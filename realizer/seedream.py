"""Seedream image generation client.

TokenHub exposes Seedream 5.5 on an OpenAI-images-shaped endpoint:

* create: ``POST {base}/images/generations``
  -> ``{"data": [{"url": "https://..."}]}``
* reference images are passed as ``image`` entries, each a data URL
  (``data:image/png;base64,...``); text-only calls omit the key entirely.
* ``watermark`` is sent as ``false`` so generated reference views are clean.
* the response only carries a URL, so the PNG is downloaded separately with
  the same HTTP client.

The endpoint is fixed by the plan: ``https://ai-tokenhub.com/api/v3`` with
model ``doubao-seedream-5-5-261028``. Both are settings so a test or a
self-hosted gateway can point elsewhere.
"""

from __future__ import annotations

import base64
from pathlib import Path

import httpx

from .config import Settings

_DEFAULT_MIME = "image/png"
_MIME_BY_SUFFIX = {
    ".png": "image/png",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".webp": "image/webp",
}


class SeedreamError(RuntimeError):
    """Raised when Seedream rejects a request or returns no usable image."""

    def __init__(
        self,
        message: str,
        *,
        http_status: int | None = None,
        body: str = "",
    ) -> None:
        super().__init__(message)
        self.http_status = http_status
        self.body = body


def _image_mime(path: Path) -> str:
    return _MIME_BY_SUFFIX.get(path.suffix.lower(), _DEFAULT_MIME)


def _data_url(path: Path) -> str:
    try:
        payload = path.read_bytes()
    except OSError as exc:
        raise SeedreamError(f"cannot read reference image {path}: {exc}") from exc
    encoded = base64.b64encode(payload).decode("ascii")
    return f"data:{_image_mime(path)};base64,{encoded}"


def _safe_json(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


def _raise_for_error(response: httpx.Response) -> None:
    if response.is_success:
        return
    body = response.text
    detail = body[:500] if body else "empty response body"
    raise SeedreamError(
        f"Seedream request failed with HTTP {response.status_code}: {detail}",
        http_status=response.status_code,
        body=body,
    )


class SeedreamClient:
    """Async client for the TokenHub Seedream image API."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(120.0))
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        key = self.settings.image_api_key or self.settings.llm_api_key
        headers = {"Content-Type": "application/json"}
        if key:
            headers["Authorization"] = f"Bearer {key}"
        return headers

    def _url(self, path: str) -> str:
        return self.settings.image_base_url.rstrip("/") + path

    async def generate(
        self,
        prompt: str,
        *,
        images: list[Path] | None = None,
        size: str | None = None,
    ) -> bytes:
        """Generate one image and return its raw bytes.

        ``images`` are sent as base64 data URLs in order; when omitted the
        ``image`` key is absent so the endpoint runs text-to-image. Image
        generation is not retried: a rejected call may already be billed.
        """
        payload: dict = {
            "model": self.settings.image_model,
            "prompt": prompt,
            "size": size or self.settings.image_size,
            "watermark": False,
        }
        if images:
            payload["image"] = [_data_url(Path(image)) for image in images]

        try:
            response = await self._client.post(
                self._url("/images/generations"),
                headers=self._headers(),
                json=payload,
            )
        except httpx.HTTPError as exc:
            raise SeedreamError(f"Seedream request failed: {exc}") from exc
        _raise_for_error(response)

        data = _safe_json(response).get("data")
        url = None
        if isinstance(data, list) and data and isinstance(data[0], dict):
            url = data[0].get("url")
        if not isinstance(url, str) or not url:
            raise SeedreamError("Seedream response has no data[0].url")

        try:
            download = await self._client.get(url)
        except httpx.HTTPError as exc:
            raise SeedreamError(f"Seedream image download failed: {exc}") from exc
        if not download.is_success:
            body = download.text
            raise SeedreamError(
                "Seedream image download failed with HTTP "
                f"{download.status_code}: {body[:500] if body else 'empty response body'}",
                http_status=download.status_code,
                body=body,
            )
        return download.content
