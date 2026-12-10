"""MiniMax H3 V2 client.

Contract, read from the official international docs on 2026-12-11
(https://platform.minimax.io/docs/api-reference/video-generation-v2-create and
.../video-generation-v2-query):

* create:  ``POST {base}/video_generation``      -> ``{"task_id": "..."}``
* query:   ``GET  {base}/query/video_generation/{task_id}``
           -> ``{"task": {"id", "status", "content": {"url"}, "error": {...}}}``
           (``response_format=flat`` returns the task at the top level)
* status:  ``queued`` / ``running`` / ``succeeded`` / ``failed`` / ``cancelled``
* ``first_frame`` / ``last_frame`` roles are mutually exclusive with
  ``reference_*`` roles.
* t2v requires a concrete ratio; i2v is always ``adaptive``; r2v defaults to
  ``adaptive`` except on Lite / NC, which do not support it yet.
* a create request whose outcome is uncertain must not be blindly resent.

Request shapes are verified against the docs and one live generation; latency,
cost and continuity quality are measured, not guaranteed, and depend on the
account, model variant and resolution.
"""

from __future__ import annotations

import asyncio
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path

import httpx

from .config import Settings
from .media import MediaError, render_placeholder, to_media_url
from .world import ShotPlan

MODEL_LIMITS: dict[str, dict[str, object]] = {
    "MiniMax-H3": {"resolutions": {"480P", "768P", "2K"}, "min": 4, "max": 15},
    "MiniMax-H3-Highspeed": {"resolutions": {"480P", "768P"}, "min": 4, "max": 15},
    "MiniMax-H3-Lite": {"resolutions": {"480P", "768P"}, "min": 4, "max": 15},
    "MiniMax-H3-Max": {"resolutions": {"480P", "768P"}, "min": 5, "max": 15},
    "MiniMax-H3-Max-Turbo": {"resolutions": {"480P", "768P"}, "min": 5, "max": 15},
    "MiniMax-H3-MG": {"resolutions": {"768P", "2K"}, "min": 4, "max": 15},
    "MiniMax-H3-NC": {"resolutions": {"480P", "768P"}, "min": 4, "max": 15},
}
# Lite and NC do not support `adaptive` yet; they need a concrete ratio.
NO_ADAPTIVE_RATIO = {"MiniMax-H3-Lite", "MiniMax-H3-NC"}
# Only these accept `extra.prompt_expansion_mode`.
SUPPORTS_EXTRA = {"MiniMax-H3-Max", "MiniMax-H3-Max-Turbo"}
RATIOS = {"21:9", "16:9", "4:3", "1:1", "3:4", "9:16", "adaptive"}
MAX_TEXT_CHARS = 7000
MAX_REFERENCE_IMAGES = 9
MAX_REFERENCE_VIDEOS = 3
MAX_REFERENCE_AUDIOS = 3

_TERMINAL = {"succeeded", "failed", "cancelled"}


class H3Error(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        request_id: str | None = None,
        http_status: int | None = None,
        uncertain: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.request_id = request_id
        self.http_status = http_status
        self.uncertain = uncertain

    def __str__(self) -> str:  # keep request_id visible in logs
        base = super().__str__()
        extras = [x for x in (f"code={self.code}", f"request_id={self.request_id}") if x]
        return f"{base} ({', '.join(extras)})" if extras else base


@dataclass
class TaskInfo:
    id: str
    status: str
    url: str | None = None
    error: str | None = None
    # Present when the task was created with response_format=flat.
    usage: dict | None = None
    resolution: str | None = None
    duration: int | None = None

    @property
    def done(self) -> bool:
        return self.status in _TERMINAL


def clamp_plan(plan: ShotPlan, settings: Settings) -> ShotPlan:
    """Force duration / resolution / ratio into what the model accepts."""
    limits = MODEL_LIMITS.get(settings.h3_model, MODEL_LIMITS["MiniMax-H3"])
    resolutions = limits["resolutions"]
    duration = plan.duration or settings.h3_duration
    lowest = int(limits["min"])
    highest = min(int(limits["max"]), max(lowest, int(settings.h3_max_duration or limits["max"])))
    duration = max(lowest, min(highest, int(duration)))
    resolution = plan.resolution or settings.h3_resolution
    if resolution not in resolutions:
        # Fall back to the cheapest documented output rather than the largest.
        resolution = "768P" if "768P" in resolutions else sorted(resolutions)[0]

    explicit = plan.ratio if plan.ratio in RATIOS and plan.ratio != "adaptive" else None
    if explicit is None:
        explicit = settings.h3_ratio if settings.h3_ratio in RATIOS else "16:9"
    if explicit == "adaptive":
        explicit = "16:9"
    if plan.mode == "t2v":
        ratio = explicit  # t2v requires a concrete ratio
    elif settings.h3_model in NO_ADAPTIVE_RATIO:
        ratio = explicit
    else:
        # i2v is always adaptive (driven by the input frame); r2v defaults to it.
        ratio = "adaptive"
    return plan.model_copy(
        update={"duration": duration, "resolution": resolution, "ratio": ratio}
    )


def _media_item(kind: str, url: str, role: str) -> dict:
    key = {"image": "image_url", "video": "video_url", "audio": "audio_url"}[kind]
    return {"type": key, key: {"url": url}, "role": role}


def build_payload(plan: ShotPlan, settings: Settings) -> dict:
    """Turn a ShotPlan into an H3 create request body, validating as we go."""
    prompt = plan.prompt.strip()
    if not prompt:
        raise H3Error("prompt must not be empty")
    if len(prompt) > MAX_TEXT_CHARS:
        raise H3Error(f"prompt is {len(prompt)} chars, limit is {MAX_TEXT_CHARS}")

    plan = clamp_plan(plan, settings)
    has_frames = bool(plan.first_frame or plan.last_frame)
    has_refs = bool(plan.reference_images or plan.reference_videos or plan.reference_audios)
    if has_frames and has_refs:
        raise H3Error("first/last frame roles cannot be combined with reference roles")
    if plan.mode == "t2v" and (has_frames or has_refs):
        raise H3Error("t2v plan must not carry frames or references")
    if plan.mode == "i2v" and not has_frames:
        raise H3Error("i2v plan needs a first or last frame")
    if plan.mode == "r2v" and not has_refs:
        raise H3Error("r2v plan needs at least one reference")
    if plan.mode == "t2v" and plan.ratio == "adaptive":
        raise H3Error("text-to-video requires an explicit ratio")
    if len(plan.reference_images) > MAX_REFERENCE_IMAGES:
        raise H3Error(f"at most {MAX_REFERENCE_IMAGES} reference images")
    if len(plan.reference_videos) > MAX_REFERENCE_VIDEOS:
        raise H3Error(f"at most {MAX_REFERENCE_VIDEOS} reference videos")
    if len(plan.reference_audios) > MAX_REFERENCE_AUDIOS:
        raise H3Error(f"at most {MAX_REFERENCE_AUDIOS} reference audio clips")
    if plan.reference_audios and not (plan.reference_images or plan.reference_videos):
        raise H3Error("reference audio must travel with an image or video reference")

    try:
        content: list[dict] = [{"type": "text", "text": prompt}]
        if plan.first_frame:
            content.append(_media_item("image", to_media_url(plan.first_frame), "first_frame"))
        if plan.last_frame:
            content.append(_media_item("image", to_media_url(plan.last_frame), "last_frame"))
        for ref in plan.reference_images:
            content.append(_media_item("image", to_media_url(ref), "reference_image"))
        for ref in plan.reference_videos:
            content.append(_media_item("video", to_media_url(ref), "reference_video"))
        for ref in plan.reference_audios:
            content.append(_media_item("audio", to_media_url(ref), "reference_audio"))
    except MediaError as exc:
        raise H3Error(str(exc)) from exc

    payload: dict = {
        "model": settings.h3_model,
        "content": content,
        "resolution": plan.resolution,
        "duration": plan.duration,
        "ratio": plan.ratio,
    }
    if not settings.h3_audio:
        payload["audio"] = False
    if settings.h3_response_format and settings.h3_response_format != "task":
        payload["response_format"] = settings.h3_response_format
    if settings.h3_prompt_expansion and settings.h3_model in SUPPORTS_EXTRA:
        payload["extra"] = {"prompt_expansion_mode": settings.h3_prompt_expansion}
    if settings.h3_aigc_watermark:
        payload["aigc_watermark"] = True
    return payload


def _raise_for_error(response: httpx.Response) -> None:
    if response.status_code < 400:
        body = _safe_json(response)
        base_resp = body.get("base_resp") if isinstance(body, dict) else None
        if isinstance(base_resp, dict) and base_resp.get("status_code"):
            raise H3Error(
                base_resp.get("status_msg", "H3 rejected the request"),
                code=str(base_resp.get("status_code")),
                http_status=response.status_code,
            )
        return
    body = _safe_json(response)
    err = body.get("error") if isinstance(body, dict) else None
    err = err if isinstance(err, dict) else {}
    message = err.get("message") or (response.text[:300] if response.text else "HTTP error")
    raise H3Error(
        message,
        code=err.get("type") or err.get("code"),
        request_id=body.get("request_id") if isinstance(body, dict) else None,
        http_status=response.status_code,
    )


def _safe_json(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


class H3Client:
    """Async client for the official H3 V2 endpoints."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(120.0))
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        if not self.settings.h3_api_key:
            raise H3Error("H3 API key is not configured (REALIZER_H3_API_KEY)")
        return {
            "Authorization": f"Bearer {self.settings.h3_api_key}",
            "Content-Type": "application/json",
        }

    def _url(self, path: str) -> str:
        return self.settings.h3_base_url.rstrip("/") + path

    async def _with_retry(self, call, *, attempts: int = 3, delay: float | None = None):
        """Retry transport failures on free, idempotent calls.

        Only used for query and download. A create request is never retried:
        the task may already have been accepted and billed.
        """
        pause = self.settings.h3_retry_delay if delay is None else delay
        last: Exception | None = None
        for attempt in range(attempts):
            try:
                return await call()
            except httpx.HTTPError as exc:
                last = exc
                if attempt + 1 < attempts:
                    await asyncio.sleep(pause * (attempt + 1))
        raise H3Error(f"request failed after {attempts} attempts: {last}") from last

    async def create(self, plan: ShotPlan) -> str:
        payload = build_payload(plan, self.settings)
        try:
            response = await self._client.post(
                self._url("/video_generation"), headers=self._headers(), json=payload
            )
        except httpx.HTTPError as exc:
            # The task may or may not have been accepted; resending would risk
            # a duplicate paid generation.
            raise H3Error(f"create request failed: {exc}", uncertain=True) from exc
        _raise_for_error(response)
        task_id = _safe_json(response).get("task_id")
        if not task_id:
            raise H3Error("create response has no task_id", uncertain=True)
        return str(task_id)

    async def query(self, task_id: str) -> TaskInfo:
        async def call() -> httpx.Response:
            response = await self._client.get(
                self._url(f"/query/video_generation/{task_id}"), headers=self._headers()
            )
            _raise_for_error(response)
            return response

        response = await self._with_retry(call)
        body = _safe_json(response)
        # `response_format=task` nests the task; `flat` returns it at top level.
        task = body.get("task") if isinstance(body.get("task"), dict) else body
        status = str(task.get("status", "running"))
        content = task.get("content") or {}
        error = task.get("error") or {}
        error_text = None
        if isinstance(error, dict) and error:
            error_text = f"{error.get('code', '')}: {error.get('message', '')}".strip(": ")
        return TaskInfo(
            id=str(task.get("id", task_id)),
            status=status,
            url=content.get("url") if isinstance(content, dict) else None,
            error=error_text,
            usage=task.get("usage") if isinstance(task.get("usage"), dict) else None,
            resolution=task.get("resolution"),
            duration=task.get("duration"),
        )

    async def wait(self, task_id: str, on_update=None) -> TaskInfo:
        deadline = time.monotonic() + self.settings.h3_poll_timeout
        while True:
            info = await self.query(task_id)
            if on_update:
                on_update(info)
            if info.status == "succeeded":
                if not info.url:
                    raise H3Error("task succeeded without a content url")
                return info
            if info.status == "failed":
                raise H3Error(info.error or "generation failed")
            if info.status == "cancelled":
                raise H3Error("generation cancelled")
            if time.monotonic() > deadline:
                raise H3Error(f"timed out after {self.settings.h3_poll_timeout:.0f}s")
            await asyncio.sleep(self.settings.h3_poll_interval)

    async def download(self, url: str, dest: str | Path) -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if url.startswith("file://"):
            shutil.copyfile(url[len("file://") :], dest)
            return dest
        if not url.startswith(("http://", "https://")):
            shutil.copyfile(url, dest)
            return dest

        async def call() -> Path:
            async with self._client.stream("GET", url) as response:
                if response.status_code >= 400:
                    raise H3Error(f"download failed with HTTP {response.status_code}")
                with dest.open("wb") as handle:
                    async for chunk in response.aiter_bytes():
                        handle.write(chunk)
            return dest

        return await self._with_retry(call)


class MockH3:
    """Offline stand-in that renders a synthetic clip with ffmpeg.

    It keeps the whole loop (plan -> task -> clip -> last frame -> next plan)
    runnable without an API key, so continuity logic can be tested for free.
    """

    def __init__(self, settings: Settings, delay: float = 1.0) -> None:
        self.settings = settings
        self.delay = delay
        self._tasks: dict[str, dict] = {}

    async def aclose(self) -> None:
        return None

    async def create(self, plan: ShotPlan) -> str:
        build_payload(plan, self.settings)  # validate exactly like the real client
        task_id = f"mock-{uuid.uuid4().hex[:10]}"
        self._tasks[task_id] = {"plan": plan, "created": time.monotonic(), "path": None}
        return task_id

    async def query(self, task_id: str) -> TaskInfo:
        task = self._tasks.get(task_id)
        if task is None:
            raise H3Error(f"unknown task {task_id}")
        if time.monotonic() - task["created"] < self.delay:
            return TaskInfo(id=task_id, status="running")
        if task["path"] is None:
            plan = clamp_plan(task["plan"], self.settings)
            out = self.settings.clips_dir / f"{task_id}.mp4"
            try:
                render_placeholder(out, duration=int(plan.duration or 6))
            except MediaError as exc:
                return TaskInfo(id=task_id, status="failed", error=str(exc))
            task["path"] = out
        plan = clamp_plan(task["plan"], self.settings)
        return TaskInfo(
            id=task_id,
            status="succeeded",
            url=f"file://{task['path']}",
            usage={
                "output_seconds": int(plan.duration or 6),
                "input_seconds": 0,
                "input_image_count": 1 if plan.first_frame else 0,
            },
            resolution=plan.resolution,
            duration=plan.duration,
        )

    async def wait(self, task_id: str, on_update=None) -> TaskInfo:
        deadline = time.monotonic() + self.settings.h3_poll_timeout
        while True:
            info = await self.query(task_id)
            if on_update:
                on_update(info)
            if info.status == "succeeded":
                return info
            if info.status in {"failed", "cancelled"}:
                raise H3Error(info.error or f"generation {info.status}")
            if time.monotonic() > deadline:
                raise H3Error("mock generation timed out")
            await asyncio.sleep(min(self.settings.h3_poll_interval, 0.5))

    async def download(self, url: str, dest: str | Path) -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        source = url[len("file://") :] if url.startswith("file://") else url
        if Path(source).resolve() != dest.resolve():
            shutil.copyfile(source, dest)
        return dest


def build_h3(settings: Settings):
    if settings.h3_provider == "mock":
        return MockH3(settings)
    return H3Client(settings)
