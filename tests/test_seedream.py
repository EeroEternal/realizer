import asyncio
import base64
import json

import pytest

from realizer.config import Settings

PNG_BYTES = b"\x89PNG\r\n\x1a\nfake-image-payload"
MODEL = "doubao-seedream-5-5-261028"


def settings(**overrides) -> Settings:
    values = {
        "image_model": MODEL,
        "image_base_url": "https://ai-tokenhub.com/api/v3",
        "image_api_key": "image-key",
        "image_size": "2K",
        "llm_api_key": "llm-key",
    }
    values.update(overrides)
    return Settings(**values)


def test_seedream_posts_v3_with_base64_images(tmp_path):
    import httpx

    from realizer.seedream import SeedreamClient

    image = tmp_path / "front.png"
    image.write_bytes(PNG_BYTES)
    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "POST":
            return httpx.Response(
                200, json={"data": [{"url": "https://cdn.example/out.png"}]}
            )
        return httpx.Response(200, content=b"GENERATED-IMAGE-BYTES")

    async def scenario():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            client = SeedreamClient(settings(), client=http)
            result = await client.generate("A calm portrait", images=[image])
            assert result == b"GENERATED-IMAGE-BYTES"

    asyncio.run(scenario())

    post = seen[0]
    assert post.method == "POST"
    assert str(post.url) == "https://ai-tokenhub.com/api/v3/images/generations"
    assert post.headers["authorization"] == "Bearer image-key"

    payload = json.loads(post.content)
    assert payload["model"] == MODEL
    assert payload["prompt"] == "A calm portrait"
    assert payload["size"] == "2K"
    assert payload["watermark"] is False
    assert payload["image"] == [
        "data:image/png;base64," + base64.b64encode(PNG_BYTES).decode("ascii")
    ]

    download = seen[1]
    assert download.method == "GET"
    assert str(download.url) == "https://cdn.example/out.png"


def test_seedream_omits_image_for_text_only(tmp_path):
    import httpx

    from realizer.seedream import SeedreamClient

    seen: list[httpx.Request] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(request)
        if request.method == "POST":
            return httpx.Response(
                200, json={"data": [{"url": "https://cdn.example/out.png"}]}
            )
        return httpx.Response(200, content=b"GENERATED-IMAGE-BYTES")

    async def scenario():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            client = SeedreamClient(
                settings(image_api_key="", image_size="2K"), client=http
            )
            result = await client.generate("A calm portrait", size="1280x720")
            assert result == b"GENERATED-IMAGE-BYTES"

    asyncio.run(scenario())

    post = seen[0]
    assert post.url.path == "/api/v3/images/generations"
    # No dedicated image key: fall back to the director LLM key.
    assert post.headers["authorization"] == "Bearer llm-key"

    payload = json.loads(post.content)
    assert "image" not in payload
    assert payload["size"] == "1280x720"


def test_seedream_reports_http_errors(tmp_path):
    import httpx

    from realizer.seedream import SeedreamClient, SeedreamError

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            409,
            json={
                "error": {
                    "code": "content_policy",
                    "message": "request blocked by content policy",
                }
            },
        )

    async def scenario():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            client = SeedreamClient(settings(), client=http)
            with pytest.raises(SeedreamError) as excinfo:
                await client.generate("A calm portrait")
            message = str(excinfo.value)
            assert "409" in message
            assert "request blocked by content policy" in message
            assert excinfo.value.http_status == 409
            assert "content_policy" in excinfo.value.body

    asyncio.run(scenario())


def test_seedream_reports_missing_url(tmp_path):
    import httpx

    from realizer.seedream import SeedreamClient, SeedreamError

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(200, json={"data": []})

    async def scenario():
        transport = httpx.MockTransport(handler)
        async with httpx.AsyncClient(transport=transport) as http:
            client = SeedreamClient(settings(), client=http)
            with pytest.raises(SeedreamError, match="data\\[0\\]\\.url"):
                await client.generate("A calm portrait")

    asyncio.run(scenario())


def test_image_settings_load_from_env(monkeypatch):
    monkeypatch.setenv("REALIZER_IMAGE_BASE_URL", "https://images.example/api/v3")
    monkeypatch.setenv("REALIZER_IMAGE_API_KEY", "env-image-key")
    monkeypatch.setenv("REALIZER_IMAGE_SIZE", "1280x720")
    monkeypatch.setenv("REALIZER_AUTO_GENERATE_REFERENCES", "false")

    settings = Settings.from_env()

    assert settings.image_base_url == "https://images.example/api/v3"
    assert settings.image_api_key == "env-image-key"
    assert settings.image_size == "1280x720"
    assert settings.auto_generate_references is False
