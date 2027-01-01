"""Tests for OmniClient LSP methods and Studio /api/cinema/lsp/* endpoints."""

from __future__ import annotations

import json
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from realizer.config import Settings
from realizer.h3 import H3Error, OmniClient
from realizer.server import create_app


@pytest.mark.anyio
async def test_omni_client_lsp_roundtrip(tmp_path: Path):
    seen: list[tuple[str, str]] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append((request.method, request.url.path))
        if request.method == "GET" and request.url.path == "/v1/lsp/checkpoints":
            return httpx.Response(200, json={"supported": True, "checkpoints": [{"key": "shot-20", "step_index": 8}]})
        if request.method == "POST" and request.url.path == "/v1/videos/lsp-repair":
            audit = {"checkpoint_key": "shot-20", "editable_tokens": 120, "outside_latent_max_abs": 0.0}
            return httpx.Response(
                200,
                content=b"\x00\x00\x00\x18ftypmp42fake",
                headers={"X-LSP-Audit": json.dumps(audit), "X-LSP-Checkpoint-Key": "shot-20"},
            )
        if request.method == "DELETE" and request.url.path == "/v1/lsp/checkpoints/shot-20":
            return httpx.Response(200, json={"deleted": "shot-20"})
        return httpx.Response(404)

    settings = Settings(
        data_dir=str(tmp_path),
        omni_base_url="http://fasth3.local:8003",
    )
    async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
        client = OmniClient(settings, client=http)
        listed = await client.list_lsp_checkpoints()
        assert listed["supported"] is True
        assert listed["checkpoints"][0]["key"] == "shot-20"

        clip_path, audit = await client.lsp_repair(
            checkpoint_key="shot-20",
            start_frame=20,
            stop_frame=110,
            box=[0.3, 0.2, 0.6, 0.7],
            box_keyframes=[{"frame": 20, "box": [0.3, 0.2, 0.6, 0.7]}, {"frame": 110, "box": [0.35, 0.2, 0.65, 0.7]}],
            prompt_scale=2.5,
            person_guide={"reference_frame": 2, "layers": [10, 12], "identity": 0.55},
            optimize={"enabled": True, "steps": 3, "max_delta": 0.05},
            unlock_audio=True,
            audio_window=[25, 95],
        )
        assert clip_path.is_file()
        assert clip_path.read_bytes().startswith(b"\x00\x00\x00\x18ftyp")
        assert audit["editable_tokens"] == 120
        assert audit["outside_latent_max_abs"] == 0.0

        deleted = await client.delete_lsp_checkpoint("shot-20")
        assert deleted == {"deleted": "shot-20"}

        with pytest.raises(H3Error):
            await client.delete_lsp_checkpoint("../escape")


def test_studio_cinema_lsp_routes(tmp_path: Path, monkeypatch: pytest.MonkeyPatch):
    settings = Settings(
        data_dir=str(tmp_path),
        h3_provider="mock",
    )
    settings.clips_dir.mkdir(parents=True, exist_ok=True)
    app = create_app(settings)

    class FakeOmni:
        async def aclose(self):
            return None

        async def list_lsp_checkpoints(self):
            return {"supported": True, "checkpoints": [{"key": "shot-20", "step_index": 8}]}

        async def delete_lsp_checkpoint(self, key: str):
            return {"deleted": key}

        async def lsp_repair(self, **kwargs):
            out = settings.clips_dir / "lsp-deadbeef01.mp4"
            out.write_bytes(b"\x00\x00\x00\x18ftypmp42repaired")
            return out, {"checkpoint_key": kwargs["checkpoint_key"], "outside_latent_max_abs": 0.0}

    monkeypatch.setattr("realizer.h3.OmniClient", lambda _s: FakeOmni())

    with TestClient(app) as tc:
        r = tc.get("/api/cinema/lsp/checkpoints")
        assert r.status_code == 200
        assert r.json()["checkpoints"][0]["key"] == "shot-20"

        bad = tc.post(
            "/api/cinema/lsp/repair",
            json={"checkpoint_key": "shot-20", "start_frame": 50, "stop_frame": 50, "box": [0.1, 0.1, 0.5, 0.5]},
        )
        assert bad.status_code == 422

        ok = tc.post(
            "/api/cinema/lsp/repair",
            json={
                "checkpoint_key": "shot-20",
                "start_frame": 20,
                "stop_frame": 110,
                "box_keyframes": [{"frame": 20, "box": [0.3, 0.2, 0.6, 0.7]}, {"frame": 110, "box": [0.34, 0.2, 0.64, 0.7]}],
                "prompt_scale": 2.5,
                "unlock_audio": True,
                "audio_window": [25, 95],
            },
        )
        assert ok.status_code == 200
        body = ok.json()
        assert body["clip_url"] == "/api/cinema/lsp/clips/lsp-deadbeef01"
        assert body["audit"]["outside_latent_max_abs"] == 0.0

        clip = tc.get(body["clip_url"])
        assert clip.status_code == 200
        assert clip.content.startswith(b"\x00\x00\x00\x18ftyp")

        esc = tc.get("/api/cinema/lsp/clips/..%2Fsecret")
        assert esc.status_code in (400, 404)

        del_r = tc.delete("/api/cinema/lsp/checkpoints/shot-20")
        assert del_r.status_code == 200
        assert del_r.json() == {"deleted": "shot-20"}
