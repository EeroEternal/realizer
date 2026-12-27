"""Tests for Realizer Cinema Studio routes (/cinema and /api/cinema/*)."""

from __future__ import annotations

import time
from pathlib import Path

from fastapi.testclient import TestClient

from realizer.config import Settings
from realizer.server import create_app


def _sample_plan() -> dict:
    return {
        "schema_version": 1,
        "shot_id": "cinema_shot_01",
        "duration": 5,
        "fps": 24,
        "scene_setting": "Rainy Tokyo backstreet at night, glowing neon signs",
        "constraints": ["color_science:Neo-Noir", "aspect_ratio:16:9"],
        "camera": {
            "lens_mm": 35.0,
            "movement": "slow dolly-in",
            "distance_m": [5.2, 2.6],
            "aperture": 2.0,
            "focus": "actor eyes",
        },
        "actor": {
            "identity": "lin_mei",
            "costume": "dark trench coat",
            "axis_side": "left",
            "gaze": "camera",
            "portraits": [],
        },
        "lighting": {
            "ambient_kelvin": 4200,
            "key_kelvin": 3200,
            "key_intensity": [0.85, 1.0],
            "description": "moody rim light",
        },
        "timeline": [
            {
                "time": [0.0, 5.0],
                "action": "turns slowly toward camera",
                "subject": "lin_mei",
            }
        ],
        "diffusion": {
            "num_inference_steps": 30,
            "guidance_scale": 6.0,
            "flow_shift": 5.0,
            "text_embed_scale": 1.0,
            "prompt_blend_mode": "blend",
            "prompt_blend_curve": "cosine",
            "negative_prompt": "flickering, face drift",
            "enable_video_timeline": True,
            "enable_mid_preview": True,
        },
        "preferred_mode": "auto",
    }


def _make_client(tmp_path: Path) -> TestClient:
    settings = Settings(
        h3_provider="mock",
        data_dir=str(tmp_path / "data"),
        h3_poll_interval=0.05,
    )
    app = create_app(settings)
    return TestClient(app)


def test_cinema_page_and_capabilities(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        page = client.get("/cinema")
        assert page.status_code == 200
        assert "REALIZER CINEMA" in page.text

        caps = client.get("/api/cinema/capabilities")
        assert caps.status_code == 200
        body = caps.json()
        assert body["active_provider"] == "mock"
        assert "h3" in body["capabilities"]
        assert "omni" in body["capabilities"]


def test_cinema_compile_valid_and_invalid(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        ok = client.post(
            "/api/cinema/compile",
            json={"plan": _sample_plan(), "provider": "omni"},
        )
        assert ok.status_code == 200
        data = ok.json()
        assert data["provider"] == "omni"
        assert data["compiled"]["shot_id"] == "cinema_shot_01"
        assert "35mm cinema lens" in data["compiled"]["plan"]["prompt"]

        bad = client.post(
            "/api/cinema/compile",
            json={"plan": {"shot_id": ""}, "provider": "omni"},
        )
        assert bad.status_code == 422

        bad_provider = client.post(
            "/api/cinema/compile",
            json={"plan": _sample_plan(), "provider": "nonexistent"},
        )
        assert bad_provider.status_code == 422


def test_cinema_generate_mock_end_to_end(tmp_path: Path) -> None:
    with _make_client(tmp_path) as client:
        res = client.post(
            "/api/cinema/generate",
            json={"plan": _sample_plan(), "provider": "mock"},
        )
        assert res.status_code == 200
        body = res.json()
        session_id = body["session_id"]
        shot_id = body["shot"]["id"]
        assert body["provider"] == "mock"
        assert body["shot"]["status"] in {"submitted", "running", "ready"}

        # Wait briefly for mock ffmpeg clip generation to finish
        status = body["shot"]["status"]
        deadline = time.time() + 15.0
        while status not in {"ready", "failed"} and time.time() < deadline:
            time.sleep(0.15)
            sess = client.get(f"/api/sessions/{session_id}").json()
            matched = [s for s in sess["shots"] if s["id"] == shot_id]
            assert matched
            status = matched[0]["status"]

        assert status == "ready"
        clip = client.get(f"/api/shots/{shot_id}/clip")
        assert clip.status_code == 200
        assert clip.headers["content-type"].startswith("video/mp4")
