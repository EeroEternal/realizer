"""Integration tests for V3 capabilities unified into the Studio workflow."""

from __future__ import annotations

import base64
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from realizer.config import Settings
from realizer.server import create_app


def _png_data_url(color: str = "red") -> str:
    buf = BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format="PNG")
    return "data:image/png;base64," + base64.b64encode(buf.getvalue()).decode("ascii")


def test_unified_studio_references_sound_and_grade(tmp_path):
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path))
    app = create_app(settings)
    with TestClient(app) as client:
        page = client.get("/studio")
        assert page.status_code == 200
        assert "/studio.js" in page.text

        js = client.get("/studio.js")
        assert js.status_code == 200
        for tab_id in ('"script"', '"cast"', '"shots"', '"production"', '"sound"', '"master"'):
            assert tab_id in js.text

        voices = client.get("/api/studio/voices")
        assert voices.status_code == 200

        created = client.post(
            "/api/projects",
            json={"title": "Unified Test", "script": "Lin walks along a quiet pier."},
        )
        assert created.status_code == 200
        project = created.json()["project"]
        pid = project["id"]

        up = client.post(
            f"/api/projects/{pid}/references",
            json={"kind": "actor", "target": "Lin", "data_url": _png_data_url("blue")},
        )
        assert up.status_code == 200
        project = up.json()["project"]
        actor_url = project["references_urls"]["actors"]["Lin"]
        assert actor_url.startswith(f"/api/projects/{pid}/media/references/actor-Lin.png")
        assert client.get(actor_url).status_code == 200

        patched = client.patch(
            f"/api/projects/{pid}",
            json={
                "base_revision": project["revision"],
                "changes": {
                    "sound": {
                        "original_db": -6,
                        "voices": {"Lin": 12},
                        "music": "warm",
                        "music_db": -18,
                        "effects": True,
                        "enable_dubbing": False,
                    },
                    "color_grade": {
                        "contrast": 1.05,
                        "saturation": 0.92,
                        "gamma": 1.04,
                        "split_tone": 0.05,
                    },
                },
            },
        )
        assert patched.status_code == 200
        project = patched.json()["project"]
        assert project["sound"]["music"] == "warm"
        assert project["sound"]["voices"] == {"Lin": 12}
        assert project["color_grade"]["contrast"] == 1.05

        removed = client.delete(f"/api/projects/{pid}/references/actor/Lin")
        assert removed.status_code == 200
        assert removed.json()["project"]["references_urls"]["actors"] == {}
