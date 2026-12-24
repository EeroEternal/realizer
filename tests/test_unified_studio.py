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


def test_bob_previs_and_nle_export(tmp_path):
    import io
    import zipfile

    import pytest
    from realizer.film_previs_bob import find_bob
    from realizer.projects import ProjectAttempt, ProjectScene, ProjectScenePlan, ProjectShot, ShotPromptPlan
    from realizer.scene import PlanCharacter

    settings = Settings(h3_provider="mock", data_dir=str(tmp_path))
    app = create_app(settings)
    with TestClient(app) as client:
        created = client.post(
            "/api/projects",
            json={"title": "NLE Demo", "script": "Lin walks along a pier."},
        )
        assert created.status_code == 200
        pid = created.json()["project"]["id"]

        store = app.state.project_service.store
        proj = store.load(pid)
        proj.scene_plan = ProjectScenePlan(
            title="NLE Demo",
            logline="Pier walk",
            characters=[PlanCharacter(id="Lin", name="Lin", appearance="Ferry pilot")],
            scenes=[ProjectScene(heading="EXT. PIER", location="Pier", weather="Foggy")],
        )
        clip_path = store.media_path(pid, "shots/shot_1/attempt-01.mp4")
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        clip_path.write_bytes(b"fake-mp4-bytes")
        proj.shots = [
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="Lin walks forward",
                characters=["Lin"],
                duration=5,
                dialogue=["你好，港口。"],
                shot_design="[Push in] slow dolly",
                plan=ShotPromptPlan(
                    prompt="[Push in] Lin walks on pier",
                    mode="t2v",
                    duration=5,
                    hard_cut=True,
                    effective_continuity="hard_cut",
                ),
                attempts=[
                    ProjectAttempt(
                        attempt=1,
                        seed=1,
                        clip="shots/shot_1/attempt-01.mp4",
                        technical={"video_duration_s": 5.0},
                        technical_pass=True,
                        accepted=True,
                    )
                ],
                selected_attempt=1,
                status="accepted",
            )
        ]
        store.save(proj)

        nle = client.get(f"/api/projects/{pid}/export-nle")
        assert nle.status_code == 200
        assert nle.headers["content-type"] == "application/zip"
        with zipfile.ZipFile(io.BytesIO(nle.content)) as zf:
            names = set(zf.namelist())
            assert {"timeline.edl", "dialogue.srt", "project_manifest.json", "clips/01_shot_1.mp4"} <= names
            assert "TITLE: NLE Demo" in zf.read("timeline.edl").decode("utf-8")
            assert "你好，港口。" in zf.read("dialogue.srt").decode("utf-8")

        try:
            find_bob()
        except FileNotFoundError:
            pytest.skip("bob executable not available")

        previs = client.post(
            f"/api/projects/{pid}/shots/shot_1/previs",
            json={"bind_frames": True},
        )
        assert previs.status_code == 200
        shot = previs.json()["project"]["shots"][0]
        assert shot["previs_urls"]["start"].endswith("shots/shot_1/previs/start.png")
        assert shot["previs_urls"]["end"].endswith("shots/shot_1/previs/end.png")
        assert shot["reference_first_frame_url"] == shot["previs_urls"]["start"]
        assert shot["reference_last_frame_url"] == shot["previs_urls"]["end"]
        assert client.get(shot["previs_urls"]["start"]).status_code == 200
