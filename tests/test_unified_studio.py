"""Integration tests for V3 capabilities unified into the Studio workflow."""

from __future__ import annotations

import base64
import time
from io import BytesIO

from fastapi.testclient import TestClient
from PIL import Image

from realizer.config import Settings
from realizer.project_service import ProjectService
from realizer.project_store import ProjectStore
from realizer.projects import ProjectScene, ProjectScenePlan
from realizer.reference_views import ensure_project_reference_views
from realizer.scene import PlanCharacter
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
        assert actor_url.startswith(f"/api/projects/{pid}/media/references/Lin-front.png")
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


def test_unified_studio_actor_view_routes_and_legacy_front_sync(tmp_path):
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path))
    app = create_app(settings)
    with TestClient(app) as client:
        created = client.post(
            "/api/projects",
            json={"title": "Reference Views", "script": "Lin walks along a pier."},
        )
        assert created.status_code == 200
        pid = created.json()["project"]["id"]

        uploaded = client.post(
            f"/api/projects/{pid}/references",
            json={"kind": "actor", "target": "Lin", "data_url": _png_data_url("blue")},
        )
        assert uploaded.status_code == 200
        project = uploaded.json()["project"]
        front = next(
            view
            for view in project["references"]["actor_views"]["Lin"]
            if view["id"] == "front"
        )
        assert front["image"] == "references/Lin-front.png"
        assert front["source"] == "imported"
        assert project["references"]["actors"] == {
            "Lin": "references/Lin-front.png"
        }
        assert project["references_urls"]["actors"]["Lin"].endswith(
            "/references/Lin-front.png"
        )

        patched = client.patch(
            f"/api/projects/{pid}/references/actors/Lin/views/front",
            json={"prompt": "  Lin, front view, soft studio light  "},
        )
        assert patched.status_code == 200
        front = next(
            view
            for view in patched.json()["project"]["references"]["actor_views"]["Lin"]
            if view["id"] == "front"
        )
        assert front["prompt"] == "  Lin, front view, soft studio light  "
        assert front["image"] == "references/Lin-front.png"

        imported = client.post(
            f"/api/projects/{pid}/references/actors/Lin/views/front/import",
            json={"data_url": _png_data_url("green")},
        )
        assert imported.status_code == 200
        project = imported.json()["project"]
        front = next(
            view
            for view in project["references"]["actor_views"]["Lin"]
            if view["id"] == "front"
        )
        assert front["image"] == "references/Lin-front.png"
        assert front["source"] == "imported"
        assert front["stale"] is False
        # The legacy map is no longer a second source of truth.
        assert project["references"]["actors"] == {}
        assert project["references_urls"]["actors"]["Lin"].endswith(
            "/references/Lin-front.png"
        )
        assert client.get(project["references_urls"]["actors"]["Lin"]).status_code == 200

        removed = client.delete(
            f"/api/projects/{pid}/references/actors/Lin/views/front"
        )
        assert removed.status_code == 200
        project = removed.json()["project"]
        front = next(
            view
            for view in project["references"]["actor_views"]["Lin"]
            if view["id"] == "front"
        )
        assert front["image"] is None
        assert front["source"] is None
        assert front["stale"] is False
        assert front["prompt"] == "  Lin, front view, soft studio light  "
        assert project["references_urls"]["actors"] == {}

        unknown = client.delete(
            f"/api/projects/{pid}/references/actors/Lin/views/profile"
        )
        assert unknown.status_code == 422

        invalid = client.post(
            f"/api/projects/{pid}/references/actors/Lin/views/front/import",
            json={"data_url": "data:image/png;base64,not-base64!"},
        )
        assert invalid.status_code == 422


def test_unified_studio_reference_generation_route(tmp_path):
    class FakeSeedream:
        def __init__(self) -> None:
            self.prompts: list[str] = []

        async def generate(self, prompt, *, images=None, size=None):
            self.prompts.append(prompt)
            buf = BytesIO()
            Image.new("RGB", (32, 32), "green").save(buf, format="PNG")
            return buf.getvalue()

        async def aclose(self) -> None:
            pass

    seedream = FakeSeedream()
    settings = Settings(
        h3_provider="mock",
        data_dir=str(tmp_path),
        image_model="doubao-seedream-5-5-261028",
    )
    store = ProjectStore(settings, repo_root=tmp_path)
    service = ProjectService(
        settings,
        store=store,
        h3_factory=lambda: None,
        seedream_factory=lambda settings: seedream,
    )
    app = create_app(settings, project_service=service)
    with TestClient(app) as client:
        created = client.post(
            "/api/projects",
            json={"title": "Reference Generation", "script": "Lin waits."},
        )
        assert created.status_code == 200
        pid = created.json()["project"]["id"]

        project = service.get_project(pid)
        project.scene_plan = ProjectScenePlan(
            title="Reference Generation",
            logline="",
            characters=[PlanCharacter(id="Lin", name="Lin")],
            scenes=[ProjectScene(heading="PIER - DAY")],
        )
        ensure_project_reference_views(project)
        store.save(project)

        response = client.post(
            f"/api/projects/{pid}/references/actors/Lin/generate",
            json={"views": ["front"]},
        )
        assert response.status_code == 200
        job = response.json()["job"]
        assert job["kind"] == "references"
        assert job["status"] == "queued"

        detail = None
        deadline = time.time() + 5
        while time.time() < deadline:
            detail = client.get(f"/api/projects/{pid}").json()["project"]
            if (
                detail["active_job"] is None
                and detail["last_job"] is not None
                and detail["last_job"]["kind"] == "references"
            ):
                break
            time.sleep(0.01)
        assert detail is not None
        assert detail["last_job"]["id"] == job["id"]
        assert detail["last_job"]["status"] == "succeeded"
        assert len(seedream.prompts) == 1

        front = next(
            view
            for view in detail["references"]["actor_views"]["Lin"]
            if view["id"] == "front"
        )
        assert front["image"] == "references/Lin-front.png"
        assert front["source"] == "generated"
        assert front["stale"] is False
        assert front["error"] is None
        assert detail["references_urls"]["actors"]["Lin"].endswith(
            "/references/Lin-front.png"
        )
        assert (
            client.get(detail["references_urls"]["actors"]["Lin"]).status_code
            == 200
        )


def test_unified_studio_reference_generation_route_rejects_unknown_view(tmp_path):
    settings = Settings(
        h3_provider="mock",
        data_dir=str(tmp_path),
        image_model="doubao-seedream-5-5-261028",
    )
    app = create_app(settings)
    with TestClient(app) as client:
        created = client.post(
            "/api/projects",
            json={"title": "Reference Generation", "script": "Lin waits."},
        )
        pid = created.json()["project"]["id"]
        service = app.state.project_service
        project = service.get_project(pid)
        project.scene_plan = ProjectScenePlan(
            title="Reference Generation",
            logline="",
            characters=[PlanCharacter(id="Lin", name="Lin")],
            scenes=[ProjectScene(heading="PIER - DAY")],
        )
        ensure_project_reference_views(project)
        service.store.save(project)

        response = client.post(
            f"/api/projects/{pid}/references/actors/Lin/generate",
            json={"views": ["profile"]},
        )
        assert response.status_code == 422
        assert "unknown reference view" in response.json()["detail"]


def test_studio_js_contains_reference_view_controls(tmp_path):
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path))
    with TestClient(create_app(settings)) as client:
        response = client.get("/studio.js")

    assert response.status_code == 200
    js = response.text
    for snippet in (
        '["front", "side", "back", "closeup"]',
        "reference-prompt-${actor}-${viewId}",
        "生成人物参考图",
        "导入视图",
        "references/actors/${encodeURIComponent(actor)}/generate",
        "references/actors/${encodeURIComponent(actor)}/views/${encodeURIComponent(viewId)}",
        "generate_disabled_reason",
        "effective_mode",
        "reference_first_frame",
    ):
        assert snippet in js


def test_studio_js_filters_stale_frames_and_refreshes_cast(tmp_path):
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path))
    with TestClient(create_app(settings)) as client:
        response = client.get("/studio.js")

    assert response.status_code == 200
    js = response.text
    selector = js[
        js.index("const allRefsByPath = new Map()") : js.index(
            "const hardCutShots", js.index("const allRefsByPath = new Map()")
        )
    ]
    assert "staleReferencePaths" in selector
    assert "staleReferencePaths.has(rel)" in selector
    assert 'if (activeTab === "cast") renderCastTab(tabPanels.get("cast"));' in js
    assert "referencePromptDrafts" in js


def test_studio_cast_async_actions_guard_project_switches(tmp_path):
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path))
    with TestClient(create_app(settings)) as client:
        response = client.get("/studio.js")

    assert response.status_code == 200
    js = response.text
    for name in (
        "saveReferencePrompt",
        "generateReferenceViews",
        "importReferenceView",
        "removeReferenceView",
    ):
        start = js.index(f"const {name} = async")
        end = js.index("\n  };", start)
        action = js[start:end]
        assert "const projectId = currentProjectId;" in action, name
        assert "if (projectId !== currentProjectId) return;" in action, name
