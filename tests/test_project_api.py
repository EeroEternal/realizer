"""Route-level tests for the Studio project JSON API."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from realizer.config import Settings
from realizer.film_references import ImageReview, ReferenceAsset
from realizer.project_service import ProjectService
from realizer.project_store import ProjectStore
from realizer.projects import (
    ChatMessage,
    Project,
    ProjectAttempt,
    ProjectConflict,
    ProjectJob,
    ProjectMaster,
    ProjectNotFound,
    ProjectScene,
    ProjectScenePlan,
    ProjectShot,
    ProjectValidationError,
    ShotPromptPlan,
)
from realizer.scene import PlanCharacter
from realizer.server import create_app
from realizer.workflow.models import KeyframeSet, WorkflowGate, WorkflowPause
from realizer.world import ShotPlan


def make_settings(tmp_path: Path) -> Settings:
    return Settings(
        director="rule",
        h3_provider="mock",
        data_dir=str(tmp_path / "data"),
    )


def make_project(project_id: str = "project-1") -> Project:
    return Project(
        id=project_id,
        title="第六周",
        script="第一场 夜。\n\n王邈坐在出租屋里。",
        status="complete",
        revision=3,
        created_at=100.0,
        updated_at=200.0,
        scene_plan=ProjectScenePlan(
            title="第六周",
            logline="A quiet night.",
            characters=[PlanCharacter(id="wang_miao", name="王邈")],
            scenes=[ProjectScene(heading="出租屋 - 夜", location="出租屋")],
        ),
        shots=[
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="王邈读邮件。",
                characters=["wang_miao"],
                duration=6,
                plan=ShotPromptPlan(
                    prompt="A quiet apartment at night.",
                    mode="t2v",
                    duration=6,
                    ratio="16:9",
                    resolution="768P",
                    hard_cut=True,
                    rationale="establish the room",
                    effective_continuity="hard_cut",
                ),
                storyboard_prompt="storyboard prompt",
                attempts=[
                    ProjectAttempt(
                        attempt=1,
                        seed=1101,
                        clip="shots/shot_1/attempt-01.mp4",
                        contact_sheet="shots/shot_1/attempt-01.jpg",
                        technical={"name": "attempt-01", "passed": True},
                        technical_pass=True,
                        review={"accepted": True, "score": 90},
                        accepted=True,
                    )
                ],
                selected_attempt=1,
                status="accepted",
            )
        ],
        chat=[ChatMessage(role="user", content="make it night", at=150.0)],
        last_job=ProjectJob(
            id="job-1",
            kind="mix",
            status="failed",
            started_at=180.0,
            finished_at=190.0,
            error="H3 task failed",
        ),
        master=ProjectMaster(
            clip="master.mp4",
            contact_sheet="master.jpg",
            technical={
                "name": "master",
                "passed": True,
                "video_duration_s": 6.0,
                "clip_path": "/private/tmp/master.mp4",
                "contact_sheet_path": "/private/tmp/master.jpg",
            },
        ),
    )


def write_project_media(store: ProjectStore, project: Project) -> None:
    directory = store.project_dir(project.id)
    (directory / "shots" / "shot_1").mkdir(parents=True)
    (directory / "shots" / "shot_1" / "attempt-01.mp4").write_bytes(b"shot-video")
    (directory / "shots" / "shot_1" / "attempt-01.jpg").write_bytes(b"shot-image")
    (directory / "shots" / "shot_1" / "selected-last.jpg").write_bytes(b"last-frame")
    (directory / "master.mp4").write_bytes(b"master-video")
    (directory / "master.jpg").write_bytes(b"master-image")


class FakeProjectService:
    """Records adapter calls and returns real persisted project documents."""

    def __init__(self, settings: Settings) -> None:
        self.settings = settings
        self.store = ProjectStore(settings)
        self.calls: list[tuple] = []
        self.errors: dict[str, Exception] = {}
        self.chat_result: dict = {
            "reply": "Changed the title.",
            "changes": {"title": "New title"},
            "diff": [{"path": "title", "before": "Old", "after": "New title"}],
            "base_revision": 3,
        }

    def _record(self, name: str, *args, **kwargs) -> None:
        self.calls.append((name, *args, *kwargs.items()))
        error = self.errors.get(name)
        if error is not None:
            raise error

    def list_projects(self) -> list[dict]:
        self._record("list_projects")
        return self.store.list_projects()

    def create_project(self, title: str, script: str) -> Project:
        self._record("create_project", title, script)
        return self.store.create_project(title, script)

    def import_task(self, task_id: str) -> Project:
        self._record("import_task", task_id)
        return self.store.create_project("Imported", "Imported script")

    async def cancel_job(self, project_id: str) -> Project:
        self._record("cancel_job", project_id)
        await asyncio.sleep(0)
        return self.store.load(project_id)

    async def delete_project(self, project_id: str) -> None:
        self._record("delete_project", project_id)
        await asyncio.sleep(0)

    def get_project(self, project_id: str) -> Project:
        self._record("get_project", project_id)
        return self.store.load(project_id)

    def apply_changes(
        self, project_id: str, changes: dict, base_revision: int
    ) -> Project:
        self._record("apply_changes", project_id, changes, base_revision)
        project = self.store.load(project_id)
        return project.model_copy(
            update={"title": "Renamed", "revision": project.revision + 1}
        )

    async def chat(self, project_id: str, message: str) -> dict:
        self._record("chat", project_id, message)
        await asyncio.sleep(0)
        return self.chat_result

    def start_plan_scene(self, project_id: str, *, replace: bool = False) -> ProjectJob:
        self._record("start_plan_scene", project_id, replace=replace)
        return ProjectJob(id="plan-scene-job", kind="plan_scene")

    def start_plan_shot(self, project_id: str, shot_id: str) -> ProjectJob:
        self._record("start_plan_shot", project_id, shot_id)
        return ProjectJob(id="plan-shot-job", kind="plan_shot", shot_id=shot_id)

    def start_generate(
        self, project_id: str, shot_id: str, *, seed: int | None = None
    ) -> ProjectJob:
        self._record("start_generate", project_id, shot_id, seed=seed)
        return ProjectJob(id="generate-job", kind="generate", shot_id=shot_id)

    def start_mix(self, project_id: str) -> ProjectJob:
        self._record("start_mix", project_id)
        return ProjectJob(id="mix-job", kind="mix")

    def start_references(self, project_id: str) -> ProjectJob:
        self._record("start_references", project_id)
        return ProjectJob(id="references-job", kind="references")

    def start_keyframes(
        self, project_id: str, shot_id: str, mode: str
    ) -> ProjectJob:
        self._record("start_keyframes", project_id, shot_id, mode)
        return ProjectJob(id="keyframes-job", kind="keyframes", shot_id=shot_id)

    def start_retry_reference(
        self, project_id: str, asset_id: str
    ) -> ProjectJob:
        self._record("start_retry_reference", project_id, asset_id)
        return ProjectJob(id="reference-retry-job", kind="references")

    def start_retry_keyframe(
        self, project_id: str, shot_id: str, frame: str
    ) -> ProjectJob:
        self._record("start_retry_keyframe", project_id, shot_id, frame)
        return ProjectJob(id="keyframe-retry-job", kind="keyframes", shot_id=shot_id)

    def update_workflow_reference_prompt(
        self, project_id: str, asset_id: str, prompt: str
    ) -> Project:
        self._record("update_workflow_reference_prompt", project_id, asset_id, prompt)
        return self.store.load(project_id)

    def update_keyframe_prompt(
        self, project_id: str, shot_id: str, frame: str, prompt: str
    ) -> Project:
        self._record("update_keyframe_prompt", project_id, shot_id, frame, prompt)
        return self.store.load(project_id)

    async def accept(
        self,
        project_id: str,
        shot_id: str,
        *,
        attempt: int | None = None,
        override_review: bool = False,
    ) -> Project:
        self._record(
            "accept",
            project_id,
            shot_id,
            attempt=attempt,
            override_review=override_review,
        )
        await asyncio.sleep(0)
        return self.store.load(project_id)


@pytest.fixture
def fake_service(tmp_path: Path) -> FakeProjectService:
    return FakeProjectService(make_settings(tmp_path))


@pytest.fixture
def client(fake_service: FakeProjectService) -> TestClient:
    app = create_app(fake_service.settings, project_service=fake_service)
    with TestClient(app) as test_client:
        yield test_client


def test_injected_service_serves_health_index_and_project_list(
    client: TestClient, fake_service: FakeProjectService
):
    assert client.app.state.project_service is fake_service

    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["director"] == "rule"

    index = client.get("/")
    assert index.status_code == 200
    assert index.headers["content-type"].startswith("text/html")

    listed = client.get("/api/projects")
    assert listed.status_code == 200
    assert listed.json() == {"projects": []}
    assert ("list_projects",) in fake_service.calls


def test_create_and_list_projects_use_the_service(
    client: TestClient, fake_service: FakeProjectService
):
    created = client.post(
        "/api/projects",
        json={"title": "My Film", "script": "INT. ROOM - NIGHT"},
    )
    assert created.status_code == 200
    payload = created.json()["project"]
    assert payload["title"] == "My Film"
    assert payload["script"] == "INT. ROOM - NIGHT"
    assert payload["status"] == "draft"
    assert ("create_project", "My Film", "INT. ROOM - NIGHT") in fake_service.calls

    untitled = client.post("/api/projects", json={"script": "Second script"})
    assert untitled.status_code == 200
    assert untitled.json()["project"]["title"] == "Untitled"

    listed = client.get("/api/projects")
    assert listed.status_code == 200
    projects = listed.json()["projects"]
    assert [item["title"] for item in projects] == ["Untitled", "My Film"]
    assert set(projects[0]) == {
        "id",
        "title",
        "status",
        "updated_at",
        "shot_count",
        "accepted_count",
        "cover_url",
    }


def test_cancel_and_delete_routes_use_service(
    client: TestClient, fake_service: FakeProjectService
):
    created = client.post(
        "/api/projects", json={"title": "Delete me", "script": "script"}
    ).json()["project"]
    project_id = created["id"]
    cancelled = client.post(f"/api/projects/{project_id}/cancel")
    assert cancelled.status_code == 200
    assert cancelled.json()["project"]["id"] == project_id
    deleted = client.delete(f"/api/projects/{project_id}")
    assert deleted.status_code == 200
    assert deleted.json() == {"ok": True}
    assert ("cancel_job", project_id) in fake_service.calls
    assert ("delete_project", project_id) in fake_service.calls


def test_import_task_uses_service_and_returns_new_project(
    client: TestClient, fake_service: FakeProjectService
):
    response = client.post("/api/projects/import", json={"task_id": "legacy-task"})
    assert response.status_code == 200
    payload = response.json()["project"]
    assert payload["title"] == "Imported"
    assert payload["script"] == "Imported script"
    assert ("import_task", "legacy-task") in fake_service.calls


def test_detail_returns_full_state_and_confined_media_urls(
    client: TestClient,
    fake_service: FakeProjectService,
    tmp_path: Path,
):
    project = make_project()
    fake_service.store.save(project)
    write_project_media(fake_service.store, project)

    response = client.get(f"/api/projects/{project.id}")

    assert response.status_code == 200
    detail = response.json()["project"]
    assert detail["id"] == project.id
    assert detail["revision"] == 3
    assert detail["chat"][0]["content"] == "make it night"
    assert detail["last_job"]["status"] == "failed"
    assert detail["last_job"]["error"] == "H3 task failed"
    assert detail["active_job"] is None

    shot = detail["shots"][0]
    assert shot["plan"]["prompt"] == "A quiet apartment at night."
    assert shot["selected_last_frame_url"] == (
        f"/api/projects/{project.id}/media/shots/shot_1/selected-last.jpg"
    )
    attempt = shot["attempts"][0]
    assert attempt["clip_url"] == (
        f"/api/projects/{project.id}/media/shots/shot_1/attempt-01.mp4"
    )
    assert attempt["contact_sheet_url"] == (
        f"/api/projects/{project.id}/media/shots/shot_1/attempt-01.jpg"
    )
    assert "clip" not in attempt
    assert "contact_sheet" not in attempt

    master = detail["master"]
    assert master["url"] == f"/api/projects/{project.id}/media/master.mp4"
    assert master["poster_url"] == f"/api/projects/{project.id}/media/master.jpg"
    assert master["technical"] == {
        "name": "master",
        "passed": True,
        "video_duration_s": 6.0,
    }
    assert detail["cover_url"] == f"/api/projects/{project.id}/media/master.jpg"

    assert str(tmp_path) not in response.text
    assert "clip_path" not in response.text
    assert "contact_sheet_path" not in response.text


def test_project_detail_exposes_actor_view_urls(
    client: TestClient,
    fake_service: FakeProjectService,
):
    project = make_project()
    views = project.references.actor_views["wang_miao"]
    for view in views:
        if view.id in {"front", "side", "back"}:
            view.image = f"references/wang_miao-{view.id}.png"
            view.source = "imported"
    next(view for view in views if view.id == "back").stale = True
    fake_service.store.save(project)
    for view_id in ("front", "side", "back"):
        path = fake_service.store.media_path(
            project.id, f"references/wang_miao-{view_id}.png"
        )
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(view_id.encode())

    response = client.get(f"/api/projects/{project.id}")

    assert response.status_code == 200
    detail = response.json()["project"]
    expected = {
        view_id: (
            f"/api/projects/{project.id}/media/references/wang_miao-{view_id}.png"
            if view_id in {"front", "side", "back"}
            else None
        )
        for view_id in ("front", "side", "back", "closeup")
    }
    assert detail["references_urls"]["actor_views"] == {"wang_miao": expected}
    # The compatibility URL remains derived from the current front view.
    assert detail["references_urls"]["actors"] == {
        "wang_miao": expected["front"]
    }


def test_generate_disabled_reason_for_missing_front_reference(
    client: TestClient,
    fake_service: FakeProjectService,
):
    project = make_project()
    fake_service.store.save(project)

    missing = client.get(f"/api/projects/{project.id}")
    assert missing.status_code == 200
    shot = missing.json()["project"]["shots"][0]
    assert shot["effective_mode"] == "ref2va"
    assert shot["generate_disabled_reason"] == (
        "shot shot_1 requires a current front reference image for: "
        "wang_miao (front reference image is missing)"
    )
    assert shot["reference_status"] == [
        {
            "actor": "wang_miao",
            "view_count": 0,
            "missing_views": ["front", "side", "back", "closeup"],
            "stale_views": [],
            "front_ready": False,
        }
    ]

    front = next(
        view
        for view in project.references.actor_views["wang_miao"]
        if view.id == "front"
    )
    front.image = "references/wang_miao-front.png"
    front.source = "imported"
    fake_service.store.save(project)
    path = fake_service.store.media_path(project.id, front.image)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"front")

    ready = client.get(f"/api/projects/{project.id}")
    ready_shot = ready.json()["project"]["shots"][0]
    assert ready_shot["generate_disabled_reason"] is None
    assert ready_shot["reference_status"][0]["view_count"] == 1
    assert ready_shot["reference_status"][0]["front_ready"] is True


def test_source_less_continuity_plan_exposes_replan_reason(
    client: TestClient,
    fake_service: FakeProjectService,
):
    project = make_project()
    front = next(
        view
        for view in project.references.actor_views["wang_miao"]
        if view.id == "front"
    )
    front.image = "references/wang_miao-front.png"
    front.source = "imported"
    fake_service.store.save(project)
    path = fake_service.store.media_path(project.id, front.image)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(b"front")
    plan = project.shots[0].plan
    plan.effective_continuity = "continue_previous"
    plan.mode = "i2v"
    plan.hard_cut = False
    plan.first_frame_source = None
    plan.first_frame_attempt = None
    fake_service.store.save(project)

    response = client.get(f"/api/projects/{project.id}")

    assert response.status_code == 200
    shot = response.json()["project"]["shots"][0]
    assert shot["generate_disabled_reason"] == (
        "shot shot_1 has inconsistent continuity; re-plan this shot"
    )


def test_stale_reference_first_frame_disables_generation(
    client: TestClient,
    fake_service: FakeProjectService,
):
    project = make_project()
    views = project.references.actor_views["wang_miao"]
    front = next(view for view in views if view.id == "front")
    side = next(view for view in views if view.id == "side")
    front.image = "references/wang_miao-front.png"
    front.source = "imported"
    side.image = "references/wang_miao-side.png"
    side.source = "generated"
    side.stale = True
    project.shots[0].reference_first_frame = side.image
    fake_service.store.save(project)
    for relative in (front.image, side.image):
        path = fake_service.store.media_path(project.id, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"reference")

    response = client.get(f"/api/projects/{project.id}")

    assert response.status_code == 200
    shot = response.json()["project"]["shots"][0]
    assert shot["effective_mode"] == "fl2va"
    assert "stale" in shot["generate_disabled_reason"]
    assert "wang_miao" in shot["generate_disabled_reason"]
    assert "side" in shot["generate_disabled_reason"]


def test_detail_uses_exact_immutable_selected_frame_url(
    client: TestClient,
    fake_service: FakeProjectService,
):
    project = make_project()
    project.shots[0].selected_frame = "shots/shot_1/attempt-01-last.jpg"
    fake_service.store.save(project)
    write_project_media(fake_service.store, project)
    immutable = (
        fake_service.store.project_dir(project.id) / project.shots[0].selected_frame
    )
    immutable.write_bytes(b"immutable-selected-frame")

    response = client.get(f"/api/projects/{project.id}")

    assert response.status_code == 200
    shot = response.json()["project"]["shots"][0]
    assert shot["selected_last_frame_url"] == (
        f"/api/projects/{project.id}/media/shots/shot_1/attempt-01-last.jpg"
    )
    assert "selected-last.jpg" not in shot["selected_last_frame_url"]
    assert "selected_frame" not in shot


def test_detail_scrubs_filesystem_paths_from_job_and_attempt_errors(
    client: TestClient,
    fake_service: FakeProjectService,
    tmp_path: Path,
):
    project = make_project()
    directory = fake_service.store.project_dir(project.id)
    executable = "/usr/local/bin/ffprobe"
    temporary = "/var/tmp/realizer-abc123.mp4"
    project.last_job = ProjectJob(
        id="job-1",
        kind="generate",
        status="failed",
        error=(
            f"Command '['{executable}', '-i', '{directory}/shots/shot_1/"
            f"attempt-01.mp4']' failed; temp output: {temporary}"
        ),
    )
    project.shots[0].attempts[0].error = (
        f"inspection failed at {executable} for {temporary}"
    )
    fake_service.store.save(project)
    write_project_media(fake_service.store, project)

    response = client.get(f"/api/projects/{project.id}")

    assert response.status_code == 200
    detail = response.json()["project"]
    assert str(tmp_path) not in response.text
    assert executable not in response.text
    assert temporary not in response.text
    assert "<path>" in detail["last_job"]["error"]
    assert "<path>" in detail["shots"][0]["attempts"][0]["error"]


def test_detail_nulls_missing_media_urls(
    client: TestClient, fake_service: FakeProjectService
):
    project = make_project()
    fake_service.store.save(project)
    directory = fake_service.store.project_dir(project.id)
    directory.mkdir(parents=True, exist_ok=True)
    (directory / "shots" / "shot_1").mkdir(parents=True)
    (directory / "shots" / "shot_1" / "attempt-01.jpg").write_bytes(b"shot-image")

    response = client.get(f"/api/projects/{project.id}")

    assert response.status_code == 200
    detail = response.json()["project"]
    assert detail["shots"][0]["attempts"][0]["clip_url"] is None
    assert detail["shots"][0]["attempts"][0]["contact_sheet_url"] is not None
    assert detail["shots"][0]["selected_last_frame_url"] is None
    assert detail["master"]["url"] is None
    assert detail["master"]["poster_url"] is None
    assert detail["cover_url"] == (
        f"/api/projects/{project.id}/media/shots/shot_1/attempt-01.jpg"
    )


def test_detail_unknown_project_is_a_clean_404(client: TestClient):
    response = client.get("/api/projects/missing")

    assert response.status_code == 404
    assert response.json()["detail"] == "project not found: missing"
    assert "Traceback" not in response.text


def test_patch_applies_validated_changes(
    client: TestClient, fake_service: FakeProjectService
):
    project = make_project()
    fake_service.store.save(project)

    response = client.patch(
        f"/api/projects/{project.id}",
        json={"base_revision": 3, "changes": {"title": "Renamed"}},
    )

    assert response.status_code == 200
    assert response.json()["project"]["title"] == "Renamed"
    assert response.json()["project"]["revision"] == 4
    assert (
        "apply_changes",
        project.id,
        {"title": "Renamed"},
        3,
    ) in fake_service.calls


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ProjectNotFound("project not found: missing"), 404),
        (ProjectConflict("revision mismatch"), 409),
        (ProjectValidationError("invalid project changes"), 422),
    ],
)
def test_patch_maps_project_errors(
    client: TestClient,
    fake_service: FakeProjectService,
    error: Exception,
    status: int,
):
    project = make_project()
    fake_service.store.save(project)
    fake_service.errors["apply_changes"] = error

    response = client.patch(
        f"/api/projects/{project.id}",
        json={"base_revision": 3, "changes": {"title": "Renamed"}},
    )

    assert response.status_code == status
    assert response.json()["detail"] == str(error)


def test_patch_requires_base_revision_and_changes(client: TestClient):
    missing = client.patch("/api/projects/project-1", json={"changes": {}})
    assert missing.status_code == 422

    extra = client.patch(
        "/api/projects/project-1",
        json={"base_revision": 0, "changes": {}, "nope": True},
    )
    assert extra.status_code == 422


def test_chat_is_awaited_and_returns_the_service_preview(
    client: TestClient, fake_service: FakeProjectService
):
    fake_service.store.save(make_project())
    response = client.post(
        "/api/projects/project-1/chat", json={"message": "make it night"}
    )

    assert response.status_code == 200
    payload = response.json()
    assert payload["reply"] == fake_service.chat_result["reply"]
    assert payload["changes"] == fake_service.chat_result["changes"]
    assert payload["diff"] == fake_service.chat_result["diff"]
    assert payload["base_revision"] == fake_service.chat_result["base_revision"]
    assert payload["project"]["id"] == "project-1"
    assert ("chat", "project-1", "make it night") in fake_service.calls


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ProjectNotFound("project not found: missing"), 404),
        (ProjectConflict("project has an active job"), 409),
        (ProjectValidationError("invalid edit_project result"), 422),
    ],
)
def test_chat_maps_project_errors(
    client: TestClient,
    fake_service: FakeProjectService,
    error: Exception,
    status: int,
):
    fake_service.errors["chat"] = error

    response = client.post(
        "/api/projects/project-1/chat", json={"message": "make it night"}
    )

    assert response.status_code == status
    assert response.json()["detail"] == str(error)


def test_chat_rejects_an_empty_message(client: TestClient):
    response = client.post("/api/projects/project-1/chat", json={"message": ""})

    assert response.status_code == 422


@pytest.mark.parametrize(
    ("path", "body", "call"),
    [
        (
            "/api/projects/project-1/plan-scene",
            None,
            ("start_plan_scene", "project-1", ("replace", False)),
        ),
        (
            "/api/projects/project-1/plan-scene",
            {"replace": True},
            ("start_plan_scene", "project-1", ("replace", True)),
        ),
        (
            "/api/projects/project-1/shots/shot_1/plan",
            None,
            ("start_plan_shot", "project-1", "shot_1"),
        ),
        (
            "/api/projects/project-1/shots/shot_1/generate",
            None,
            ("start_generate", "project-1", "shot_1", ("seed", None)),
        ),
        (
            "/api/projects/project-1/shots/shot_1/generate",
            {"seed": 42},
            ("start_generate", "project-1", "shot_1", ("seed", 42)),
        ),
        (
            "/api/projects/project-1/mix",
            None,
            ("start_mix", "project-1"),
        ),
    ],
)
def test_job_routes_start_work_and_return_the_job(
    client: TestClient,
    fake_service: FakeProjectService,
    path: str,
    body: dict | None,
    call: tuple,
):
    response = client.post(path, json=body) if body is not None else client.post(path)

    assert response.status_code == 200
    job = response.json()["job"]
    assert job["id"]
    assert job["status"] == "queued"
    assert call in fake_service.calls


@pytest.mark.parametrize(
    ("method", "path"),
    [
        ("start_plan_scene", "/api/projects/project-1/plan-scene"),
        ("start_plan_shot", "/api/projects/project-1/shots/shot_1/plan"),
        ("start_generate", "/api/projects/project-1/shots/shot_1/generate"),
        ("start_mix", "/api/projects/project-1/mix"),
    ],
)
@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ProjectNotFound("project not found: missing"), 404),
        (ProjectConflict("project has an active job"), 409),
        (ProjectValidationError("plan_scene requires a non-empty script"), 422),
    ],
)
def test_job_routes_map_project_errors(
    client: TestClient,
    fake_service: FakeProjectService,
    method: str,
    path: str,
    error: Exception,
    status: int,
):
    fake_service.errors[method] = error

    response = client.post(path)

    assert response.status_code == status
    assert response.json()["detail"] == str(error)


def test_accept_route_passes_gates_and_returns_the_project(
    client: TestClient, fake_service: FakeProjectService
):
    project = make_project()
    fake_service.store.save(project)
    write_project_media(fake_service.store, project)

    response = client.post(
        f"/api/projects/{project.id}/shots/shot_1/accept",
        json={"attempt": 1, "override_review": True},
    )

    assert response.status_code == 200
    assert response.json()["project"]["id"] == project.id
    assert (
        "accept",
        project.id,
        "shot_1",
        ("attempt", 1),
        ("override_review", True),
    ) in fake_service.calls


@pytest.mark.parametrize(
    ("error", "status"),
    [
        (ProjectNotFound("shot not found: nope"), 404),
        (ProjectConflict("attempt failed the technical gate"), 409),
        (ProjectValidationError("invalid accept request"), 422),
    ],
)
def test_accept_maps_project_errors(
    client: TestClient,
    fake_service: FakeProjectService,
    error: Exception,
    status: int,
):
    fake_service.errors["accept"] = error

    response = client.post(
        "/api/projects/project-1/shots/shot_1/accept", json={}
    )

    assert response.status_code == status
    assert response.json()["detail"] == str(error)


def test_media_serves_confined_video_and_images(
    client: TestClient, fake_service: FakeProjectService
):
    project = make_project()
    fake_service.store.save(project)
    write_project_media(fake_service.store, project)

    video = client.get(f"/api/projects/{project.id}/media/master.mp4")
    assert video.status_code == 200
    assert video.content == b"master-video"
    assert video.headers["content-type"].startswith("video/mp4")

    clip = client.get(
        f"/api/projects/{project.id}/media/shots/shot_1/attempt-01.mp4"
    )
    assert clip.status_code == 200
    assert clip.content == b"shot-video"
    assert clip.headers["content-type"].startswith("video/mp4")

    image = client.get(f"/api/projects/{project.id}/media/master.jpg")
    assert image.status_code == 200
    assert image.content == b"master-image"
    assert image.headers["content-type"].startswith("image/jpeg")


def test_media_rejects_arbitrary_files_traversal_and_symlinks(
    client: TestClient,
    fake_service: FakeProjectService,
    tmp_path: Path,
):
    project = make_project()
    fake_service.store.save(project)
    write_project_media(fake_service.store, project)
    directory = fake_service.store.project_dir(project.id)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    (directory / "escape.mp4").symlink_to(outside)

    for relative in ("project.json", "script.txt"):
        response = client.get(
            f"/api/projects/{project.id}/media/{relative}"
        )
        assert response.status_code == 422, relative
        assert response.content != b"outside", relative

    traversal = client.get(
        f"/api/projects/{project.id}/media/..%5Coutside.mp4"
    )
    assert traversal.status_code == 422
    assert traversal.content != b"outside"

    slash_traversal = client.get(
        f"/api/projects/{project.id}/media/..%2Foutside.mp4"
    )
    assert slash_traversal.status_code == 422
    assert slash_traversal.content != b"outside"

    escaped = client.get(f"/api/projects/{project.id}/media/escape.mp4")
    assert escaped.status_code == 422
    assert escaped.content != b"outside"

    missing = client.get(f"/api/projects/{project.id}/media/missing.mp4")
    assert missing.status_code == 404

    unknown = client.get("/api/projects/missing/media/master.mp4")
    assert unknown.status_code == 404

    invalid_id = client.get("/api/projects/bad%24id/media/master.mp4")
    assert invalid_id.status_code == 422


def test_create_app_builds_a_default_project_service(tmp_path: Path):
    app = create_app(make_settings(tmp_path))

    assert isinstance(app.state.project_service, ProjectService)


def test_existing_session_and_shot_routes_are_unchanged(client: TestClient):
    created = client.post(
        "/api/sessions", json={"location": "Room", "style": "noir"}
    )
    assert created.status_code == 200
    session_id = created.json()["session"]["id"]
    assert created.json()["shots"] == []

    detail = client.get(f"/api/sessions/{session_id}")
    assert detail.status_code == 200
    assert detail.json()["session"]["id"] == session_id

    assert client.get("/api/sessions/missing").status_code == 404
    assert client.post("/api/shots/missing/retry").status_code == 404
    assert client.get("/api/shots/missing/clip").status_code == 404
    assert client.get("/api/shots/missing/frame").status_code == 404


def test_project_detail_exposes_workflow_gates_and_keyframe_urls(
    client: TestClient, fake_service: FakeProjectService
):
    project = make_project()
    directory = fake_service.store.project_dir(project.id)
    nested_record = {
        "attempt": 1,
        "image_path": str(directory / "shots/shot_1/first-attempt.png"),
        "accepted_path": str(directory / "shots/shot_1/first.png"),
        "review": {"accepted": True, "score": 95},
        "error": None,
    }
    gate = WorkflowGate(
        stage="keyframes_reviewed",
        shot_id="shot_1",
        actions=["retry", "edit", "continue"],
    )
    keyframes = KeyframeSet(
        mode="first_only",
        first_frame="shots/shot_1/first.png",
        last_frame=None,
        first_source="generated",
        last_source="none",
        first_prompt="first prompt",
        last_prompt=None,
        reference_image_ids=["character:wang_miao:front"],
        attempts=[nested_record],
    )
    attempt_plan = ShotPlan(
        prompt="planned motion",
        mode="i2v",
        first_frame=str(directory / "shots/shot_1/first.png"),
        reference_images=[str(directory / "references/wang_miao-front.png")],
        hard_cut=True,
    )
    video_attempt = project.shots[0].attempts[0].model_copy(
        update={"plan": attempt_plan}
    )
    shot = project.shots[0].model_copy(
        update={
            "plan": project.shots[0].plan.model_copy(update={"mode": "i2v"}),
            "attempts": [video_attempt],
            "keyframes": keyframes,
            "workflow_status": "keyframes_reviewed",
            "workflow_gate": gate,
        }
    )
    asset = ReferenceAsset(
        id="character:wang_miao:front",
        kind="character",
        owner="wang_miao",
        prompt="front prompt",
        path="references/wang_miao-front.png",
        review=ImageReview(accepted=True, score=100),
        attempts=[nested_record],
    )
    project = project.model_copy(
        update={
            "shots": [shot],
            "workflow_status": "awaiting_user",
            "workflow_gate": gate,
            "workflow_pause": WorkflowPause(
                stage="first_frame",
                shot_id="shot_1",
                owner="shot_1",
                attempts=1,
                attempt_history=[nested_record],
            ),
            "reference_assets": [asset],
        }
    )
    fake_service.store.save(project)
    for relative in (
        keyframes.first_frame,
        "shots/shot_1/first-attempt.png",
        asset.path,
    ):
        path = fake_service.store.media_path(project.id, relative)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(b"image")

    response = client.get(f"/api/projects/{project.id}")

    assert response.status_code == 200
    detail = response.json()["project"]
    assert detail["workflow_status"] == "awaiting_user"
    assert detail["workflow_gate"]["stage"] == "keyframes_reviewed"
    assert detail["workflow_gate"]["actions"] == ["retry", "edit", "continue"]
    assert detail["reference_assets"][0]["url"].endswith(
        "/references/wang_miao-front.png"
    )
    assert "path" not in detail["reference_assets"][0]
    serialized = detail["shots"][0]["keyframes"]
    assert serialized["mode"] == "first_only"
    assert serialized["first_frame_url"].endswith("/shots/shot_1/first.png")
    assert serialized["last_frame_url"] is None
    assert "first_frame" not in serialized
    assert "last_frame" not in serialized
    nested = serialized["attempts"][0]
    assert nested["image_url"].endswith("/shots/shot_1/first-attempt.png")
    assert nested["accepted_url"].endswith("/shots/shot_1/first.png")
    assert "image_path" not in nested
    assert "accepted_path" not in nested
    paused = detail["workflow_pause"]["attempt_history"][0]
    assert paused["image_url"].endswith("/shots/shot_1/first-attempt.png")
    assert "image_path" not in paused
    planned = detail["shots"][0]["attempts"][0]["plan"]
    assert planned["first_frame_url"].endswith("/shots/shot_1/first.png")
    assert planned["reference_image_urls"][0].endswith(
        "/references/wang_miao-front.png"
    )
    assert "first_frame" not in planned
    assert "reference_images" not in planned
    asset_attempt = detail["reference_assets"][0]["attempts"][0]
    assert asset_attempt["accepted_url"].endswith("/shots/shot_1/first.png")
    assert "accepted_path" not in asset_attempt
    assert str(directory) not in response.text
    assert detail["shots"][0]["workflow_gate"]["shot_id"] == "shot_1"
    assert detail["shots"][0]["effective_mode"] == "fl2va"
    assert detail["shots"][0]["generate_disabled_reason"] is None
    # Existing fields remain readable alongside the additive workflow state.
    assert detail["chat"][0]["content"] == "make it night"
    assert detail["shots"][0]["attempts"][0]["accepted"] is True
    assert detail["references"]["actor_views"]["wang_miao"][0]["id"] == "front"


def test_workflow_reference_and_keyframe_routes_are_explicit(
    client: TestClient, fake_service: FakeProjectService
):
    project = make_project()
    fake_service.store.save(project)

    references = client.post(f"/api/projects/{project.id}/workflow/references")
    assert references.status_code == 200
    assert references.json()["job"]["kind"] == "references"

    for mode in ("first_last", "first_only"):
        response = client.post(
            f"/api/projects/{project.id}/shots/shot_1/keyframes",
            json={"mode": mode},
        )
        assert response.status_code == 200
        assert response.json()["job"]["kind"] == "keyframes"
        assert (
            "start_keyframes",
            project.id,
            "shot_1",
            mode,
        ) in fake_service.calls

    edited_reference = client.patch(
        f"/api/projects/{project.id}/workflow/references/character:wang:front",
        json={"prompt": "edited reference"},
    )
    assert edited_reference.status_code == 200
    retried_reference = client.post(
        f"/api/projects/{project.id}/workflow/references/character:wang:front/retry"
    )
    assert retried_reference.status_code == 200

    edited_keyframe = client.patch(
        f"/api/projects/{project.id}/shots/shot_1/keyframes/first",
        json={"prompt": "edited first"},
    )
    assert edited_keyframe.status_code == 200
    retried_keyframe = client.post(
        f"/api/projects/{project.id}/shots/shot_1/keyframes/first/retry"
    )
    assert retried_keyframe.status_code == 200

    assert (
        "update_workflow_reference_prompt",
        project.id,
        "character:wang:front",
        "edited reference",
    ) in fake_service.calls
    assert (
        "start_retry_reference",
        project.id,
        "character:wang:front",
    ) in fake_service.calls
    assert (
        "update_keyframe_prompt",
        project.id,
        "shot_1",
        "first",
        "edited first",
    ) in fake_service.calls
    assert (
        "start_retry_keyframe",
        project.id,
        "shot_1",
        "first",
    ) in fake_service.calls

    invalid = client.post(
        f"/api/projects/{project.id}/shots/shot_1/keyframes",
        json={"mode": "last_only"},
    )
    assert invalid.status_code == 422
