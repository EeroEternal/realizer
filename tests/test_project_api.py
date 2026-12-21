"""Route-level tests for the Studio project JSON API."""

from __future__ import annotations

import asyncio
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from realizer.config import Settings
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
    response = client.post(
        "/api/projects/project-1/chat", json={"message": "make it night"}
    )

    assert response.status_code == 200
    assert response.json() == fake_service.chat_result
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
