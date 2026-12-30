from __future__ import annotations

import asyncio
import json
import logging
import threading
from io import BytesIO
from pathlib import Path

import pytest
from PIL import Image

import realizer.project_service as project_service_module
from realizer import taskboard
from realizer.agent import AgentDirector
from realizer.config import Settings
from realizer.film_references import (
    CharacterReferencePlan,
    ImageReview,
    KeyframePlan,
    ReferenceAsset,
    ReferenceImageSpec,
    ReferencePlan,
    SceneReferencePlan,
)
from realizer.h3 import TaskInfo
from realizer.project_service import ProjectService
from realizer.project_store import ProjectStore
from realizer.projects import (
    Project,
    ProjectAttempt,
    ProjectChanges,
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
from realizer.scene import PlanCharacter, PlanScene, PlanShot, ScriptPlan, ShotReview
from realizer.workflow import KeyframeSet
from realizer.studio import ShotQualityReport
from realizer.workflow.engine import WorkflowEngine
from realizer.world import DirectorDecision, ShotPlan


class FakeDirector:
    def __init__(self, plan: ScriptPlan | None = None):
        self.plan = plan or make_script_plan()
        self.scene_calls: list[tuple[str, dict | None]] = []
        self.shot_calls: list[tuple[object, str, dict | None]] = []
        self.scene_started: asyncio.Event | None = None
        self.scene_release: asyncio.Event | None = None
        self.shot_started: asyncio.Event | None = None
        self.shot_release: asyncio.Event | None = None
        self.review = ShotReview(accepted=True, score=92, issues=[])
        self.review_error: Exception | None = None
        self.review_calls: list[dict] = []
        self.edit_result: dict = {"reply": "No changes needed.", "changes": {}}
        self.edit_error: Exception | None = None
        self.edit_calls: list[tuple[dict, str, list[dict]]] = []

    async def plan_scene(self, script, *, constraints=None):
        self.scene_calls.append((script, constraints))
        if self.scene_release is not None:
            assert self.scene_started is not None
            self.scene_started.set()
            await self.scene_release.wait()
        return self.plan

    async def plan_shot(self, state, intent, *, context=None):
        self.shot_calls.append((state.model_copy(deep=True), intent, context))
        if self.shot_release is not None:
            assert self.shot_started is not None
            self.shot_started.set()
            await self.shot_release.wait()
        first_frame = state.continuity.last_frame
        return DirectorDecision(
            plan=ShotPlan(
                prompt=f"prompt: {intent}",
                mode="i2v" if first_frame else "t2v",
                first_frame=first_frame,
                duration=6,
                resolution="768P",
                ratio="16:9",
                hard_cut=first_frame is None,
                rationale="fake rationale",
            ),
            storyboard_prompt=f"storyboard: {intent}",
        )

    async def review_shot(self, **kwargs):
        self.review_calls.append(kwargs)
        if self.review_error is not None:
            raise self.review_error
        return self.review

    async def edit_project(self, project, message, history, **kwargs):
        self.edit_calls.append((project, message, history))
        if self.edit_error is not None:
            raise self.edit_error
        return self.edit_result


class FakeH3:
    def __init__(self, *, wait_error: Exception | None = None):
        self.wait_error = wait_error
        self.plans: list[ShotPlan] = []
        self.seeds: list[int | None] = []
        self.wait_calls = 0
        self.download_calls = 0
        self.download_active = 0
        self.max_download_active = 0
        self.active = 0
        self.max_active = 0
        self.wait_started: asyncio.Event | None = None
        self.wait_release: asyncio.Event | None = None

    async def create(self, plan: ShotPlan, *, seed: int | None = None):
        self.plans.append(plan.model_copy(deep=True))
        self.seeds.append(seed)
        return f"fake-task-{len(self.plans)}"

    async def wait(self, task_id: str):
        self.wait_calls += 1
        self.active += 1
        self.max_active = max(self.max_active, self.active)
        try:
            if self.wait_release is not None:
                assert self.wait_started is not None
                self.wait_started.set()
                await self.wait_release.wait()
            if self.wait_error is not None:
                raise self.wait_error
            return TaskInfo(id=task_id, status="succeeded", url=f"fake://{task_id}")
        finally:
            self.active -= 1

    async def download(self, url: str, dest: str | Path):
        self.download_calls += 1
        self.download_active += 1
        self.max_download_active = max(
            self.max_download_active, self.download_active
        )
        try:
            await asyncio.sleep(0)
            path = Path(dest)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"fake generated video")
            return path
        finally:
            self.download_active -= 1


def make_script_plan(title: str = "Planned film") -> ScriptPlan:
    return ScriptPlan(
        title=title,
        logline="A logline",
        characters=[
            PlanCharacter(
                id="wang",
                name="Wang",
                gender="female",
                age="30",
                appearance="short hair",
                costume="red coat",
                notes="reserved",
            )
        ],
        scenes=[
            PlanScene(
                heading="ROOM - NIGHT",
                location="Room",
                time_of_day="night",
                weather="rain",
                style="noir",
                objects=["desk"],
                shots=[
                    PlanShot(
                        id="shot_1",
                        beat="Wang reads",
                        characters=["wang"],
                        duration=6,
                        dialogue=["Oh"],
                        screen_text=["Monday"],
                        shot_design="close-up",
                        prompt_brief="read the letter",
                        continuity="hard_cut",
                        allow_static=True,
                    ),
                    PlanShot(
                        id="shot_2",
                        beat="Wang answers",
                        characters=["wang"],
                        duration=7,
                        continuity="continue_previous",
                        prompt_brief="answer the phone",
                    ),
                    PlanShot(
                        id="shot_3",
                        beat="Wang returns",
                        characters=["wang"],
                        duration=8,
                        continuity="from_shot",
                        from_shot="shot_1",
                    ),
                ],
            )
        ],
    )


def make_service(tmp_path: Path, director: FakeDirector | None = None):
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path / "data"))
    store = ProjectStore(settings, repo_root=tmp_path)
    service = ProjectService(
        settings,
        store=store,
        director=director or FakeDirector(),
        h3_factory=lambda: None,
    )
    return service, store, service.director


def fake_inspect(
    clip_path: str | Path,
    *,
    name: str,
    contact_sheet_out: str | Path | None = None,
    **kwargs,
):
    del kwargs
    contact_sheet = Path(contact_sheet_out) if contact_sheet_out else None
    if contact_sheet is not None:
        contact_sheet.parent.mkdir(parents=True, exist_ok=True)
        contact_sheet.write_bytes(b"fake contact sheet")
    return ShotQualityReport(
        name=name,
        clip_path=str(clip_path),
        contact_sheet_path=str(contact_sheet) if contact_sheet else None,
        width=640,
        height=360,
        video_duration_s=6.0,
        audio_duration_s=6.0,
        av_sync_drift_s=0.0,
        mean_luma=100.0,
        motion_score=2.0,
        seam_psnr_db=30.0,
        passed=True,
        notes=[],
        lighting={"mean_luma": [100.0]},
    )


def make_generation_service(
    tmp_path: Path,
    *,
    director: FakeDirector | None = None,
    h3: FakeH3 | None = None,
    inspector=None,
):
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path / "data"))
    store = ProjectStore(settings, repo_root=tmp_path)
    h3 = h3 or FakeH3()
    service = ProjectService(
        settings,
        store=store,
        director=director or FakeDirector(),
        h3_factory=lambda settings: h3,
        inspector=inspector or fake_inspect,
    )
    return service, store, service.director, h3


def accept_shot(project: Project, shot_id: str, *, attempt: int = 1) -> None:
    shot = next(item for item in project.shots if item.id == shot_id)
    shot.attempts = [
        ProjectAttempt(
            attempt=attempt,
            seed=123,
            clip=f"shots/{shot_id}/attempt-{attempt:02}.mp4",
            contact_sheet=f"shots/{shot_id}/attempt-{attempt:02}.jpg",
            state_revision=shot.state_revision,
            technical_pass=True,
            accepted=True,
        )
    ]
    shot.selected_attempt = attempt
    shot.selected_frame = f"shots/{shot_id}/attempt-{attempt:02}-last.jpg"
    shot.status = "accepted"
    shot.stale = False


def make_attempt(
    project: Project,
    shot_id: str,
    attempt: int,
    *,
    state_revision: int | None = None,
    technical_pass: bool = True,
    review: dict | None = None,
) -> ProjectAttempt:
    shot = next(item for item in project.shots if item.id == shot_id)
    return ProjectAttempt(
        attempt=attempt,
        seed=1000 + attempt,
        clip=f"shots/{shot_id}/attempt-{attempt:02}.mp4",
        contact_sheet=f"shots/{shot_id}/attempt-{attempt:02}.jpg",
        state_revision=shot.state_revision if state_revision is None else state_revision,
        technical={"passed": technical_pass},
        technical_pass=technical_pass,
        review=review or ShotReview(accepted=True, score=90).model_dump(mode="json"),
    )


def write_attempt_media(store: ProjectStore, project: Project, attempt: ProjectAttempt):
    directory = store.project_dir(project.id)
    clip = directory / attempt.clip
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"fake generated video")
    if attempt.contact_sheet:
        (directory / attempt.contact_sheet).write_bytes(b"fake contact sheet")
    return clip


def write_selected_frame(
    store: ProjectStore, project: Project, shot_id: str
) -> Path:
    shot = next(item for item in project.shots if item.id == shot_id)
    relative = shot.selected_frame or f"shots/{shot_id}/selected-last.jpg"
    frame = store.project_dir(project.id) / relative
    frame.parent.mkdir(parents=True, exist_ok=True)
    frame.write_bytes(b"accepted last frame")
    return frame


def write_reference_view(
    service: ProjectService,
    project_id: str,
    actor: str,
    view_id: str,
    *,
    stale: bool = False,
) -> Path:
    """Give an actor view a current image so H3 generation can consume it."""
    project = service.get_project(project_id)
    views = project.references.actor_views.get(actor)
    assert views, f"{actor} has no reference gallery"
    view = next((item for item in views if item.id == view_id), None)
    assert view is not None, f"{actor} has no {view_id} view"
    relative = view.image or f"references/{actor}-{view_id}.png"
    view.image = relative
    view.source = "imported"
    view.stale = stale
    view.error = None
    path = service.store.media_path(project_id, relative)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(f"{actor} {view_id} reference".encode())
    service.store.save(project)
    return path


def add_front_reference(
    service: ProjectService, project_id: str, actor: str = "wang"
) -> Path:
    """Create a current front reference for reference-routed shots."""
    return write_reference_view(service, project_id, actor, "front")


@pytest.fixture
def fake_last_frame(monkeypatch):
    def extract(clip, out):
        assert Path(clip).is_file()
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"selected last frame")
        return out

    monkeypatch.setattr(
        project_service_module, "extract_last_frame", extract, raising=False
    )


def test_create_get_and_list_projects_delegate_to_store(tmp_path):
    service, _, _ = make_service(tmp_path)

    created = service.create_project("  My film  ", "A screenplay")

    assert created.title == "My film"
    assert service.get_project(created.id).model_dump() == created.model_dump()
    assert [item["id"] for item in service.list_projects()] == [created.id]
    with pytest.raises(ProjectNotFound):
        service.get_project("missing")


def test_start_plan_scene_persists_job_rejects_concurrency_and_finishes(tmp_path):
    async def scenario():
        service, store, director = make_service(tmp_path)
        director.scene_started = asyncio.Event()
        director.scene_release = asyncio.Event()
        project = service.create_project("Film", "A screenplay")

        job = service.start_plan_scene(project.id)
        assert job.kind == "plan_scene"
        assert job.status == "queued"
        assert service.get_project(project.id).active_job.id == job.id

        await asyncio.wait_for(director.scene_started.wait(), timeout=1)
        running = service.get_project(project.id)
        assert running.active_job.status == "running"
        assert json.loads(
            (store.project_dir(project.id) / "project.json").read_text()
        )["active_job"]["status"] == "running"
        with pytest.raises(ProjectConflict, match="active job"):
            service.start_plan_scene(project.id)
        with pytest.raises(ProjectConflict, match="active job"):
            service.start_plan_shot(project.id, "shot_1")

        director.scene_release.set()
        finished = await service.wait_for_job(project.id, timeout=1)
        assert finished.id == job.id
        assert finished.status == "succeeded"
        assert finished.finished_at is not None
        saved = service.get_project(project.id)
        assert saved.active_job is None
        assert saved.last_job == finished
        assert saved.status == "scene_ready"
        assert saved.revision == project.revision + 1

    asyncio.run(scenario())


def test_job_finalization_save_failure_is_retried_as_failed(tmp_path, monkeypatch):
    async def scenario():
        service, store, _ = make_service(tmp_path)
        project = service.create_project("Film", "A screenplay")
        original_save = store.save

        def fail_success_save(saved: Project):
            if (
                saved.active_job is None
                and saved.last_job is not None
                and saved.last_job.status == "succeeded"
            ):
                raise OSError("simulated finalization failure")
            original_save(saved)

        monkeypatch.setattr(store, "save", fail_success_save)
        started = service.start_plan_scene(project.id)
        finished = await service.wait_for_job(project.id, timeout=1)

        assert finished.id == started.id
        assert finished.status == "failed"
        assert finished.error == "simulated finalization failure"
        assert finished.finished_at is not None
        saved = service.get_project(project.id)
        assert saved.active_job is None
        assert saved.last_job == finished

    asyncio.run(scenario())


def test_job_failure_redacts_paths_and_logs_raw_details(
    tmp_path, monkeypatch, caplog
):
    async def scenario():
        service, store, director = make_service(tmp_path)
        project = service.create_project("Film", "A screenplay")
        executable = "/usr/local/bin/ffprobe"
        temporary = "/var/tmp/realizer-abc123.mp4"

        async def fail_scene(*args, **kwargs):
            raise RuntimeError(
                f"Command '['{executable}', '-i', '{temporary}']' failed"
            )

        monkeypatch.setattr(director, "plan_scene", fail_scene)
        with caplog.at_level(logging.ERROR, logger="realizer.project_service"):
            service.start_plan_scene(project.id)
            finished = await service.wait_for_job(project.id, timeout=1)

        assert finished.status == "failed"
        assert executable not in finished.error
        assert temporary not in finished.error
        assert "<path>" in finished.error
        saved = service.get_project(project.id)
        assert saved.last_job == finished
        assert executable in caplog.text
        assert temporary in caplog.text

    asyncio.run(scenario())


@pytest.mark.parametrize("interrupted_status", ["queued", "running"])
def test_restart_marks_persisted_active_jobs_failed(tmp_path, interrupted_status):
    service, _, _ = make_service(tmp_path)
    project = service.create_project("Film", "A screenplay")
    project.active_job = ProjectJob(
        id="interrupted", kind="plan_scene", status=interrupted_status
    )
    service.store.save(project)

    restarted, _, _ = make_service(tmp_path)

    saved = restarted.get_project(project.id)
    assert saved.active_job is None
    assert saved.last_job.id == "interrupted"
    assert saved.last_job.status == "failed"
    assert saved.last_job.error == "interrupted by server restart"
    assert saved.last_job.finished_at is not None


def test_plan_scene_flattens_script_plan_and_uses_runner_constraints(tmp_path):
    service, _, director = make_service(tmp_path)
    project = service.create_project("Original title", "Screenplay text")

    result = asyncio.run(service.plan_scene(project.id))

    assert service.get_project(project.id).model_dump() == result.model_dump()
    assert result.title == "Original title"
    assert result.status == "scene_ready"
    assert result.scene_plan_stale is False
    assert result.revision == project.revision + 1
    assert result.scene_plan.title == "Planned film"
    assert result.scene_plan.logline == "A logline"
    assert [character.id for character in result.scene_plan.characters] == ["wang"]
    views = result.references.actor_views["wang"]
    assert [view.id for view in views] == ["front", "side", "back", "closeup"]
    assert "Wang" in views[0].prompt
    assert "short hair" in views[0].prompt
    assert len(result.scene_plan.scenes) == 1
    scene = result.scene_plan.scenes[0]
    assert scene.model_dump() == {
        "heading": "ROOM - NIGHT",
        "location": "Room",
        "time_of_day": "night",
        "weather": "rain",
        "style": "noir",
        "objects": ["desk"],
    }
    assert [shot.id for shot in result.shots] == ["shot_1", "shot_2", "shot_3"]
    first = result.shots[0]
    assert first.scene_index == 0
    assert first.beat == "Wang reads"
    assert first.characters == ["wang"]
    assert first.duration == 6
    assert first.dialogue == ["Oh"]
    assert first.screen_text == ["Monday"]
    assert first.shot_design == "close-up"
    assert first.prompt_brief == "read the letter"
    assert first.continuity == "hard_cut"
    assert first.allow_static is True
    assert first.status == "needs_plan"
    assert result.shots[2].from_shot == "shot_1"
    assert director.scene_calls == [
        (
            "Screenplay text",
            {
                "max_shots": 10,
                "min_duration_s": 4,
                "max_duration_s": 12,
                "style": "",
                "acceptance": (
                    "visual + technical; exact on-screen text and dialogue "
                    "audio are handled in post-production"
                ),
            },
        )
    ]


def test_plan_scene_requires_script_and_replace_for_existing_shots(tmp_path):
    service, _, director = make_service(tmp_path)
    empty = service.create_project("Empty", "  ")
    with pytest.raises(ProjectValidationError, match="script"):
        asyncio.run(service.plan_scene(empty.id))

    project = service.create_project("Film", "Screenplay")
    planned = asyncio.run(service.plan_scene(project.id))
    calls = len(director.scene_calls)

    with pytest.raises(ProjectConflict, match="replace"):
        asyncio.run(service.plan_scene(project.id))
    assert len(director.scene_calls) == calls
    assert service.get_project(project.id).revision == planned.revision


def test_plan_scene_replace_archives_old_project_and_media(tmp_path):
    service, store, director = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    planned = asyncio.run(service.plan_scene(project.id))
    old_shot = planned.shots[0]
    old_shot.attempts = [
        ProjectAttempt(
            attempt=1,
            seed=1,
            clip="shots/shot_1/attempt-01.mp4",
            state_revision=0,
        )
    ]
    service.store.save(planned)
    old_media = store.project_dir(project.id) / "shots" / "shot_1" / "attempt-01.mp4"
    old_media.parent.mkdir(parents=True)
    old_media.write_bytes(b"old take")
    director.plan = ScriptPlan(
        title="Replacement",
        scenes=[
            PlanScene(
                heading="NEW SCENE",
                shots=[
                    PlanShot(id="new_shot", beat="New beat", continuity="hard_cut")
                ],
            )
        ],
    )

    replaced = asyncio.run(service.plan_scene(project.id, replace=True))

    assert [shot.id for shot in replaced.shots] == ["new_shot"]
    assert replaced.scene_plan.title == "Replacement"
    assert replaced.shots[0].attempts == []
    assert replaced.status == "scene_ready"
    archives = list((store.project_dir(project.id) / "archive").iterdir())
    assert len(archives) == 1
    archived = json.loads((archives[0] / "project.json").read_text())
    assert [shot["id"] for shot in archived["shots"]] == [
        "shot_1",
        "shot_2",
        "shot_3",
    ]
    assert (archives[0] / "shots" / "shot_1" / "attempt-01.mp4").read_bytes() == (
        b"old take"
    )


def test_plan_shot_builds_world_context_and_saves_hard_cut_plan(tmp_path):
    service, _, director = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    planned = asyncio.run(service.plan_scene(project.id))
    target = planned.shots[0]
    target.plan_stale = True
    service.store.save(planned)

    result = asyncio.run(service.plan_shot(project.id, "shot_1"))

    shot = result.shots[0]
    assert shot.status == "planned"
    assert shot.plan_stale is False
    assert shot.storyboard_prompt == "storyboard: read the letter"
    assert shot.plan.prompt == "prompt: read the letter"
    assert shot.plan.mode == "t2v"
    assert shot.plan.duration == 6
    assert shot.plan.ratio == "16:9"
    assert shot.plan.resolution == "768P"
    assert shot.plan.hard_cut is True
    assert shot.plan.rationale == "fake rationale"
    assert shot.plan.effective_continuity == "hard_cut"
    assert shot.plan.first_frame_source is None
    assert shot.plan.first_frame_attempt is None
    assert result.revision == planned.revision + 1
    assert service.get_project(project.id).shots[0].plan == shot.plan

    world, intent, context = director.shot_calls[-1]
    assert intent == "read the letter"
    assert world.location == "Room"
    assert world.time_of_day == "night"
    assert world.weather == "rain"
    assert world.objects == ["desk"]
    assert world.continuity.style == "noir"
    assert world.continuity.last_frame is None
    assert [character.id for character in world.characters] == ["wang"]
    assert "Wang" in world.characters[0].description
    assert context == {
        "shot_context": {
            "shot_id": "shot_1",
            "scene_heading": "ROOM - NIGHT",
            "beat": "Wang reads",
            "characters": ["wang"],
            "duration": 6,
            "dialogue": ["Oh"],
            "screen_text": ["Monday"],
            "shot_design": "close-up",
            "prompt_brief": "read the letter",
            "continuity": "hard_cut",
            "from_shot": None,
            "prompt_feedback": None,
        }
    }


def test_plan_shot_records_exact_accepted_previous_frame(tmp_path):
    service, store, director = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    planned = asyncio.run(service.plan_scene(project.id))
    accept_shot(planned, "shot_1", attempt=2)
    write_selected_frame(store, planned, "shot_1")
    service.store.save(planned)

    result = asyncio.run(service.plan_shot(project.id, "shot_2"))

    shot = result.shots[1]
    assert shot.plan.effective_continuity == "continue_previous"
    assert shot.plan.first_frame_source == "shot_1"
    assert shot.plan.first_frame_attempt == 2
    assert shot.plan.mode == "i2v"
    assert shot.plan.hard_cut is False
    expected_frame = str(
        store.project_dir(project.id) / "shots" / "shot_1" / "attempt-02-last.jpg"
    )
    expected_clip = str(
        store.project_dir(project.id) / "shots" / "shot_1" / "attempt-02.mp4"
    )
    assert shot.plan.mode == "i2v"
    world, _, context = director.shot_calls[-1]
    assert world.continuity.last_frame == expected_frame
    assert world.continuity.last_clip == expected_clip
    assert context["shot_context"]["continuity"] == "continue_previous"
    assert "continuity_note" not in context["shot_context"]


def test_plan_shot_missing_previous_frame_file_falls_back_with_warning(tmp_path):
    service, store, director = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    planned = asyncio.run(service.plan_scene(project.id))
    accept_shot(planned, "shot_1", attempt=1)
    store.save(planned)

    result = asyncio.run(service.plan_shot(project.id, "shot_2"))

    plan = result.shots[1].plan
    assert plan.effective_continuity == "hard_cut"
    assert plan.first_frame_source is None
    assert plan.first_frame_attempt is None
    assert plan.mode == "t2v"
    assert plan.hard_cut is True
    assert "missing" in result.shots[1].continuity_warning.lower()
    context = director.shot_calls[-1][2]["shot_context"]
    assert context["continuity"] == "hard_cut"
    assert "missing" in context["continuity_note"].lower()
    assert director.shot_calls[-1][0].continuity.last_frame is None


def test_plan_shot_missing_from_shot_frame_file_is_an_error(tmp_path):
    service, store, director = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    planned = asyncio.run(service.plan_scene(project.id))
    accept_shot(planned, "shot_1", attempt=1)
    store.save(planned)
    before = store.load(project.id).model_dump()

    with pytest.raises(ProjectValidationError, match="shot_1.*frame|frame.*shot_1"):
        asyncio.run(service.plan_shot(project.id, "shot_3"))

    assert store.load(project.id).model_dump() == before
    assert director.shot_calls == []


def test_plan_shot_missing_previous_acceptance_falls_back_with_warning(
    tmp_path, caplog
):
    service, _, director = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    asyncio.run(service.plan_scene(project.id))

    with caplog.at_level(logging.WARNING):
        result = asyncio.run(service.plan_shot(project.id, "shot_2"))

    warning = "No previous accepted frame; treated as a hard cut."
    assert result.shots[1].continuity_warning == warning
    assert service.get_project(project.id).shots[1].continuity_warning == warning
    plan = result.shots[1].plan
    assert plan.effective_continuity == "hard_cut"
    assert plan.first_frame_source is None
    assert plan.first_frame_attempt is None
    assert plan.mode == "t2v"
    assert plan.hard_cut is True
    context = director.shot_calls[-1][2]["shot_context"]
    assert context["continuity"] == "hard_cut"
    assert context["continuity_note"] == warning
    assert "No previous accepted frame; treated as a hard cut." in caplog.text


def test_plan_shot_rejects_missing_from_shot_acceptance(tmp_path):
    service, _, director = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    planned = asyncio.run(service.plan_scene(project.id))
    before = planned.model_dump()

    with pytest.raises(ProjectValidationError, match="shot_1.*accepted"):
        asyncio.run(service.plan_shot(project.id, "shot_3"))

    assert service.get_project(project.id).model_dump() == before
    assert director.shot_calls == []


def test_plan_shot_invalidates_old_attempts_with_state_revision(tmp_path):
    service, _, _ = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    planned = asyncio.run(service.plan_scene(project.id))
    accept_shot(planned, "shot_1", attempt=1)
    target = planned.shots[0]
    target.state_revision = 4
    target.attempts[0].state_revision = 4
    target.plan_stale = True
    service.store.save(planned)

    result = asyncio.run(service.plan_shot(project.id, "shot_1"))

    shot = result.shots[0]
    assert shot.state_revision == 5
    assert shot.attempts[0].state_revision == 4
    assert shot.selected_attempt is None
    assert shot.stale is True
    assert shot.plan_stale is False
    assert shot.status == "planned"
    assert shot.plan.prompt == "prompt: read the letter"


def test_plan_shot_invalidates_direct_and_transitive_frame_dependents(tmp_path):
    async def scenario():
        service, store, _ = make_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        planned = await service.plan_scene(project.id)
        accept_shot(planned, "shot_1")
        write_selected_frame(store, planned, "shot_1")
        service.store.save(planned)

        planned = await service.plan_shot(project.id, "shot_2")
        accept_shot(planned, "shot_2")
        write_selected_frame(store, planned, "shot_2")
        service.store.save(planned)
        planned = service.apply_changes(
            project.id,
            ProjectChanges(
                shots={
                    "shot_3": {"continuity": "from_shot", "from_shot": "shot_2"}
                }
            ),
            planned.revision,
        )
        planned = await service.plan_shot(project.id, "shot_3")
        accept_shot(planned, "shot_3")
        service.store.save(planned)
        assert planned.shots[1].plan.first_frame_source == "shot_1"
        assert planned.shots[2].plan.first_frame_source == "shot_2"
        old_revisions = {shot.id: shot.state_revision for shot in planned.shots}

        result = await service.plan_shot(project.id, "shot_1")

        assert result.shots[0].status == "planned"
        assert result.shots[0].plan_stale is False
        for index, source_id in ((1, "shot_1"), (2, "shot_2")):
            dependent = result.shots[index]
            assert dependent.plan.first_frame_source == source_id
            assert dependent.state_revision == old_revisions[dependent.id] + 1
            assert dependent.selected_attempt is None
            assert dependent.status == "needs_plan"
            assert dependent.plan_stale is True
            assert dependent.stale is True
            assert dependent.attempts[0].state_revision == old_revisions[dependent.id]

    asyncio.run(scenario())


def test_plan_shot_unknown_shot_is_not_found(tmp_path):
    service, _, _ = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    asyncio.run(service.plan_scene(project.id))

    with pytest.raises(ProjectNotFound, match="missing"):
        asyncio.run(service.plan_shot(project.id, "missing"))


@pytest.mark.parametrize("planning_kind", ["plan_scene", "plan_shot"])
def test_direct_planning_rejects_concurrent_apply_changes(tmp_path, planning_kind):
    async def scenario():
        service, _, director = make_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        if planning_kind == "plan_scene":
            director.scene_started = asyncio.Event()
            director.scene_release = asyncio.Event()
            started = director.scene_started
            planning = asyncio.create_task(service.plan_scene(project.id))
        else:
            project = await service.plan_scene(project.id)
            director.shot_started = asyncio.Event()
            director.shot_release = asyncio.Event()
            started = director.shot_started
            planning = asyncio.create_task(service.plan_shot(project.id, "shot_1"))
        await asyncio.wait_for(started.wait(), timeout=1)

        try:
            with pytest.raises(ProjectConflict, match="active job"):
                service.apply_changes(
                    project.id,
                    ProjectChanges(title="Concurrent edit"),
                    project.revision,
                )
            assert service.get_project(project.id).title == "Film"
        finally:
            if planning_kind == "plan_scene":
                director.scene_release.set()
            else:
                director.shot_release.set()
            await planning

        assert service.get_project(project.id).title == "Film"

    asyncio.run(scenario())


def test_apply_changes_checks_active_job_and_revision_then_saves(tmp_path):
    service, _, _ = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    original_updated_at = project.updated_at
    project.active_job = ProjectJob(id="active", kind="plan_scene", status="running")
    service.store.save(project)

    with pytest.raises(ProjectConflict, match="active job"):
        service.apply_changes(project.id, ProjectChanges(title="Blocked"), 0)

    project.active_job = None
    service.store.save(project)
    with pytest.raises(ProjectConflict, match="revision"):
        service.apply_changes(project.id, ProjectChanges(title="Stale"), 9)
    assert service.get_project(project.id).title == "Film"

    changed = service.apply_changes(project.id, ProjectChanges(title="Renamed"), 0)

    assert changed.title == "Renamed"
    assert changed.revision == 1
    assert changed.updated_at >= original_updated_at
    assert service.get_project(project.id).model_dump() == changed.model_dump()


def test_apply_changes_archives_completed_project_and_clears_active_master(tmp_path):
    service, store, _ = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    planned = asyncio.run(service.plan_scene(project.id))
    planned.status = "complete"
    planned.master = ProjectMaster(
        clip="master.mp4", contact_sheet="master.jpg", technical={"passed": True}
    )
    service.store.save(planned)
    directory = store.project_dir(project.id)
    (directory / "master.mp4").write_bytes(b"master")
    (directory / "master.jpg").write_bytes(b"image")
    store.write_report(planned)

    changed = service.apply_changes(
        project.id, ProjectChanges(title="New cut"), planned.revision
    )

    assert changed.status == "scene_ready"
    assert changed.master is None
    assert changed.revision == planned.revision + 1
    assert not (directory / "report.json").exists()
    assert not (directory / "master.mp4").exists()
    assert not (directory / "master.jpg").exists()
    archives = list((directory / "archive").iterdir())
    assert len(archives) == 1
    assert (archives[0] / "master.mp4").read_bytes() == b"master"
    archived = json.loads((archives[0] / "project.json").read_text())
    assert archived["status"] == "complete"
    assert archived["title"] == "Film"
    assert service.get_project(project.id).model_dump() == changed.model_dump()


def test_plan_shot_archives_completed_project_and_removes_active_master(tmp_path):
    service, store, _ = make_service(tmp_path)
    project = service.create_project("Film", "Screenplay")
    planned = asyncio.run(service.plan_scene(project.id))
    planned.status = "complete"
    planned.master = ProjectMaster(
        clip="master.mp4", contact_sheet="master.jpg", technical={"passed": True}
    )
    service.store.save(planned)
    directory = store.project_dir(project.id)
    (directory / "master.mp4").write_bytes(b"master")
    (directory / "master.jpg").write_bytes(b"image")
    store.write_report(planned)

    result = asyncio.run(service.plan_shot(project.id, "shot_1"))

    assert result.status == "scene_ready"
    assert result.master is None
    assert result.shots[0].status == "planned"
    assert result.revision == planned.revision + 1
    assert not (directory / "report.json").exists()
    assert not (directory / "master.mp4").exists()
    assert not (directory / "master.jpg").exists()
    archives = list((directory / "archive").iterdir())
    assert len(archives) == 1
    assert (archives[0] / "report.json").is_file()
    assert (archives[0] / "master.mp4").read_bytes() == b"master"
    assert (archives[0] / "master.jpg").read_bytes() == b"image"
    archived = json.loads((archives[0] / "project.json").read_text())
    assert archived["status"] == "complete"
    assert archived["master"]["clip"] == "master.mp4"
    assert service.get_project(project.id).model_dump() == result.model_dump()


def test_generate_refuses_symlinked_shot_output_directory(tmp_path):
    async def scenario():
        service, store, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        await service.plan_shot(project.id, "shot_1")
        add_front_reference(service, project.id)
        directory = store.project_dir(project.id)
        (directory / "shots").mkdir()
        outside = tmp_path / "outside-media"
        outside.mkdir()
        try:
            (directory / "shots" / "shot_1").symlink_to(
                outside, target_is_directory=True
            )
        except OSError:
            pytest.skip("symlinks unavailable")

        with pytest.raises(ProjectValidationError, match="escapes|media path"):
            await service.generate(project.id, "shot_1")

        assert list(outside.iterdir()) == []
        assert h3.download_calls == 0

    asyncio.run(scenario())


def test_generate_appends_reviewed_attempt_without_auto_accept_or_retry(tmp_path):
    async def scenario():
        service, _, director, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        planned = await service.plan_shot(project.id, "shot_1")
        front = add_front_reference(service, project.id)
        expected_revision = planned.shots[0].state_revision

        result = await service.generate(project.id, "shot_1", seed=4242)

        shot = result.shots[0]
        assert result.revision == planned.revision + 1
        assert shot.status == "reviewed"
        assert shot.selected_attempt is None
        assert len(shot.attempts) == 1
        attempt = shot.attempts[0]
        assert attempt.attempt == 1
        assert attempt.seed == 4242
        assert attempt.state_revision == expected_revision
        assert attempt.clip == "shots/shot_1/attempt-01.mp4"
        assert attempt.contact_sheet == "shots/shot_1/attempt-01.jpg"
        assert attempt.technical["passed"] is True
        assert attempt.technical["has_audio"] is True
        assert attempt.technical_pass is True
        assert attempt.review == director.review.model_dump(mode="json")
        assert attempt.accepted is False
        assert attempt.error is None
        assert attempt.generation_mode == "ref2va"
        assert attempt.reference_images == ["references/wang-front.png"]
        assert len(h3.plans) == 1
        assert h3.seeds == [4242]
        assert h3.wait_calls == 1
        assert h3.plans[0].mode == "r2v"
        assert h3.plans[0].first_frame is None
        assert h3.plans[0].hard_cut is True
        assert h3.plans[0].reference_images == [str(front)]
        assert h3.plans[0].prompt.endswith(
            "Reference images: 1 = wang (front)"
        )
        assert len(director.review_calls) == 1
        review_call = director.review_calls[0]
        assert review_call["attempt"] == 1
        assert review_call["shot_context"]["continuity"] == "hard_cut"
        assert review_call["first_frame"] is None
        assert service.get_project(project.id).model_dump() == result.model_dump()

    asyncio.run(scenario())


def test_review_shot_receives_character_reference_paths(tmp_path):
    async def scenario():
        service, _, director, _ = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        front = write_reference_view(service, project.id, "wang", "front")
        side = write_reference_view(service, project.id, "wang", "side")
        await service.plan_shot(project.id, "shot_1")

        await service.generate(project.id, "shot_1")

        assert len(director.review_calls) == 1
        assert director.review_calls[0]["reference_images"] == [front, side]

    asyncio.run(scenario())


def test_agent_review_payload_includes_reference_image_paths(tmp_path):
    class ReviewRuntime:
        name = "review-test"

        def __init__(self):
            self.prompts = []

        def install(self, skill_names):
            self.skill_names = list(skill_names)

        async def run(self, prompt, *, files=(), timeout=300.0):
            assert files == ()
            self.prompts.append(prompt)
            return json.dumps(
                {
                    "accepted": True,
                    "score": 88,
                    "issues": [],
                    "needs_prompt_revision": False,
                    "prompt_feedback": None,
                }
            )

    clip = tmp_path / "clip.mp4"
    front = tmp_path / "front.png"
    side = tmp_path / "side.png"
    for path in (clip, front, side):
        path.write_bytes(path.name.encode())
    runtime = ReviewRuntime()
    director = AgentDirector(
        Settings(h3_provider="mock", data_dir=str(tmp_path / "data")),
        runtime=runtime,
    )

    review = asyncio.run(
        director.review_shot(
            video_path=clip,
            shot_context={"shot_id": "shot_1"},
            plan_prompt="prompt",
            storyboard_prompt="storyboard",
            technical={"passed": True},
            reference_images=[front, side],
        )
    )

    assert review.accepted is True
    payload = json.loads(runtime.prompts[0].split("\n\n", 1)[1])
    assert payload["reference_image_paths"] == [
        str(front.resolve()),
        str(side.resolve()),
    ]


def test_remove_then_readd_shot_never_overwrites_retained_attempt(tmp_path):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        directory = store.project_dir(planned.id)
        retained = directory / "shots" / "shot_1" / "attempt-01.mp4"
        retained.write_bytes(b"retained original take")

        removed = service.apply_changes(
            planned.id, ProjectChanges(remove_shots=["shot_1"]), planned.revision
        )
        assert retained.read_bytes() == b"retained original take"
        readded = service.apply_changes(
            planned.id,
            ProjectChanges(
                add_shots=[
                    {
                        "id": "shot_1",
                        "scene_index": 0,
                        "beat": "Replacement design",
                        "duration": 6,
                        "continuity": "hard_cut",
                        "prompt_brief": "new take",
                    }
                ]
            ),
            removed.revision,
        )
        await service.plan_shot(planned.id, "shot_1")

        result = await service.generate(planned.id, "shot_1", seed=4242)

        new_attempt = result.shots[0].attempts[0]
        assert new_attempt.attempt == 2
        assert new_attempt.clip == "shots/shot_1/attempt-02.mp4"
        assert retained.read_bytes() == b"retained original take"
        assert (directory / new_attempt.clip).read_bytes() == b"fake generated video"
        assert readded.shots[0].attempts == []

    asyncio.run(scenario())


def test_generate_uses_exact_recorded_source_frame_for_i2v(tmp_path):
    async def scenario():
        inspections = []

        def inspector(*args, **kwargs):
            inspections.append((args, kwargs))
            return fake_inspect(*args, **kwargs)

        service, store, director, h3 = make_generation_service(
            tmp_path, inspector=inspector
        )
        project = service.create_project("Film", "Screenplay")
        planned = await service.plan_scene(project.id)
        accept_shot(planned, "shot_1", attempt=2)
        write_attempt_media(store, planned, planned.shots[0].attempts[0])
        expected_frame = write_selected_frame(store, planned, "shot_1")
        expected_frame.write_bytes(b"exact accepted frame")
        service.store.save(planned)
        planned = await service.plan_shot(project.id, "shot_2")
        recorded_plan = planned.shots[1].plan
        assert recorded_plan.effective_continuity == "continue_previous"
        assert recorded_plan.first_frame_source == "shot_1"
        assert recorded_plan.first_frame_attempt == 2
        add_front_reference(service, project.id)

        result = await service.generate(project.id, "shot_2")

        assert result.shots[1].status == "reviewed"
        assert result.shots[1].attempts[0].generation_mode == "fl2va"
        assert result.shots[1].attempts[0].reference_images == []
        assert len(h3.plans) == 1
        assert h3.plans[0].mode == "i2v"
        assert h3.plans[0].hard_cut is False
        assert h3.plans[0].first_frame == str(expected_frame)
        assert h3.plans[0].reference_images == []
        assert len(inspections) == 1
        assert inspections[0][1]["anchor_first_frame"] == str(expected_frame)
        assert len(director.review_calls) == 1
        review_call = director.review_calls[0]
        assert review_call["first_frame"] == expected_frame
        assert review_call["shot_context"]["continuity"] == "continue_previous"
        assert review_call["shot_context"]["from_shot"] is None

    asyncio.run(scenario())


def test_shot_generation_uses_ref2va_for_character_hard_cut(tmp_path):
    async def scenario():
        service, _, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        front = write_reference_view(service, project.id, "wang", "front")
        side = write_reference_view(service, project.id, "wang", "side")

        planned = await service.plan_shot(project.id, "shot_1")
        # The planner's mode stays advisory; H3 routing is computed at generate time.
        assert planned.shots[0].plan.mode == "t2v"

        result = await service.generate(project.id, "shot_1", seed=4242)

        assert len(h3.plans) == 1
        plan = h3.plans[0]
        assert plan.mode == "r2v"
        assert plan.first_frame is None
        assert plan.reference_images == [str(front), str(side)]
        assert plan.prompt.endswith("Reference images: 1-2 = wang (front, side)")
        assert result.shots[0].plan.prompt == planned.shots[0].plan.prompt
        attempt = result.shots[0].attempts[0]
        assert attempt.generation_mode == "ref2va"
        assert attempt.reference_images == [
            "references/wang-front.png",
            "references/wang-side.png",
        ]

    asyncio.run(scenario())


def test_shot_generation_keeps_fl2va_for_continue_previous(tmp_path):
    async def scenario():
        service, store, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        planned = await service.plan_scene(project.id)
        accept_shot(planned, "shot_1")
        write_attempt_media(store, planned, planned.shots[0].attempts[0])
        expected_frame = write_selected_frame(store, planned, "shot_1")
        service.store.save(planned)
        add_front_reference(service, project.id)

        await service.plan_shot(project.id, "shot_2")
        result = await service.generate(project.id, "shot_2")

        plan = h3.plans[0]
        assert plan.mode == "i2v"
        assert plan.first_frame == str(expected_frame)
        assert plan.reference_images == []
        attempt = result.shots[1].attempts[0]
        assert attempt.generation_mode == "fl2va"
        assert attempt.reference_images == []

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("shot_id", "continuity"),
    [("shot_2", "continue_previous"), ("shot_3", "from_shot")],
)
@pytest.mark.parametrize(
    "with_characters", [False, True], ids=["without-characters", "with-characters"]
)
def test_source_less_continuity_plan_requires_replan_before_reference_routing(
    tmp_path, shot_id, continuity, with_characters
):
    async def scenario():
        service, store, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        planned = await service.plan_scene(project.id)
        accept_shot(planned, "shot_1")
        write_selected_frame(store, planned, "shot_1")
        store.save(planned)
        if with_characters:
            add_front_reference(service, project.id)
        else:
            current = service.get_project(project.id)
            shot = next(item for item in current.shots if item.id == shot_id)
            shot.characters = []
            store.save(current)

        await service.plan_shot(project.id, shot_id)
        planned = service.get_project(project.id)
        shot = next(item for item in planned.shots if item.id == shot_id)
        shot.plan.effective_continuity = continuity
        shot.plan.mode = "i2v"
        shot.plan.hard_cut = False
        shot.plan.first_frame_source = None
        shot.plan.first_frame_attempt = None
        store.save(planned)

        with pytest.raises(ProjectConflict, match="inconsistent continuity; re-plan"):
            await service.generate(project.id, shot_id)

        assert h3.plans == []

    asyncio.run(scenario())


def test_explicit_reference_first_frame_keeps_fl2va(tmp_path):
    async def scenario():
        service, store, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        add_front_reference(service, project.id)
        explicit = write_reference_view(service, project.id, "wang", "side")

        loaded = service.get_project(project.id)
        loaded.shots[0].reference_first_frame = "references/wang-side.png"
        service.store.save(loaded)
        await service.plan_shot(project.id, "shot_1")

        result = await service.generate(project.id, "shot_1")

        plan = h3.plans[0]
        assert plan.mode == "i2v"
        assert plan.first_frame == str(explicit)
        assert plan.reference_images == []
        attempt = result.shots[0].attempts[0]
        assert attempt.generation_mode == "fl2va"
        assert attempt.reference_images == []

    asyncio.run(scenario())


def test_stale_reference_first_frame_is_rejected(tmp_path):
    async def scenario():
        service, _, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        add_front_reference(service, project.id)
        stale_side = write_reference_view(
            service, project.id, "wang", "side", stale=True
        )
        loaded = service.get_project(project.id)
        loaded.shots[0].reference_first_frame = "references/wang-side.png"
        service.store.save(loaded)
        await service.plan_shot(project.id, "shot_1")
        assert stale_side.is_file()

        with pytest.raises(ProjectValidationError, match="stale.*wang.*side"):
            await service.generate(project.id, "shot_1")
        with pytest.raises(ProjectValidationError, match="stale.*wang.*side"):
            service.start_generate(project.id, "shot_1")

        assert h3.plans == []
        assert service.get_project(project.id).active_job is None

    asyncio.run(scenario())


def test_shot_generation_uses_t2va_without_characters_and_first_frame(tmp_path):
    async def scenario():
        service, _, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        current = service.get_project(project.id)
        service.apply_changes(
            project.id,
            {"shots": {"shot_1": {"characters": []}}},
            current.revision,
        )

        await service.plan_shot(project.id, "shot_1")
        result = await service.generate(project.id, "shot_1")

        plan = h3.plans[0]
        assert plan.mode == "t2v"
        assert plan.first_frame is None
        assert plan.reference_images == []
        attempt = result.shots[0].attempts[0]
        assert attempt.generation_mode == "t2va"
        assert attempt.reference_images == []

    asyncio.run(scenario())


def test_fl2va_does_not_require_front_reference(tmp_path):
    async def scenario():
        service, store, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        planned = await service.plan_scene(project.id)
        accept_shot(planned, "shot_1")
        write_attempt_media(store, planned, planned.shots[0].attempts[0])
        expected_frame = write_selected_frame(store, planned, "shot_1")
        service.store.save(planned)

        # No actor reference views are present; shot_2 is a continuation
        # with an accepted predecessor frame, so generation is fl2va.
        await service.plan_shot(project.id, "shot_2")
        result = await service.generate(project.id, "shot_2")
        plan = h3.plans[0]
        assert plan.mode == "i2v"
        assert plan.first_frame == str(expected_frame)
        assert result.shots[1].attempts[0].generation_mode == "fl2va"

    asyncio.run(scenario())


def test_missing_front_reference_blocks_generation(tmp_path):
    async def scenario():
        service, _, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        await service.plan_shot(project.id, "shot_1")

        with pytest.raises(ProjectValidationError, match="front reference.*wang"):
            await service.generate(project.id, "shot_1")
        with pytest.raises(ProjectValidationError, match="front reference.*wang"):
            service.start_generate(project.id, "shot_1")
        assert h3.plans == []
        assert service.get_project(project.id).active_job is None

        write_reference_view(service, project.id, "wang", "front", stale=True)
        with pytest.raises(ProjectValidationError, match="stale"):
            await service.generate(project.id, "shot_1")
        assert h3.plans == []

    asyncio.run(scenario())


def test_stale_views_are_not_sent_to_h3(tmp_path):
    async def scenario():
        service, _, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        front = write_reference_view(service, project.id, "wang", "front")
        write_reference_view(service, project.id, "wang", "side", stale=True)
        back = write_reference_view(service, project.id, "wang", "back")
        closeup = write_reference_view(service, project.id, "wang", "closeup")

        await service.plan_shot(project.id, "shot_1")
        result = await service.generate(project.id, "shot_1")

        plan = h3.plans[0]
        assert plan.reference_images == [str(front), str(back), str(closeup)]
        assert plan.prompt.endswith(
            "Reference images: 1-3 = wang (front, back, closeup)"
        )
        attempt = result.shots[0].attempts[0]
        assert attempt.generation_mode == "ref2va"
        assert attempt.reference_images == [
            "references/wang-front.png",
            "references/wang-back.png",
            "references/wang-closeup.png",
        ]

    asyncio.run(scenario())


def test_more_than_12_references_is_rejected(tmp_path):
    async def scenario():
        characters = [
            PlanCharacter(id=f"actor_{index}") for index in range(4)
        ]
        director = FakeDirector()
        director.plan = ScriptPlan(
            title="Many references",
            characters=characters,
            scenes=[
                PlanScene(
                    heading="ROOM - NIGHT",
                    shots=[
                        PlanShot(
                            id="shot_1",
                            beat="Four characters together",
                            characters=[character.id for character in characters],
                            duration=6,
                            continuity="hard_cut",
                        )
                    ],
                )
            ],
        )
        service, _, _, h3 = make_generation_service(tmp_path, director=director)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        for character in characters:
            for view_id in ("front", "side", "back", "closeup"):
                write_reference_view(
                    service, project.id, character.id, view_id
                )
        await service.plan_shot(project.id, "shot_1")

        with pytest.raises(ProjectValidationError, match="12"):
            await service.generate(project.id, "shot_1")
        assert h3.plans == []

    asyncio.run(scenario())


def test_generate_requires_current_plan(tmp_path):
    async def scenario():
        service, _, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        planned = await service.plan_shot(project.id, "shot_1")
        planned.shots[0].plan_stale = True
        service.store.save(planned)

        with pytest.raises(ProjectValidationError, match="re-plan"):
            await service.generate(project.id, "shot_1")
        with pytest.raises(ProjectValidationError, match="re-plan"):
            service.start_generate(project.id, "shot_1")

        saved = service.get_project(project.id)
        assert saved.revision == planned.revision
        assert saved.active_job is None
        assert saved.shots[0].attempts == []
        assert h3.plans == []

    asyncio.run(scenario())


@pytest.mark.parametrize("source_problem", ["changed", "missing"])
def test_generate_job_with_invalid_recorded_source_requires_replan(
    tmp_path, source_problem
):
    async def scenario():
        service, store, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        planned = await service.plan_scene(project.id)
        accept_shot(planned, "shot_1")
        write_attempt_media(store, planned, planned.shots[0].attempts[0])
        selected_last = write_selected_frame(store, planned, "shot_1")
        selected_last.write_bytes(b"first accepted frame")
        service.store.save(planned)
        planned = await service.plan_shot(project.id, "shot_2")
        assert planned.shots[1].plan.first_frame_attempt == 1

        if source_problem == "changed":
            accept_shot(planned, "shot_1", attempt=2)
            write_attempt_media(store, planned, planned.shots[0].attempts[0])
            selected_last = write_selected_frame(store, planned, "shot_1")
            selected_last.write_bytes(b"different accepted frame")
        else:
            selected_last.unlink()
        service.store.save(planned)
        add_front_reference(service, project.id)

        started = service.start_generate(project.id, "shot_2")
        finished = await service.wait_for_job(project.id, timeout=1)

        assert started.kind == "generate"
        assert finished.status == "failed"
        assert "re-plan" in finished.error
        saved = service.get_project(project.id)
        assert saved.active_job is None
        assert saved.shots[1].status == "failed"
        assert saved.shots[1].attempts == []
        assert h3.plans == []

    asyncio.run(scenario())


def test_generate_h3_failure_fails_job_without_retry(tmp_path):
    async def scenario():
        h3 = FakeH3(wait_error=RuntimeError("H3 offline"))
        service, _, director, _ = make_generation_service(tmp_path, h3=h3)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        await service.plan_shot(project.id, "shot_1")
        add_front_reference(service, project.id)

        service.start_generate(project.id, "shot_1")
        finished = await service.wait_for_job(project.id, timeout=1)

        assert finished.status == "failed"
        assert "H3 offline" in finished.error
        assert service.get_project(project.id).shots[0].status == "failed"
        assert service.get_project(project.id).shots[0].attempts == []
        assert len(h3.plans) == 1
        assert h3.wait_calls == 1
        assert director.review_calls == []

    asyncio.run(scenario())


def test_generate_review_failure_retains_saved_media_and_technical(tmp_path):
    async def scenario():
        director = FakeDirector()
        director.review_error = RuntimeError("review offline")
        service, store, _, h3 = make_generation_service(tmp_path, director=director)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        planned = await service.plan_shot(project.id, "shot_1")
        add_front_reference(service, project.id)

        service.start_generate(project.id, "shot_1")
        finished = await service.wait_for_job(project.id, timeout=1)

        assert finished.status == "failed"
        assert "review offline" in finished.error
        saved = service.get_project(project.id)
        assert saved.revision == planned.revision + 1
        shot = saved.shots[0]
        assert shot.status == "failed"
        assert shot.selected_attempt is None
        assert len(shot.attempts) == 1
        attempt = shot.attempts[0]
        assert attempt.technical["passed"] is True
        assert attempt.technical_pass is True
        assert attempt.review == {}
        assert "review offline" in attempt.error
        assert attempt.accepted is False
        directory = store.project_dir(project.id)
        assert (directory / attempt.clip).read_bytes() == b"fake generated video"
        assert (directory / attempt.contact_sheet).read_bytes() == b"fake contact sheet"
        assert len(h3.plans) == 1
        assert h3.wait_calls == 1
        assert len(director.review_calls) == 1

    asyncio.run(scenario())


def test_start_generate_enforces_one_active_job_per_project(tmp_path):
    async def scenario():
        service, _, _, h3 = make_generation_service(tmp_path)
        h3.wait_started = asyncio.Event()
        h3.wait_release = asyncio.Event()
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        await service.plan_shot(project.id, "shot_1")
        add_front_reference(service, project.id)

        started = service.start_generate(project.id, "shot_1")
        await asyncio.wait_for(h3.wait_started.wait(), timeout=1)
        assert service.get_project(project.id).active_job.status == "running"
        with pytest.raises(ProjectConflict, match="active job"):
            service.start_generate(project.id, "shot_1")
        with pytest.raises(ProjectConflict, match="active job"):
            service.start_plan_scene(project.id)
        with pytest.raises(ProjectConflict, match="active job"):
            await service.accept(project.id, "shot_1")

        h3.wait_release.set()
        finished = await service.wait_for_job(project.id, timeout=1)

        assert started.kind == "generate"
        assert started.shot_id == "shot_1"
        assert finished.status == "succeeded"
        assert service.get_project(project.id).shots[0].status == "reviewed"
        assert len(service.get_project(project.id).shots[0].attempts) == 1

    asyncio.run(scenario())


def test_generate_h3_is_serialized_globally(tmp_path):
    async def scenario():
        h3 = FakeH3()
        h3.wait_started = asyncio.Event()
        h3.wait_release = asyncio.Event()
        service1, _, _, _ = make_generation_service(tmp_path, h3=h3)
        service2, _, _, _ = make_generation_service(tmp_path, h3=h3)
        project1 = service1.create_project("One", "Screenplay")
        project2 = service2.create_project("Two", "Screenplay")
        await service1.plan_scene(project1.id)
        await service1.plan_shot(project1.id, "shot_1")
        await service2.plan_scene(project2.id)
        await service2.plan_shot(project2.id, "shot_1")
        add_front_reference(service1, project1.id)
        add_front_reference(service2, project2.id)

        service1.start_generate(project1.id, "shot_1")
        await asyncio.wait_for(h3.wait_started.wait(), timeout=1)
        service2.start_generate(project2.id, "shot_1")
        try:
            await asyncio.sleep(0.05)
            assert len(h3.plans) == 1
            assert h3.active == 1
            assert h3.download_calls == 0
        finally:
            h3.wait_release.set()
            finished = await asyncio.gather(
                service1.wait_for_job(project1.id, timeout=1),
                service2.wait_for_job(project2.id, timeout=1),
            )

        assert [job.status for job in finished] == ["succeeded", "succeeded"]
        assert len(h3.plans) == 2
        assert h3.wait_calls == 2
        assert h3.max_active == 1
        assert h3.download_calls == 2
        assert h3.max_download_active == 1

    asyncio.run(scenario())


def test_accept_current_attempt_sets_selection_status_and_last_frame(
    tmp_path, fake_last_frame
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        planned = await service.plan_shot(project.id, "shot_1")
        attempt = make_attempt(planned, "shot_1", 1)
        planned.shots[0].attempts = [attempt]
        planned.shots[0].status = "reviewed"
        planned.shots[0].stale = True
        write_attempt_media(store, planned, attempt)
        service.store.save(planned)

        result = await service.accept(project.id, "shot_1")

        shot = result.shots[0]
        assert result.revision == planned.revision + 1
        assert shot.selected_attempt == 1
        assert shot.status == "accepted"
        assert shot.stale is False
        assert shot.attempts[0].accepted is True
        selected_last = store.project_dir(project.id) / shot.selected_frame
        assert shot.selected_frame == "shots/shot_1/attempt-01-last.jpg"
        assert selected_last.read_bytes() == b"selected last frame"
        assert service.get_project(project.id).model_dump() == result.model_dump()

    asyncio.run(scenario())


def test_accept_offloads_extraction_and_holds_the_project_lock(
    tmp_path, monkeypatch, fake_last_frame
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project, _, _ = await make_replacement_project(service, store)
        extract = project_service_module.extract_last_frame
        started = threading.Event()
        release = threading.Event()
        seen: dict[str, threading.Thread] = {}

        def blocking_extract(clip, out):
            seen["thread"] = threading.current_thread()
            started.set()
            if not release.wait(timeout=2):
                raise RuntimeError("test did not release extraction")
            return extract(clip, out)

        monkeypatch.setattr(
            project_service_module, "extract_last_frame", blocking_extract
        )
        loop_thread = threading.current_thread()
        task = asyncio.create_task(
            service.accept(project.id, "shot_1", attempt=2)
        )
        try:
            await asyncio.wait_for(asyncio.to_thread(started.wait), timeout=1)
            assert seen["thread"] is not loop_thread

            with pytest.raises(ProjectConflict, match="active job"):
                await service.accept(project.id, "shot_1", attempt=2)
            with pytest.raises(ProjectConflict, match="active job"):
                service.start_plan_shot(project.id, "shot_1")
        finally:
            release.set()

        result = await asyncio.wait_for(task, timeout=2)
        assert result.shots[0].selected_attempt == 2
        assert service.get_project(project.id).shots[0].selected_attempt == 2

    asyncio.run(scenario())


def test_accept_rejects_recorded_clip_outside_project_before_frame_write(
    tmp_path, fake_last_frame
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        planned = await service.plan_shot(project.id, "shot_1")
        attempt = make_attempt(planned, "shot_1", 1)
        attempt.clip = "../outside.mp4"
        planned.shots[0].attempts = [attempt]
        planned.shots[0].status = "reviewed"
        directory = store.project_dir(project.id)
        outside = directory.parent / "outside.mp4"
        outside.write_bytes(b"outside video")
        store.save(planned)
        before = store.load(project.id).model_dump()

        with pytest.raises(ProjectValidationError, match="media path|traverse"):
            await service.accept(project.id, "shot_1", attempt=1)

        assert outside.read_bytes() == b"outside video"
        assert store.load(project.id).model_dump() == before
        assert not (directory / "shots" / "shot_1" / "selected-last.jpg").exists()

    asyncio.run(scenario())


def test_accept_rejects_stale_and_technical_failed_attempts(
    tmp_path, fake_last_frame
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        planned = await service.plan_shot(project.id, "shot_1")
        shot = planned.shots[0]
        old = make_attempt(
            planned, "shot_1", 1, state_revision=shot.state_revision - 1
        )
        failed = make_attempt(planned, "shot_1", 2, technical_pass=False)
        shot.attempts = [old, failed]
        shot.status = "reviewed"
        write_attempt_media(store, planned, old)
        write_attempt_media(store, planned, failed)
        service.store.save(planned)
        before = service.get_project(project.id).model_dump()

        with pytest.raises(ProjectConflict, match="stale|current"):
            await service.accept(project.id, "shot_1", attempt=1)
        with pytest.raises(ProjectConflict, match="technical"):
            await service.accept(project.id, "shot_1", attempt=2, override_review=True)

        assert service.get_project(project.id).model_dump() == before
        assert not (
            store.project_dir(project.id) / "shots" / "shot_1" / "selected-last.jpg"
        ).exists()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "review",
    [
        ShotReview(accepted=False, score=95, issues=["wrong action"]),
        ShotReview(accepted=True, score=59),
    ],
)
def test_accept_review_rejection_or_low_score_requires_override(
    tmp_path, fake_last_frame, review
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        planned = await service.plan_shot(project.id, "shot_1")
        attempt = make_attempt(
            planned,
            "shot_1",
            1,
            review=review.model_dump(mode="json"),
        )
        planned.shots[0].attempts = [attempt]
        planned.shots[0].status = "reviewed"
        write_attempt_media(store, planned, attempt)
        service.store.save(planned)

        with pytest.raises(ProjectConflict, match="override_review"):
            await service.accept(project.id, "shot_1", attempt=1)
        assert service.get_project(project.id).shots[0].selected_attempt is None

        result = await service.accept(
            project.id, "shot_1", attempt=1, override_review=True
        )
        assert result.shots[0].selected_attempt == 1
        assert result.shots[0].status == "accepted"
        assert result.shots[0].attempts[0].accepted is True

    asyncio.run(scenario())


def test_accept_different_upstream_attempt_recursively_invalidates_dependents(
    tmp_path, fake_last_frame
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        planned = await service.plan_scene(project.id)
        accept_shot(planned, "shot_1")
        write_attempt_media(store, planned, planned.shots[0].attempts[0])
        write_selected_frame(store, planned, "shot_1")
        service.store.save(planned)

        planned = await service.plan_shot(project.id, "shot_2")
        accept_shot(planned, "shot_2")
        write_attempt_media(store, planned, planned.shots[1].attempts[0])
        write_selected_frame(store, planned, "shot_2")
        service.store.save(planned)
        planned = service.apply_changes(
            project.id,
            ProjectChanges(
                shots={
                    "shot_3": {"continuity": "from_shot", "from_shot": "shot_2"}
                }
            ),
            planned.revision,
        )
        planned = await service.plan_shot(project.id, "shot_3")
        accept_shot(planned, "shot_3")
        write_attempt_media(store, planned, planned.shots[2].attempts[0])

        replacement = make_attempt(planned, "shot_1", 2)
        planned.shots[0].attempts.append(replacement)
        planned.shots[0].status = "reviewed"
        write_attempt_media(store, planned, replacement)
        service.store.save(planned)
        old_revisions = {shot.id: shot.state_revision for shot in planned.shots}

        result = await service.accept(project.id, "shot_1", attempt=2)

        assert result.shots[0].selected_attempt == 2
        assert result.shots[0].attempts[0].accepted is False
        assert result.shots[0].attempts[1].accepted is True
        for index, source_id in ((1, "shot_1"), (2, "shot_2")):
            dependent = result.shots[index]
            assert dependent.plan.first_frame_source == source_id
            assert dependent.state_revision == old_revisions[dependent.id] + 1
            assert dependent.selected_attempt is None
            assert dependent.status == "needs_plan"
            assert dependent.plan_stale is True
            assert dependent.stale is True
            assert dependent.attempts[0].state_revision == old_revisions[dependent.id]

        again = await service.accept(project.id, "shot_1", attempt=2)
        assert [
            shot.state_revision for shot in again.shots
        ] == [shot.state_revision for shot in result.shots]

    asyncio.run(scenario())


async def make_replacement_project(service, store):
    project = service.create_project("Film", "Screenplay")
    await service.plan_scene(project.id)
    planned = await service.plan_shot(project.id, "shot_1")
    first = make_attempt(planned, "shot_1", 1)
    replacement = make_attempt(planned, "shot_1", 2)
    first.accepted = True
    shot = planned.shots[0]
    shot.attempts = [first, replacement]
    shot.selected_attempt = 1
    shot.selected_frame = "shots/shot_1/attempt-01-last.jpg"
    shot.status = "accepted"
    shot.stale = False
    write_attempt_media(store, planned, first)
    write_attempt_media(store, planned, replacement)
    old_frame = store.project_dir(project.id) / shot.selected_frame
    old_frame.parent.mkdir(parents=True, exist_ok=True)
    old_frame.write_bytes(b"old selected frame")
    selected_last = (
        store.project_dir(project.id) / "shots" / "shot_1" / "selected-last.jpg"
    )
    selected_last.write_bytes(b"old selected frame")
    service.store.save(planned)
    return project, planned, selected_last


def test_accept_uses_immutable_frame_and_does_not_require_selected_last_replace(
    tmp_path, monkeypatch, fake_last_frame
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project, _, selected_last = await make_replacement_project(service, store)
        old_derived_bytes = selected_last.read_bytes()

        def fail_replace(*args, **kwargs):
            raise OSError("mutable selected-last replace failed")

        monkeypatch.setattr(Path, "replace", fail_replace)
        result = await service.accept(project.id, "shot_1", attempt=2)

        shot = result.shots[0]
        assert shot.selected_attempt == 2
        assert shot.selected_frame == "shots/shot_1/attempt-02-last.jpg"
        assert (store.project_dir(project.id) / shot.selected_frame).read_bytes() == (
            b"selected last frame"
        )
        # The legacy derived frame is not authoritative and need not be replaced.
        assert selected_last.read_bytes() == old_derived_bytes
        assert store.load(project.id).shots[0].selected_frame == shot.selected_frame

    asyncio.run(scenario())


def test_accept_crash_after_frame_write_preserves_exact_old_frame_reference(
    tmp_path, monkeypatch, fake_last_frame
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        planned = await service.plan_shot(project.id, "shot_1")
        first = make_attempt(planned, "shot_1", 1)
        planned.shots[0].attempts = [first]
        planned.shots[0].status = "reviewed"
        write_attempt_media(store, planned, first)
        store.save(planned)
        accepted = await service.accept(project.id, "shot_1", attempt=1)
        old_reference = accepted.shots[0].selected_frame
        old_frame = store.project_dir(project.id) / old_reference
        old_bytes = old_frame.read_bytes()

        replacement = make_attempt(accepted, "shot_1", 2)
        accepted.shots[0].attempts.append(replacement)
        write_attempt_media(store, accepted, replacement)
        store.save(accepted)

        def crash_after_write(clip, out):
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(b"uncommitted replacement frame")
            raise RuntimeError("crash after frame write")

        monkeypatch.setattr(project_service_module, "extract_last_frame", crash_after_write)
        with pytest.raises(RuntimeError, match="crash after frame write"):
            await service.accept(project.id, "shot_1", attempt=2)

        saved = store.load(project.id)
        assert saved.shots[0].selected_attempt == 1
        assert saved.shots[0].selected_frame == old_reference
        assert old_frame.read_bytes() == old_bytes
        assert old_reference == "shots/shot_1/attempt-01-last.jpg"

    asyncio.run(scenario())


def test_accept_extraction_failure_preserves_selection_and_selected_frame(
    tmp_path, monkeypatch
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project, _, selected_last = await make_replacement_project(service, store)
        before = service.get_project(project.id).model_dump()

        def fail_extraction(clip, out):
            out = Path(out)
            out.parent.mkdir(parents=True, exist_ok=True)
            out.write_bytes(b"partial replacement frame")
            raise RuntimeError("frame decode failed")

        monkeypatch.setattr(
            project_service_module, "extract_last_frame", fail_extraction
        )
        with pytest.raises(RuntimeError, match="frame decode failed"):
            await service.accept(project.id, "shot_1", attempt=2)

        assert service.get_project(project.id).model_dump() == before
        assert selected_last.read_bytes() == b"old selected frame"
        assert list(selected_last.parent.glob("selected-last-*.tmp.jpg")) == []

    asyncio.run(scenario())


def test_accept_save_failure_preserves_selection_and_selected_frame(
    tmp_path, monkeypatch, fake_last_frame
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project, _, selected_last = await make_replacement_project(service, store)
        before = service.get_project(project.id).model_dump()
        original_save = store.save

        def fail_replacement_save(saved):
            if saved.shots[0].selected_attempt == 2:
                raise OSError("project save failed")
            original_save(saved)

        monkeypatch.setattr(store, "save", fail_replacement_save)
        with pytest.raises(OSError, match="project save failed"):
            await service.accept(project.id, "shot_1", attempt=2)

        assert service.get_project(project.id).model_dump() == before
        assert selected_last.read_bytes() == b"old selected frame"
        assert list(selected_last.parent.glob("selected-last-*.tmp.jpg")) == []

    asyncio.run(scenario())


def test_accept_save_failure_after_replace_preserves_committed_frame(
    tmp_path, monkeypatch, fake_last_frame
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project, planned, _ = await make_replacement_project(service, store)
        original_save = store.save

        def write_then_raise(saved):
            if saved.shots[0].selected_attempt == 2:
                original_save(saved)
                raise OSError("save reported failure after replace")
            original_save(saved)

        monkeypatch.setattr(store, "save", write_then_raise)
        with pytest.raises(OSError, match="failure after replace"):
            await service.accept(project.id, "shot_1", attempt=2)

        saved = store.load(project.id)
        assert saved.shots[0].selected_attempt == 2
        assert saved.shots[0].selected_frame == "shots/shot_1/attempt-02-last.jpg"
        committed_frame = store.project_dir(project.id) / saved.shots[0].selected_frame
        assert committed_frame.read_bytes() == b"selected last frame"
        old_frame = store.project_dir(project.id) / "shots/shot_1/attempt-01-last.jpg"
        assert old_frame.read_bytes() == b"old selected frame"

    asyncio.run(scenario())


def test_direct_generate_review_failure_bumps_revision_and_retains_attempt(tmp_path):
    async def scenario():
        director = FakeDirector()
        director.review_error = RuntimeError("review offline")
        service, _, _, _ = make_generation_service(tmp_path, director=director)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        planned = await service.plan_shot(project.id, "shot_1")
        add_front_reference(service, project.id)

        with pytest.raises(RuntimeError, match="review offline"):
            await service.generate(project.id, "shot_1")

        saved = service.get_project(project.id)
        assert saved.revision == planned.revision + 1
        assert saved.active_job is None
        assert saved.last_job is None
        assert saved.shots[0].status == "failed"
        assert len(saved.shots[0].attempts) == 1
        attempt = saved.shots[0].attempts[0]
        assert attempt.technical_pass is True
        assert attempt.technical["passed"] is True
        assert "review offline" in attempt.error


def test_direct_generate_redacts_absolute_paths_in_attempt_error(tmp_path):
    async def scenario():
        director = FakeDirector()
        executable = "/opt/tools/ffprobe"
        temporary = "/var/tmp/realizer-review-abc.mp4"
        director.review_error = RuntimeError(
            f"review failed at {executable} for {temporary}"
        )
        service, _, _, _ = make_generation_service(tmp_path, director=director)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        await service.plan_shot(project.id, "shot_1")
        add_front_reference(service, project.id)

        with pytest.raises(RuntimeError, match="review failed"):
            await service.generate(project.id, "shot_1")

        attempt = service.get_project(project.id).shots[0].attempts[0]
        assert attempt.error is not None
        assert executable not in attempt.error
        assert temporary not in attempt.error
        assert "<path>" in attempt.error

    asyncio.run(scenario())


async def make_mix_ready_project(tmp_path: Path):
    service, store, director, _ = make_generation_service(tmp_path)
    director.plan = ScriptPlan(
        title="Mix film",
        scenes=[
            PlanScene(
                heading="ROOM - NIGHT",
                shots=[
                    PlanShot(
                        id="shot_1",
                        beat="Wang reads",
                        duration=6,
                        continuity="hard_cut",
                        prompt_brief="mix this shot",
                    )
                ],
            )
        ],
    )
    project = service.create_project("Mix film", "Screenplay")
    await service.plan_scene(project.id)
    planned = await service.plan_shot(project.id, "shot_1")
    accept_shot(planned, "shot_1")
    attempt = planned.shots[0].attempts[0]
    attempt.review = {"accepted": True, "score": 91}
    write_attempt_media(store, planned, attempt)
    store.save(planned)

    mix_calls = []

    def fake_mix(film, picks, out):
        mix_calls.append(
            {
                "title": film.title,
                "prompt": film.shots[0].prompt,
                "duration": film.shots[0].duration,
                "clips": [pick.clip_path for pick in picks],
            }
        )
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(f"mixed master {len(mix_calls)}".encode())
        return {"fps": 24, "frames": 144, "cuts": [], "tracks": []}

    service.mixer = fake_mix
    return service, store, planned, mix_calls


@pytest.mark.parametrize(
    "problem",
    [
        "no_shots",
        "missing",
        "missing_plan",
        "unaccepted",
        "stale",
        "flagged_stale",
        "plan_stale",
    ],
)
def test_mix_refuses_unready_shots_without_changing_project(tmp_path, problem):
    async def scenario():
        service, store, planned, mix_calls = await make_mix_ready_project(tmp_path)
        if problem == "no_shots":
            planned.shots = []
        else:
            shot = planned.shots[0]
            if problem == "missing":
                shot.selected_attempt = None
            elif problem == "missing_plan":
                shot.plan = None
            elif problem == "unaccepted":
                shot.attempts[0].accepted = False
            elif problem == "stale":
                shot.attempts[0].state_revision = shot.state_revision - 1
            elif problem == "flagged_stale":
                shot.stale = True
            elif problem == "plan_stale":
                shot.plan_stale = True
        store.save(planned)
        before = store.load(planned.id).model_dump()

        with pytest.raises(ProjectConflict, match="mix|accepted|current|stale|plan"):
            await service.mix(planned.id)
        assert store.load(planned.id).model_dump() == before

        with pytest.raises(ProjectConflict, match="mix|accepted|current|stale|plan"):
            service.start_mix(planned.id)
        assert store.load(planned.id).model_dump() == before
        assert mix_calls == []

    asyncio.run(scenario())


def test_mix_checks_every_shot_before_starting(tmp_path):
    async def scenario():
        service, store, planned, mix_calls = await make_mix_ready_project(tmp_path)
        second = planned.shots[0].model_copy(deep=True)
        second.id = "shot_2"
        second.selected_attempt = None
        planned.shots.append(second)
        store.save(planned)
        before = store.load(planned.id).model_dump()

        with pytest.raises(ProjectConflict, match="shot_2.*accepted"):
            await service.mix(planned.id)

        assert store.load(planned.id).model_dump() == before
        assert mix_calls == []

    asyncio.run(scenario())


def test_start_mix_writes_complete_master_report_and_task_center_entry(tmp_path):
    async def scenario():
        service, store, planned, mix_calls = await make_mix_ready_project(tmp_path)

        started = service.start_mix(planned.id)
        finished = await service.wait_for_job(planned.id, timeout=1)

        assert started.kind == "mix"
        assert started.shot_id is None
        assert finished.status == "succeeded"
        assert finished.error is None
        result = store.load(planned.id)
        assert result.active_job is None
        assert result.last_job == finished
        assert result.status == "complete"
        assert result.revision == planned.revision + 1
        assert result.master is not None
        assert result.master.clip == "master.mp4"
        assert result.master.contact_sheet == "master.jpg"
        assert result.master.technical["passed"] is True

        directory = store.project_dir(planned.id)
        assert (directory / "master.mp4").read_bytes() == b"mixed master 1"
        assert (directory / "master.jpg").read_bytes() == b"fake contact sheet"
        assert len(mix_calls) == 1
        assert mix_calls[0]["title"] == "Mix film"
        assert mix_calls[0]["prompt"] == "prompt: mix this shot"
        assert mix_calls[0]["duration"] == 6
        assert mix_calls[0]["clips"] == [
            str(directory / "shots" / "shot_1" / "attempt-01.mp4")
        ]

        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        assert report["status"] == "complete"
        assert report["review_method"] == "video_path"
        assert report["master"]["clip_path"] == "master.mp4"
        assert report["master"]["contact_sheet_path"] == "master.jpg"
        assert report["master"]["passed"] is True
        report_shot = report["shots"][0]
        project_shot = result.shots[0]
        project_attempt = project_shot.attempts[0]
        expected_attempt = {
            "attempt": 1,
            "seed": 123,
            "clip": "shots/shot_1/attempt-01.mp4",
            "contact_sheet": "shots/shot_1/attempt-01.jpg",
            "state_revision": project_shot.state_revision,
            "technical": {},
            "technical_pass": True,
            "review": {"accepted": True, "score": 91},
            "accepted": True,
            "error": None,
            "created_at": project_attempt.created_at,
        }
        assert report_shot["shot_id"] == project_shot.id
        assert report_shot["beat"] == project_shot.beat
        assert report_shot["plan"]["prompt"] == project_shot.plan.prompt
        assert report_shot["selected_attempt"] == 1
        assert report_shot["attempts"] == [expected_attempt]
        assert report_shot["selected"] == expected_attempt
        assert report_shot["accepted"] is True

        listing = taskboard.list_tasks(store.data_dir, tmp_path)
        assert listing["errors"] == []
        assert [task["id"] for task in listing["tasks"]] == [planned.id]
        task = listing["tasks"][0]
        assert task["status"] == "complete"
        assert task["shot_count"] == 1
        assert task["accepted_count"] == 1
        assert task["master_url"] == (
            f"/api/film-tasks/{planned.id}/media/master.mp4"
        )

    asyncio.run(scenario())


def test_completed_edit_archives_snapshot_and_direct_remix_reuses_project_id(tmp_path):
    async def scenario():
        service, store, planned, mix_calls = await make_mix_ready_project(tmp_path)
        directory = store.project_dir(planned.id)
        first = await service.mix(planned.id)
        old_project_json = (directory / "project.json").read_bytes()
        assert taskboard.list_tasks(store.data_dir, tmp_path)["tasks"][0]["id"] == first.id

        changed = service.apply_changes(
            planned.id, ProjectChanges(title="New cut"), first.revision
        )

        assert changed.id == first.id
        assert changed.status == "scene_ready"
        assert changed.master is None
        assert not (directory / "report.json").exists()
        assert not (directory / "master.mp4").exists()
        assert not (directory / "master.jpg").exists()
        assert taskboard.list_tasks(store.data_dir, tmp_path)["tasks"] == []
        archives = list((directory / "archive").iterdir())
        assert len(archives) == 1
        archived = archives[0]
        assert (archived / "project.json").read_bytes() == old_project_json
        assert (archived / "master.mp4").read_bytes() == b"mixed master 1"
        assert (archived / "master.jpg").read_bytes() == b"fake contact sheet"
        old_report = json.loads((archived / "report.json").read_text(encoding="utf-8"))
        assert old_report["title"] == "Mix film"
        assert old_report["status"] == "complete"

        second = await service.mix(planned.id)

        assert second.id == first.id
        assert second.title == "New cut"
        assert second.status == "complete"
        assert second.master is not None
        assert (directory / "master.mp4").read_bytes() == b"mixed master 2"
        assert (directory / "master.jpg").is_file()
        new_report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        assert new_report["title"] == "New cut"
        assert new_report["status"] == "complete"
        listing = taskboard.list_tasks(store.data_dir, tmp_path)
        assert listing["errors"] == []
        assert [task["id"] for task in listing["tasks"]] == [planned.id]
        assert len(mix_calls) == 2
        assert len(list((directory / "archive").iterdir())) == 1

    asyncio.run(scenario())


def test_generate_after_completion_archives_and_withdraws_active_master(tmp_path):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        completed = await service.mix(planned.id)
        directory = store.project_dir(planned.id)
        old_project_json = (directory / "project.json").read_bytes()
        old_report = (directory / "report.json").read_bytes()

        result = await service.generate(planned.id, "shot_1", seed=4242)

        assert result.status == "scene_ready"
        assert result.master is None
        assert result.shots[0].status == "reviewed"
        assert len(result.shots[0].attempts) == 2
        assert not (directory / "report.json").exists()
        assert not (directory / "master.mp4").exists()
        assert not (directory / "master.jpg").exists()
        assert taskboard.list_tasks(store.data_dir, tmp_path)["tasks"] == []
        archives = list((directory / "archive").iterdir())
        assert len(archives) == 1
        archived = archives[0]
        assert (archived / "project.json").read_bytes() == old_project_json
        assert (archived / "report.json").read_bytes() == old_report
        assert (archived / "master.mp4").read_bytes() == b"mixed master 1"
        assert (archived / "master.jpg").read_bytes() == b"fake contact sheet"
        archived_project = json.loads((archived / "project.json").read_text())
        assert archived_project["status"] == "complete"
        assert len(archived_project["shots"][0]["attempts"]) == 1
        assert not (archived / "shots" / "shot_1" / "attempt-02.mp4").exists()
        assert store.load(completed.id).model_dump() == result.model_dump()

    asyncio.run(scenario())


def test_accept_after_completion_archives_and_withdraws_active_master(
    tmp_path, fake_last_frame
):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        replacement = make_attempt(planned, "shot_1", 2)
        planned.shots[0].attempts.append(replacement)
        write_attempt_media(store, planned, replacement)
        store.save(planned)
        completed = await service.mix(planned.id)
        directory = store.project_dir(planned.id)
        old_project_json = (directory / "project.json").read_bytes()
        old_report = (directory / "report.json").read_bytes()

        result = await service.accept(planned.id, "shot_1", attempt=2)

        assert result.status == "scene_ready"
        assert result.master is None
        assert result.shots[0].selected_attempt == 2
        assert result.shots[0].status == "accepted"
        assert result.shots[0].attempts[0].accepted is False
        assert result.shots[0].attempts[1].accepted is True
        assert not (directory / "report.json").exists()
        assert not (directory / "master.mp4").exists()
        assert not (directory / "master.jpg").exists()
        assert taskboard.list_tasks(store.data_dir, tmp_path)["tasks"] == []
        archives = list((directory / "archive").iterdir())
        assert len(archives) == 1
        archived = archives[0]
        assert (archived / "project.json").read_bytes() == old_project_json
        assert (archived / "report.json").read_bytes() == old_report
        assert (archived / "master.mp4").read_bytes() == b"mixed master 1"
        assert (archived / "master.jpg").read_bytes() == b"fake contact sheet"
        archived_project = json.loads((archived / "project.json").read_text())
        assert archived_project["status"] == "complete"
        assert archived_project["shots"][0]["selected_attempt"] == 1
        assert store.load(completed.id).model_dump() == result.model_dump()

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "entry", ["edit", "plan_scene", "plan_shot", "generate", "accept"]
)
def test_completed_archive_save_failure_keeps_old_snapshot_active(
    tmp_path, monkeypatch, fake_last_frame, entry
):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        if entry == "accept":
            replacement = make_attempt(planned, "shot_1", 2)
            planned.shots[0].attempts.append(replacement)
            write_attempt_media(store, planned, replacement)
            store.save(planned)
        completed = await service.mix(planned.id)
        directory = store.project_dir(planned.id)
        old_master = (directory / "master.mp4").read_bytes()
        old_sheet = (directory / "master.jpg").read_bytes()
        old_report = (directory / "report.json").read_bytes()
        original_save = store.save
        failed = False

        def fail_first_noncomplete_save(saved):
            nonlocal failed
            if saved.status != "complete" and not failed:
                failed = True
                raise OSError(f"save failed after {entry} archive")
            original_save(saved)

        monkeypatch.setattr(store, "save", fail_first_noncomplete_save)
        with pytest.raises(OSError, match="save failed after"):
            if entry == "edit":
                service.apply_changes(
                    planned.id, ProjectChanges(title="Changed"), completed.revision
                )
            elif entry == "plan_scene":
                await service.plan_scene(planned.id, replace=True)
            elif entry == "plan_shot":
                await service.plan_shot(planned.id, "shot_1")
            elif entry == "generate":
                await service.generate(planned.id, "shot_1")
            else:
                await service.accept(planned.id, "shot_1", attempt=2)

        assert failed is True
        assert store.load(planned.id).status == "complete"
        assert (directory / "master.mp4").read_bytes() == old_master
        assert (directory / "master.jpg").read_bytes() == old_sheet
        assert (directory / "report.json").read_bytes() == old_report
        assert [task["id"] for task in taskboard.list_tasks(store.data_dir, tmp_path)["tasks"]] == [
            planned.id
        ]

    asyncio.run(scenario())


def test_mix_terminal_save_failure_withdraws_task_center_report(tmp_path, monkeypatch):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        original_save = store.save

        def fail_terminal_mix_save(saved: Project):
            if (
                saved.active_job is None
                and saved.last_job is not None
                and saved.last_job.kind == "mix"
                and saved.last_job.status == "succeeded"
            ):
                raise OSError("simulated mix finalization failure")
            original_save(saved)

        monkeypatch.setattr(store, "save", fail_terminal_mix_save)
        service.start_mix(planned.id)
        finished = await service.wait_for_job(planned.id, timeout=1)

        assert finished.status == "failed"
        assert finished.error == "simulated mix finalization failure"
        saved = store.load(planned.id)
        assert saved.active_job is None
        assert saved.last_job == finished
        assert saved.status == "scene_ready"
        assert saved.master is None
        directory = store.project_dir(planned.id)
        assert not (directory / "report.json").exists()
        assert taskboard.list_tasks(store.data_dir, tmp_path)["tasks"] == []

    asyncio.run(scenario())


def test_direct_mix_save_failure_withdraws_task_center_report(tmp_path, monkeypatch):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        original_save = store.save

        def fail_completed_mix_save(saved: Project):
            if saved.status == "complete" and saved.master is not None:
                raise OSError("simulated direct mix save failure")
            original_save(saved)

        monkeypatch.setattr(store, "save", fail_completed_mix_save)
        with pytest.raises(OSError, match="simulated direct mix save failure"):
            await service.mix(planned.id)

        saved = store.load(planned.id)
        assert saved.status == "scene_ready"
        assert saved.master is None
        directory = store.project_dir(planned.id)
        assert not (directory / "report.json").exists()
        assert taskboard.list_tasks(store.data_dir, tmp_path)["tasks"] == []

    asyncio.run(scenario())


def test_failed_direct_remix_preserves_prior_task_center_report(tmp_path, monkeypatch):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        completed = await service.mix(planned.id)
        directory = store.project_dir(planned.id)
        prior_report = (directory / "report.json").read_bytes()
        original_save = store.save

        def fail_remix_save(saved: Project):
            if saved.status == "complete" and saved.revision > completed.revision:
                raise OSError("simulated re-mix save failure")
            original_save(saved)

        monkeypatch.setattr(store, "save", fail_remix_save)
        with pytest.raises(OSError, match="simulated re-mix save failure"):
            await service.mix(planned.id)

        assert store.load(planned.id).model_dump() == completed.model_dump()
        assert (directory / "report.json").read_bytes() == prior_report
        listing = taskboard.list_tasks(store.data_dir, tmp_path)
        assert listing["errors"] == []
        assert [task["id"] for task in listing["tasks"]] == [planned.id]

    asyncio.run(scenario())


def test_failed_queued_remix_preserves_prior_task_center_report(tmp_path, monkeypatch):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        first = service.start_mix(planned.id)
        first_finished = await service.wait_for_job(planned.id, timeout=1)
        assert first_finished.status == "succeeded"
        completed = store.load(planned.id)
        directory = store.project_dir(planned.id)
        prior_report = (directory / "report.json").read_bytes()
        original_save = store.save

        def fail_second_terminal_save(saved: Project):
            if (
                saved.active_job is None
                and saved.last_job is not None
                and saved.last_job.kind == "mix"
                and saved.last_job.status == "succeeded"
                and saved.last_job.id != first.id
            ):
                raise OSError("simulated queued re-mix save failure")
            original_save(saved)

        monkeypatch.setattr(store, "save", fail_second_terminal_save)
        second = service.start_mix(planned.id)
        finished = await service.wait_for_job(planned.id, timeout=1)

        assert second.id != first.id
        assert finished.status == "failed"
        assert finished.error == "simulated queued re-mix save failure"
        saved = store.load(planned.id)
        assert saved.status == "complete"
        assert saved.master == completed.master
        assert (directory / "report.json").read_bytes() == prior_report
        listing = taskboard.list_tasks(store.data_dir, tmp_path)
        assert listing["errors"] == []
        assert [task["id"] for task in listing["tasks"]] == [planned.id]

    asyncio.run(scenario())


@pytest.mark.parametrize("failure", ["mixer", "report"])
def test_failed_remix_preserves_old_master_report_bytes_and_archives(
    tmp_path, monkeypatch, failure
):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        completed = await service.mix(planned.id)
        directory = store.project_dir(planned.id)
        old_master = (directory / "master.mp4").read_bytes()
        old_sheet = (directory / "master.jpg").read_bytes()
        old_report = (directory / "report.json").read_bytes()

        if failure == "mixer":
            def destructive_mix(film, picks, out):
                Path(out).write_bytes(b"partial replacement master")
                raise RuntimeError("mixer failed after partial output")

            service.mixer = destructive_mix
        else:
            def fail_report(project):
                raise OSError("report publication failed")

            monkeypatch.setattr(store, "write_report", fail_report)

        with pytest.raises((RuntimeError, OSError), match="mixer failed|report publication"):
            await service.mix(planned.id)

        assert store.load(planned.id).model_dump() == completed.model_dump()
        assert (directory / "master.mp4").read_bytes() == old_master
        assert (directory / "master.jpg").read_bytes() == old_sheet
        assert (directory / "report.json").read_bytes() == old_report
        archives = list((directory / "archive").iterdir())
        assert len(archives) == 1
        assert (archives[0] / "master.mp4").read_bytes() == old_master
        assert (archives[0] / "report.json").read_bytes() == old_report

    asyncio.run(scenario())


@pytest.mark.parametrize("queued", [False, True])
def test_report_publication_failure_never_exposes_mix_success(
    tmp_path, monkeypatch, queued
):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        directory = store.project_dir(planned.id)

        def fail_report(project):
            raise OSError("durable report write failed")

        monkeypatch.setattr(store, "write_report", fail_report)
        if queued:
            service.start_mix(planned.id)
            finished = await service.wait_for_job(planned.id, timeout=1)
            assert finished.status == "failed"
            assert "durable report write failed" in finished.error
        else:
            with pytest.raises(OSError, match="durable report write failed"):
                await service.mix(planned.id)

        saved = store.load(planned.id)
        assert saved.status == "scene_ready"
        assert saved.master is None
        assert saved.last_job is None or saved.last_job.status == "failed"
        assert not (directory / "report.json").exists()
        assert taskboard.list_tasks(store.data_dir, tmp_path)["tasks"] == []

    asyncio.run(scenario())


@pytest.mark.parametrize("problem", ["missing", "mismatched"])
def test_terminal_mix_report_is_recovered_on_restart(tmp_path, problem):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        completed = await service.mix(planned.id)
        directory = store.project_dir(planned.id)
        if problem == "missing":
            (directory / "report.json").unlink()
        else:
            (directory / "report.json").write_text(
                json.dumps({"status": "complete", "project_revision": -1}),
                encoding="utf-8",
            )

        restarted, _, _, _ = make_generation_service(tmp_path)

        recovered = restarted.get_project(planned.id)
        report = json.loads((directory / "report.json").read_text(encoding="utf-8"))
        assert recovered.status == "complete"
        assert recovered.last_job is None or recovered.last_job.status != "failed"
        assert report["project_revision"] == completed.revision
        assert report["master"]["clip_path"] == "master.mp4"
        assert report["status"] == "complete"

    asyncio.run(scenario())


@pytest.mark.parametrize("field", ["archive", "stage"])
def test_mix_recovery_rejects_dot_aliases_before_any_filesystem_action(
    tmp_path, field
):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        completed = await service.mix(planned.id)
        directory = store.project_dir(planned.id)
        journal = directory / f".mix-malicious-{field}.json"
        payload = {
            "archive": ".." if field == "archive" else None,
            "stage": ".." if field == "stage" else None,
            "revision": completed.revision,
            "master_created_at": completed.master.created_at,
        }
        journal.write_text(json.dumps(payload), encoding="utf-8")
        old_project = (directory / "project.json").read_bytes()

        restarted, _, _, _ = make_generation_service(tmp_path)

        assert (directory / "project.json").read_bytes() == old_project
        assert journal.is_file()
        assert restarted.get_project(planned.id).revision == completed.revision

    asyncio.run(scenario())


def test_interrupted_mix_recovery_withdraws_noncomplete_report(tmp_path):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        planned.active_job = ProjectJob(
            id="interrupted-mix", kind="mix", status="running"
        )
        store.save(planned)
        directory = store.project_dir(planned.id)
        (directory / "master.mp4").write_bytes(b"interrupted master")
        (directory / "master.jpg").write_bytes(b"interrupted image")
        published = planned.model_copy(deep=True)
        published.status = "complete"
        published.master = ProjectMaster(
            clip="master.mp4", contact_sheet="master.jpg", technical={"passed": True}
        )
        store.write_report(published)
        assert len(taskboard.list_tasks(store.data_dir, tmp_path)["tasks"]) == 1

        restarted, _, _, _ = make_generation_service(tmp_path)

        saved = restarted.get_project(planned.id)
        assert saved.active_job is None
        assert saved.last_job.id == "interrupted-mix"
        assert saved.last_job.status == "failed"
        assert saved.last_job.error == "interrupted by server restart"
        assert saved.status == "scene_ready"
        assert not (directory / "report.json").exists()
        assert taskboard.list_tasks(store.data_dir, tmp_path)["tasks"] == []

    asyncio.run(scenario())


def test_interrupted_remix_recovery_preserves_complete_report(tmp_path):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        await service.mix(planned.id)
        completed = store.load(planned.id)
        completed.active_job = ProjectJob(
            id="interrupted-remix", kind="mix", status="running"
        )
        store.save(completed)
        directory = store.project_dir(planned.id)
        prior_report = (directory / "report.json").read_bytes()

        restarted, _, _, _ = make_generation_service(tmp_path)

        saved = restarted.get_project(planned.id)
        assert saved.active_job is None
        assert saved.last_job.id == "interrupted-remix"
        assert saved.last_job.status == "failed"
        assert saved.status == "complete"
        recovered_report = json.loads((directory / "report.json").read_text())
        previous_report = json.loads(prior_report)
        assert recovered_report["project_revision"] == saved.revision
        assert recovered_report["master"] == previous_report["master"]
        assert recovered_report["shots"] == previous_report["shots"]
        listing = taskboard.list_tasks(store.data_dir, tmp_path)
        assert listing["errors"] == []
        assert [task["id"] for task in listing["tasks"]] == [planned.id]

    asyncio.run(scenario())


def test_generate_cancellation_removes_partial_download_and_marks_failed(tmp_path):
    class CancelledDownloadH3(FakeH3):
        async def download(self, url, dest):
            path = Path(dest)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"partial cancelled download")
            raise asyncio.CancelledError()

    async def scenario():
        h3 = CancelledDownloadH3()
        service, store, _, _ = make_generation_service(tmp_path, h3=h3)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        await service.plan_shot(project.id, "shot_1")
        add_front_reference(service, project.id)

        with pytest.raises(asyncio.CancelledError):
            await service.generate(project.id, "shot_1")

        saved = store.load(project.id)
        directory = store.project_dir(project.id)
        assert saved.shots[0].status == "failed"
        assert saved.shots[0].attempts == []
        assert not (directory / "shots" / "shot_1" / "attempt-01.mp4").exists()
        assert not (directory / "shots" / "shot_1" / "attempt-01.jpg").exists()

    asyncio.run(scenario())


def test_queued_mix_cancellation_cleans_staging_and_records_failed_job(tmp_path):
    async def scenario():
        service, store, planned, _ = await make_mix_ready_project(tmp_path)
        started = threading.Event()
        release = threading.Event()

        def blocking_mix(film, picks, out):
            started.set()
            release.wait(timeout=2)
            Path(out).write_bytes(b"late mixer output")

        service.mixer = blocking_mix
        service.start_mix(planned.id)
        assert await asyncio.to_thread(started.wait, 1)
        task = service._tasks[planned.id]
        task.cancel()
        release.set()
        with pytest.raises(asyncio.CancelledError):
            await task

        saved = store.load(planned.id)
        assert saved.active_job is None
        assert saved.last_job.status == "failed"
        assert "cancel" in saved.last_job.error.lower()
        staging = store.project_dir(planned.id) / ".staging"
        assert not staging.exists() or list(staging.iterdir()) == []

    asyncio.run(scenario())


def test_chat_returns_preview_without_applying_and_uses_sanitized_snapshot(tmp_path):
    async def scenario():
        service, store, director = make_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        planned = await service.plan_shot(project.id, "shot_1")
        attempt = make_attempt(planned, "shot_1", 1)
        attempt.accepted = True
        planned.shots[0].attempts = [attempt]
        planned.shots[0].selected_attempt = 1
        planned.shots[0].status = "accepted"
        store.save(planned)
        before = store.load(project.id).model_dump()
        director.edit_result = {
            "reply": "Prepared a new title and design.",
            "changes": {
                "title": "Agent title",
                "shots": {"shot_1": {"shot_design": "wide shot"}},
            },
        }

        result = await service.chat(project.id, "Rename it and widen the first shot")

        assert set(result) == {"reply", "changes", "diff", "base_revision"}
        assert result == {
            "reply": "Prepared a new title and design.",
            "changes": {
                "title": "Agent title",
                "shots": {"shot_1": {"shot_design": "wide shot"}},
            },
            "diff": [
                {"path": "title", "before": "Film", "after": "Agent title"},
                {
                    "path": "shots.shot_1.shot_design",
                    "before": "close-up",
                    "after": "wide shot",
                },
            ],
            "base_revision": before["revision"],
        }
        snapshot, message, history = director.edit_calls[0]
        assert message == "Rename it and widen the first shot"
        assert history == []
        assert set(snapshot) == {"id", "title", "revision", "path"}
        assert snapshot["id"] == project.id
        assert snapshot["title"] == "Film"
        assert snapshot["path"].endswith("/project.json")
        assert snapshot["revision"] == before["revision"]

        saved = store.load(project.id)
        assert saved.revision == before["revision"]
        assert saved.title == "Film"
        assert saved.shots[0].shot_design == "close-up"
        assert saved.shots[0].attempts[0].clip == "shots/shot_1/attempt-01.mp4"
        assert saved.shots[0].selected_attempt == 1
        assert saved.status == before["status"]
        assert saved.model_dump(exclude={"chat", "updated_at"}) == {
            key: value
            for key, value in before.items()
            if key not in {"chat", "updated_at"}
        }
        assert [(item.role, item.content) for item in saved.chat] == [
            ("user", "Rename it and widen the first shot"),
            ("assistant", "Prepared a new title and design."),
        ]
        assert saved.updated_at >= before["updated_at"]

    asyncio.run(scenario())


def test_chat_passes_stored_history_and_returns_empty_diff_for_questions(tmp_path):
    async def scenario():
        service, store, director = make_service(tmp_path)
        project = service.create_project("Film", "Screenplay")

        first = await service.chat(project.id, "What is the title?")
        director.edit_result = {"reply": "It is Film.", "changes": {}}
        second = await service.chat(project.id, "Which title did I create?")

        assert first["diff"] == []
        assert second == {
            "reply": "It is Film.",
            "changes": {},
            "diff": [],
            "base_revision": 0,
        }
        history = director.edit_calls[1][2]
        assert [(item["role"], item["content"]) for item in history] == [
            ("user", "What is the title?"),
            ("assistant", "No changes needed."),
        ]
        assert all(isinstance(item["at"], float) for item in history)
        saved = store.load(project.id)
        assert saved.revision == 0
        assert len(saved.chat) == 4

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "changes",
    [
        {"shots": {"shot_1": {"status": "accepted", "attempts": []}}},
        {"shots": {"shot_1": {"characters": ["unknown_character"]}}},
    ],
)
def test_chat_and_manual_changes_share_validation_without_mutation(tmp_path, changes):
    async def scenario():
        service, store, director = make_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        before = store.load(project.id).model_dump()
        director.edit_result = {"reply": "Invalid proposal", "changes": changes}

        with pytest.raises(ProjectValidationError):
            await service.chat(project.id, "Make this invalid edit")
        assert store.load(project.id).model_dump() == before

        with pytest.raises(ProjectValidationError):
            service.apply_changes(project.id, changes, before["revision"])
        assert store.load(project.id).model_dump() == before

    asyncio.run(scenario())


@pytest.mark.parametrize(
    "agent_result",
    [
        None,
        {"reply": "Missing changes"},
        {"reply": 42, "changes": {}},
        {"reply": "Extra state", "changes": {}, "status": "accepted"},
    ],
)
def test_chat_rejects_malformed_director_results_without_mutation(
    tmp_path, agent_result
):
    async def scenario():
        service, store, director = make_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        before = store.load(project.id).model_dump()
        director.edit_result = agent_result

        with pytest.raises(ProjectValidationError, match="edit_project"):
            await service.chat(project.id, "Hello")

        assert store.load(project.id).model_dump() == before

    asyncio.run(scenario())


def test_chat_rejects_active_job_without_calling_director(tmp_path):
    async def scenario():
        service, store, director = make_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        project.active_job = ProjectJob(
            id="active-chat-test", kind="plan_scene", status="running"
        )
        store.save(project)
        before = store.load(project.id).model_dump()

        with pytest.raises(ProjectConflict, match="active job"):
            await service.chat(project.id, "Edit while busy")

        assert director.edit_calls == []
        assert store.load(project.id).model_dump() == before

    asyncio.run(scenario())


def test_chat_whole_project_edit_project_integration_validates_all_operations(tmp_path):
    class EditRuntime:
        name = "edit-runtime"

        def __init__(self, response):
            self.response = response
            self.prompts = []

        def install(self, skill_names):
            self.skill_names = list(skill_names)

        async def run(self, prompt, *, files=(), timeout=300.0):
            assert files == ()
            self.prompts.append(prompt)
            return self.response

    async def scenario():
        service, store, _ = make_service(tmp_path)
        project = service.create_project("Film", "Original screenplay")
        planned = await service.plan_scene(project.id)
        before = store.load(project.id).model_dump()
        changes = {
            "title": "Revised film",
            "script": "Revised screenplay",
            "scene_plan": {
                "characters": [
                    {
                        "id": "wang",
                        "name": "Wang",
                        "gender": "female",
                        "age": "30",
                        "appearance": "short hair and a red coat",
                        "costume": "red coat",
                        "notes": "determined",
                    },
                    {
                        "id": "li",
                        "name": "Li",
                        "gender": "male",
                        "age": "32",
                        "appearance": "dark jacket",
                        "costume": "dark jacket",
                        "notes": "new arrival",
                    },
                ],
                "scenes": [
                    {
                        "heading": "ROOM - DAWN",
                        "location": "Room",
                        "time_of_day": "dawn",
                        "weather": "clear",
                        "style": "naturalistic",
                        "objects": ["desk", "phone"],
                    }
                ],
            },
            "shots": {"shot_2": {"characters": ["wang", "li"]}},
            "add_shots": [
                {
                    "id": "shot_4",
                    "scene_index": 0,
                    "beat": "Li enters",
                    "characters": ["li"],
                    "duration": 5,
                    "dialogue": [],
                    "screen_text": [],
                    "shot_design": "wide entrance shot",
                    "prompt_brief": "Li enters the room",
                    "continuity": "hard_cut",
                    "from_shot": None,
                    "allow_static": False,
                    "plan": {
                        "prompt": "Li enters through the door",
                        "mode": "t2v",
                        "duration": 5,
                        "ratio": "16:9",
                        "resolution": "768P",
                        "hard_cut": True,
                        "rationale": "introduce Li",
                    },
                    "storyboard_prompt": "Wide shot as Li enters",
                }
            ],
            "remove_shots": ["shot_3"],
            "shot_order": ["shot_4", "shot_1", "shot_2"],
        }
        runtime = EditRuntime(
            json.dumps({"reply": "Whole-project proposal", "changes": changes})
        )
        service.director = AgentDirector(
            service.settings,
            runtime=EditRuntime(""),
            editor_runtime=runtime,
        )

        result = await service.chat(project.id, "Revise the cast, scene and shot list")

        assert result["reply"] == "Whole-project proposal"
        assert result["changes"] == changes
        assert result["base_revision"] == planned.revision
        paths = {entry["path"] for entry in result["diff"]}
        assert {
            "title",
            "script",
            "scene_plan.characters",
            "scene_plan.scenes",
            "shots.shot_2.characters",
            "shots.shot_3",
            "shots.shot_4",
            "shot_order",
        } <= paths
        order = next(entry for entry in result["diff"] if entry["path"] == "shot_order")
        assert order == {
            "path": "shot_order",
            "before": ["shot_1", "shot_2", "shot_3"],
            "after": ["shot_4", "shot_1", "shot_2"],
        }
        payload = json.loads(runtime.prompts[0])
        assert payload["task"] == "edit_project"
        assert payload["history"] == []

        saved = store.load(project.id)
        assert saved.revision == planned.revision
        assert saved.title == "Film"
        assert saved.script == "Original screenplay"
        assert [shot.id for shot in saved.shots] == ["shot_1", "shot_2", "shot_3"]
        assert saved.model_dump(exclude={"chat", "updated_at"}) == {
            key: value
            for key, value in before.items()
            if key not in {"chat", "updated_at"}
        }
        assert len(saved.chat) == 2

    asyncio.run(scenario())


def test_chat_sends_only_twenty_most_recent_messages(tmp_path):
    async def scenario():
        service, store, director = make_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        for index in range(12):
            await service.chat(project.id, f"question {index}")

        await service.chat(project.id, "current question")

        history = director.edit_calls[-1][2]
        assert len(history) == 20
        assert [(item["role"], item["content"]) for item in history[:2]] == [
            ("user", "question 2"),
            ("assistant", "No changes needed."),
        ]
        assert history[-2]["content"] == "question 11"
        assert history[-1]["role"] == "assistant"
        contents = {item["content"] for item in history}
        assert "question 0" not in contents
        assert "question 1" not in contents
        assert "current question" not in contents
        assert len(store.load(project.id).chat) == 26
        assert store.load(project.id).revision == 0

    asyncio.run(scenario())


def test_studio_generate_uses_performance_in_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    async def scenario():
        service, _, director, _ = make_generation_service(tmp_path)
        service.performance = True
        model = tmp_path / "face.task"
        model.write_text("model", encoding="utf-8")
        service.performance_model = model
        seen = []

        def fake_analyze(video, face_model):
            seen.append((Path(video), Path(face_model)))
            return {
                "status": "ok",
                "samples": [],
                "motion": {},
                "lip_timing": {"status": "no_dialogue"},
            }

        monkeypatch.setattr(
            project_service_module, "analyze_performance", fake_analyze
        )
        project = service.create_project("Film", "Screenplay")
        await service.plan_scene(project.id)
        await service.plan_shot(project.id, "shot_1")
        add_front_reference(service, project.id)
        result = await service.generate(project.id, "shot_1")
        attempt = result.shots[0].attempts[0]
        assert attempt.performance["status"] == "ok"
        assert len(seen) == 1
        assert director.review_calls[-1]["shot_context"]["performance"]["status"] == "ok"

    asyncio.run(scenario())


def test_scene_reference_shot_routes_characterless_hard_cut_to_ref2va(tmp_path):
    async def scenario():
        service, store, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        planned = await service.plan_scene(project.id)
        accept_shot(planned, "shot_1")
        write_attempt_media(store, planned, planned.shots[0].attempts[0])
        source_frame = write_selected_frame(store, planned, "shot_1")
        service.store.save(planned)

        current = service.get_project(project.id)
        service.apply_changes(
            project.id,
            {
                "shots": {
                    "shot_2": {
                        "characters": [],
                        "continuity": "hard_cut",
                        "from_shot": None,
                        "scene_reference_shots": ["shot_1"],
                    }
                }
            },
            current.revision,
        )
        await service.plan_shot(project.id, "shot_2")
        current = service.get_project(project.id)
        shot = next(item for item in current.shots if item.id == "shot_2")
        shot.plan.mode = "r2v"
        service.store.save(current)
        result = await service.generate(project.id, "shot_2")

        plan = h3.plans[0]
        assert plan.mode == "r2v"
        assert plan.reference_images == [str(source_frame)]
        assert plan.prompt.endswith("Reference images: 1 = shot_1 (scene reference)")
        attempt = result.shots[1].attempts[0]
        assert attempt.generation_mode == "ref2va"
        assert attempt.reference_images == [
            str(source_frame.relative_to(store.project_dir(project.id)))
        ]

    asyncio.run(scenario())


class WorkflowDirector(FakeDirector):
    """Agent boundary with the reference/keyframe operations used by Studio."""

    def __init__(self):
        super().__init__()
        self.reference_calls = 0
        self.keyframe_calls: list[dict] = []
        self.image_review_calls: list[dict] = []
        self.rejected_image_kinds: set[str] = set()

    async def plan_references(self, plan):
        self.reference_calls += 1
        return ReferencePlan(
            characters=[
                CharacterReferencePlan(
                    character_id="wang",
                    views=[
                        ReferenceImageSpec(id="front", prompt="Wang front"),
                        ReferenceImageSpec(
                            id="side",
                            prompt="Wang side",
                            reference_ids=["character:wang:front"],
                        ),
                    ],
                )
            ],
            scenes=[
                SceneReferencePlan(
                    scene_index=0,
                    images=[ReferenceImageSpec(id="wide", prompt="Room wide")],
                )
            ],
        )

    async def review_image(self, **kwargs):
        self.image_review_calls.append(kwargs)
        accepted = kwargs["kind"] not in self.rejected_image_kinds
        return ImageReview(
            accepted=accepted,
            score=95 if accepted else 20,
            issues=[] if accepted else ["wrong likeness"],
            feedback=None if accepted else "try again",
        )

    async def plan_keyframes(
        self, *, shot, shot_context, references, first_frame_source
    ):
        self.keyframe_calls.append(
            {
                "shot_id": shot.id,
                "references": references,
                "first_frame_source": first_frame_source,
            }
        )
        return KeyframePlan(
            first_frame_prompt=f"{shot.id} first",
            last_frame_prompt=f"{shot.id} last",
            reference_image_ids=["character:wang:front"],
        )


class WorkflowSeedream:
    def __init__(self):
        self.calls: list[dict] = []
        self.closed = False

    async def generate(self, prompt, *, images=None, size=None):
        self.calls.append(
            {"prompt": prompt, "images": list(images or []), "size": size}
        )
        output = BytesIO()
        Image.new("RGB", (32, 32), "navy").save(output, format="PNG")
        return output.getvalue()

    async def aclose(self):
        self.closed = True


def make_workflow_service(tmp_path: Path):
    settings = Settings(
        h3_provider="mock",
        data_dir=str(tmp_path / "data"),
        image_model="doubao-seedream-5-5-261028",
        auto_generate_references=True,
    )
    store = ProjectStore(settings, repo_root=tmp_path)
    director = WorkflowDirector()
    seedream = WorkflowSeedream()
    h3 = FakeH3()
    service = ProjectService(
        settings,
        store=store,
        director=director,
        seedream_factory=lambda settings: seedream,
        h3_factory=lambda settings: h3,
        inspector=fake_inspect,
    )
    return service, store, director, seedream, h3


async def make_referenced_project(tmp_path: Path):
    service, store, director, seedream, h3 = make_workflow_service(tmp_path)
    project = service.create_project("Workflow film", "A screenplay")
    await service.plan_scene(project.id)
    job = await service.wait_for_job(project.id, timeout=5)
    assert job.kind == "references"
    assert job.status == "succeeded"
    return service, store, director, seedream, h3, project.id


def test_plan_scene_auto_references_stops_at_review_gate(tmp_path):
    async def scenario():
        service, _, director, _, h3, project_id = await make_referenced_project(
            tmp_path
        )
        saved = service.get_project(project_id)

        assert saved.workflow_status == "awaiting_user"
        assert saved.workflow_gate is not None
        assert saved.workflow_gate.stage == "references_reviewed"
        assert saved.workflow_gate.actions == ["retry", "edit", "continue"]
        assert saved.reference_plan is not None
        assert [asset.id for asset in saved.reference_assets] == [
            "character:wang:front",
            "character:wang:side",
            "scene:0:wide",
        ]
        assert director.reference_calls == 1
        assert director.keyframe_calls == []
        assert h3.plans == []
        assert saved.active_job is None
        assert saved.last_job.kind == "references"
        assert saved.last_job.status == "succeeded"
        assert all(shot.keyframes is None for shot in saved.shots)

    asyncio.run(scenario())


def test_scene_only_project_auto_runs_references_to_gate(tmp_path):
    async def scenario():
        service, _, director, _, _, = make_workflow_service(tmp_path)
        director.plan = ScriptPlan(
            title="Scene only",
            characters=[],
            scenes=[
                PlanScene(
                    heading="EMPTY ROOM - NIGHT",
                    shots=[
                        PlanShot(
                            id="shot_1",
                            beat="The empty room",
                            characters=[],
                            continuity="hard_cut",
                        )
                    ],
                )
            ],
        )

        async def scene_references(plan):
            return ReferencePlan(
                scenes=[
                    SceneReferencePlan(
                        scene_index=0,
                        images=[ReferenceImageSpec(id="wide", prompt="Empty room")],
                    )
                ]
            )

        director.plan_references = scene_references
        project = service.create_project("Scene only", "An empty room")
        service.start_plan_scene(project.id)
        planned = await service.wait_for_job(project.id, timeout=5)
        assert planned.kind in {"plan_scene", "references"}
        if service.get_project(project.id).active_job is not None:
            await service.wait_for_job(project.id, timeout=5)

        saved = service.get_project(project.id)
        assert saved.last_job.kind == "references"
        assert saved.last_job.status == "succeeded"
        assert saved.workflow_status == "awaiting_user"
        assert saved.workflow_gate.stage == "references_reviewed"
        assert [asset.id for asset in saved.reference_assets] == ["scene:0:wide"]

    asyncio.run(scenario())


def test_reference_gate_does_not_require_keyframe_planner(tmp_path):
    async def scenario():
        service, _, director, _, _ = make_workflow_service(tmp_path)
        director.plan_keyframes = None
        project = service.create_project("Workflow film", "A screenplay")

        await service.plan_scene(project.id)
        finished = await service.wait_for_job(project.id, timeout=5)

        assert finished.kind == "references"
        assert finished.status == "succeeded"
        saved = service.get_project(project.id)
        assert saved.workflow_status == "awaiting_user"
        assert saved.workflow_gate.stage == "references_reviewed"

    asyncio.run(scenario())


def test_keyframes_first_last_is_one_explicit_shot_gate(tmp_path):
    async def scenario():
        service, _, director, seedream, h3, project_id = (
            await make_referenced_project(tmp_path)
        )
        reference_calls = len(seedream.calls)

        started = service.start_keyframes(project_id, "shot_1", "first_last")
        finished = await service.wait_for_job(project_id, timeout=5)

        assert started.kind == "keyframes"
        assert started.shot_id == "shot_1"
        assert finished.status == "succeeded"
        saved = service.get_project(project_id)
        shot = saved.shots[0]
        assert shot.keyframes is not None
        assert shot.keyframes.mode == "first_last"
        assert shot.keyframes.first_frame is not None
        assert shot.keyframes.last_frame is not None
        assert shot.workflow_status == "keyframes_reviewed"
        assert saved.workflow_status == "awaiting_user"
        assert saved.workflow_gate.stage == "keyframes_reviewed"
        assert saved.workflow_gate.shot_id == "shot_1"
        assert [call["shot_id"] for call in director.keyframe_calls] == ["shot_1"]
        assert len(seedream.calls) == reference_calls + 2
        assert h3.plans == []
        assert saved.last_job.kind == "keyframes"

    asyncio.run(scenario())


def test_existing_scene_reference_is_reused_for_keyframes(tmp_path):
    async def scenario():
        service, store, director, seedream, _, project_id = (
            await make_referenced_project(tmp_path)
        )
        project = service.get_project(project_id)
        project.references.scenes["0"] = "references/imported-scene.png"
        project.reference_plan.scenes = [
            SceneReferencePlan(
                scene_index=0,
                images=[ReferenceImageSpec(id="wide", prompt="Room wide")],
            )
        ]
        scene_path = store.media_path(project.id, "references/imported-scene.png")
        scene_path.parent.mkdir(parents=True, exist_ok=True)
        scene_path.write_bytes(b"imported scene")
        store.save(project)

        plan_keyframes = director.plan_keyframes

        async def with_scene_reference(**kwargs):
            plan = await plan_keyframes(**kwargs)
            plan.reference_image_ids.append("scene:0:wide")
            return plan

        director.plan_keyframes = with_scene_reference
        calls = len(seedream.calls)

        service.start_keyframes(project_id, "shot_1", "first_only")
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        assert len(seedream.calls) == calls + 1
        assert scene_path in seedream.calls[-1]["images"]
        assert service.get_project(project_id).references.scenes["0"] == (
            "references/imported-scene.png"
        )

    asyncio.run(scenario())


def give_canonical_scene(service, store, director, project_id: str) -> str:
    project = service.get_project(project_id)
    relative = "references/old-scene.png"
    project.references.scenes["0"] = relative
    project.reference_plan.scenes = [
        SceneReferencePlan(
            scene_index=0,
            images=[ReferenceImageSpec(id="wide", prompt="Room wide")],
        )
    ]
    project.reference_assets.append(
        ReferenceAsset(
            id="scene:0:wide",
            kind="scene",
            owner="0",
            prompt="Room wide",
            path=relative,
            review=ImageReview(accepted=True, score=95),
            attempts=[{"attempt": 1, "image_path": relative}],
        )
    )
    old_path = store.media_path(project_id, relative)
    old_path.parent.mkdir(parents=True, exist_ok=True)
    old_path.write_bytes(b"old scene")
    store.save(project)

    plan_references = director.plan_references

    async def with_scene(script_plan):
        plan = await plan_references(script_plan)
        plan.scenes = [
            SceneReferencePlan(
                scene_index=0,
                images=[ReferenceImageSpec(id="wide", prompt="Room wide")],
            )
        ]
        return plan

    director.plan_references = with_scene
    return relative


def test_scene_reference_replacement_remains_authoritative(tmp_path):
    async def scenario():
        service, store, director, _, _, project_id = await make_referenced_project(
            tmp_path
        )
        old_relative = give_canonical_scene(service, store, director, project_id)
        image = BytesIO()
        Image.new("RGB", (32, 32), "green").save(image, format="PNG")
        replaced = service.save_reference(
            project_id,
            kind="scene",
            target="0",
            image_bytes=image.getvalue(),
        )
        new_relative = replaced.references.scenes["0"]
        assert new_relative != old_relative

        service.start_references(project_id)
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        saved = service.get_project(project_id)
        assert saved.references.scenes["0"] == new_relative
        asset = next(item for item in saved.reference_assets if item.id == "scene:0:wide")
        assert asset.path == new_relative

    asyncio.run(scenario())


def test_scene_reference_deletion_does_not_resurrect_old_asset(tmp_path):
    async def scenario():
        service, store, director, seedream, _, project_id = (
            await make_referenced_project(tmp_path)
        )
        old_relative = give_canonical_scene(service, store, director, project_id)
        service.delete_reference(project_id, kind="scene", target="0")
        assert "0" not in service.get_project(project_id).references.scenes
        calls = len(seedream.calls)

        service.start_references(project_id)
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        assert len(seedream.calls) == calls + 1
        assert seedream.calls[-1]["prompt"] == "Room wide"
        saved = service.get_project(project_id)
        assert saved.references.scenes["0"] != old_relative
        asset = next(item for item in saved.reference_assets if item.id == "scene:0:wide")
        assert asset.path == saved.references.scenes["0"]

    asyncio.run(scenario())


def test_continuous_first_only_reuses_generated_predecessor_last(tmp_path):
    async def scenario():
        service, _, _, seedream, h3, project_id = await make_referenced_project(
            tmp_path
        )
        service.start_keyframes(project_id, "shot_1", "first_last")
        await service.wait_for_job(project_id, timeout=5)
        reference_calls = len(seedream.calls)

        service.start_keyframes(project_id, "shot_2", "first_only")
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        saved = service.get_project(project_id)
        first = saved.shots[0]
        second = saved.shots[1]
        assert second.keyframes.mode == "first_only"
        assert second.keyframes.first_source == "previous"
        assert second.keyframes.first_frame == first.keyframes.last_frame
        assert second.keyframes.last_frame is None
        assert len(seedream.calls) == reference_calls
        assert h3.plans == []

    asyncio.run(scenario())


def test_continuous_first_only_falls_back_to_accepted_video_last(tmp_path):
    async def scenario():
        service, store, _, _, _, project_id = await make_referenced_project(tmp_path)
        project = service.get_project(project_id)
        accept_shot(project, "shot_1")
        frame = write_selected_frame(store, project, "shot_1")
        project.shots[0].attempts[0].technical["last_frame"] = (
            project.shots[0].selected_frame
        )
        store.save(project)

        service.start_keyframes(project_id, "shot_2", "first_only")
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        second = service.get_project(project_id).shots[1]
        assert second.keyframes.first_source == "previous_video"
        assert second.keyframes.first_frame == project.shots[0].selected_frame
        assert second.keyframes.last_frame is None
        assert frame.is_file()

    asyncio.run(scenario())


def test_continuous_first_only_missing_source_pauses_without_generation(tmp_path):
    async def scenario():
        service, _, _, seedream, h3, project_id = await make_referenced_project(
            tmp_path
        )
        before = len(seedream.calls)

        service.start_keyframes(project_id, "shot_2", "first_only")
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        saved = service.get_project(project_id)
        assert saved.workflow_status == "paused"
        assert saved.workflow_gate.pause is True
        assert saved.workflow_gate.shot_id == "shot_2"
        assert "accepted video last frame" in saved.workflow_pause.error
        assert len(seedream.calls) == before
        assert h3.plans == []

    asyncio.run(scenario())


def test_new_flow_plan_generate_and_accept_require_explicit_commands(
    tmp_path, fake_last_frame
):
    async def scenario():
        service, _, director, _, h3, project_id = await make_referenced_project(
            tmp_path
        )
        service.start_keyframes(project_id, "shot_1", "first_last")
        await service.wait_for_job(project_id, timeout=5)
        assert director.shot_calls == []
        assert h3.plans == []

        service.start_plan_shot(project_id, "shot_1")
        planned_job = await service.wait_for_job(project_id, timeout=5)
        assert planned_job.status == "succeeded"
        assert len(director.shot_calls) == 1
        assert h3.plans == []
        planned = service.get_project(project_id)
        assert planned.shots[0].workflow_status == "prompt_ready"
        assert planned.workflow_gate is None

        service.start_generate(project_id, "shot_1")
        generated_job = await service.wait_for_job(project_id, timeout=5)
        assert generated_job.status == "succeeded"
        generated = service.get_project(project_id)
        attempt = generated.shots[0].attempts[-1]
        assert len(h3.plans) == 1
        assert h3.plans[0].first_frame is not None
        assert h3.plans[0].last_frame is not None
        assert attempt.accepted is False
        assert generated.shots[0].workflow_status == "video_reviewed"
        assert generated.workflow_gate.stage == "video_acceptance"

        accepted = await service.accept(project_id, "shot_1")
        assert accepted.revision == generated.revision + 1
        assert accepted.shots[0].selected_attempt == attempt.attempt
        assert accepted.shots[0].attempts[-1].accepted is True
        assert accepted.shots[0].workflow_status == "accepted"
        assert accepted.workflow_gate is None

        def fake_mix(film, reports, out_path):
            Path(out_path).write_bytes(b"workflow master")
            return {"clip": str(out_path)}

        service.mixer = fake_mix
        accepted.shots = accepted.shots[:1]
        service.store.save(accepted)
        service.start_mix(project_id)
        mixed_job = await service.wait_for_job(project_id, timeout=5)
        assert mixed_job.status == "succeeded"
        mixed = service.get_project(project_id)
        assert mixed.status == "complete"
        assert mixed.workflow_status == "complete"
        assert mixed.master is not None
        assert len(h3.plans) == 1

    asyncio.run(scenario())


def test_new_flow_accept_cleans_partial_last_frame_on_extract_failure(
    tmp_path, monkeypatch
):
    async def scenario():
        service, store, _, _, _, project_id = await make_referenced_project(tmp_path)
        service.start_keyframes(project_id, "shot_1", "first_only")
        await service.wait_for_job(project_id, timeout=5)
        service.start_plan_shot(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)
        service.start_generate(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)

        def fail_after_partial_write(clip, out):
            Path(out).parent.mkdir(parents=True, exist_ok=True)
            Path(out).write_bytes(b"partial frame")
            raise RuntimeError("simulated extraction failure")

        monkeypatch.setattr(
            project_service_module, "extract_last_frame", fail_after_partial_write
        )
        with pytest.raises(RuntimeError, match="simulated extraction failure"):
            await service.accept(project_id, "shot_1")

        frame = store.project_dir(project_id) / "shots/shot_1/attempt-01-last.jpg"
        assert not frame.exists()
        saved = service.get_project(project_id)
        assert saved.shots[0].attempts[-1].accepted is False
        assert saved.shots[0].selected_attempt is None
        assert saved.workflow_gate.stage == "video_acceptance"

    asyncio.run(scenario())


def test_imported_replacement_overrides_generated_reference_asset(tmp_path):
    async def scenario():
        service, store, _, seedream, _, project_id = await make_referenced_project(
            tmp_path
        )
        project = service.get_project(project_id)
        front = next(
            view for view in project.references.actor_views["wang"] if view.id == "front"
        )
        front.image = "references/imported-front.png"
        front.source = "imported"
        imported = store.media_path(project.id, front.image)
        imported.parent.mkdir(parents=True, exist_ok=True)
        imported.write_bytes(b"imported front")
        store.save(project)
        calls = len(seedream.calls)

        service.start_references(project_id)
        await service.wait_for_job(project_id, timeout=5)
        assert len(seedream.calls) == calls
        service.start_keyframes(project_id, "shot_1", "first_only")
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        assert imported in seedream.calls[-1]["images"]
        saved = service.get_project(project_id)
        asset = next(
            item for item in saved.reference_assets if item.id == "character:wang:front"
        )
        assert asset.path == "references/imported-front.png"
        assert next(
            view for view in saved.references.actor_views["wang"] if view.id == "front"
        ).source == "imported"

    asyncio.run(scenario())


def test_import_reference_invalidates_new_keyframe_flow(tmp_path):
    async def scenario():
        service, _, _, _, _, project_id = await make_referenced_project(tmp_path)
        service.start_keyframes(project_id, "shot_1", "first_last")
        await service.wait_for_job(project_id, timeout=5)
        service.start_plan_shot(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)
        service.start_keyframes(project_id, "shot_2", "first_only")
        await service.wait_for_job(project_id, timeout=5)
        dependent = service.get_project(project_id)
        dependent.shots[1].characters = []
        service.store.save(dependent)

        image = BytesIO()
        Image.new("RGB", (32, 32), "green").save(image, format="PNG")
        replaced = service.import_reference_view(
            project_id, "wang", "front", image.getvalue()
        )

        shot = replaced.shots[0]
        assert shot.keyframes is None
        assert shot.plan is None
        assert shot.workflow_status == "needs_keyframes"
        assert shot.stale is True
        assert next(
            view for view in replaced.references.actor_views["wang"] if view.id == "front"
        ).source == "imported"
        assert replaced.shots[1].keyframes is None
        assert replaced.shots[1].workflow_status == "needs_keyframes"

    asyncio.run(scenario())


def test_stale_generated_reference_is_not_reused_as_accepted(tmp_path):
    async def scenario():
        service, _, _, seedream, _, project_id = await make_referenced_project(
            tmp_path
        )
        project = service.get_project(project_id)
        front = next(
            view for view in project.references.actor_views["wang"] if view.id == "front"
        )
        front.stale = True
        service.store.save(project)
        calls = len(seedream.calls)

        service.start_references(project_id)
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        assert len(seedream.calls) == calls + 1
        saved = service.get_project(project_id)
        assert saved.workflow_status == "awaiting_user"
        assert next(
            view for view in saved.references.actor_views["wang"] if view.id == "front"
        ).stale is False

    asyncio.run(scenario())


def test_reference_edit_retry_targets_one_asset_and_preserves_others(tmp_path):
    async def scenario():
        service, _, _, seedream, _, project_id = await make_referenced_project(
            tmp_path
        )
        before = service.get_project(project_id)
        other = next(
            asset
            for asset in before.reference_assets
            if asset.id == "character:wang:side"
        ).model_copy(deep=True)
        imported = before.references.actor_views["wang"][2]
        imported.image = "references/imported-back.png"
        imported.source = "imported"
        imported_path = service.store.media_path(project_id, imported.image)
        imported_path.parent.mkdir(parents=True, exist_ok=True)
        imported_path.write_bytes(b"imported")
        service.store.save(before)
        calls = len(seedream.calls)

        service.update_workflow_reference_prompt(
            project_id, "character:wang:front", "Edited Wang front"
        )
        service.start_retry_reference(project_id, "character:wang:front")
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        saved = service.get_project(project_id)
        front = next(
            asset
            for asset in saved.reference_assets
            if asset.id == "character:wang:front"
        )
        assert front.prompt == "Edited Wang front"
        assert len(front.attempts) == 1
        assert next(
            asset for asset in saved.reference_assets if asset.id == other.id
        ) == other
        assert len(seedream.calls) == calls + 1
        assert seedream.calls[-1]["prompt"] == "Edited Wang front"
        assert saved.references.actor_views["wang"][2].image == imported.image
        assert saved.references.actor_views["wang"][2].source == "imported"

    asyncio.run(scenario())


def test_keyframe_retry_after_pause_starts_fresh_and_preserves_last(tmp_path):
    async def scenario():
        service, _, director, seedream, _, project_id = (
            await make_referenced_project(tmp_path)
        )
        service.start_keyframes(project_id, "shot_1", "first_last")
        await service.wait_for_job(project_id, timeout=5)
        last_before = service.get_project(project_id).shots[0].keyframes.last_frame

        director.rejected_image_kinds.add("first_frame")
        service.start_retry_keyframe(project_id, "shot_1", "first")
        paused_job = await service.wait_for_job(project_id, timeout=5)
        assert paused_job.status == "succeeded"
        paused = service.get_project(project_id)
        assert paused.workflow_status == "paused"
        assert paused.workflow_pause.attempts == 3

        director.rejected_image_kinds.clear()
        service.update_keyframe_prompt(
            project_id, "shot_1", "first", "Edited first keyframe"
        )
        service.start_retry_keyframe(project_id, "shot_1", "first")
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        saved = service.get_project(project_id)
        keyframes = saved.shots[0].keyframes
        assert saved.workflow_status == "awaiting_user"
        assert keyframes.first_prompt.endswith("Edited first keyframe")
        assert keyframes.last_frame == last_before
        first_attempts = [
            record for record in keyframes.attempts if record.get("frame") == "first"
        ]
        assert len(first_attempts) == 1
        assert first_attempts[0]["prompt"].endswith("Edited first keyframe")
        assert len(seedream.calls) == 9

    asyncio.run(scenario())


def test_new_flow_edits_invalidate_prompt_or_keyframes_by_scope(tmp_path):
    async def scenario():
        service, _, _, _, _, project_id = await make_referenced_project(tmp_path)
        service.start_keyframes(project_id, "shot_1", "first_last")
        await service.wait_for_job(project_id, timeout=5)
        service.start_plan_shot(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)
        planned = service.get_project(project_id)
        keyframes = planned.shots[0].keyframes.model_copy(deep=True)

        prompt_edited = service.apply_changes(
            project_id,
            {"shots": {"shot_1": {"plan": {"prompt": "Edited video prompt"}}}},
            planned.revision,
        )

        assert prompt_edited.shots[0].keyframes == keyframes
        assert prompt_edited.shots[0].workflow_status == "prompt_ready"
        assert prompt_edited.shots[0].plan_stale is False
        assert prompt_edited.shots[0].selected_attempt is None

        design_edited = service.apply_changes(
            project_id,
            {"shots": {"shot_1": {"beat": "A redesigned beat"}}},
            prompt_edited.revision,
        )

        assert design_edited.shots[0].keyframes is not None
        assert design_edited.shots[0].keyframes == keyframes
        assert design_edited.shots[0].workflow_status == "prompt_ready"
        assert design_edited.shots[0].plan is not None
        assert design_edited.shots[0].plan_stale is False
        assert design_edited.shots[0].stale is True
        assert design_edited.workflow_gate is None

    asyncio.run(scenario())


@pytest.mark.parametrize(
    ("generation_mode", "plan_mode"),
    [("t2va", "t2v"), ("ref2va", "r2v"), ("fl2va", "i2v")],
)
def test_legacy_accepted_routes_remain_mixable(
    tmp_path, generation_mode, plan_mode, monkeypatch
):
    async def scenario():
        service, store, _, _ = make_generation_service(tmp_path)
        project = service.create_project("Legacy film", "A screenplay")
        planned = await service.plan_scene(project.id)
        planned.scene_plan.characters = []
        for shot in planned.shots:
            shot.characters = []
            shot.plan = ShotPromptPlan(
                prompt=f"legacy {shot.id}",
                mode=plan_mode,
                effective_continuity=shot.continuity,
            )
            accept_shot(planned, shot.id)
            shot.attempts[0].generation_mode = generation_mode
            write_attempt_media(store, planned, shot.attempts[0])
            write_selected_frame(store, planned, shot.id)
        store.save(planned)

        def fake_mix(film, reports, out_path):
            Path(out_path).write_bytes(b"legacy master")
            return {"clip": str(out_path)}

        service.mixer = fake_mix
        engine_calls = []
        engine_mix = WorkflowEngine.mix

        async def record_engine_mix(engine, state):
            engine_calls.append(state.project_id)
            return await engine_mix(engine, state)

        monkeypatch.setattr(WorkflowEngine, "mix", record_engine_mix)
        service.start_mix(project.id)
        finished = await service.wait_for_job(project.id, timeout=5)

        assert finished.status == "succeeded"
        mixed = service.get_project(project.id)
        assert mixed.status == "complete"
        assert engine_calls == [project.id]
        assert mixed.master is not None
        assert [shot.attempts[0].generation_mode for shot in mixed.shots] == [
            generation_mode
        ] * 3
        assert all(shot.keyframes is None for shot in mixed.shots)

    asyncio.run(scenario())


def test_studio_two_shot_workflow_is_manual_at_every_gate(
    tmp_path, fake_last_frame
):
    async def scenario():
        service, store, director, _, h3 = make_workflow_service(tmp_path)
        director.plan.scenes[0].shots = director.plan.scenes[0].shots[:2]
        project = service.create_project("Two-shot Studio film", "A screenplay")
        await service.plan_scene(project.id)
        reference_job = await service.wait_for_job(project.id, timeout=5)

        def assert_gate_has_no_video(saved):
            assert saved.master is None
            assert saved.active_job is None
            assert saved.last_job.kind in {"references", "keyframes"}
            assert h3.plans == []
            assert all(shot.attempts == [] for shot in saved.shots)

        assert reference_job.kind == "references"
        assert reference_job.status == "succeeded"
        referenced = service.get_project(project.id)
        assert referenced.workflow_gate.stage == "references_reviewed"
        assert all(shot.keyframes is None for shot in referenced.shots)
        assert director.keyframe_calls == []
        assert_gate_has_no_video(referenced)

        side_before = next(
            asset.model_copy(deep=True)
            for asset in referenced.reference_assets
            if asset.id == "character:wang:side"
        )
        service.update_workflow_reference_prompt(
            project.id, "character:wang:front", "Edited front reference"
        )
        service.start_retry_reference(project.id, "character:wang:front")
        assert (await service.wait_for_job(project.id, timeout=5)).status == "succeeded"
        retried = service.get_project(project.id)
        assert retried.workflow_gate.stage == "references_reviewed"
        assert next(
            asset for asset in retried.reference_assets if asset.id == "character:wang:side"
        ) == side_before
        assert_gate_has_no_video(retried)

        service.start_keyframes(project.id, "shot_1", "first_last")
        first_frames_job = await service.wait_for_job(project.id, timeout=5)
        assert first_frames_job.status == "succeeded"
        first_frames = service.get_project(project.id)
        assert first_frames.workflow_gate.stage == "keyframes_reviewed"
        assert first_frames.workflow_gate.shot_id == "shot_1"
        assert_gate_has_no_video(first_frames)

        last_before = first_frames.shots[0].keyframes.last_frame
        service.update_keyframe_prompt(
            project.id, "shot_1", "first", "Edited first keyframe"
        )
        service.start_retry_keyframe(project.id, "shot_1", "first")
        assert (await service.wait_for_job(project.id, timeout=5)).status == "succeeded"
        retried_frames = service.get_project(project.id)
        assert retried_frames.shots[0].keyframes.first_prompt.endswith(
            "Edited first keyframe"
        )
        assert retried_frames.shots[0].keyframes.last_frame == last_before
        assert_gate_has_no_video(retried_frames)

        service.start_keyframes(project.id, "shot_2", "first_only")
        second_frames_job = await service.wait_for_job(project.id, timeout=5)
        assert second_frames_job.status == "succeeded"
        second_frames = service.get_project(project.id)
        assert second_frames.workflow_gate.stage == "keyframes_reviewed"
        assert second_frames.workflow_gate.shot_id == "shot_2"
        assert second_frames.shots[1].keyframes.first_source == "previous"
        assert second_frames.shots[1].keyframes.first_frame == (
            second_frames.shots[0].keyframes.last_frame
        )
        assert second_frames.shots[1].keyframes.last_frame is None
        assert_gate_has_no_video(second_frames)

        for index, shot_id in enumerate(("shot_1", "shot_2")):
            service.start_plan_shot(project.id, shot_id)
            prompt_job = await service.wait_for_job(project.id, timeout=5)
            assert prompt_job.status == "succeeded"
            prompted = service.get_project(project.id)
            assert prompted.shots[index].workflow_status == "prompt_ready"
            assert prompted.master is None
            assert len(h3.plans) == index
            assert sum(len(shot.attempts) for shot in prompted.shots) == index

            service.start_generate(project.id, shot_id)
            generate_job = await service.wait_for_job(project.id, timeout=5)
            assert generate_job.status == "succeeded"
            generated = service.get_project(project.id)
            attempt = generated.shots[index].attempts[-1]
            assert len(h3.plans) == index + 1
            assert attempt.accepted is False
            assert generated.shots[index].selected_attempt is None
            assert generated.workflow_gate.stage == "video_acceptance"
            assert generated.master is None

            accepted = await service.accept(project.id, shot_id)
            assert accepted.shots[index].attempts[-1].accepted is True
            assert accepted.shots[index].selected_attempt == attempt.attempt
            assert accepted.shots[index].workflow_status == "accepted"
            assert accepted.master is None
            assert len(h3.plans) == index + 1

        assert h3.plans[0].first_frame is not None
        assert h3.plans[0].last_frame is not None
        assert h3.plans[1].first_frame == str(
            store.project_dir(project.id)
            / second_frames.shots[0].keyframes.last_frame
        )
        assert h3.plans[1].last_frame is None

        def fake_mix(film, reports, out_path):
            Path(out_path).write_bytes(b"two-shot Studio master")
            return {"clip": str(out_path)}

        service.mixer = fake_mix
        service.start_mix(project.id)
        mix_job = await service.wait_for_job(project.id, timeout=5)
        assert mix_job.status == "succeeded"
        mixed = service.get_project(project.id)
        assert mixed.status == "complete"
        assert mixed.workflow_status == "complete"
        assert mixed.master is not None
        assert len(h3.plans) == 2
        assert len(director.shot_calls) == 2
        assert store.project_dir(project.id).joinpath("master.mp4").is_file()

    asyncio.run(scenario())


def test_legacy_project_json_without_workflow_fields_remains_mixable(tmp_path):
    async def scenario():
        service, store, _, h3 = make_generation_service(tmp_path)
        project = service.create_project("Legacy JSON film", "A screenplay")
        planned = await service.plan_scene(project.id)
        planned.shots = planned.shots[:1]
        shot = planned.shots[0]
        shot.plan = ShotPromptPlan(
            prompt="legacy first-frame prompt",
            mode="i2v",
            effective_continuity="hard_cut",
        )
        accept_shot(planned, shot.id)
        shot.attempts[0].generation_mode = "fl2va"
        write_attempt_media(store, planned, shot.attempts[0])
        write_selected_frame(store, planned, shot.id)
        store.save(planned)

        project_file = store.project_dir(project.id) / "project.json"
        legacy_json = json.loads(project_file.read_text(encoding="utf-8"))
        for field in (
            "reference_plan",
            "reference_assets",
            "workflow_status",
            "workflow_gate",
            "workflow_pause",
        ):
            legacy_json.pop(field, None)
        for field in ("keyframes", "workflow_status", "workflow_gate"):
            legacy_json["shots"][0].pop(field, None)
        for field in ("task", "plan", "storyboard_prompt", "error"):
            legacy_json["shots"][0]["attempts"][0].pop(field, None)
        project_file.write_text(json.dumps(legacy_json), encoding="utf-8")

        legacy = service.get_project(project.id)
        assert legacy.reference_plan is None
        assert legacy.reference_assets == []
        assert legacy.workflow_status == "running"
        assert legacy.shots[0].keyframes is None
        assert legacy.shots[0].workflow_status == "needs_keyframes"
        assert legacy.shots[0].selected_attempt == 1
        assert legacy.shots[0].attempts[0].accepted is True
        assert legacy.shots[0].attempts[0].generation_mode == "fl2va"
        assert legacy.shots[0].attempts[0].plan is None

        def fake_mix(film, reports, out_path):
            Path(out_path).write_bytes(b"legacy JSON master")
            return {"clip": str(out_path)}

        service.mixer = fake_mix
        service.start_mix(project.id)
        mix_job = await service.wait_for_job(project.id, timeout=5)
        assert mix_job.status == "succeeded"
        mixed = service.get_project(project.id)
        assert mixed.status == "complete"
        assert mixed.master is not None
        assert mixed.shots[0].attempts[0].accepted is True
        assert mixed.shots[0].attempts[0].generation_mode == "fl2va"
        assert mixed.shots[0].keyframes is None
        assert h3.plans == []

    asyncio.run(scenario())


def test_failed_keyframe_retry_preserves_accepted_video_revision_and_success_bumps_once(
    tmp_path, fake_last_frame
):
    async def scenario():
        service, _, director, _, _, project_id = await make_referenced_project(
            tmp_path
        )
        service.start_keyframes(project_id, "shot_1", "first_last")
        await service.wait_for_job(project_id, timeout=5)
        service.start_plan_shot(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)
        service.start_generate(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)
        accepted = await service.accept(project_id, "shot_1")
        before = accepted.shots[0]
        selected = before.attempts[before.selected_attempt - 1]
        assert before.selected_attempt == selected.attempt
        assert selected.state_revision == before.state_revision

        director.rejected_image_kinds.add("last_frame")
        service.start_retry_keyframe(project_id, "shot_1", "last")
        paused_job = await service.wait_for_job(project_id, timeout=5)

        assert paused_job.status == "succeeded"
        paused = service.get_project(project_id)
        failed = paused.shots[0]
        retained = failed.attempts[before.selected_attempt - 1]
        assert paused.workflow_status == "paused"
        assert failed.state_revision == before.state_revision
        assert failed.selected_attempt == before.selected_attempt
        assert failed.status == "accepted"
        assert failed.stale is False
        assert retained.accepted is True
        assert retained.state_revision == failed.state_revision

        director.rejected_image_kinds.clear()
        service.start_retry_keyframe(project_id, "shot_1", "last")
        replaced_job = await service.wait_for_job(project_id, timeout=5)

        assert replaced_job.status == "succeeded"
        replaced = service.get_project(project_id).shots[0]
        assert replaced.state_revision == before.state_revision + 1
        assert replaced.selected_attempt is None
        assert replaced.stale is True

    asyncio.run(scenario())


def test_successful_reference_retry_only_regenerates_target_until_explicit_resume(
    tmp_path,
):
    async def scenario():
        service, _, director, seedream, _ = make_workflow_service(tmp_path)

        async def three_views(plan):
            director.reference_calls += 1
            return ReferencePlan(
                characters=[
                    CharacterReferencePlan(
                        character_id="wang",
                        views=[
                            ReferenceImageSpec(id="front", prompt="Wang front"),
                            ReferenceImageSpec(
                                id="side",
                                prompt="Wang side",
                                reference_ids=["character:wang:front"],
                            ),
                            ReferenceImageSpec(
                                id="back",
                                prompt="Wang back",
                                reference_ids=["character:wang:side"],
                            ),
                        ],
                    )
                ],
                scenes=[
                    SceneReferencePlan(
                        scene_index=0,
                        images=[ReferenceImageSpec(id="wide", prompt="Room wide")],
                    )
                ],
            )

        director.plan_references = three_views
        review_image = director.review_image
        reject_side = True

        async def sometimes_reject_side(**kwargs):
            if reject_side and kwargs["context"].get("view_id") == "side":
                return ImageReview(accepted=False, score=10, feedback="fix side")
            return await review_image(**kwargs)

        director.review_image = sometimes_reject_side
        project = service.create_project("Reference recovery", "A screenplay")
        await service.plan_scene(project.id)
        await service.wait_for_job(project.id, timeout=5)
        paused = service.get_project(project.id)
        assert paused.workflow_status == "paused"
        assert [asset.id for asset in paused.reference_assets] == [
            "character:wang:front"
        ]
        assert director.reference_calls == 1

        service.update_workflow_reference_prompt(
            project.id, "character:wang:back", "Edited unattempted back"
        )
        reject_side = False
        service.start_retry_reference(project.id, "character:wang:side")
        finished = await service.wait_for_job(project.id, timeout=5)

        assert finished.status == "succeeded"
        recovered = service.get_project(project.id)
        assert recovered.workflow_status == "running"
        assert recovered.workflow_gate is None
        assert [asset.id for asset in recovered.reference_assets] == [
            "character:wang:front",
            "character:wang:side",
        ]
        assert seedream.calls[-1]["prompt"] == "Wang side"
        prompts = [call["prompt"] for call in seedream.calls]
        assert "Wang back" not in prompts
        assert "Room wide" not in prompts

        service.start_references(project.id)
        finished = await service.wait_for_job(project.id, timeout=5)
        assert finished.status == "succeeded"
        recovered = service.get_project(project.id)
        assert recovered.workflow_status == "awaiting_user"
        assert recovered.workflow_gate.stage == "references_reviewed"
        assert [asset.id for asset in recovered.reference_assets] == [
            "character:wang:front",
            "character:wang:side",
            "character:wang:back",
            "scene:0:wide",
        ]
        assert next(
            asset
            for asset in recovered.reference_assets
            if asset.id == "character:wang:back"
        ).prompt == "Edited unattempted back"
        assert director.reference_calls == 1
        assert seedream.calls[-2]["prompt"] == "Edited unattempted back"
        assert seedream.calls[-1]["prompt"] == "Room wide"

    asyncio.run(scenario())


def test_prompt_and_storyboard_edits_generate_exact_saved_prompt_with_fixed_frames(
    tmp_path, fake_last_frame
):
    async def scenario():
        service, _, _, _, h3, project_id = await make_referenced_project(tmp_path)
        service.start_keyframes(project_id, "shot_1", "first_only")
        await service.wait_for_job(project_id, timeout=5)
        service.start_plan_shot(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)
        service.start_generate(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)
        accepted = await service.accept(project_id, "shot_1")
        before = accepted.shots[0]
        original_frames = before.keyframes.model_copy(deep=True)
        exact_prompt = "USER EDIT: hold the exact saved framing, then pan left"

        prompt_edited = service.apply_changes(
            project_id,
            {"shots": {"shot_1": {"plan": {"prompt": exact_prompt}}}},
            accepted.revision,
        )

        edited = prompt_edited.shots[0]
        assert edited.keyframes == original_frames
        assert edited.plan.prompt == exact_prompt
        assert edited.plan_stale is False
        assert edited.workflow_status == "prompt_ready"
        assert edited.state_revision == before.state_revision + 1
        assert edited.selected_attempt is None
        assert edited.stale is True

        storyboard_edited = service.apply_changes(
            project_id,
            {"shots": {"shot_1": {"storyboard_prompt": "Exact saved storyboard"}}},
            prompt_edited.revision,
        )
        service.start_generate(project_id, "shot_1")
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        generated = service.get_project(project_id).shots[0]
        assert h3.plans[-1].prompt == exact_prompt
        assert generated.attempts[-1].plan.prompt == exact_prompt
        assert generated.attempts[-1].storyboard_prompt == "Exact saved storyboard"
        assert generated.keyframes == original_frames
        assert generated.plan_stale is False
        assert storyboard_edited.shots[0].plan_stale is False

    asyncio.run(scenario())


def test_new_flow_h3_is_serialized_across_projects(tmp_path):
    async def scenario():
        h3 = FakeH3()
        h3.wait_started = asyncio.Event()
        h3.wait_release = asyncio.Event()
        service1, _, _, seedream1, _ = make_workflow_service(tmp_path / "one")
        service2, _, _, seedream2, _ = make_workflow_service(tmp_path / "two")
        for service, seedream in ((service1, seedream1), (service2, seedream2)):
            service.h3_factory = lambda settings, shared=h3: shared
            service.seedream_factory = lambda settings, client=seedream: client
        project1 = service1.create_project("One", "Screenplay")
        project2 = service2.create_project("Two", "Screenplay")
        for service, project in ((service1, project1), (service2, project2)):
            await service.plan_scene(project.id)
            await service.wait_for_job(project.id, timeout=5)
            service.start_keyframes(project.id, "shot_1", "first_only")
            await service.wait_for_job(project.id, timeout=5)
            service.start_plan_shot(project.id, "shot_1")
            await service.wait_for_job(project.id, timeout=5)

        service1.start_generate(project1.id, "shot_1")
        await asyncio.wait_for(h3.wait_started.wait(), timeout=1)
        service2.start_generate(project2.id, "shot_1")
        try:
            await asyncio.sleep(0.05)
            assert len(h3.plans) == 1
            assert h3.active == 1
            assert h3.download_calls == 0
        finally:
            h3.wait_release.set()
            finished = await asyncio.gather(
                service1.wait_for_job(project1.id, timeout=5),
                service2.wait_for_job(project2.id, timeout=5),
            )

        assert [job.status for job in finished] == ["succeeded", "succeeded"]
        assert len(h3.plans) == 2
        assert h3.max_active == 1
        assert h3.max_download_active == 1

    asyncio.run(scenario())


def test_new_flow_remove_then_readd_shot_never_overwrites_retained_attempt(tmp_path):
    async def scenario():
        service, store, _, _, _, project_id = await make_referenced_project(tmp_path)
        service.start_keyframes(project_id, "shot_1", "first_only")
        await service.wait_for_job(project_id, timeout=5)
        service.start_plan_shot(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)
        service.start_generate(project_id, "shot_1")
        initial_job = await service.wait_for_job(project_id, timeout=5)
        assert initial_job.status == "succeeded"
        initial_attempt = next(
            item for item in service.get_project(project_id).shots if item.id == "shot_1"
        ).attempts[0]
        retained = store.project_dir(project_id) / initial_attempt.clip
        assert retained.name == "attempt-01.mp4"
        retained.write_bytes(b"retained original new-flow take")
        current = service.get_project(project_id)
        current.shots = [
            shot for shot in current.shots if shot.id == "shot_1"
        ]
        store.save(current)

        removed = service.apply_changes(
            project_id, ProjectChanges(remove_shots=["shot_1"]), current.revision
        )
        readded = service.apply_changes(
            project_id,
            ProjectChanges(
                add_shots=[
                    {
                        "id": "shot_1",
                        "scene_index": 0,
                        "beat": "Replacement new-flow design",
                        "duration": 6,
                        "continuity": "hard_cut",
                        "prompt_brief": "new take",
                    }
                ]
            ),
            removed.revision,
        )
        assert readded.shots[-1].attempts == []
        service.start_keyframes(project_id, "shot_1", "first_only")
        await service.wait_for_job(project_id, timeout=5)
        service.start_plan_shot(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)
        service.start_generate(project_id, "shot_1", seed=4242)
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        shot = next(
            item for item in service.get_project(project_id).shots if item.id == "shot_1"
        )
        assert service._get_h3().seeds[-1] == 4242
        assert shot.attempts[0].attempt == 2
        assert shot.attempts[0].clip == str(
            Path(initial_attempt.clip).with_name("attempt-02.mp4")
        )
        assert retained.read_bytes() == b"retained original new-flow take"
        assert (store.project_dir(project_id) / shot.attempts[0].clip).is_file()

    asyncio.run(scenario())


@pytest.mark.parametrize("missing", ["character", "scene"])
def test_studio_reference_plan_requires_character_and_scene_coverage(
    tmp_path, missing
):
    async def scenario():
        service, _, director, _, _ = make_workflow_service(tmp_path)

        async def incomplete_plan(plan):
            characters = []
            scenes = []
            if missing == "scene":
                characters = [
                    CharacterReferencePlan(
                        character_id="wang",
                        views=[ReferenceImageSpec(id="front", prompt="Wang front")],
                    )
                ]
            else:
                scenes = [
                    SceneReferencePlan(
                        scene_index=0,
                        images=[ReferenceImageSpec(id="wide", prompt="Room wide")],
                    )
                ]
            return ReferencePlan(characters=characters, scenes=scenes)

        director.plan_references = incomplete_plan
        project = service.create_project("Incomplete references", "A screenplay")
        await service.plan_scene(project.id)
        finished = await service.wait_for_job(project.id, timeout=5)

        assert finished.status == "failed"
        assert f"missing required {missing}" in finished.error

    asyncio.run(scenario())


def test_studio_reference_coverage_accepts_legacy_character_and_scene_assets(tmp_path):
    async def scenario():
        service, store, director, seedream, _ = make_workflow_service(tmp_path)
        service.settings.auto_generate_references = False

        async def no_new_assets(plan):
            return ReferencePlan()

        director.plan_references = no_new_assets
        project = service.create_project("Legacy references", "A screenplay")
        await service.plan_scene(project.id)
        planned = service.get_project(project.id)
        front = next(
            view
            for view in planned.references.actor_views["wang"]
            if view.id == "front"
        )
        front.image = "references/legacy-front.png"
        front.source = "imported"
        planned.references.scenes["0"] = "references/legacy-room.png"
        for relative in (front.image, planned.references.scenes["0"]):
            path = store.media_path(project.id, relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(b"legacy accepted image")
        store.save(planned)

        service.start_references(project.id)
        finished = await service.wait_for_job(project.id, timeout=5)

        assert finished.status == "succeeded"
        recovered = service.get_project(project.id)
        assert recovered.workflow_gate.stage == "references_reviewed"
        assert seedream.calls == []
        assert {asset.id for asset in recovered.reference_assets} >= {
            "character:wang:front",
            "scene:0:wide",
        }

    asyncio.run(scenario())


def test_custom_director_without_keyframe_planner_fails_before_queue(tmp_path):
    async def scenario():
        service, _, director, _, _, project_id = await make_referenced_project(
            tmp_path
        )
        director.plan_keyframes = None

        with pytest.raises(ProjectValidationError, match="plan_keyframes"):
            service.start_keyframes(project_id, "shot_1", "first_last")
        assert service.get_project(project_id).active_job is None

    asyncio.run(scenario())


def test_reference_retry_completion_rechecks_required_coverage(tmp_path):
    async def scenario():
        service, _, director, _, _ = make_workflow_service(tmp_path)

        async def missing_scene(plan):
            return ReferencePlan(
                characters=[
                    CharacterReferencePlan(
                        character_id="wang",
                        views=[ReferenceImageSpec(id="front", prompt="Wang front")],
                    )
                ]
            )

        director.plan_references = missing_scene
        project = service.create_project("Retry coverage", "A screenplay")
        await service.plan_scene(project.id)
        initial = await service.wait_for_job(project.id, timeout=5)
        assert initial.status == "failed"
        assert "missing required scene" in initial.error

        service.start_retry_reference(project.id, "character:wang:front")
        retried = await service.wait_for_job(project.id, timeout=5)

        assert retried.status == "failed"
        assert "missing required scene" in retried.error
        saved = service.get_project(project.id)
        assert saved.workflow_status == "failed"
        assert saved.workflow_gate is None
        assert [asset.id for asset in saved.reference_assets] == [
            "character:wang:front"
        ]

    asyncio.run(scenario())


def test_mixed_raw_and_safe_attempt_media_use_one_attempt_and_seed_number(tmp_path):
    async def scenario():
        service, store, _, _, h3, project_id = await make_referenced_project(tmp_path)
        service.start_keyframes(project_id, "shot_1", "first_only")
        await service.wait_for_job(project_id, timeout=5)
        service.start_plan_shot(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)
        planned = service.get_project(project_id)
        shot = planned.shots[0]
        raw_retained = store.project_dir(project_id) / "shots/shot_1/attempt-05.mp4"
        safe_retained = (
            store.project_dir(project_id) / shot.keyframes.first_frame
        ).parent / "attempt-02.mp4"
        for path, payload in (
            (raw_retained, b"raw attempt five"),
            (safe_retained, b"safe attempt two"),
        ):
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(payload)

        service.start_generate(project_id, "shot_1", seed=9000)
        finished = await service.wait_for_job(project_id, timeout=5)

        assert finished.status == "succeeded"
        generated = service.get_project(project_id).shots[0]
        attempt = generated.attempts[-1]
        assert attempt.attempt == 6
        assert attempt.seed == 9000
        assert h3.seeds[-1] == 9000
        assert Path(attempt.clip).name == "attempt-06.mp4"
        assert raw_retained.read_bytes() == b"raw attempt five"
        assert safe_retained.read_bytes() == b"safe attempt two"

    asyncio.run(scenario())


def test_clearing_new_flow_plan_requires_prompt_and_blocks_generation(tmp_path):
    async def scenario():
        service, _, _, _, h3, project_id = await make_referenced_project(tmp_path)
        service.start_keyframes(project_id, "shot_1", "first_only")
        await service.wait_for_job(project_id, timeout=5)
        service.start_plan_shot(project_id, "shot_1")
        await service.wait_for_job(project_id, timeout=5)
        planned = service.get_project(project_id)

        cleared = service.apply_changes(
            project_id,
            {"shots": {"shot_1": {"plan": None}}},
            planned.revision,
        )

        shot = cleared.shots[0]
        assert shot.plan is None
        assert shot.keyframes is not None
        assert shot.plan_stale is True
        assert shot.workflow_status == "needs_prompt"
        assert shot.status == "needs_plan"
        assert shot.selected_attempt is None
        with pytest.raises(ProjectValidationError, match="needs a current plan"):
            service.start_generate(project_id, "shot_1")
        assert h3.plans == []

    asyncio.run(scenario())


def test_delete_workflow_reference_removes_plan_legacy_and_keyframe_refs(tmp_path):
    async def scenario():
        service, store, director, seedream, h3 = make_workflow_service(tmp_path)
        project = service.create_project("Delete reference", "A screenplay")
        await service.plan_scene(project.id)
        await service.wait_for_job(project.id, timeout=5)
        saved = store.load(project.id)
        assert any(asset.id == "scene:0:wide" for asset in saved.reference_assets)
        shot = saved.shots[0]
        shot.keyframes = KeyframeSet(
            mode="first_only",
            first_frame="shots/shot_1/first.png",
            last_frame=None,
            first_source="generated",
            last_source="none",
            first_prompt="First prompt",
            last_prompt=None,
            reference_image_ids=["scene:0:wide"],
        )
        store.save(saved)

        service.delete_workflow_reference(project.id, "scene:0:wide")
        result = store.load(project.id)

        assert all(asset.id != "scene:0:wide" for asset in result.reference_assets)
        assert all(
            image.id != "wide"
            for scene in (result.reference_plan.scenes if result.reference_plan else [])
            for image in scene.images
        )
        assert "0" not in result.references.scenes
        assert "scene:0:wide" not in result.shots[0].keyframes.reference_image_ids

    asyncio.run(scenario())


def test_chat_persists_the_project_agent_session_id(tmp_path):
    async def scenario():
        service, store, director = make_service(tmp_path)
        project = service.create_project("Session project", "A screenplay")
        director.edit_result = {"reply": "ok", "changes": {}}
        director.session_id = lambda project_id: "session-123"

        await service.chat(project.id, "hello")

        saved = store.load(project.id)
        assert saved.agent_session_id == "session-123"

    asyncio.run(scenario())


def test_extract_reference_frame_creates_project_asset(tmp_path, monkeypatch):
    service, store, _director = make_service(tmp_path)
    project = service.create_project("Frame reference", "A screenplay")
    project.scene_plan = ProjectScenePlan(
        title="Frame reference",
        scenes=[ProjectScene(heading="A scene")],
    )
    project.shots = [
        ProjectShot(id="shot_7", scene_index=0, beat="A beat")
    ]
    project.shots[0].attempts = [
        ProjectAttempt(
            attempt=7,
            seed=1,
            clip="shots/shot_7/attempt-07.mp4",
            accepted=True,
        )
    ]
    clip = store.media_path(project.id, "shots/shot_7/attempt-07.mp4")
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"video")
    store.save(project)
    calls = []

    def fake_extract(video, out, at):
        calls.append((Path(video), Path(out), at))
        Path(out).parent.mkdir(parents=True, exist_ok=True)
        Path(out).write_bytes(b"jpeg")
        return Path(out)

    monkeypatch.setattr(
        "realizer.project_service.extract_frame_at", fake_extract
    )
    saved, asset = service.extract_reference_frame(
        project.id,
        "shot_7",
        attempt=7,
        at=5.9,
        asset_id="scene:shot_7:phone_down",
        prompt="Phone just placed on the desk",
    )

    assert asset.id == "scene:shot_7:phone_down"
    assert asset.kind == "scene"
    assert asset.owner == "shot_7"
    assert asset.path.startswith("references/extracted-")
    assert calls[0][2] == 5.9
    assert store.media_path(project.id, asset.path).is_file()
    reloaded = store.load(project.id)
    assert any(item.id == asset.id for item in reloaded.reference_assets)


def test_project_sync_keeps_extracted_shot_reference_assets(tmp_path):
    service, store, _director = make_service(tmp_path)
    project = service.create_project("Custom refs", "A screenplay")
    store.save(project)
    state = service._workflow.load(project.id)
    state.references = [
        ReferenceAsset(
            id="frame:shot_7:phone_placed",
            kind="scene",
            owner="shot_7",
            prompt="Extracted phone frame",
            path="/tmp/phone.jpg",
            review=ImageReview(accepted=True, score=100),
            attempts=[],
        ),
        ReferenceAsset(
            id="shot:shot_1:first",
            kind="scene",
            owner="shot_1",
            prompt="Synthetic first frame",
            path="/tmp/first.jpg",
            review=ImageReview(accepted=True, score=100),
            attempts=[],
        ),
    ]

    projected = service._workflow.project(state, project)

    ids = [asset.id for asset in projected.reference_assets]
    assert "frame:shot_7:phone_placed" in ids
    assert "shot:shot_1:first" not in ids


def test_reference_namespaces_distinguish_synthetic_and_extracted_frames():
    from realizer.reference_ids import (
        extracted_frame_reference_id,
        is_extracted_frame_reference,
        is_synthetic_shot_reference,
        shot_frame_reference_id,
    )

    assert is_synthetic_shot_reference("shot:shot_7:first")
    assert is_synthetic_shot_reference("shot:shot_7:last")
    assert not is_synthetic_shot_reference("frame:shot_7:phone_placed")
    assert is_extracted_frame_reference("frame:shot_7:phone_placed")
    assert extracted_frame_reference_id("shot_7", "phone placed") == (
        "frame:shot_7:phone-placed"
    )
    assert shot_frame_reference_id("shot_7", "first") == "shot:shot_7:first"
