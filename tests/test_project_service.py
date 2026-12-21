from __future__ import annotations

import asyncio
import json
import logging
import threading
from pathlib import Path

import pytest

import realizer.project_service as project_service_module
from realizer import taskboard
from realizer.agent import AgentDirector
from realizer.config import Settings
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
    ProjectValidationError,
)
from realizer.scene import PlanCharacter, PlanScene, PlanShot, ScriptPlan, ShotReview
from realizer.studio import ShotQualityReport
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

    async def edit_project(self, project, message, history):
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
        assert len(h3.plans) == 1
        assert h3.seeds == [4242]
        assert h3.wait_calls == 1
        assert h3.plans[0].mode == "t2v"
        assert h3.plans[0].first_frame is None
        assert h3.plans[0].hard_cut is True
        assert len(director.review_calls) == 1
        review_call = director.review_calls[0]
        assert review_call["attempt"] == 1
        assert review_call["shot_context"]["continuity"] == "hard_cut"
        assert review_call["first_frame"] is None
        assert service.get_project(project.id).model_dump() == result.model_dump()

    asyncio.run(scenario())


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

        result = await service.generate(project.id, "shot_2")

        assert result.shots[1].status == "reviewed"
        assert len(h3.plans) == 1
        assert h3.plans[0].mode == "i2v"
        assert h3.plans[0].hard_cut is False
        assert h3.plans[0].first_frame == str(expected_frame)
        assert len(inspections) == 1
        assert inspections[0][1]["anchor_first_frame"] == str(expected_frame)
        assert len(director.review_calls) == 1
        review_call = director.review_calls[0]
        assert review_call["first_frame"] == expected_frame
        assert review_call["shot_context"]["continuity"] == "continue_previous"
        assert review_call["shot_context"]["from_shot"] is None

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
        assert set(snapshot) == {"title", "script", "scene_plan", "shots"}
        assert snapshot["title"] == "Film"
        assert snapshot["script"] == "Screenplay"
        assert snapshot["scene_plan"]["characters"][0]["id"] == "wang"
        shot_snapshot = snapshot["shots"][0]
        assert shot_snapshot["id"] == "shot_1"
        assert shot_snapshot["shot_design"] == "close-up"
        assert shot_snapshot["plan"] == {
            "prompt": "prompt: read the letter",
            "mode": "t2v",
            "duration": 6,
            "ratio": "16:9",
            "resolution": "768P",
            "hard_cut": True,
            "rationale": "fake rationale",
        }
        for forbidden in (
            "attempts",
            "selected_attempt",
            "status",
            "state_revision",
            "plan_stale",
            "stale",
            "continuity_warning",
        ):
            assert forbidden not in shot_snapshot
        assert "attempt-01.mp4" not in json.dumps(snapshot)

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
