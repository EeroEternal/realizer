from __future__ import annotations

import asyncio
import json
import logging
from pathlib import Path

import pytest

from realizer.config import Settings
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
from realizer.scene import PlanCharacter, PlanScene, PlanShot, ScriptPlan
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
    shot.status = "accepted"
    shot.stale = False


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
    service.store.save(planned)

    result = asyncio.run(service.plan_shot(project.id, "shot_2"))

    shot = result.shots[1]
    assert shot.plan.effective_continuity == "continue_previous"
    assert shot.plan.first_frame_source == "shot_1"
    assert shot.plan.first_frame_attempt == 2
    assert shot.plan.mode == "i2v"
    assert shot.plan.hard_cut is False
    expected_frame = str(
        store.project_dir(project.id) / "shots" / "shot_1" / "selected-last.jpg"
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
        service, _, _ = make_service(tmp_path)
        project = service.create_project("Film", "Screenplay")
        planned = await service.plan_scene(project.id)
        accept_shot(planned, "shot_1")
        service.store.save(planned)

        planned = await service.plan_shot(project.id, "shot_2")
        accept_shot(planned, "shot_2")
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
