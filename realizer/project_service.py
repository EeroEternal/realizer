"""Studio project orchestration, persistent jobs, and Agent planning.

Generation, acceptance, mixing, chat, and HTTP routes intentionally live outside
this task's scope.  The service keeps project edits synchronous and runs planning
jobs as asyncio tasks while persisting their observable state in project.json.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .agent import AgentDirector
from .agent_film import AgentFilmRunner
from .config import Settings
from .h3 import build_h3
from .project_store import ProjectStore
from .projects import (
    Project,
    ProjectAttempt,
    ProjectChanges,
    ProjectConflict,
    ProjectJob,
    ProjectNotFound,
    ProjectScene,
    ProjectScenePlan,
    ProjectShot,
    ProjectValidationError,
    ShotPromptPlan,
    apply_changes as apply_project_changes,
)
from .scene import PlanShot
from .world import WorldState

log = logging.getLogger(__name__)

_CONTINUITY_WARNING = "No previous accepted frame; treated as a hard cut."


class ProjectService:
    """Coordinate Studio projects, one persistent job per project, and planning."""

    def __init__(
        self,
        settings: Settings,
        *,
        store: ProjectStore | None = None,
        director: Any | None = None,
        h3_factory: Callable[[Settings], Any] | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or ProjectStore(settings)
        self.director = director
        # Kept as an injection seam for the later generation task; no H3 client is
        # constructed for scene/shot planning.
        self.h3_factory = h3_factory or build_h3
        self._locks: dict[str, asyncio.Lock] = {}
        self._tasks: dict[str, asyncio.Task[None]] = {}
        self._recover_interrupted_jobs()

    # ------------------------------------------------------------- basic CRUD

    def create_project(self, title: str, script: str) -> Project:
        return self.store.create_project(title, script)

    def get_project(self, project_id: str) -> Project:
        return self.store.load(project_id)

    def list_projects(self) -> list[dict[str, Any]]:
        return self.store.list_projects()

    def apply_changes(
        self,
        project_id: str,
        changes: ProjectChanges | dict[str, Any],
        base_revision: int,
    ) -> Project:
        """Validate and save an optimistic-concurrency-checked project edit."""
        # Direct planning methods use the same per-project lock as persistent jobs.
        # Reject while either path holds it; otherwise a synchronous edit could be
        # overwritten when the planner saves the older in-memory document.
        if self._lock(project_id).locked():
            raise ProjectConflict(f"project {project_id} has an active job")
        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        if base_revision != project.revision:
            raise ProjectConflict(
                f"project revision mismatch: expected {project.revision}, "
                f"got {base_revision}"
            )
        if not isinstance(changes, ProjectChanges):
            try:
                changes = ProjectChanges.model_validate(changes)
            except ValidationError as exc:
                raise ProjectValidationError(f"invalid project changes: {exc}") from exc

        candidate = apply_project_changes(project, changes)
        if candidate.revision == project.revision:
            return project

        self._archive_completed(project, candidate, "edit completed project")
        candidate.updated_at = time.time()
        self.store.save(candidate)
        return candidate

    # ------------------------------------------------------------------- jobs

    def start_plan_scene(self, project_id: str, *, replace: bool = False) -> ProjectJob:
        return self._start_job(
            project_id,
            kind="plan_scene",
            shot_id=None,
            validate=lambda project: self._validate_plan_scene(project, replace),
            operation=lambda project: self._plan_scene(project, replace=replace),
        )

    def start_plan_shot(self, project_id: str, shot_id: str) -> ProjectJob:
        return self._start_job(
            project_id,
            kind="plan_shot",
            shot_id=shot_id,
            validate=lambda project: self._find_shot(project, shot_id),
            operation=lambda project: self._plan_shot(project, shot_id),
        )

    async def wait_for_job(self, project_id: str, timeout: float = 300) -> ProjectJob:
        """Wait for this process's current project job without cancelling it."""
        task = self._tasks.get(project_id)
        if task is not None:
            await asyncio.wait_for(asyncio.shield(task), timeout=timeout)
        project = self.store.load(project_id)
        if project.last_job is None:
            raise ProjectNotFound(f"project has no completed job: {project_id}")
        return project.last_job

    def _start_job(
        self,
        project_id: str,
        *,
        kind: str,
        shot_id: str | None,
        validate: Callable[[Project], Any],
        operation: Callable[[Project], Awaitable[Project]],
    ) -> ProjectJob:
        # Fail before persisting a queued job if there is no running event loop.
        asyncio.get_running_loop()
        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        lock = self._lock(project_id)
        if lock.locked():
            raise ProjectConflict(f"project {project_id} has an active job")
        validate(project)

        job = ProjectJob(id=uuid.uuid4().hex, kind=kind, shot_id=shot_id)
        project.active_job = job
        project.updated_at = time.time()
        self.store.save(project)
        task = asyncio.create_task(self._run_job(project_id, job.id, operation))
        self._tasks[project_id] = task
        task.add_done_callback(
            lambda done, key=project_id: self._forget_task(key, done)
        )
        return job.model_copy(deep=True)

    def _forget_task(self, project_id: str, task: asyncio.Task[None]) -> None:
        if self._tasks.get(project_id) is task:
            self._tasks.pop(project_id, None)

    async def _run_job(
        self,
        project_id: str,
        job_id: str,
        operation: Callable[[Project], Awaitable[Project]],
    ) -> None:
        async with self._lock(project_id):
            project = self.store.load(project_id)
            job = project.active_job
            if job is None or job.id != job_id:
                return
            job.status = "running"
            job.started_at = time.time()
            project.updated_at = job.started_at
            self.store.save(project)

            try:
                result = await operation(project)
                active = result.active_job
                if active is None or active.id != job_id:
                    raise ProjectConflict(f"job {job_id} lost its active project state")
                finished = active.model_copy(
                    update={
                        "status": "succeeded",
                        "finished_at": time.time(),
                        "error": None,
                    }
                )
                result.active_job = None
                result.last_job = finished
                result.revision += 1
                result.updated_at = finished.finished_at
                self.store.save(result)
            except Exception as exc:
                # A terminal-success write can fail before os.replace. Reload the
                # persisted running job and make one atomic failure-write attempt.
                self._record_job_failure(project_id, job_id, exc)

    def _record_job_failure(
        self, project_id: str, job_id: str, exc: Exception
    ) -> None:
        latest = self.store.load(project_id)
        running = latest.active_job
        if running is None or running.id != job_id:
            return
        finished = running.model_copy(
            update={
                "status": "failed",
                "finished_at": time.time(),
                "error": str(exc),
            }
        )
        latest.active_job = None
        latest.last_job = finished
        latest.revision += 1
        latest.updated_at = finished.finished_at
        self.store.save(latest)

    def _recover_interrupted_jobs(self) -> None:
        """Fail persisted unfinished jobs left by a previous server process."""
        for summary in self.store.list_projects():
            project = self.store.load(summary["id"])
            job = project.active_job
            if job is None or job.status not in {"queued", "running"}:
                continue
            finished_at = time.time()
            project.last_job = job.model_copy(
                update={
                    "status": "failed",
                    "finished_at": finished_at,
                    "error": "interrupted by server restart",
                }
            )
            project.active_job = None
            project.revision += 1
            project.updated_at = finished_at
            self.store.save(project)

    def _archive_completed(
        self, persisted: Project, candidate: Project, reason: str
    ) -> None:
        """Archive a complete snapshot before any validated replacement is saved."""
        if persisted.status != "complete":
            return
        self.store.archive(persisted.id, reason)
        candidate.status = "scene_ready"
        candidate.master = None

    @staticmethod
    def _ensure_no_active_job(project: Project) -> None:
        if project.active_job is not None:
            raise ProjectConflict(f"project {project.id} has an active job")

    def _lock(self, project_id: str) -> asyncio.Lock:
        return self._locks.setdefault(project_id, asyncio.Lock())

    # -------------------------------------------------------------- plan scene

    async def plan_scene(self, project_id: str, *, replace: bool = False) -> Project:
        async with self._lock(project_id):
            project = self.store.load(project_id)
            self._ensure_no_active_job(project)
            result = await self._plan_scene(project, replace=replace)
            result.revision += 1
            result.updated_at = time.time()
            self.store.save(result)
            return result

    @staticmethod
    def _validate_plan_scene(project: Project, replace: bool) -> None:
        if not project.script.strip():
            raise ProjectValidationError("plan_scene requires a non-empty script")
        if project.shots and not replace:
            raise ProjectConflict(
                "project already has shots; use replace=True to archive and replace them"
            )

    async def _plan_scene(self, project: Project, *, replace: bool) -> Project:
        self._validate_plan_scene(project, replace)
        director = self._get_director()
        constraints = {
            "max_shots": 10,
            "min_duration_s": 4,
            "max_duration_s": 12,
            "style": "",
            "acceptance": (
                "visual + technical; exact on-screen text and dialogue "
                "audio are handled in post-production"
            ),
        }
        script_plan = await director.plan_scene(project.script, constraints=constraints)

        if replace and (project.scene_plan is not None or project.shots):
            self.store.archive(project.id, "replan scene")

        project.scene_plan = ProjectScenePlan(
            title=script_plan.title,
            logline=script_plan.logline,
            characters=list(script_plan.characters),
            scenes=[
                ProjectScene(**scene.model_dump(exclude={"shots"}))
                for scene in script_plan.scenes
            ],
        )
        project.shots = [
            ProjectShot(
                **shot.model_dump(),
                scene_index=scene_index,
            )
            for scene_index, scene in enumerate(script_plan.scenes)
            for shot in scene.shots
        ]
        project.scene_plan_stale = False
        project.status = "scene_ready"
        project.master = None
        return project

    # --------------------------------------------------------------- plan shot

    async def plan_shot(self, project_id: str, shot_id: str) -> Project:
        async with self._lock(project_id):
            project = self.store.load(project_id)
            self._ensure_no_active_job(project)
            result = await self._plan_shot(project, shot_id)
            result.revision += 1
            result.updated_at = time.time()
            self.store.save(result)
            return result

    async def _plan_shot(self, project: Project, shot_id: str) -> Project:
        shot_index, shot = self._find_shot(project, shot_id)
        if project.scene_plan is None:
            raise ProjectValidationError("plan_shot requires a scene plan")
        if not 0 <= shot.scene_index < len(project.scene_plan.scenes):
            raise ProjectValidationError(
                f"shot {shot_id} has an invalid scene index: {shot.scene_index}"
            )
        scene = project.scene_plan.scenes[shot.scene_index]

        source: ProjectShot | None = None
        source_attempt: ProjectAttempt | None = None
        effective_continuity = shot.continuity
        continuity_note: str | None = None
        if shot.continuity == "continue_previous":
            predecessor = project.shots[shot_index - 1] if shot_index > 0 else None
            accepted = self._accepted_attempt(predecessor)
            if predecessor is None or accepted is None:
                effective_continuity = "hard_cut"
                continuity_note = _CONTINUITY_WARNING
                log.warning("shot %s: %s", shot.id, _CONTINUITY_WARNING)
            else:
                source, source_attempt = predecessor, accepted
        elif shot.continuity == "from_shot":
            source = next(
                (item for item in project.shots[:shot_index] if item.id == shot.from_shot),
                None,
            )
            source_attempt = self._accepted_attempt(source)
            if source is None or source_attempt is None:
                raise ProjectValidationError(
                    f"shot {shot.id} cannot continue from {shot.from_shot!r}: "
                    "that shot has no accepted current attempt/last frame"
                )

        first_frame: Path | None = None
        base_clip: Path | None = None
        if source is not None and source_attempt is not None:
            directory = self.store.project_dir(project.id)
            first_frame = directory / "shots" / source.id / "selected-last.jpg"
            recorded_clip = Path(source_attempt.clip)
            base_clip = (
                recorded_clip
                if recorded_clip.is_absolute()
                else directory / recorded_clip
            )

        director = self._get_director()
        runner = AgentFilmRunner(
            self.settings,
            self.store.project_dir(project.id),
            director=director,
        )
        world = WorldState(
            location=scene.location or "unspecified location",
            time_of_day=scene.time_of_day or "night",
            weather=scene.weather or "clear",
            objects=list(scene.objects),
        )
        world.continuity.style = scene.style or world.continuity.style
        # ProjectScenePlan has the same PlanCharacter records as ScriptPlan;
        # reuse the runner's character-description conversion verbatim.
        world.characters = list(runner._characters(project.scene_plan).values())
        world.continuity.last_frame = str(first_frame) if first_frame else None
        world.continuity.last_clip = str(base_clip) if base_clip else None

        shot_context: dict[str, Any] = {
            "shot_id": shot.id,
            "scene_heading": scene.heading,
            "beat": shot.beat,
            "characters": list(shot.characters),
            "duration": shot.duration,
            "dialogue": list(shot.dialogue),
            "screen_text": list(shot.screen_text),
            "shot_design": shot.shot_design,
            "prompt_brief": shot.prompt_brief,
            "continuity": effective_continuity,
            "from_shot": shot.from_shot,
            "prompt_feedback": None,
        }
        if continuity_note:
            shot_context["continuity_note"] = continuity_note

        runner_shot = PlanShot.model_validate(
            shot.model_dump(include=set(PlanShot.model_fields))
        )
        intent = shot.prompt_brief.strip() or shot.beat
        decision, current_plan = await runner._plan_for_shot(
            world,
            runner_shot,
            intent,
            shot_context,
            first_frame,
        )
        self._archive_completed(project, project, "replan completed shot")
        shot.plan = ShotPromptPlan(
            prompt=current_plan.prompt,
            mode=current_plan.mode,
            duration=current_plan.duration or self.settings.h3_duration,
            ratio=current_plan.ratio or self.settings.h3_ratio,
            resolution=current_plan.resolution or self.settings.h3_resolution,
            hard_cut=current_plan.hard_cut,
            rationale=current_plan.rationale,
            effective_continuity=effective_continuity,
            first_frame_source=source.id if source is not None else None,
            first_frame_attempt=(
                source_attempt.attempt if source_attempt is not None else None
            ),
        )
        shot.storyboard_prompt = decision.storyboard_prompt or current_plan.prompt
        shot.continuity_warning = continuity_note
        shot.state_revision += 1
        shot.selected_attempt = None
        shot.stale = bool(shot.attempts)
        shot.plan_stale = False
        shot.status = "planned"
        self._invalidate_frame_dependents(project, {shot.id})
        return project

    @staticmethod
    def _invalidate_frame_dependents(project: Project, source_ids: set[str]) -> None:
        """Invalidate recorded frame users recursively after their source changes."""
        invalidated = set(source_ids)
        pending = list(source_ids)
        while pending:
            source_id = pending.pop()
            for dependent in project.shots:
                if dependent.id in invalidated or dependent.plan is None:
                    continue
                if dependent.plan.first_frame_source != source_id:
                    continue
                dependent.state_revision += 1
                dependent.selected_attempt = None
                dependent.status = "needs_plan"
                dependent.plan_stale = True
                dependent.stale = True
                invalidated.add(dependent.id)
                pending.append(dependent.id)

    @staticmethod
    def _find_shot(project: Project, shot_id: str) -> tuple[int, ProjectShot]:
        for index, shot in enumerate(project.shots):
            if shot.id == shot_id:
                return index, shot
        raise ProjectNotFound(f"shot not found: {shot_id}")

    @staticmethod
    def _accepted_attempt(shot: ProjectShot | None) -> ProjectAttempt | None:
        if shot is None or shot.selected_attempt is None:
            return None
        for attempt in shot.attempts:
            if (
                attempt.attempt == shot.selected_attempt
                and attempt.accepted
                and attempt.state_revision == shot.state_revision
            ):
                return attempt
        return None

    def _get_director(self) -> Any:
        if self.director is None:
            self.director = AgentDirector(self.settings)
        return self.director
