"""Studio project orchestration, chat previews, jobs, production, and mixing.

HTTP routes intentionally live outside this module. The service keeps project
edits synchronous and runs jobs as asyncio tasks while persisting observable
state in project.json.
"""

from __future__ import annotations

import asyncio
import logging
import time
import uuid
from dataclasses import asdict
from collections.abc import Awaitable, Callable
from pathlib import Path
from typing import Any

from pydantic import ValidationError

from .agent import AgentDirector
from .agent_film import (
    AgentFilmRunner,
    _create_task,
    _review_policy,
    _technical_pass,
    _technical_payload,
)
from .config import Settings
from .film_mix import mix as mix_film
from .film_project import Project as FilmProject
from .film_project import Shot as FilmShot
from .h3 import H3Error, build_h3, clamp_plan
from .media import extract_last_frame
from .project_store import ProjectStore
from .projects import (
    ChatMessage,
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
    apply_changes as apply_project_changes,
    diff_changes,
    redact_absolute_paths,
)
from .scene import PlanShot
from .studio import ShotQualityReport, inspect_clip
from .world import ShotPlan, WorldState

log = logging.getLogger(__name__)

_CONTINUITY_WARNING = "No previous accepted frame; treated as a hard cut."
_CHAT_HISTORY_LIMIT = 20
_H3_GENERATION_LOCK = asyncio.Lock()


class ProjectService:
    """Coordinate Studio projects, one persistent job per project, and planning."""

    def __init__(
        self,
        settings: Settings,
        *,
        store: ProjectStore | None = None,
        director: Any | None = None,
        h3_factory: Callable[[Settings], Any] | None = None,
        inspector: Callable[..., Any] | None = None,
        mixer: Callable[..., Any] | None = None,
        score_threshold: float = 60.0,
    ) -> None:
        self.settings = settings
        self.store = store or ProjectStore(settings)
        self.director = director
        self.h3_factory = h3_factory or build_h3
        self.inspector = inspector or inspect_clip
        self.mixer = mixer or mix_film
        self.score_threshold = float(score_threshold)
        self._h3: Any | None = None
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

    async def chat(self, project_id: str, message: str) -> dict[str, Any]:
        """Return a validated edit preview and persist only the conversation."""
        lock = self._lock(project_id)
        if lock.locked():
            raise ProjectConflict(f"project {project_id} has an active job")
        async with lock:
            project = self.store.load(project_id)
            self._ensure_no_active_job(project)
            base_revision = project.revision
            history = [
                item.model_dump(mode="json")
                for item in project.chat[-_CHAT_HISTORY_LIMIT:]
            ]
            result = await self._get_director().edit_project(
                self._chat_snapshot(project), message, history
            )

            try:
                if not isinstance(result, dict) or set(result) != {"reply", "changes"}:
                    raise ValueError(
                        "edit_project result must contain exactly reply and changes"
                    )
                reply = result["reply"]
                raw_changes = result["changes"]
                if not isinstance(reply, str):
                    raise ValueError("edit_project reply must be a string")
                if not isinstance(raw_changes, dict):
                    raise ValueError("edit_project changes must be an object")
                changes = ProjectChanges.model_validate(raw_changes)
            except (ValidationError, ValueError) as exc:
                raise ProjectValidationError(f"invalid edit_project result: {exc}") from exc

            # diff_changes applies to a deep copy and performs the same model and
            # cross-reference validation as manual edits. Nothing is saved here.
            diff = diff_changes(project, changes)
            normalized_changes = changes.model_dump(mode="json", exclude_unset=True)

            project.chat.extend(
                [
                    ChatMessage(role="user", content=message),
                    ChatMessage(role="assistant", content=reply),
                ]
            )
            project.updated_at = time.time()
            self.store.save(project)
            return {
                "reply": reply,
                "changes": normalized_changes,
                "diff": diff,
                "base_revision": base_revision,
            }

    @staticmethod
    def _chat_snapshot(project: Project) -> dict[str, Any]:
        """Expose editable project state without generated or server-owned fields."""
        plan_fields = {
            "prompt",
            "mode",
            "duration",
            "ratio",
            "resolution",
            "hard_cut",
            "rationale",
        }
        shot_fields = {
            "id",
            "scene_index",
            "beat",
            "characters",
            "duration",
            "dialogue",
            "screen_text",
            "shot_design",
            "prompt_brief",
            "continuity",
            "from_shot",
            "allow_static",
            "storyboard_prompt",
        }
        shots = []
        for shot in project.shots:
            item = shot.model_dump(mode="json", include=shot_fields)
            item["plan"] = (
                shot.plan.model_dump(mode="json", include=plan_fields)
                if shot.plan is not None
                else None
            )
            shots.append(item)
        return {
            "title": project.title,
            "script": project.script,
            "scene_plan": (
                project.scene_plan.model_dump(mode="json")
                if project.scene_plan is not None
                else None
            ),
            "shots": shots,
        }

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

    def start_generate(
        self, project_id: str, shot_id: str, *, seed: int | None = None
    ) -> ProjectJob:
        return self._start_job(
            project_id,
            kind="generate",
            shot_id=shot_id,
            validate=lambda project: self._validate_generate(project, shot_id),
            operation=lambda project: self._generate(project, shot_id, seed=seed),
        )

    def start_mix(self, project_id: str) -> ProjectJob:
        return self._start_job(
            project_id,
            kind="mix",
            shot_id=None,
            validate=self._validate_mix,
            operation=self._mix,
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
                if finished.kind == "mix":
                    self.store.write_report(result)
            except Exception as exc:
                # A terminal-success write can fail before os.replace. Reload the
                # persisted running job and make one atomic failure-write attempt.
                log.exception("project %s job %s failed", project_id, job_id)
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
                "error": redact_absolute_paths(str(exc)),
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
            if job.kind == "mix" and project.status != "complete":
                # Older mixes could publish before the terminal project save.
                # A crash in that window must not leave a false complete entry;
                # an already-complete re-mix instead retains its prior report.
                (self.store.project_dir(project.id) / "report.json").unlink(
                    missing_ok=True
                )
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

    # --------------------------------------------------------------- generate

    async def generate(
        self, project_id: str, shot_id: str, *, seed: int | None = None
    ) -> Project:
        async with self._lock(project_id):
            project = self.store.load(project_id)
            self._ensure_no_active_job(project)
            # Validation failures do not mutate state and therefore keep the revision.
            self._validate_generate(project, shot_id)
            try:
                result = await self._generate(project, shot_id, seed=seed)
            except Exception:
                # _generate persists failed status and any partial attempt data.
                failed = self.store.load(project_id)
                failed.revision += 1
                failed.updated_at = time.time()
                self.store.save(failed)
                raise
            result.revision += 1
            result.updated_at = time.time()
            self.store.save(result)
            return result

    def _validate_generate(self, project: Project, shot_id: str) -> None:
        _, shot = self._find_shot(project, shot_id)
        if shot.plan is None or shot.plan_stale:
            raise ProjectValidationError(
                f"shot {shot_id} needs a current plan; re-plan this shot before generating"
            )

    async def _generate(
        self, project: Project, shot_id: str, *, seed: int | None = None
    ) -> Project:
        shot_index, shot = self._find_shot(project, shot_id)
        self._validate_generate(project, shot_id)
        assert shot.plan is not None
        self._archive_completed(project, project, "generate after completion")
        shot.status = "generating"
        project.updated_at = time.time()
        self.store.save(project)
        attempt_record: ProjectAttempt | None = None
        try:
            first_frame = self._recorded_first_frame(project, shot)
            plan = clamp_plan(
                ShotPlan(
                    prompt=shot.plan.prompt,
                    mode=shot.plan.mode,
                    first_frame=str(first_frame) if first_frame else None,
                    duration=shot.plan.duration,
                    ratio=shot.plan.ratio,
                    resolution=shot.plan.resolution,
                    hard_cut=shot.plan.hard_cut,
                    rationale=shot.plan.rationale,
                ),
                self.settings,
            )
            attempt_no = max(
                (item.attempt for item in shot.attempts), default=0
            ) + 1
            attempt_seed = (
                int(seed)
                if seed is not None
                else 1101 + shot_index * 100 + attempt_no
            )
            directory = self.store.project_dir(project.id)
            shot_dir = directory / "shots" / shot.id
            clip_relative = f"shots/{shot.id}/attempt-{attempt_no:02}.mp4"
            sheet_relative = f"shots/{shot.id}/attempt-{attempt_no:02}.jpg"

            async with _H3_GENERATION_LOCK:
                h3 = self._get_h3()
                task = await _create_task(
                    h3,
                    plan,
                    seed=attempt_seed,
                    provider=self.settings.h3_provider,
                )
                info = await h3.wait(task)
                if info.status != "succeeded" or not info.url:
                    raise H3Error(info.error or f"task {task}: {info.status}")
                clip = await h3.download(info.url, directory / clip_relative)

            attempt_record = ProjectAttempt(
                attempt=attempt_no,
                seed=attempt_seed,
                clip=clip_relative,
                contact_sheet=sheet_relative,
                state_revision=shot.state_revision,
            )
            shot.attempts.append(attempt_record)
            # Once a clip exists, persist its attempt before any later stage can fail.
            self.store.save(project)
            report = await asyncio.to_thread(
                self.inspector,
                clip,
                name=f"attempt-{attempt_no:02}",
                contact_sheet_out=shot_dir / f"attempt-{attempt_no:02}.jpg",
                anchor_first_frame=plan.first_frame,
                min_seam_psnr=self.settings.seam_psnr_warn,
                allow_silent=True,
                allow_static=shot.allow_static,
            )
            attempt_record.technical = _technical_payload(report)
            attempt_record.technical_pass = _technical_pass(
                report, plan, self.settings
            )
            # Review failure must leave the saved clip and technical inspection visible.
            self.store.save(project)
            contact_sheet = (
                Path(report.contact_sheet_path)
                if report.contact_sheet_path
                else None
            )
            if contact_sheet is None:
                raise RuntimeError("inspect_clip returned no contact sheet")
            review = await self._get_director().review_shot(
                video_path=clip,
                shot_context=self._generation_shot_context(project, shot),
                plan_prompt=plan.prompt,
                storyboard_prompt=shot.storyboard_prompt or plan.prompt,
                technical=attempt_record.technical,
                contact_sheet=contact_sheet,
                first_frame=first_frame,
                policy=_review_policy(self.score_threshold),
                attempt=attempt_no,
            )
            attempt_record.review = review.model_dump(mode="json")
            attempt_record.error = None
            shot.status = "reviewed"
            return project
        except Exception as exc:
            if attempt_record is not None:
                attempt_record.error = redact_absolute_paths(str(exc))
            shot.status = "failed"
            project.updated_at = time.time()
            self.store.save(project)
            raise

    def _recorded_first_frame(
        self, project: Project, shot: ProjectShot
    ) -> Path | None:
        assert shot.plan is not None
        plan = shot.plan
        if plan.first_frame_source is None:
            if (
                plan.effective_continuity != "hard_cut"
                or plan.mode != "t2v"
                or not plan.hard_cut
            ):
                raise ProjectConflict(
                    f"shot {shot.id} has inconsistent continuity; re-plan this shot"
                )
            return None

        source = next(
            (item for item in project.shots if item.id == plan.first_frame_source),
            None,
        )
        accepted = self._accepted_attempt(source)
        if (
            accepted is None
            or accepted.attempt != plan.first_frame_attempt
            or plan.effective_continuity not in {"continue_previous", "from_shot"}
            or plan.mode != "i2v"
            or plan.hard_cut
        ):
            raise ProjectConflict(
                f"shot {shot.id}'s recorded first-frame source changed or is missing; "
                "re-plan this shot"
            )
        first_frame = (
            self.store.project_dir(project.id)
            / "shots"
            / source.id
            / "selected-last.jpg"
        )
        if not first_frame.is_file():
            raise ProjectConflict(
                f"shot {shot.id}'s recorded first frame is missing; re-plan this shot"
            )
        return first_frame

    def _generation_shot_context(
        self, project: Project, shot: ProjectShot
    ) -> dict[str, Any]:
        assert shot.plan is not None
        assert project.scene_plan is not None
        scene = project.scene_plan.scenes[shot.scene_index]
        context: dict[str, Any] = {
            "shot_id": shot.id,
            "scene_heading": scene.heading,
            "beat": shot.beat,
            "characters": list(shot.characters),
            "duration": shot.duration,
            "dialogue": list(shot.dialogue),
            "screen_text": list(shot.screen_text),
            "shot_design": shot.shot_design,
            "prompt_brief": shot.prompt_brief,
            "continuity": shot.plan.effective_continuity,
            "from_shot": shot.from_shot,
            "prompt_feedback": None,
        }
        if shot.continuity_warning:
            context["continuity_note"] = shot.continuity_warning
        return context

    def _get_h3(self) -> Any:
        if self._h3 is None:
            self._h3 = self.h3_factory(self.settings)
        return self._h3

    # -------------------------------------------------------------------- mix

    async def mix(self, project_id: str) -> Project:
        async with self._lock(project_id):
            project = self.store.load(project_id)
            self._ensure_no_active_job(project)
            self._validate_mix(project)
            result = await self._mix(project)
            result.revision += 1
            result.updated_at = time.time()
            self.store.save(result)
            self.store.write_report(result)
            return result

    def _validate_mix(self, project: Project) -> None:
        if not project.shots:
            raise ProjectConflict("mix requires at least one shot")
        for shot in project.shots:
            if shot.plan_stale or shot.plan is None:
                raise ProjectConflict(
                    f"shot {shot.id} needs a current plan before mix"
                )
            if shot.stale:
                raise ProjectConflict(
                    f"shot {shot.id} is stale; accept a current attempt before mix"
                )
            if self._accepted_attempt(shot) is None:
                raise ProjectConflict(
                    f"shot {shot.id} needs a current accepted selected attempt before mix"
                )

    async def _mix(self, project: Project) -> Project:
        self._validate_mix(project)
        directory = self.store.project_dir(project.id)
        selected_reports: list[ShotQualityReport] = []
        selected_shots: list[FilmShot] = []
        for shot in project.shots:
            attempt = self._accepted_attempt(shot)
            assert attempt is not None and shot.plan is not None
            clip = self.store.media_path(project.id, attempt.clip)
            report = await asyncio.to_thread(
                self.inspector,
                clip,
                name=f"{shot.id}-attempt-{attempt.attempt:02}",
                allow_silent=True,
                allow_static=shot.allow_static,
            )
            selected_reports.append(report)
            selected_shots.append(
                FilmShot(
                    prompt=shot.plan.prompt,
                    duration=shot.plan.duration,
                    original_db=0,
                    allow_static=shot.allow_static,
                )
            )

        film = FilmProject(title=project.title, shots=selected_shots)
        master = directory / "master.mp4"
        await asyncio.to_thread(self.mixer, film, selected_reports, master)
        final = await asyncio.to_thread(
            self.inspector,
            master,
            name="master",
            contact_sheet_out=directory / "master.jpg",
            allow_static=True,
        )
        project.master = ProjectMaster(
            clip="master.mp4",
            contact_sheet="master.jpg",
            technical=asdict(final),
        )
        project.status = "complete"
        project.updated_at = time.time()
        return project

    # ----------------------------------------------------------------- accept

    async def accept(
        self,
        project_id: str,
        shot_id: str,
        *,
        attempt: int | None = None,
        override_review: bool = False,
    ) -> Project:
        lock = self._lock(project_id)
        if lock.locked():
            raise ProjectConflict(f"project {project_id} has an active job")
        async with lock:
            project = self.store.load(project_id)
            self._ensure_no_active_job(project)
            _, shot = self._find_shot(project, shot_id)
            if attempt is None:
                if not shot.attempts:
                    raise ProjectNotFound(f"shot {shot_id} has no attempts")
                attempt_no = shot.attempts[-1].attempt
            else:
                attempt_no = attempt
            selected = next(
                (item for item in shot.attempts if item.attempt == attempt_no), None
            )
            if selected is None:
                raise ProjectNotFound(
                    f"attempt not found for shot {shot_id}: {attempt_no}"
                )
            if selected.state_revision != shot.state_revision:
                raise ProjectConflict(
                    f"attempt {attempt_no} is stale; generate against the "
                    "current shot state"
                )
            if not selected.technical_pass:
                raise ProjectConflict(
                    f"attempt {attempt_no} failed the technical gate and "
                    "cannot be accepted"
                )
            review = selected.review
            review_blocked = (
                review.get("accepted") is not True
                or float(review.get("score", 0.0)) < self.score_threshold
            )
            if review_blocked and not override_review:
                raise ProjectConflict(
                    f"attempt {attempt_no} was rejected or scored below "
                    f"{self.score_threshold}; override_review=True is required"
                )

            directory = self.store.project_dir(project.id)
            recorded_clip = Path(selected.clip)
            clip = (
                recorded_clip
                if recorded_clip.is_absolute()
                else directory / recorded_clip
            )
            shot_dir = directory / "shots" / shot.id
            selected_last = shot_dir / "selected-last.jpg"
            temporary_frame = shot_dir / f"selected-last-{uuid.uuid4().hex}.tmp.jpg"
            persisted = project.model_copy(deep=True)
            previous_attempt = shot.selected_attempt
            try:
                # Never let a partial decode touch the frame used by the
                # current selection; ffmpeg runs outside the event loop.
                await asyncio.to_thread(extract_last_frame, clip, temporary_frame)
                self._archive_completed(project, project, "accept after completion")
                for item in shot.attempts:
                    item.accepted = item.attempt == selected.attempt
                shot.selected_attempt = selected.attempt
                shot.status = "accepted"
                shot.stale = False
                if previous_attempt != selected.attempt:
                    self._invalidate_frame_dependents(project, {shot.id})
                project.revision += 1
                project.updated_at = time.time()
                # Save first: a metadata failure leaves the previous frame untouched.
                self.store.save(project)
            except Exception:
                temporary_frame.unlink(missing_ok=True)
                raise
            try:
                temporary_frame.replace(selected_last)
            except Exception:
                # The old frame is still in place; restore its matching metadata too.
                temporary_frame.unlink(missing_ok=True)
                self.store.save(persisted)
                raise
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
