"""Studio project orchestration, chat previews, jobs, production, and mixing.

HTTP routes intentionally live outside this module. The service keeps project
edits synchronous and runs jobs as asyncio tasks while persisting observable
state in project.json.
"""

from __future__ import annotations

import asyncio
import json
import logging
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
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
from .film_edit import Finish as EditFinish
from .film_edit import finish as render_edit
from .film_mix import mix as mix_film
from .film_project import Actor as FilmActor
from .film_project import ColorGrade as FilmColorGrade
from .film_project import Speech as FilmDialogue
from .film_project import Project as FilmProject
from .film_project import Shot as FilmShot
from .film_project import Sound as FilmSound
from .film_sound import soundtrack as build_sound
from .h3 import H3Error, build_h3, clamp_plan
from .media import extract_last_frame
from .project_store import ProjectStore, _atomic_write_json
from .task_import import import_task as import_task_from_report
from .projects import (
    ChatMessage,
    Project,
    ProjectAttempt,
    ProjectChanges,
    ProjectConflict,
    ProjectEdit,
    ProjectError,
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


@dataclass
class _MixTransaction:
    token: str
    persisted: Project
    archive: Path | None
    stage_clip: Path
    stage_sheet: Path
    recovery_path: Path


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
        self._pending_mix: dict[str, _MixTransaction] = {}
        self._mix_archives: dict[str, Path | None] = {}
        self._recover_mix_transactions()
        self._recover_interrupted_jobs()
        self._recover_terminal_reports()

    # ------------------------------------------------------------- basic CRUD

    def create_project(self, title: str, script: str) -> Project:
        return self.store.create_project(title, script)

    def import_task(self, task_id: str) -> Project:
        """Import an existing task report/media as a new editable Studio project."""
        return import_task_from_report(self.store, task_id)

    async def cancel_job(self, project_id: str) -> Project:
        """Cancel the active project job, or mark an orphaned job failed."""
        project = self.store.load(project_id)
        job = project.active_job
        if job is None:
            return project
        task = self._tasks.get(project_id)
        if task is not None and not task.done():
            task.cancel()
            try:
                await asyncio.wait_for(asyncio.shield(task), timeout=8)
            except (asyncio.CancelledError, asyncio.TimeoutError):
                pass
            except Exception:
                log.exception("error while cancelling project %s job", project_id)
        else:
            self._record_job_failure(project_id, job.id, asyncio.CancelledError())
        return self.store.load(project_id)

    async def delete_project(self, project_id: str) -> None:
        """Cancel any active job and delete the Studio project directory."""
        self.store.load(project_id)
        await self.cancel_job(project_id)
        self.store.delete_project(project_id)
        self._locks.pop(project_id, None)
        self._tasks.pop(project_id, None)

    def get_project(self, project_id: str) -> Project:
        return self.store.load(project_id)

    def list_projects(self) -> list[dict[str, Any]]:
        return self.store.list_projects()

    def save_reference(
        self,
        project_id: str,
        *,
        kind: str,
        target: str,
        image_bytes: bytes,
    ) -> Project:
        if kind not in {"actor", "costume", "scene"}:
            raise ProjectValidationError(f"unsupported reference kind: {kind}")
        cleaned = target.strip()
        if not cleaned or len(cleaned) > 80:
            raise ProjectValidationError("reference target must be 1..80 characters")
        if not image_bytes or len(image_bytes) > 8 * 1024 * 1024:
            raise ProjectValidationError("reference image must be non-empty and <= 8 MiB")
        from io import BytesIO
        from PIL import Image

        try:
            with Image.open(BytesIO(image_bytes)) as img:
                fmt = (img.format or "").upper()
                if fmt not in {"PNG", "JPEG"}:
                    raise ProjectValidationError("reference image must be PNG or JPEG")
                if img.width * img.height > 16_000_000:
                    raise ProjectValidationError("reference image exceeds 16 MP")
        except ProjectValidationError:
            raise
        except Exception as exc:
            raise ProjectValidationError(f"invalid reference image: {exc}") from exc

        ext = "png" if fmt == "PNG" else "jpg"
        safe = re.sub(r"[^a-zA-Z0-9_-]+", "_", cleaned).strip("_") or "item"
        rel = f"references/{kind}-{safe}.{ext}"

        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        dest = self.store.media_path(project_id, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(image_bytes)
        bucket = {"actor": project.references.actors, "costume": project.references.costumes, "scene": project.references.scenes}[kind]
        bucket[cleaned] = rel
        project.revision += 1
        project.updated_at = time.time()
        self.store.save(project)
        return project

    def delete_reference(self, project_id: str, *, kind: str, target: str) -> Project:
        if kind not in {"actor", "costume", "scene"}:
            raise ProjectValidationError(f"unsupported reference kind: {kind}")
        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        bucket = {"actor": project.references.actors, "costume": project.references.costumes, "scene": project.references.scenes}[kind]
        removed = bucket.pop(target, None)
        if removed is not None:
            for shot in project.shots:
                if shot.reference_first_frame == removed:
                    shot.reference_first_frame = None
                if shot.reference_last_frame == removed:
                    shot.reference_last_frame = None
        project.revision += 1
        project.updated_at = time.time()
        self.store.save(project)
        return project

    async def render_previs(
        self,
        project_id: str,
        shot_id: str,
        *,
        bind_frames: bool = False,
        bob_executable: str | None = None,
    ) -> Project:
        from .film_previs_bob import find_bob
        from .film_previs_bob import render as render_bob_previs

        async with self._lock(project_id):
            project = self.store.load(project_id)
            self._ensure_no_active_job(project)
            _, shot = self._find_shot(project, shot_id)
            try:
                bob_bin = find_bob(bob_executable)
            except FileNotFoundError as exc:
                raise ProjectConflict(str(exc)) from exc

            out_start = self.store.media_path(
                project_id, f"shots/{shot.id}/previs/start.png"
            )
            out_dir = out_start.parent
            out_dir.mkdir(parents=True, exist_ok=True)

            cast_payload: dict[str, Any] = {}
            chars = list(shot.characters) or ["Subject"]
            for idx, name in enumerate(chars):
                offset_x = (idx - (len(chars) - 1) / 2.0) * 1.4
                cast_payload[name] = {
                    "start": [offset_x - 0.4, 0.0, 0.0],
                    "end": [offset_x + 0.4, 0.0, 0.0],
                }
            design = f"{shot.shot_design} {shot.plan.prompt if shot.plan else ''}".lower()
            cam_start = [0.0, -6.0, 1.6]
            cam_end = [0.0, -4.5, 1.6]
            if "pull out" in design or "dolly out" in design:
                cam_start, cam_end = [0.0, -4.0, 1.6], [0.0, -7.0, 1.7]
            elif "pan left" in design:
                cam_start, cam_end = [1.2, -5.5, 1.6], [-1.2, -5.5, 1.6]
            elif "pan right" in design:
                cam_start, cam_end = [-1.2, -5.5, 1.6], [1.2, -5.5, 1.6]
            elif "static" in design or "locked" in design:
                cam_start, cam_end = [0.0, -5.2, 1.6], [0.0, -5.2, 1.6]

            job_payload = {
                "out": str(out_dir.resolve()),
                "duration": shot.plan.duration if shot.plan else shot.duration,
                "camera": {
                    "lens_mm": 35.0,
                    "start": cam_start,
                    "end": cam_end,
                    "target": [0.0, 0.0, 1.0],
                },
                "cast": cast_payload,
            }
            await self._blocking_stage_call(render_bob_previs, job_payload, bob_bin)
            shot.previs_frames = {
                "start": f"shots/{shot.id}/previs/start.png",
                "middle": f"shots/{shot.id}/previs/middle.png",
                "end": f"shots/{shot.id}/previs/end.png",
            }
            if bind_frames:
                shot.reference_first_frame = shot.previs_frames["start"]
                shot.reference_last_frame = shot.previs_frames["end"]
                shot.state_revision += 1
            project.revision += 1
            project.updated_at = time.time()
            self.store.save(project)
            return project

    async def export_edit(
        self, project_id: str, settings: EditFinish
    ) -> Project:
        async with self._lock(project_id):
            project = self.store.load(project_id)
            self._ensure_no_active_job(project)
            if project.master is None or not project.master.clip:
                raise ProjectConflict("mix the project master before exporting an edit")
            source = self.store.media_path(project_id, project.master.clip)
            if not source.is_file():
                raise ProjectConflict("master clip file is missing")
            selected_shots = []
            cuts = []
            cursor = 0
            for idx, shot in enumerate(project.shots, 1):
                attempt = self._accepted_attempt(shot)
                if attempt is None:
                    raise ProjectConflict(f"shot {shot.id} has no accepted attempt")
                dur_s = (shot.plan.duration if shot.plan else shot.duration) or 5
                frames = max(1, round(float(dur_s) * 24))
                cuts.append({"shot": idx, "start_frame": cursor, "frames": frames})
                cursor += frames
                selected_shots.append(
                    {
                        "camera": {"lens_mm": 50},
                        "selected": f"attempt-{attempt.attempt:02}",
                        "takes": [
                            {
                                "name": f"attempt-{attempt.attempt:02}",
                                "score": (attempt.review or {}).get("score"),
                            }
                        ],
                    }
                )
            master_frames = max(
                1,
                round(
                    float(project.master.technical.get("video_duration_s", cursor / 24))
                    * 24
                ),
            )
            if cuts:
                scale = master_frames / max(1, cursor)
                pos = 0
                for c in cuts:
                    c["start_frame"] = pos
                    c["frames"] = max(1, round(c["frames"] * scale))
                    pos += c["frames"]
                cuts[-1]["frames"] = max(1, master_frames - cuts[-1]["start_frame"])
            report = {
                "project": {
                    "title": project.title,
                    "shots": [{"camera": {"lens_mm": 50}} for _ in selected_shots],
                },
                "shots": [
                    {"selected": s["selected"], "takes": s["takes"]}
                    for s in selected_shots
                ],
                "timeline": {"frames": master_frames, "cuts": cuts},
                "master": {
                    "width": int(project.master.technical.get("width", 1280)),
                    "height": int(project.master.technical.get("height", 720)),
                },
            }
            edit_id = f"edit-{int(time.time())}-{uuid.uuid4().hex[:6]}"
            out_clip = self.store.media_path(project_id, f"edits/{edit_id}/film.mp4")
            out_dir = out_clip.parent
            out_dir.mkdir(parents=True, exist_ok=True)
            await self._blocking_stage_call(
                render_edit, source, out_dir, report, settings
            )
            project.edits.append(
                ProjectEdit(
                    id=edit_id,
                    clip=f"edits/{edit_id}/film.mp4",
                    settings=settings.model_dump(mode="json"),
                )
            )
            project.revision += 1
            project.updated_at = time.time()
            self.store.save(project)
            return project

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
        if project.status == "complete":
            self.store.withdraw_completed(project.id)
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

        if kind == "mix" and project.status == "complete":
            # Capture the completed project before queued/running job metadata can
            # change project.json. Media/report stay active until commit or rollback.
            self._mix_archives[project_id] = self.store.archive(
                project_id, "re-mix completed project", withdraw=False
            )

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
            persisted = project.model_copy(deep=True)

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
                if finished.kind == "mix":
                    self._commit_mix(result)
                else:
                    self.store.save(result)
                    if persisted.status == "complete" and result.status != "complete":
                        self.store.withdraw_completed(result.id)
            except asyncio.CancelledError as exc:
                transaction = self._pending_mix.pop(project_id, None)
                if transaction is not None:
                    shutil.rmtree(transaction.stage_clip.parent, ignore_errors=True)
                    transaction.recovery_path.unlink(missing_ok=True)
                self._mix_archives.pop(project_id, None)
                self._record_job_failure(project_id, job_id, exc)
                raise
            except Exception as exc:
                # A terminal-success write can fail before os.replace. Reload the
                # persisted running job and make one atomic failure-write attempt.
                log.exception("project %s job %s failed", project_id, job_id)
                self._record_job_failure(project_id, job_id, exc)

    def _record_job_failure(
        self, project_id: str, job_id: str, exc: BaseException
    ) -> None:
        latest = self.store.load(project_id)
        running = latest.active_job
        if running is None or running.id != job_id:
            return
        finished = running.model_copy(
            update={
                "status": "failed",
                "finished_at": time.time(),
                "error": (
                    "job cancelled"
                    if isinstance(exc, asyncio.CancelledError)
                    else redact_absolute_paths(str(exc))
                ),
            }
        )
        latest.active_job = None
        latest.last_job = finished
        latest.revision += 1
        latest.updated_at = finished.finished_at
        self.store.save(latest)

    @staticmethod
    def _recovery_child(
        directory: Path, root_name: str, value: Any, field: str
    ) -> Path:
        if (
            not isinstance(value, str)
            or not value
            or value in {".", ".."}
            or Path(value).name != value
        ):
            raise ProjectValidationError(f"invalid mix recovery {field}")
        try:
            resolved_directory = directory.resolve()
            root = (directory / root_name).resolve()
            candidate = (root / value).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ProjectValidationError(f"invalid mix recovery {field}") from exc
        if (
            root == resolved_directory
            or resolved_directory not in root.parents
            or candidate.parent != root
        ):
            raise ProjectValidationError(f"invalid mix recovery {field}")
        return candidate

    def _recover_mix_transactions(self) -> None:
        """Resolve any crash window between media/report and project publication."""
        for summary in self.store.list_projects():
            project = self.store.load(summary["id"])
            directory = self.store.project_dir(project.id)
            for recovery_path in directory.glob(".mix-*.json"):
                try:
                    payload = json.loads(recovery_path.read_text(encoding="utf-8"))
                    archive_name = payload.get("archive")
                    archive = (
                        self._recovery_child(directory, "archive", archive_name, "archive")
                        if archive_name is not None
                        else None
                    )
                    stage_name = payload.get("stage")
                    stage = (
                        self._recovery_child(directory, ".staging", stage_name, "stage")
                        if stage_name is not None
                        else None
                    )
                    committed = bool(
                        project.status == "complete"
                        and project.active_job is None
                        and project.revision == payload.get("revision")
                        and project.master is not None
                        and project.master.created_at == payload.get("master_created_at")
                    )
                    if committed:
                        if not self.store.report_matches(project):
                            self.store.write_report(project)
                    else:
                        self._rollback_mix_media(directory, archive)
                    if stage is not None:
                        shutil.rmtree(stage, ignore_errors=True)
                    recovery_path.unlink(missing_ok=True)
                except (OSError, ValueError, TypeError, ProjectError) as exc:
                    log.error(
                        "could not recover mix transaction %s: %s", recovery_path, exc
                    )

    def _recover_terminal_reports(self) -> None:
        """Repair durable reports for terminal mixes and withdraw stale ones."""
        for summary in self.store.list_projects():
            project = self.store.load(summary["id"])
            if project.active_job is not None:
                continue
            directory = self.store.project_dir(project.id)
            if project.status == "complete" and project.master is not None:
                try:
                    if not self.store.report_matches(project):
                        self.store.write_report(project)
                except Exception as exc:
                    log.error("could not recover report for %s: %s", project.id, exc)
                    project.status = "scene_ready"
                    project.master = None
                    if (
                        project.last_job is not None
                        and project.last_job.kind == "mix"
                        and project.last_job.status == "succeeded"
                    ):
                        project.last_job = project.last_job.model_copy(
                            update={
                                "status": "failed",
                                "finished_at": time.time(),
                                "error": "completed report recovery failed",
                            }
                        )
                    project.revision += 1
                    project.updated_at = time.time()
                    self.store.save(project)
                    self.store.withdraw_completed(project.id)
            elif project.status != "complete" and (directory / "report.json").exists():
                self.store.withdraw_completed(project.id)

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
        self.store.archive(persisted.id, reason, withdraw=False)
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
            was_complete = project.status == "complete"
            result = await self._plan_scene(project, replace=replace)
            result.revision += 1
            result.updated_at = time.time()
            self.store.save(result)
            if was_complete:
                self.store.withdraw_completed(project.id)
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
            self.store.archive(project.id, "replan scene", withdraw=False)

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
            was_complete = project.status == "complete"
            result = await self._plan_shot(project, shot_id)
            result.revision += 1
            result.updated_at = time.time()
            self.store.save(result)
            if was_complete:
                self.store.withdraw_completed(project.id)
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
        first_frame: Path | None = None
        if shot.continuity == "continue_previous":
            predecessor = project.shots[shot_index - 1] if shot_index > 0 else None
            accepted = self._accepted_attempt(predecessor)
            candidate_frame = (
                self._selected_frame_path(project.id, predecessor)
                if predecessor is not None and accepted is not None
                else None
            )
            if (
                predecessor is None
                or accepted is None
                or candidate_frame is None
                or not candidate_frame.is_file()
            ):
                effective_continuity = "hard_cut"
                continuity_note = (
                    "Previous accepted last frame file is missing; treated as a hard cut."
                    if accepted is not None
                    else _CONTINUITY_WARNING
                )
                log.warning("shot %s: %s", shot.id, continuity_note)
            else:
                source, source_attempt = predecessor, accepted
                first_frame = candidate_frame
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
            first_frame = self._selected_frame_path(project.id, source)
            if first_frame is None or not first_frame.is_file():
                raise ProjectValidationError(
                    f"shot {shot.id} cannot continue from {shot.from_shot!r}: "
                    "the accepted last frame file is missing"
                )

        base_clip: Path | None = None
        if source is not None and source_attempt is not None:
            base_clip = self.store.media_path(project.id, source_attempt.clip)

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
        shot.selected_frame = None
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
            except BaseException:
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

    def _next_attempt_number(self, project: Project, shot: ProjectShot) -> int:
        """Never reuse a number whose media survived shot removal or a crash."""
        numbers = {item.attempt for item in shot.attempts}
        shot_dir = self.store.project_dir(project.id) / "shots" / shot.id
        if shot_dir.is_dir():
            for path in shot_dir.iterdir():
                match = re.match(r"^attempt-(\d+)(?:\.|-)", path.name)
                if match:
                    numbers.add(int(match.group(1)))
        return max(numbers, default=0) + 1

    async def _generate(
        self, project: Project, shot_id: str, *, seed: int | None = None
    ) -> Project:
        shot_index, shot = self._find_shot(project, shot_id)
        self._validate_generate(project, shot_id)
        assert shot.plan is not None
        was_complete = project.status == "complete"
        self._archive_completed(project, project, "generate after completion")
        shot.status = "generating"
        project.updated_at = time.time()
        self.store.save(project)
        if was_complete:
            self.store.withdraw_completed(project.id)
        attempt_record: ProjectAttempt | None = None
        clip_path: Path | None = None
        sheet_path: Path | None = None
        try:
            first_frame = self._recorded_first_frame(project, shot)
            effective_mode = shot.plan.mode
            if first_frame is None and shot.reference_first_frame:
                ref_path = self.store.media_path(project.id, shot.reference_first_frame)
                if not ref_path.is_file():
                    raise ProjectConflict(
                        f"shot {shot.id}'s reference first frame is missing"
                    )
                first_frame = ref_path
                effective_mode = "i2v"
            last_frame: Path | None = None
            if shot.reference_last_frame:
                last_path = self.store.media_path(project.id, shot.reference_last_frame)
                if not last_path.is_file():
                    raise ProjectConflict(
                        f"shot {shot.id}'s reference last frame is missing"
                    )
                last_frame = last_path
                effective_mode = "i2v"
            plan = clamp_plan(
                ShotPlan(
                    prompt=shot.plan.prompt,
                    mode=effective_mode,
                    first_frame=str(first_frame) if first_frame else None,
                    last_frame=str(last_frame) if last_frame else None,
                    duration=shot.plan.duration,
                    ratio=shot.plan.ratio,
                    resolution=shot.plan.resolution,
                    hard_cut=shot.plan.hard_cut,
                    rationale=shot.plan.rationale,
                ),
                self.settings,
            )
            attempt_no = self._next_attempt_number(project, shot)
            attempt_seed = (
                int(seed)
                if seed is not None
                else 1101 + shot_index * 100 + attempt_no
            )
            clip_relative = f"shots/{shot.id}/attempt-{attempt_no:02}.mp4"
            sheet_relative = f"shots/{shot.id}/attempt-{attempt_no:02}.jpg"
            clip_path = self.store.media_path(project.id, clip_relative)
            sheet_path = self.store.media_path(project.id, sheet_relative)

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
                clip = await h3.download(info.url, clip_path)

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
                contact_sheet_out=sheet_path,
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
        except BaseException as exc:
            if attempt_record is None:
                # A cancelled/failed download was never committed as an attempt.
                if clip_path is not None:
                    clip_path.unlink(missing_ok=True)
                if sheet_path is not None:
                    sheet_path.unlink(missing_ok=True)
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
        first_frame = self._selected_frame_path(project.id, source)
        if first_frame is None or not first_frame.is_file():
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
            self._commit_mix(result)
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

    @staticmethod
    async def _blocking_stage_call(func: Callable[..., Any], *args, **kwargs) -> Any:
        """Do not remove staging until a cancelled worker has actually stopped."""
        task = asyncio.create_task(asyncio.to_thread(func, *args, **kwargs))
        try:
            return await asyncio.shield(task)
        except asyncio.CancelledError:
            try:
                await task
            except BaseException:
                pass
            raise

    async def _mix(self, project: Project) -> Project:
        self._validate_mix(project)
        directory = self.store.project_dir(project.id)
        persisted = project.model_copy(deep=True)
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
            film_dialogue = []
            if project.sound.enable_dubbing and shot.dialogue:
                actor_name = shot.characters[0] if shot.characters else "Narrator"
                for line_idx, text in enumerate(shot.dialogue):
                    cleaned_line = text.strip()
                    if cleaned_line:
                        film_dialogue.append(
                            FilmDialogue(
                                actor=actor_name,
                                text=cleaned_line,
                                start=0.2 + line_idx * 1.2,
                            )
                        )
            selected_shots.append(
                FilmShot(
                    prompt=shot.plan.prompt,
                    duration=shot.plan.duration,
                    original_db=project.sound.original_db,
                    allow_static=shot.allow_static,
                    dialogue=film_dialogue,
                )
            )

        archive = self._mix_archives.pop(project.id, None)
        if archive is None and project.status == "complete":
            archive = self.store.archive(
                project.id, "re-mix completed project", withdraw=False
            )

        token = uuid.uuid4().hex
        stage_clip = self.store.media_path(
            project.id, f".staging/mix-{token}/master.mp4"
        )
        stage_sheet = self.store.media_path(
            project.id, f".staging/mix-{token}/master.jpg"
        )
        stage_dir = stage_clip.parent
        stage_clip.parent.mkdir(parents=True, exist_ok=True)
        film_actors: dict[str, FilmActor] = {}
        if project.scene_plan is not None:
            for ch in project.scene_plan.characters:
                film_actors[ch.id] = FilmActor(
                    appearance=ch.description or ch.name or ch.id
                )
        for s in selected_shots:
            for dl in s.dialogue:
                film_actors.setdefault(dl.actor, FilmActor(appearance=dl.actor))
        film_grade = (
            FilmColorGrade(**project.color_grade.model_dump())
            if project.color_grade is not None
            else None
        )
        film_sound = FilmSound(
            voices=dict(project.sound.voices),
            music=project.sound.music,
            music_db=project.sound.music_db,
            original_db=project.sound.original_db,
        )
        film = FilmProject(
            title=project.title,
            actors=film_actors,
            shots=selected_shots,
            color_grade=film_grade,
            sound=film_sound,
        )
        try:
            if (
                project.sound.music != "off"
                or project.sound.effects
                or any(s.dialogue for s in selected_shots)
            ):
                sound_dir = stage_dir / "sound"
                tracks, _ = await self._blocking_stage_call(
                    build_sound, film, selected_reports, sound_dir
                )
                film = film.model_copy(update={"tracks": tracks})
            await self._blocking_stage_call(
                self.mixer, film, selected_reports, stage_clip
            )
            final = await self._blocking_stage_call(
                self.inspector,
                stage_clip,
                name="master",
                contact_sheet_out=stage_sheet,
                allow_static=True,
            )
        except BaseException:
            shutil.rmtree(stage_clip.parent, ignore_errors=True)
            raise

        project.master = ProjectMaster(
            clip="master.mp4",
            contact_sheet="master.jpg",
            technical=asdict(final),
        )
        project.status = "complete"
        project.updated_at = time.time()
        self._pending_mix[project.id] = _MixTransaction(
            token=token,
            persisted=persisted,
            archive=archive,
            stage_clip=stage_clip,
            stage_sheet=stage_sheet,
            recovery_path=directory / f".mix-{token}.json",
        )
        return project

    def _commit_mix(self, project: Project) -> None:
        """Publish report and media, then expose terminal success atomically."""
        transaction = self._pending_mix[project.id]
        directory = self.store.project_dir(project.id)
        assert project.master is not None
        payload = {
            "token": transaction.token,
            "job_id": project.last_job.id if project.last_job else None,
            "revision": project.revision,
            "master_created_at": project.master.created_at,
            "archive": transaction.archive.name if transaction.archive else None,
            "stage": transaction.stage_clip.parent.name,
        }
        try:
            _atomic_write_json(transaction.recovery_path, payload)
            os.replace(transaction.stage_clip, directory / "master.mp4")
            os.replace(transaction.stage_sheet, directory / "master.jpg")
            # No successful job/complete project is saved before this durable write.
            self.store.write_report(project)
            self.store.save(project)
        except BaseException:
            # If rollback itself fails, leave the journal and staging in place so
            # startup recovery can retry instead of hiding the incomplete commit.
            self._rollback_mix_media(directory, transaction.archive)
            latest = self.store.load(project.id)
            if (
                latest.revision == project.revision
                and latest.status == "complete"
                and latest.master == project.master
            ):
                # Also handle a save wrapper that fails after os.replace.
                self.store.save(transaction.persisted)
            self._pending_mix.pop(project.id, None)
            shutil.rmtree(transaction.stage_clip.parent, ignore_errors=True)
            transaction.recovery_path.unlink(missing_ok=True)
            raise
        self._pending_mix.pop(project.id, None)
        shutil.rmtree(transaction.stage_clip.parent, ignore_errors=True)
        transaction.recovery_path.unlink(missing_ok=True)

    def _rollback_mix_media(self, directory: Path, archive: Path | None) -> None:
        if archive is not None:
            self.store.restore_archive_media(archive)
            return
        for name in ("report.json", "master.mp4", "master.jpg"):
            (directory / name).unlink(missing_ok=True)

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

            clip = self.store.media_path(project.id, selected.clip)
            frame_relative = f"shots/{shot.id}/attempt-{attempt_no:02}-last.jpg"
            previous_frame = shot.selected_frame
            if (
                previous_frame != frame_relative
                and self.store.media_path(project.id, frame_relative).exists()
            ):
                # A crashed earlier acceptance may have left an unreferenced
                # artifact. Never overwrite or trust it; make a fresh immutable one.
                frame_relative = (
                    f"shots/{shot.id}/attempt-{attempt_no:02}-last-"
                    f"{uuid.uuid4().hex}.jpg"
                )
            frame_path = self.store.media_path(project.id, frame_relative)
            previous_attempt = shot.selected_attempt
            was_complete = project.status == "complete"
            committed = False
            try:
                if previous_frame != frame_relative:
                    # The new artifact is not referenced until the single metadata
                    # save below. A crash can leave an orphan, never mixed provenance.
                    await asyncio.to_thread(extract_last_frame, clip, frame_path)
                self._archive_completed(project, project, "accept after completion")
                for item in shot.attempts:
                    item.accepted = item.attempt == selected.attempt
                shot.selected_attempt = selected.attempt
                shot.selected_frame = frame_relative
                shot.status = "accepted"
                shot.stale = False
                if previous_attempt != selected.attempt:
                    self._invalidate_frame_dependents(project, {shot.id})
                project.revision += 1
                project.updated_at = time.time()
                self.store.save(project)
                committed = True
                if was_complete:
                    self.store.withdraw_completed(project.id)
            except BaseException:
                if not committed and previous_frame != frame_relative:
                    try:
                        latest = self.store.load(project.id)
                        latest_shot = next(
                            (item for item in latest.shots if item.id == shot.id),
                            None,
                        )
                        committed = bool(
                            latest_shot is not None
                            and latest_shot.selected_attempt == selected.attempt
                            and latest_shot.selected_frame == frame_relative
                        )
                    except Exception:
                        # An unreadable ambiguous state must never trigger deletion.
                        log.warning(
                            "could not verify acceptance commit for %s/%s; preserving frame",
                            project.id,
                            shot.id,
                        )
                        committed = True
                    if not committed:
                        frame_path.unlink(missing_ok=True)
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
                dependent.selected_frame = None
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

    def _selected_frame_path(
        self, project_id: str, shot: ProjectShot | None
    ) -> Path | None:
        if shot is None:
            return None
        relative = getattr(shot, "selected_frame", None) or (
            f"shots/{shot.id}/selected-last.jpg"
        )
        return self.store.media_path(project_id, relative)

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
