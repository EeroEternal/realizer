"""Studio project orchestration, chat previews, jobs, production, and mixing.

HTTP routes intentionally live outside this module. The service keeps project
edits synchronous and runs jobs as asyncio tasks while persisting observable
state in project.json.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import logging
import math
import os
import re
import shutil
import time
import uuid
from dataclasses import asdict, dataclass
from collections.abc import Awaitable, Callable
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Literal
from weakref import WeakKeyDictionary

from pydantic import ValidationError

from .agent import AgentDirector, agent_session_scope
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
from .film_performance import analyze as analyze_performance
from .film_references import ImageReview, ReferenceAsset, _safe_id, keyframe_size
from .film_project import Actor as FilmActor
from .film_project import ColorGrade as FilmColorGrade
from .film_project import Speech as FilmDialogue
from .film_project import Project as FilmProject
from .film_project import Shot as FilmShot
from .film_project import Sound as FilmSound
from .film_sound import soundtrack as build_sound
from .h3 import H3Error, build_h3, clamp_plan
from .media import extract_frame_at, extract_last_frame
from .project_store import ProjectStore, _atomic_write_json
from .reference_ids import (
    extracted_frame_reference_id,
    is_synthetic_shot_reference,
    shot_frame_reference_id,
)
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
from .reference_views import (
    DEFAULT_REFERENCE_VIEWS,
    MAX_REFERENCE_IMAGES,
    ReferenceView,
    ensure_actor_views,
    ensure_project_reference_views,
    reference_image_views,
    reference_manifest,
)
from .scene import PlanShot, ShotReview
from .seedream import SeedreamClient
from .studio import ShotQualityReport, inspect_clip
from .workflow.adapters import (
    AgentImageReviewer,
    AgentKeyframePlanner,
    AgentReferencePlanner,
    AgentScenePlanner,
    AgentShotPlanner,
    AgentVideoReviewer,
    InspectionAdapter,
    SeedreamImageGenerator,
    VideoAdapter,
    _legacy_assets,
    _project_scene_plan,
    _script_plan,
    _shot_design,
    _shot_design_from_neutral,
)
from .workflow.engine import WorkflowEngine
from .workflow.models import (
    KeyframeMode,
    KeyframeSet,
    ShotState,
    VideoAttempt,
    WorkflowPause,
    WorkflowState,
)
from .workflow.policies import StudioPolicy
from .world import ShotPlan, WorldState

log = logging.getLogger(__name__)

_CONTINUITY_WARNING = "No previous accepted frame; treated as a hard cut."
_CHAT_HISTORY_LIMIT = 20
_CHAT_HISTORY_CHARS = 2000
_H3_GENERATION_LOCKS: WeakKeyDictionary[
    asyncio.AbstractEventLoop, asyncio.Lock
] = WeakKeyDictionary()


def _h3_generation_lock() -> asyncio.Lock:
    """Share one provider lock across every ProjectService on this event loop."""
    loop = asyncio.get_running_loop()
    lock = _H3_GENERATION_LOCKS.get(loop)
    if lock is None:
        lock = asyncio.Lock()
        _H3_GENERATION_LOCKS[loop] = lock
    return lock


_MAX_REFERENCE_BYTES = 8 * 1024 * 1024
_MAX_REFERENCE_PIXELS = 16_000_000
_REFERENCE_VIEW_ORDER = {
    view_id: index for index, view_id in enumerate(DEFAULT_REFERENCE_VIEWS)
}


def _reference_image_extension(image_bytes: bytes) -> str:
    """Validate an uploaded reference image and return its media suffix."""
    if not image_bytes or len(image_bytes) > _MAX_REFERENCE_BYTES:
        raise ProjectValidationError("reference image must be non-empty and <= 8 MiB")
    from io import BytesIO
    from PIL import Image

    try:
        with Image.open(BytesIO(image_bytes)) as img:
            fmt = (img.format or "").upper()
            if fmt not in {"PNG", "JPEG"}:
                raise ProjectValidationError("reference image must be PNG or JPEG")
            if img.width * img.height > _MAX_REFERENCE_PIXELS:
                raise ProjectValidationError("reference image exceeds 16 MP")
    except ProjectValidationError:
        raise
    except Exception as exc:
        raise ProjectValidationError(f"invalid reference image: {exc}") from exc
    return "png" if fmt == "PNG" else "jpg"


def _safe_media_name(value: str) -> str:
    return re.sub(r"[^a-zA-Z0-9_-]+", "_", value).strip("_") or "item"


def _reference_image_stem(actor_key: str) -> str:
    """Return a readable, collision-resistant media stem for an actor key.

    Names that are already safe and unambiguous keep their readable form (so
    ``wang`` still maps to ``wang-...``); names that lose information to
    sanitization get a short stable digest of the original key. This keeps CJK
    ids and ambiguous names such as ``"Li Na"`` / ``"Li_Na"`` on distinct
    paths instead of both collapsing to ``item`` / ``Li_Na``.
    """
    safe = _safe_media_name(actor_key)
    if safe != actor_key:
        digest = hashlib.sha256(actor_key.encode("utf-8")).hexdigest()[:10]
        return f"{safe}-{digest}"
    return safe


@dataclass
class _MixTransaction:
    token: str
    persisted: Project
    archive: Path | None
    stage_clip: Path
    stage_sheet: Path
    recovery_path: Path


@dataclass(frozen=True)
class GenerationInputs:
    """Resolved H3 inputs for one shot, computed when generation starts.

    ``mode`` is the effective Omni task name (``fl2va``/``ref2va``/``t2va``),
    not the advisory ``ShotPromptPlan.mode``.
    """

    mode: str
    first_frame: Path | None
    reference_images: list[Path]
    reference_manifest: str


class _LockedVideoGenerator:
    """Serialize the new-flow provider create/wait/download port like legacy."""

    def __init__(self, delegate: Any) -> None:
        self.delegate = delegate

    async def generate_video(self, **kwargs: Any) -> Any:
        async with _h3_generation_lock():
            return await self.delegate.generate_video(**kwargs)


class _StudioMixPort:
    """Adapt the shared mixer command to Studio's transactional master pipeline."""

    def __init__(self, operation: Callable[[], Awaitable[Project]]) -> None:
        self.operation = operation

    async def mix(self, *, state: WorkflowState, out_path: Path) -> None:
        del state, out_path  # Studio owns sound settings and atomic staging paths.
        await self.operation()


_WORKFLOW_PATH_RECORD_KEYS = {
    "accepted_path",
    "clip_path",
    "contact_sheet_path",
    "image_path",
    "last_frame",
    "selected_frame",
    "selected_last_frame",
}


def _absolute_workflow_path(project_dir: Path, value: str | None) -> str | None:
    if not value:
        return None
    path = Path(value)
    if not path.is_absolute():
        path = project_dir / path
    return str(path.resolve())


def _stored_workflow_path(project_dir: Path, value: str | None) -> str | None:
    if not value:
        return None
    path = Path(value)
    try:
        return path.resolve().relative_to(project_dir.resolve()).as_posix()
    except ValueError:
        return str(path)


def _workflow_records(
    value: Any, converter: Callable[[str], str | None]
) -> Any:
    """Convert only known media fields in attempt/technical dictionaries."""
    if isinstance(value, dict):
        return {
            key: (
                converter(item)
                if key in _WORKFLOW_PATH_RECORD_KEYS
                and isinstance(item, str)
                and item
                else _workflow_records(item, converter)
            )
            for key, item in value.items()
        }
    if isinstance(value, list):
        return [_workflow_records(item, converter) for item in value]
    return value


def _absolute_shot_plan(project_dir: Path, plan: ShotPlan | None) -> ShotPlan | None:
    if plan is None:
        return None
    absolute = lambda value: _absolute_workflow_path(project_dir, value)
    return plan.model_copy(
        deep=True,
        update={
            "first_frame": absolute(plan.first_frame),
            "last_frame": absolute(plan.last_frame),
            "reference_images": [absolute(item) for item in plan.reference_images],
            "reference_videos": [absolute(item) for item in plan.reference_videos],
            "reference_audios": [absolute(item) for item in plan.reference_audios],
        },
    )


def _stored_shot_plan(project_dir: Path, plan: ShotPlan | None) -> ShotPlan | None:
    if plan is None:
        return None
    stored = lambda value: _stored_workflow_path(project_dir, value)
    return plan.model_copy(
        deep=True,
        update={
            "first_frame": stored(plan.first_frame),
            "last_frame": stored(plan.last_frame),
            "reference_images": [stored(item) for item in plan.reference_images],
            "reference_videos": [stored(item) for item in plan.reference_videos],
            "reference_audios": [stored(item) for item in plan.reference_audios],
        },
    )


def _absolute_keyframes(
    project_dir: Path, keyframes: KeyframeSet | None
) -> KeyframeSet | None:
    if keyframes is None:
        return None
    absolute = lambda value: _absolute_workflow_path(project_dir, value)
    return keyframes.model_copy(
        deep=True,
        update={
            "first_frame": absolute(keyframes.first_frame),
            "last_frame": absolute(keyframes.last_frame),
            "attempts": _workflow_records(keyframes.attempts, absolute),
        },
    )


def _stored_keyframes(
    project_dir: Path, keyframes: KeyframeSet | None
) -> KeyframeSet | None:
    if keyframes is None:
        return None
    stored = lambda value: _stored_workflow_path(project_dir, value)
    return keyframes.model_copy(
        deep=True,
        update={
            "first_frame": stored(keyframes.first_frame),
            "last_frame": stored(keyframes.last_frame),
            "attempts": _workflow_records(keyframes.attempts, stored),
        },
    )


def _keyframes_commit_changed(
    existing: KeyframeSet | None, current: KeyframeSet | None
) -> bool:
    """Compare committed media, never transient attempt/review checkpoints.

    New engine commits carry an increasing counter. A pre-counter Studio
    keyframe set is still treated as committed when it is cleared, and its first
    successful engine replacement advances from zero to one.
    """
    if existing is not None and current is not None:
        return existing.committed_revision != current.committed_revision
    was_committed = existing is not None and bool(
        existing.committed_revision or existing.first_frame or existing.last_frame
    )
    is_committed = current is not None and current.committed_revision > 0
    return was_committed != is_committed


class StudioStateAdapter:
    """Map canonical neutral workflow state to the additive Studio document.

    Engine paths are absolute while a command runs. Persisted project media stays
    project-relative, and all legacy fields not owned by the neutral model are
    copied from the current shot/attempt. Shots without keyframes stay on their
    legacy route and are never destructively migrated.
    """

    def __init__(self, store: ProjectStore) -> None:
        self.store = store

    @staticmethod
    def _scene_asset_id(project: Project, owner: str) -> str:
        image_id = "wide"
        if project.reference_plan is not None and owner.isdigit():
            planned = next(
                (
                    scene
                    for scene in project.reference_plan.scenes
                    if scene.scene_index == int(owner)
                ),
                None,
            )
            if planned is not None and planned.images:
                image_id = planned.images[0].id
        return f"scene:{owner}:{image_id}"

    @classmethod
    def _scene_assets(cls, project: Project) -> list[ReferenceAsset]:
        assets: list[ReferenceAsset] = []
        for owner, recorded in project.references.scenes.items():
            assets.append(
                ReferenceAsset(
                    id=cls._scene_asset_id(project, owner),
                    kind="scene",
                    owner=owner,
                    prompt=f"Scene {owner} reference",
                    path=recorded,
                    review=ImageReview(accepted=True, score=100),
                    attempts=[],
                )
            )
        return assets

    def _attempt_last_frame(self, project: Project, source: ProjectShot) -> str | None:
        """Resolve a last frame, extracting it from a reviewed clip if needed.

        Selection precedence: explicit selected attempt, latest reviewed and
        technically passed attempt, then older accepted attempts. Extraction is
        a cache write; it does not adopt the video attempt.
        """
        candidates: list[ProjectAttempt] = []
        if source.selected_attempt is not None:
            selected = next(
                (item for item in source.attempts if item.attempt == source.selected_attempt),
                None,
            )
            if selected is not None and selected.accepted:
                candidates.append(selected)
        for attempt in sorted(
            source.attempts, key=lambda item: item.attempt, reverse=True
        ):
            review = attempt.review if isinstance(attempt.review, dict) else {}
            if attempt.technical_pass and review.get("accepted"):
                candidates.append(attempt)
        for attempt in sorted(
            source.attempts, key=lambda item: item.attempt, reverse=True
        ):
            if attempt.accepted:
                candidates.append(attempt)
        seen: set[int] = set()
        for attempt in candidates:
            if attempt.attempt in seen:
                continue
            seen.add(attempt.attempt)
            candidate = f"shots/{source.id}/attempt-{attempt.attempt:02d}-last.jpg"
            path = self.store.media_path(project.id, candidate)
            if path.is_file():
                return candidate
            review = attempt.review if isinstance(attempt.review, dict) else {}
            if not (
                attempt.technical_pass
                and review.get("accepted")
                and attempt.clip
            ):
                continue
            try:
                clip = self.store.media_path(project.id, attempt.clip)
                if not clip.is_file():
                    continue
                extract_last_frame(clip, path)
            except Exception:
                continue
            if path.is_file():
                return candidate
        return None

    def _shot_reference_frame(
        self, project: Project, source: ProjectShot, frame: str
    ) -> str | None:
        """Resolve an earlier shot frame for keyframe position references."""
        if frame == "last":
            if source.keyframes is not None and source.keyframes.last_frame:
                return source.keyframes.last_frame
            if source.selected_frame:
                return source.selected_frame
            return self._attempt_last_frame(project, source)
        if source.keyframes is not None and source.keyframes.first_frame:
            return source.keyframes.first_frame
        if source.selected_frame:
            return source.selected_frame
        return None

    def _shot_reference_assets(self, project: Project) -> list[ReferenceAsset]:
        assets: list[ReferenceAsset] = []
        for source in project.shots:
            for frame in ("first", "last"):
                asset_id = shot_frame_reference_id(source.id, frame)
                frame_path = self._shot_reference_frame(project, source, frame)
                if not frame_path:
                    continue
                path = self.store.media_path(project.id, frame_path)
                if not path.is_file():
                    continue
                label = "first" if frame == "first" else "last"
                assets.append(
                    ReferenceAsset(
                        id=asset_id,
                        kind="scene",
                        owner=source.id,
                        prompt=f"{label.capitalize()}-frame position reference from shot {source.id}",
                        path=str(path.resolve()),
                        review=ImageReview(accepted=True, score=100),
                        attempts=[],
                    )
                )
        return assets

    def from_project(self, project: Project) -> WorkflowState:
        root = self.store.project_dir(project.id)
        absolute = lambda value: _absolute_workflow_path(root, value)
        actor_views = {
            f"character:{actor}:{view.id}": view
            for actor, views in project.references.actor_views.items()
            for view in views
        }
        stale_ids = {
            asset_id
            for asset_id, view in actor_views.items()
            if view.stale and view.source == "generated"
        }
        references: list[ReferenceAsset] = []
        for asset in project.reference_assets:
            if asset.kind == "scene" and asset.id == self._scene_asset_id(
                project, asset.owner
            ):
                recorded = project.references.scenes.get(str(asset.owner))
                if not recorded or absolute(recorded) != absolute(asset.path):
                    # The legacy scene slot owns replacement/deletion for its
                    # matching planned asset, just as actor views do.
                    continue
            view = actor_views.get(asset.id)
            if view is not None:
                # Existing imports/deletions/edits remain authoritative. The
                # canonical review history is reusable only for the same media.
                if not view.image or asset.id in stale_ids:
                    continue
                if absolute(view.image) != absolute(asset.path):
                    continue
            updated = asset.model_copy(
                deep=True,
                update={
                    "path": absolute(asset.path),
                    "prompt": view.prompt if view is not None else asset.prompt,
                    "attempts": _workflow_records(asset.attempts, absolute),
                },
            )
            references.append(updated)
        known = {asset.id for asset in references}
        for asset in [*_legacy_assets(self.store, project), *self._scene_assets(project)]:
            if asset.id not in known and asset.id not in stale_ids:
                asset = asset.model_copy(
                    deep=True,
                    update={
                        "path": absolute(asset.path),
                        "attempts": _workflow_records(asset.attempts, absolute),
                    },
                )
                references.append(asset)
                known.add(asset.id)

        for asset in self._shot_reference_assets(project):
            if asset.id not in {item.id for item in references}:
                references.append(asset)
        shots: list[ShotState] = []
        for shot in project.shots:
            plan = None
            if shot.plan is not None:
                plan = ShotPlan(
                    prompt=shot.plan.prompt,
                    mode=shot.plan.mode,
                    first_frame=absolute(
                        shot.keyframes.first_frame
                        if shot.keyframes is not None
                        else shot.reference_first_frame
                    ),
                    last_frame=absolute(
                        shot.keyframes.last_frame
                        if shot.keyframes is not None
                        and shot.keyframes.mode == "first_last"
                        else None
                    ),
                    duration=shot.plan.duration,
                    ratio=shot.plan.ratio,
                    resolution=shot.plan.resolution,
                    hard_cut=shot.plan.hard_cut,
                    rationale=shot.plan.rationale,
                )
            attempts = [
                VideoAttempt(
                    attempt=attempt.attempt,
                    seed=attempt.seed,
                    task=attempt.task,
                    clip=absolute(attempt.clip),
                    contact_sheet=absolute(attempt.contact_sheet),
                    technical=_workflow_records(attempt.technical, absolute),
                    technical_pass=attempt.technical_pass,
                    plan=_absolute_shot_plan(root, attempt.plan),
                    storyboard_prompt=attempt.storyboard_prompt,
                    review=ShotReview.model_validate(attempt.review)
                    if attempt.review
                    else None,
                    accepted=attempt.accepted,
                    error=attempt.error,
                )
                for attempt in shot.attempts
            ]
            status = shot.workflow_status
            if shot.keyframes is None and status == "needs_keyframes":
                status = {
                    "accepted": "accepted",
                    "failed": "failed",
                    "reviewed": "video_reviewed",
                }.get(shot.status, "needs_keyframes")
            shots.append(
                ShotState(
                    **_shot_design(shot),
                    scene_index=shot.scene_index,
                    scene_reference_shots=list(shot.scene_reference_shots),
                    keyframes=_absolute_keyframes(root, shot.keyframes),
                    plan=plan,
                    storyboard_prompt=shot.storyboard_prompt,
                    attempts=attempts,
                    selected_attempt=shot.selected_attempt,
                    status=status,
                )
            )
        pause = project.workflow_pause
        if pause is not None:
            pause = pause.model_copy(
                deep=True,
                update={
                    "attempt_history": _workflow_records(
                        pause.attempt_history, absolute
                    )
                },
            )
        return WorkflowState(
            project_id=project.id,
            title=project.title,
            scene_plan=_script_plan(project),
            reference_plan=project.reference_plan,
            references=references,
            shots=shots,
            status=(
                "complete"
                if project.status == "complete" and project.workflow_status == "running"
                else project.workflow_status
            ),
            gate=project.workflow_gate,
            pause=pause,
            revision=project.revision,
        )

    def load(self, project_id: str) -> WorkflowState:
        return self.from_project(self.store.load(project_id))

    def save(self, state: WorkflowState) -> None:
        project = self.project(state, self.store.load(state.project_id))
        self.store.save(project)

    def _project_attempt(
        self,
        root: Path,
        attempt: VideoAttempt,
        state_revision: int,
        existing: ProjectAttempt | None,
    ) -> ProjectAttempt:
        stored = lambda value: _stored_workflow_path(root, value)
        technical = _workflow_records(attempt.technical, stored)
        performance = technical.pop("performance", None)
        data = existing.model_dump(mode="python") if existing is not None else {}
        data.update(
            {
                "attempt": attempt.attempt,
                "seed": attempt.seed or 0,
                "clip": stored(attempt.clip) or "",
                "contact_sheet": stored(attempt.contact_sheet),
                "state_revision": (
                    existing.state_revision if existing is not None else state_revision
                ),
                "technical": technical,
                "technical_pass": attempt.technical_pass,
                "review": attempt.review.model_dump(mode="json")
                if attempt.review
                else {},
                "performance": performance
                if performance is not None
                else (existing.performance if existing is not None else {}),
                "accepted": attempt.accepted,
                "task": attempt.task,
                "plan": _stored_shot_plan(root, attempt.plan),
                "storyboard_prompt": attempt.storyboard_prompt,
                "error": attempt.error,
                "generation_mode": (
                    existing.generation_mode if existing is not None else "fl2va"
                ),
            }
        )
        return ProjectAttempt.model_validate(data)

    def _project_shot(
        self,
        root: Path,
        shot: ShotState,
        existing: ProjectShot | None,
        gate,
    ) -> ProjectShot:
        keyframes = _stored_keyframes(root, shot.keyframes)
        legacy = (
            existing is not None
            and existing.keyframes is None
            and keyframes is None
        )
        plan = None
        if legacy:
            plan = existing.plan
        elif shot.plan is not None:
            old_plan = existing.plan if existing is not None else None
            plan = ShotPromptPlan(
                prompt=shot.plan.prompt,
                mode=shot.plan.mode,
                duration=shot.plan.duration or shot.duration,
                ratio=shot.plan.ratio or "16:9",
                resolution=shot.plan.resolution or "768P",
                hard_cut=shot.plan.hard_cut,
                rationale=shot.plan.rationale,
                effective_continuity=shot.continuity,
                first_frame_source=(
                    old_plan.first_frame_source if old_plan is not None else None
                ),
                first_frame_attempt=(
                    old_plan.first_frame_attempt if old_plan is not None else None
                ),
            )
        keyframes_changed = _keyframes_commit_changed(
            existing.keyframes if existing is not None else None, keyframes
        )
        plan_replaced = not legacy and plan is not None and (
            existing is None or existing.plan != plan
        )
        revision = existing.state_revision if existing is not None else 0
        if keyframes_changed or plan_replaced:
            revision += 1
        existing_attempts = (
            {attempt.attempt: attempt for attempt in existing.attempts}
            if existing is not None
            else {}
        )
        attempts = [
            self._project_attempt(
                root, attempt, revision, existing_attempts.get(attempt.attempt)
            )
            for attempt in shot.attempts
        ]
        data = existing.model_dump(mode="python") if existing is not None else {}
        status = existing.status if legacy else {
            "needs_keyframes": "needs_plan",
            "keyframes_reviewed": "needs_plan",
            "needs_prompt": "needs_plan",
            "prompt_ready": "planned",
            "needs_video": "generating",
            "video_reviewed": "reviewed",
            "accepted": "accepted",
            "failed": "failed",
        }[shot.status]
        stale = existing.stale if existing is not None else False
        if keyframes_changed or plan_replaced:
            stale = bool(attempts)
        if (
            existing is not None
            and existing.selected_attempt is not None
            and shot.selected_attempt is None
        ):
            stale = True
        if shot.status == "accepted":
            stale = False
        plan_stale = existing.plan_stale if existing is not None else False
        if keyframes_changed:
            plan_stale = keyframes is None
        if plan is not None:
            plan_stale = False
        data.update(
            {
                **_shot_design_from_neutral(shot),
                "scene_index": shot.scene_index,
                "plan": plan,
                "storyboard_prompt": shot.storyboard_prompt,
                "attempts": attempts,
                "selected_attempt": shot.selected_attempt,
                "selected_frame": (
                    None if shot.selected_attempt is None else data.get("selected_frame")
                ),
                "status": status,
                "state_revision": revision,
                "plan_stale": plan_stale,
                "stale": stale,
                "keyframes": keyframes,
                "workflow_status": shot.status,
                "workflow_gate": (
                    gate if gate is not None and gate.shot_id == shot.id else None
                ),
            }
        )
        return ProjectShot.model_validate(data)

    def project(self, state: WorkflowState, project: Project) -> Project:
        """Project neutral state onto ``project`` without saving or bumping revisions."""
        root = self.store.project_dir(project.id)
        existing = {shot.id: shot for shot in project.shots}
        project.title = state.title
        project.scene_plan = _project_scene_plan(state.scene_plan)
        project.reference_plan = state.reference_plan
        project.reference_assets = [
            asset.model_copy(
                deep=True,
                update={
                    "path": _stored_workflow_path(root, asset.path),
                    "attempts": _workflow_records(
                        asset.attempts,
                        lambda value: _stored_workflow_path(root, value),
                    ),
                },
            )
            for asset in state.references
            if not is_synthetic_shot_reference(asset.id)
        ]
        project.workflow_status = state.status
        project.workflow_gate = state.gate
        project.workflow_pause = (
            state.pause.model_copy(
                deep=True,
                update={
                    "attempt_history": _workflow_records(
                        state.pause.attempt_history,
                        lambda value: _stored_workflow_path(root, value),
                    )
                },
            )
            if state.pause is not None
            else None
        )
        project.shots = [
            self._project_shot(root, shot, existing.get(shot.id), state.gate)
            for shot in state.shots
        ]
        # Preserve every gallery slot, including empty and imported views. Assets
        # update their matching slot only; unrelated views are never removed.
        for asset in project.reference_assets:
            if asset.kind == "scene":
                if asset.id == self._scene_asset_id(project, asset.owner):
                    project.references.scenes[str(asset.owner)] = asset.path
                continue
            gallery = project.references.actor_views.setdefault(asset.owner, [])
            prefix = f"character:{asset.owner}:"
            view_id = asset.id[len(prefix) :] if asset.id.startswith(prefix) else asset.id
            view = next((item for item in gallery if item.id == view_id), None)
            if view is None:
                view = ReferenceView(id=view_id)
                gallery.append(view)
            changed = view.image != asset.path
            view.prompt = asset.prompt
            view.image = asset.path
            if changed:
                view.source = "generated"
                view.generated_at = time.time()
            view.stale = False
            view.error = None
        ensure_project_reference_views(project)
        project.updated_at = time.time()
        return project


class ProjectService:
    """Coordinate Studio projects, one persistent job per project, and planning."""

    def __init__(
        self,
        settings: Settings,
        *,
        store: ProjectStore | None = None,
        director: Any | None = None,
        h3_factory: Callable[[Settings], Any] | None = None,
        seedream_factory: Callable[[Settings], Any] | None = None,
        inspector: Callable[..., Any] | None = None,
        mixer: Callable[..., Any] | None = None,
        score_threshold: float = 60.0,
        performance: bool = False,
        performance_model: Path | None = None,
    ) -> None:
        self.settings = settings
        self.store = store or ProjectStore(settings)
        self._workflow = StudioStateAdapter(self.store)
        self.director = director
        self.h3_factory = h3_factory or build_h3
        self.seedream_factory = seedream_factory
        self.inspector = inspector or inspect_clip
        self.mixer = mixer or mix_film
        self.score_threshold = float(score_threshold)
        self.performance = bool(performance)
        self.performance_model = Path(performance_model or "data/models/face.task")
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
        ext = _reference_image_extension(image_bytes)
        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        if kind == "actor":
            self._replace_reference_view(
                project,
                cleaned,
                "front",
                image_bytes,
                ext,
                forget_legacy=False,
            )
            front = self._find_reference_view(
                self._actor_views_or_raise(project, cleaned), "front"
            )
            # Keep the old API's map as a read-compatible mirror of the view.
            assert front.image is not None
            project.references.actors[cleaned] = front.image
        else:
            safe = _reference_image_stem(cleaned)
            rel = f"references/{kind}-{safe}.{ext}"
            dest = self.store.media_path(project_id, rel)
            dest.parent.mkdir(parents=True, exist_ok=True)
            dest.write_bytes(image_bytes)
            bucket = {
                "costume": project.references.costumes,
                "scene": project.references.scenes,
            }[kind]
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
        deleted = {removed} if removed else set()
        is_actor = kind == "actor" and bool(target.strip())
        if is_actor:
            views = self._actor_views_or_none(project, target)
            front = next(
                (view for view in views or () if view.id == "front"), None
            )
            if front is not None:
                if front.image:
                    deleted.add(front.image)
                self._clear_reference_image(front)
                self._mark_front_dependents_stale(views)
            self._forget_legacy_actor_references(
                project, self._reference_actor_keys(project, target)
            )
        # Clear stale first-frame bindings before computing reference users:
        # otherwise the shot still looks like an fl2va shot and is exempted.
        invalidated = self._clear_reference_first_frame(project, deleted)
        if is_actor:
            invalidated |= self._reference_user_shot_ids(project, target)
        self._invalidate_shots(project, invalidated)
        project.revision += 1
        project.updated_at = time.time()
        self.store.save(project)
        return project

    # --------------------------------------------------- actor reference views

    def update_reference_prompt(
        self, project_id: str, actor: str, view_id: str, prompt: str
    ) -> Project:
        """Edit one view prompt without touching generated media or staleness."""
        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        view = self._find_reference_view(
            self._actor_views_or_raise(project, actor), view_id
        )
        view.prompt = str(prompt)
        project.revision += 1
        project.updated_at = time.time()
        self.store.save(project)
        return project

    def import_reference_view(
        self, project_id: str, actor: str, view_id: str, image_bytes: bytes
    ) -> Project:
        """Replace one view with an externally imported PNG/JPEG image."""
        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        ext = _reference_image_extension(image_bytes)
        self._replace_reference_view(
            project, actor, view_id, image_bytes, ext
        )
        project.revision += 1
        project.updated_at = time.time()
        self.store.save(project)
        return project

    def _replace_reference_view(
        self,
        project: Project,
        actor: str,
        view_id: str,
        image_bytes: bytes,
        ext: str,
        *,
        forget_legacy: bool = True,
    ) -> None:
        """Write one imported view and invalidate every affected generation."""
        views = self._actor_views_or_raise(project, actor)
        view = self._find_reference_view(views, view_id)
        canonical = self._canonical_actor_key(project, actor, views)
        rel = self._reference_image_path(project, canonical, view.id, ext)
        previous = view.image
        dest = self.store.media_path(project.id, rel)
        dest.parent.mkdir(parents=True, exist_ok=True)
        dest.write_bytes(image_bytes)

        view.image = rel
        view.source = "imported"
        view.stale = False
        view.generated_at = None
        view.error = None
        if view.id == "front":
            self._mark_front_dependents_stale(views)
            if forget_legacy:
                self._forget_legacy_actor_references(
                    project, self._reference_actor_keys(project, actor)
                )
        replaced = {path for path in (previous, rel) if path is not None}
        self._invalidate_reference_users(project, actor, replaced)

    def delete_reference_view(
        self, project_id: str, actor: str, view_id: str
    ) -> Project:
        """Remove one view's image binding while keeping its prompt and defaults."""
        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        views = self._actor_views_or_raise(project, actor)
        view = self._find_reference_view(views, view_id)
        deleted = {view.image} if view.image else set()
        self._clear_reference_image(view)
        if view.id == "front":
            self._mark_front_dependents_stale(views)
            self._forget_legacy_actor_references(
                project, self._reference_actor_keys(project, actor)
            )
        invalidated = self._clear_reference_first_frame(project, deleted)
        invalidated |= self._reference_user_shot_ids(project, actor)
        self._invalidate_shots(project, invalidated)
        project.revision += 1
        project.updated_at = time.time()
        self.store.save(project)
        return project

    def _actor_views_or_raise(
        self, project: Project, actor: str
    ) -> list[ReferenceView]:
        self._validate_reference_actor(project, actor)
        try:
            return ensure_actor_views(project, actor)
        except ValueError as exc:
            raise ProjectValidationError(str(exc)) from exc

    def _actor_views_or_none(
        self, project: Project, actor: str
    ) -> list[ReferenceView] | None:
        if not str(actor).strip():
            return None
        try:
            keys = self._reference_actor_keys(project, actor)
        except ProjectValidationError:
            return None
        for key in keys:
            views = project.references.actor_views.get(key)
            if views is not None:
                return views
        return None

    @staticmethod
    def _canonical_actor_key(
        project: Project, actor: str, views: list[ReferenceView]
    ) -> str:
        """Return the gallery key backing ``views`` (the canonical character id)."""
        for key, gallery in project.references.actor_views.items():
            if gallery is views:
                return key
        key = str(actor).strip()
        if project.scene_plan is not None:
            for character in project.scene_plan.characters:
                if key in (character.id, character.name):
                    return character.id
        return key

    @staticmethod
    def _reference_image_owners(
        project: Project, rel: str
    ) -> set[tuple[str, str]]:
        return {
            (key, view.id)
            for key, views in project.references.actor_views.items()
            for view in views
            if view.image == rel
        }

    def _reference_image_path(
        self, project: Project, actor_key: str, view_id: str, ext: str
    ) -> str:
        """Choose a path that cannot overwrite another view's image.

        Ambiguous actor keys already carry a stable digest from
        :func:`_reference_image_stem`; an additional digest disambiguates old
        projects whose galleries were written before that fix.
        """
        stem = _reference_image_stem(actor_key)
        owner = (actor_key, view_id)
        candidate = f"references/{stem}-{view_id}.{ext}"
        if not (self._reference_image_owners(project, candidate) - {owner}):
            return candidate
        digest = hashlib.sha256(
            f"{actor_key}\0{view_id}".encode("utf-8")
        ).hexdigest()[:10]
        candidate = f"references/{stem}-{digest}-{view_id}.{ext}"
        if not (self._reference_image_owners(project, candidate) - {owner}):
            return candidate
        raise ProjectValidationError(
            f"reference image path is already in use: {candidate}"
        )

    @staticmethod
    def _find_reference_view(
        views: list[ReferenceView], view_id: str
    ) -> ReferenceView:
        view = next((item for item in views if item.id == view_id), None)
        if view is None:
            raise ProjectValidationError(f"unknown reference view: {view_id}")
        return view

    @staticmethod
    def _clear_reference_image(view: ReferenceView) -> None:
        view.image = None
        view.source = None
        view.stale = False
        view.generated_at = None
        view.error = None

    @staticmethod
    def _mark_front_dependents_stale(views: list[ReferenceView]) -> None:
        for view in views:
            if view.id != "front" and view.source == "generated":
                view.stale = True

    @staticmethod
    def _reference_actor_keys(project: Project, actor: str) -> set[str]:
        key = str(actor).strip()
        if not key:
            raise ProjectValidationError("actor must not be empty")
        keys = {key}
        if project.scene_plan is not None:
            for character in project.scene_plan.characters:
                if key == character.id or (character.name and key == character.name):
                    keys.add(character.id)
                    if character.name:
                        keys.add(character.name)
        return keys

    @staticmethod
    def _forget_legacy_actor_references(
        project: Project, actor_keys: set[str]
    ) -> None:
        for key in list(project.references.actors):
            if key in actor_keys:
                project.references.actors.pop(key, None)

    def _invalidate_reference_users(
        self,
        project: Project,
        actor: str,
        replaced_paths: set[str] | None = None,
    ) -> None:
        """Invalidate reference users and shots bound to replaced view bytes."""
        shot_ids = self._reference_user_shot_ids(project, actor)
        if replaced_paths:
            shot_ids.update(
                shot.id
                for shot in project.shots
                if shot.reference_first_frame in replaced_paths
            )
        self._invalidate_shots(project, shot_ids)

    def _reference_user_shot_ids(
        self, project: Project, actor: str
    ) -> set[str]:
        actor_keys = self._reference_actor_keys(project, actor)
        shot_ids: set[str] = set()
        for shot in project.shots:
            if not actor_keys.intersection(shot.characters):
                continue
            if self._has_effective_first_frame(project, shot):
                continue
            shot_ids.add(shot.id)
        return shot_ids

    def _clear_reference_first_frame(
        self, project: Project, media_paths: set[str]
    ) -> set[str]:
        """Clear deleted first-frame bindings and return rerouted shot ids."""
        rerouted: set[str] = set()
        if not media_paths:
            return rerouted
        for shot in project.shots:
            if shot.reference_first_frame not in media_paths:
                continue
            shot.reference_first_frame = None
            # Clearing an unused binding on a continuous shot does not change
            # its effective route, so only bump shots that lost their frame.
            if not self._has_effective_first_frame(project, shot):
                rerouted.add(shot.id)
        return rerouted

    def _invalidate_shots(self, project: Project, shot_ids: set[str]) -> None:
        """Bump and clear selected state for exactly the given shots."""
        if not shot_ids:
            return
        for shot in project.shots:
            if shot.id not in shot_ids:
                continue
            shot.state_revision += 1
            shot.selected_attempt = None
            shot.selected_frame = None
            shot.stale = True
            if shot.keyframes is not None:
                shot.keyframes = None
                shot.plan = None
                shot.storyboard_prompt = None
                shot.plan_stale = True
                shot.status = "needs_plan"
                shot.workflow_status = "needs_keyframes"
                shot.workflow_gate = None
                project.workflow_status = "running"
                project.workflow_gate = None
                project.workflow_pause = None
        self._invalidate_frame_dependents(project, shot_ids)

    def _has_effective_first_frame(
        self, project: Project, shot: ProjectShot
    ) -> bool:
        if shot.reference_first_frame:
            return True
        plan = shot.plan
        if plan is None or plan.first_frame_source is None:
            return False
        source = next(
            (item for item in project.shots if item.id == plan.first_frame_source),
            None,
        )
        return self._accepted_attempt(source) is not None

    def _mark_generated_views_stale(
        self, project: Project, actors: set[str] | list[str]
    ) -> None:
        """Mark generated views stale after their character description changes."""
        for actor in actors:
            if not str(actor).strip():
                continue
            for key in self._reference_actor_keys(project, actor):
                views = project.references.actor_views.get(key)
                if not views:
                    continue
                for view in views:
                    if view.source == "generated":
                        view.stale = True

    @staticmethod
    def _changed_character_ids(before, after) -> set[str]:
        old = {character.id: character for character in before}
        new = {character.id: character for character in after}
        return {
            character_id
            for character_id in old.keys() | new.keys()
            if old.get(character_id) != new.get(character_id)
        }

    def _mark_changed_character_views_stale(
        self, before: Project, after: Project
    ) -> None:
        if before.scene_plan is None or after.scene_plan is None:
            return
        changed = self._changed_character_ids(
            before.scene_plan.characters, after.scene_plan.characters
        )
        if changed:
            self._mark_generated_views_stale(after, changed)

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

        self._mark_changed_character_views_stale(project, candidate)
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
            history = []
            for item in project.chat[-_CHAT_HISTORY_LIMIT:]:
                record = item.model_dump(mode="json")
                content = record.get("content")
                if isinstance(content, str) and len(content) > _CHAT_HISTORY_CHARS:
                    record["content"] = content[:_CHAT_HISTORY_CHARS]
                history.append(record)
            project_path = str(self.store.project_dir(project.id) / "project.json")
            project_locator = {
                "id": project.id,
                "title": project.title,
                "revision": project.revision,
                "path": project_path,
            }
            with agent_session_scope(
                project.id,
                project.agent_session_id,
                str(self.store.project_dir(project.id) / "project.json"),
            ):
                result = await self._get_director().edit_project(
                    project_locator,
                    message,
                    history,
                    project_id=project.id,
                    project_path=project_path,
                )

            # The Agent may have used the frame-extraction tool while the chat
            # lock was held; reload so its new reference asset is not overwritten.
            project = self.store.load(project_id)
            base_revision = project.revision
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
            session_id = self._agent_session_id(project.id)
            if session_id:
                project.agent_session_id = session_id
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
            "scene_reference_shots",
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
            item["keyframes"] = (
                {
                    "first_prompt": shot.keyframes.first_prompt,
                    "last_prompt": shot.keyframes.last_prompt,
                    "reference_image_ids": list(
                        shot.keyframes.reference_image_ids
                    ),
                    "has_first_frame": bool(shot.keyframes.first_frame),
                    "has_last_frame": bool(shot.keyframes.last_frame),
                }
                if shot.keyframes is not None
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
            "reference_assets": [
                {
                    "id": asset.id,
                    "kind": asset.kind,
                    "owner": asset.owner,
                    # The catalog is for id selection, not prompt editing. Keep
                    # it small so the OpenCode runtime can pass the snapshot as
                    # a command argument without hitting ARG_MAX.
                    "prompt": (asset.prompt or "")[:160],
                }
                for asset in project.reference_assets
            ],
            "shots": shots,
        }

    # -------------------------------------------------------- shared workflow

    def _workflow_engine(
        self,
        project: Project,
        *,
        store: StudioStateAdapter | None = None,
        image_generator: Any | None = None,
        video: bool = False,
        base_seed: int = 1101,
        mixer: Any | None = None,
    ) -> WorkflowEngine:
        """Compose neutral ports; only the requested stage performs external I/O."""
        director = self._get_director()
        ports = SimpleNamespace(
            out_dir=self.store.project_dir(project.id),
            threshold=self.score_threshold,
            require_reference_coverage=True,
            keyframe_size=keyframe_size(self.settings),
            base_seed=base_seed,
            store=store,
            attempt_number_allocator=lambda shot: self._next_attempt_number(
                project, shot
            ),
            scene_planner=AgentScenePlanner(director),
            reference_planner=AgentReferencePlanner(director),
            keyframe_planner=AgentKeyframePlanner(director),
            image_reviewer=AgentImageReviewer(director),
            shot_planner=AgentShotPlanner(director, settings=self.settings),
        )
        if image_generator is not None:
            ports.image_generator = SeedreamImageGenerator(image_generator)
        if mixer is not None:
            ports.mixer = mixer
        if video:
            ports.video_generator = _LockedVideoGenerator(
                VideoAdapter(self.settings, client=self._get_h3())
            )
            ports.technical_inspector = InspectionAdapter(
                self.settings,
                performance=self.performance,
                performance_model=self.performance_model,
                inspector=self.inspector,
            )
            ports.video_reviewer = AgentVideoReviewer(
                director, policy=_review_policy(self.score_threshold)
            )
        return WorkflowEngine(ports, StudioPolicy())

    def _new_seedream(self) -> Any:
        return (
            self.seedream_factory(self.settings)
            if self.seedream_factory is not None
            else SeedreamClient(self.settings)
        )

    @staticmethod
    async def _close_seedream(client: Any) -> None:
        close = getattr(client, "aclose", None)
        if close is not None:
            try:
                await close()
            except Exception:
                log.warning("could not close Seedream client", exc_info=True)

    def _supports_shared_references(self) -> bool:
        if self.director is None:
            return True
        return all(
            callable(getattr(self.director, name, None))
            for name in ("plan_references", "review_image")
        )

    @staticmethod
    def _require_reference_plan(project: Project):
        if project.scene_plan is None:
            raise ProjectValidationError("references requires a scene plan")
        return project.scene_plan

    @staticmethod
    def _require_reference_retry(project: Project):
        if project.reference_plan is None:
            raise ProjectValidationError("reference retry requires a reference plan")
        return project.reference_plan

    def _validate_keyframe_capability(self, project: Project, shot_id: str) -> None:
        self._find_shot(project, shot_id)
        if not callable(getattr(self._get_director(), "plan_keyframes", None)):
            raise ProjectValidationError(
                "shared keyframes require the director to implement plan_keyframes; "
                "use the legacy shot flow or configure a keyframe-capable director"
            )

    def _validate_keyframe_retry(
        self, project: Project, shot_id: str, frame: str
    ) -> None:
        self._validate_keyframe_capability(project, shot_id)
        _, shot = self._find_shot(project, shot_id)
        if shot.keyframes is None:
            raise ProjectValidationError(f"shot {shot_id} has no keyframes to retry")
        if frame == "last" and shot.keyframes.mode != "first_last":
            raise ProjectValidationError(f"shot {shot_id} has no last keyframe to retry")

    async def _prepare_references(self, project: Project) -> Project:
        self._archive_completed(project, project, "replace references after completion")
        self.store.save(project)
        client = self._new_seedream()
        try:
            engine = self._workflow_engine(
                project, store=self._workflow, image_generator=client
            )
            await engine.prepare_references(self._workflow.load(project.id))
            return self.store.load(project.id)
        finally:
            await self._close_seedream(client)

    async def _keyframes(
        self,
        project: Project,
        shot_id: str,
        mode: KeyframeMode,
        *,
        retry_frame: Literal["first", "last"] | None = None,
    ) -> Project:
        self._archive_completed(project, project, "replace keyframes after completion")
        self.store.save(project)
        client = self._new_seedream()
        try:
            engine = self._workflow_engine(
                project, store=self._workflow, image_generator=client
            )
            state = self._workflow.load(project.id)
            if retry_frame is None:
                await engine.generate_keyframes(state, shot_id, mode)
            else:
                await engine.retry_keyframe(state, shot_id, retry_frame)
            return self.store.load(project.id)
        finally:
            await self._close_seedream(client)

    def update_workflow_reference_prompt(
        self, project_id: str, asset_id: str, prompt: str
    ) -> Project:
        if not prompt.strip():
            raise ProjectValidationError("reference prompt must not be empty")
        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        found = False
        for asset in project.reference_assets:
            if asset.id == asset_id:
                asset.prompt = prompt
                found = True
        if project.reference_plan is not None:
            for character in project.reference_plan.characters:
                for view in character.views:
                    if f"character:{character.character_id}:{view.id}" == asset_id:
                        view.prompt = prompt
                        found = True
            for scene in project.reference_plan.scenes:
                for image in scene.images:
                    if f"scene:{scene.scene_index}:{image.id}" == asset_id:
                        image.prompt = prompt
                        found = True
        if not found:
            raise ProjectNotFound(f"reference asset not found: {asset_id}")
        # Keep the existing actor panel editable/readable during the migration.
        for actor, views in project.references.actor_views.items():
            for view in views:
                if f"character:{actor}:{view.id}" == asset_id:
                    view.prompt = prompt
        project.revision += 1
        project.updated_at = time.time()
        self.store.save(project)
        return project

    def delete_workflow_reference(
        self, project_id: str, asset_id: str
    ) -> Project:
        """Remove a generated reference asset and every editable reference to it."""
        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        asset = next(
            (item for item in project.reference_assets if item.id == asset_id),
            None,
        )
        if asset is None:
            raise ProjectNotFound(f"reference asset not found: {asset_id}")
        project.reference_assets = [
            item for item in project.reference_assets if item.id != asset_id
        ]
        if project.reference_plan is not None:
            for character in project.reference_plan.characters:
                character.views = [
                    view
                    for view in character.views
                    if f"character:{character.character_id}:{view.id}" != asset_id
                ]
            for scene in project.reference_plan.scenes:
                scene.images = [
                    image
                    for image in scene.images
                    if f"scene:{scene.scene_index}:{image.id}" != asset_id
                ]
            project.reference_plan.characters = [
                character
                for character in project.reference_plan.characters
                if character.views
            ]
            project.reference_plan.scenes = [
                scene for scene in project.reference_plan.scenes if scene.images
            ]
        if asset.kind == "scene":
            owner = str(asset.owner)
            if project.references.scenes.get(owner) == asset.path:
                project.references.scenes.pop(owner, None)
        elif asset.kind == "character":
            for views in project.references.actor_views.values():
                views[:] = [
                    view
                    for view in views
                    if f"character:{asset.owner}:{view.id}" != asset_id
                ]
        for shot in project.shots:
            if shot.keyframes is None:
                continue
            shot.keyframes.reference_image_ids = [
                reference_id
                for reference_id in shot.keyframes.reference_image_ids
                if reference_id != asset_id
            ]
        project.revision += 1
        project.updated_at = time.time()
        self.store.save(project)
        return project

    def extract_reference_frame(
        self,
        project_id: str,
        shot_id: str,
        *,
        attempt: int | None = None,
        at: float = 0.0,
        asset_id: str | None = None,
        prompt: str = "",
    ) -> tuple[Project, ReferenceAsset]:
        """Extract one video frame and add it to the project reference catalog."""
        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        _, shot = self._find_shot(project, shot_id)
        if not math.isfinite(at) or at < 0:
            raise ProjectValidationError("frame time must be a non-negative number")
        source_attempt = (
            next((item for item in shot.attempts if item.attempt == attempt), None)
            if attempt is not None
            else next(
                (
                    item
                    for item in reversed(shot.attempts)
                    if item.attempt == shot.selected_attempt
                ),
                None,
            )
            or (shot.attempts[-1] if shot.attempts else None)
        )
        if source_attempt is None:
            raise ProjectValidationError(
                f"shot {shot_id} has no video attempt to extract a frame from"
            )
        clip = self.store.media_path(project.id, source_attempt.clip)
        if not clip.is_file():
            raise ProjectValidationError(
                f"shot {shot_id} attempt {source_attempt.attempt} clip is missing"
            )
        chosen_id = (asset_id or "").strip() or extracted_frame_reference_id(
            shot_id, f"frame-{int(round(at * 1000))}"
        )
        if is_synthetic_shot_reference(chosen_id):
            raise ProjectValidationError(
                "extracted frame ids use the frame:<shot_id>:<label> namespace, "
                "not shot:<shot_id>:first|last"
            )
        if any(asset.id == chosen_id for asset in project.reference_assets):
            raise ProjectValidationError(f"reference asset already exists: {chosen_id}")
        safe = _safe_id(chosen_id)
        relative = f"references/extracted-{safe}-{uuid.uuid4().hex[:12]}.jpg"
        destination = self.store.media_path(project.id, relative)
        extract_frame_at(clip, destination, at)
        asset = ReferenceAsset(
            id=chosen_id,
            kind="scene",
            owner=shot.id,
            prompt=prompt.strip()
            or f"Extracted frame at {at:.2f}s from {shot.id} attempt {source_attempt.attempt}",
            references=[],
            path=relative,
            review=ImageReview(accepted=True, score=100),
            attempts=[],
        )
        project.reference_assets.append(asset)
        project.revision += 1
        project.updated_at = time.time()
        self.store.save(project)
        return project, asset

    def update_keyframe_prompt(
        self, project_id: str, shot_id: str, frame: str, prompt: str
    ) -> Project:
        if frame not in {"first", "last"}:
            raise ProjectValidationError(f"unknown keyframe: {frame}")
        if not prompt.strip():
            raise ProjectValidationError("keyframe prompt must not be empty")
        project = self.store.load(project_id)
        self._ensure_no_active_job(project)
        _, shot = self._find_shot(project, shot_id)
        if shot.keyframes is None:
            raise ProjectValidationError(f"shot {shot_id} has no keyframes to edit")
        if frame == "last" and shot.keyframes.mode != "first_last":
            raise ProjectValidationError(f"shot {shot_id} has no last keyframe to edit")
        setattr(shot.keyframes, f"{frame}_prompt", prompt)
        project.revision += 1
        project.updated_at = time.time()
        self.store.save(project)
        return project

    # ------------------------------------------------------------------- jobs

    def start_plan_scene(self, project_id: str, *, replace: bool = False) -> ProjectJob:
        return self._start_job(
            project_id,
            kind="plan_scene",
            shot_id=None,
            validate=lambda project: self._validate_plan_scene(project, replace),
            operation=lambda project: self._plan_scene(project, replace=replace),
        )

    def start_references(self, project_id: str) -> ProjectJob:
        return self._start_job(
            project_id,
            kind="references",
            shot_id=None,
            validate=self._require_reference_plan,
            operation=self._prepare_references,
        )

    def start_retry_reference(self, project_id: str, asset_id: str) -> ProjectJob:
        async def retry(project: Project) -> Project:
            self._archive_completed(project, project, "retry reference after completion")
            self.store.save(project)
            client = self._new_seedream()
            try:
                engine = self._workflow_engine(
                    project, store=self._workflow, image_generator=client
                )
                await engine.retry_reference(
                    self._workflow.load(project.id), asset_id
                )
                return self.store.load(project.id)
            finally:
                await self._close_seedream(client)

        return self._start_job(
            project_id,
            kind="references",
            shot_id=None,
            validate=self._require_reference_retry,
            operation=retry,
        )

    def start_keyframes(
        self, project_id: str, shot_id: str, mode: KeyframeMode
    ) -> ProjectJob:
        if mode not in {"first_last", "first_only"}:
            raise ProjectValidationError(f"unknown keyframe mode: {mode}")
        return self._start_job(
            project_id,
            kind="keyframes",
            shot_id=shot_id,
            validate=lambda project: self._validate_keyframe_capability(
                project, shot_id
            ),
            operation=lambda project: self._keyframes(project, shot_id, mode),
        )

    def start_retry_keyframe(
        self, project_id: str, shot_id: str, frame: Literal["first", "last"]
    ) -> ProjectJob:
        if frame not in {"first", "last"}:
            raise ProjectValidationError(f"unknown keyframe: {frame}")
        return self._start_job(
            project_id,
            kind="keyframes",
            shot_id=shot_id,
            validate=lambda project: self._validate_keyframe_retry(
                project, shot_id, frame
            ),
            operation=lambda project: self._keyframes(
                project,
                shot_id,
                self._find_shot(project, shot_id)[1].keyframes.mode,
                retry_frame=frame,
            ),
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

    def start_generate_references(
        self,
        project_id: str,
        actor: str | None = None,
        views: list[str] | None = None,
    ) -> ProjectJob:
        """Queue Seedream generation for one actor or every character.

        ``views=None`` fills only views that have no image yet, so an automatic
        queue can never overwrite an existing (or user-imported) reference.
        Passing ``views`` explicitly regenerates exactly those views.
        """
        selected = None if views is None else list(views)
        return self._start_job(
            project_id,
            kind="references",
            shot_id=None,
            validate=lambda project: self._validate_generate_references(
                project, actor, selected
            ),
            operation=lambda project: self._generate_references(
                project, actor, selected
            ),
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
        auto_queue_references = False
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
                with agent_session_scope(
                    project_id,
                    project.agent_session_id,
                    str(self.store.project_dir(project_id) / "project.json"),
                ):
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
                session_id = self._agent_session_id(project_id)
                if session_id:
                    result.agent_session_id = session_id
                result.revision += 1
                result.updated_at = finished.finished_at
                if finished.kind == "mix":
                    self._commit_mix(result)
                else:
                    self.store.save(result)
                    if persisted.status == "complete" and result.status != "complete":
                        self.store.withdraw_completed(result.id)
                auto_queue_references = finished.kind == "plan_scene"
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
        if auto_queue_references:
            # The project lock is released here so the reference job can use the
            # normal single-active-job path instead of a private queueing route.
            self._auto_queue_references(project_id)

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
        session_id = self._agent_session_id(project_id)
        if session_id:
            latest.agent_session_id = session_id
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

    def _auto_queue_references(self, project_id: str) -> None:
        """Fill missing reference views once, after a successful scene plan.

        This is deliberately best-effort: a failed queue must never turn a
        successful ``plan_scene`` job into a failure. Existing views (including
        imported ones) are never replaced because ``views=None`` only selects
        image-less views.
        """
        if not self.settings.auto_generate_references:
            return
        if not self.settings.image_model.strip():
            return
        try:
            project = self.store.load(project_id)
            if project.active_job is not None:
                return
            if project.scene_plan is None:
                return
            if self._supports_shared_references():
                # Characterless projects can still have planned scene assets.
                self.start_references(project_id)
                return
            if not project.scene_plan.characters:
                return
            if not self._has_missing_reference_views(project):
                return
            self.start_generate_references(project_id)
        except Exception:
            log.exception(
                "could not auto-queue reference generation for %s", project_id
            )

    @staticmethod
    def _has_missing_reference_views(project: Project) -> bool:
        if project.scene_plan is None:
            return False
        for character in project.scene_plan.characters:
            views = project.references.actor_views.get(character.id)
            if not views or any(view.image is None for view in views):
                return True
        return False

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
        self._auto_queue_references(project_id)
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
        previous_characters = (
            list(project.scene_plan.characters)
            if project.scene_plan is not None
            else []
        )
        constraints = {
            "max_shots": 10,
            "min_duration_s": 4,
            "max_duration_s": 30,
            "style": "",
            "acceptance": (
                "visual + technical; exact on-screen text and dialogue "
                "audio are handled in post-production"
            ),
        }
        engine = self._workflow_engine(project, store=None)
        planned_state = await engine.plan_scene(
            self._workflow.from_project(project), project.script, constraints
        )
        script_plan = planned_state.state.scene_plan
        assert script_plan is not None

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
        project.workflow_status = "running"
        project.workflow_gate = None
        project.workflow_pause = None
        project.reference_plan = None
        project.master = None
        ensure_project_reference_views(project)
        changed = self._changed_character_ids(
            previous_characters, project.scene_plan.characters
        )
        if changed:
            self._mark_generated_views_stale(project, changed)
        return project

    # --------------------------------------------------- reference generation

    def _validate_generate_references(
        self,
        project: Project,
        actor: str | None,
        views: list[str] | None,
    ) -> None:
        if views is not None:
            if not views:
                raise ProjectValidationError("views must not be empty")
            unknown = next(
                (view for view in views if view not in DEFAULT_REFERENCE_VIEWS),
                None,
            )
            if unknown is not None:
                raise ProjectValidationError(f"unknown reference view: {unknown}")
        self._reference_targets(project, actor)

    @staticmethod
    def _validate_reference_actor(project: Project, actor: str) -> str:
        key = str(actor).strip()
        if not key:
            raise ProjectValidationError("actor must not be empty")
        if project.scene_plan is not None:
            known = {
                candidate
                for character in project.scene_plan.characters
                for candidate in (character.id, character.name)
                if candidate
            }
            if key not in known and key not in project.references.actor_views:
                raise ProjectValidationError(f"unknown actor: {actor}")
        return key

    def _reference_targets(
        self, project: Project, actor: str | None
    ) -> list[str]:
        """Return the actors whose galleries a reference job should touch."""
        if actor is not None:
            return [self._validate_reference_actor(project, actor)]
        characters = (
            project.scene_plan.characters if project.scene_plan is not None else []
        )
        targets: list[str] = []
        seen: set[str] = set()
        for character in characters:
            if not character.id or character.id in seen:
                continue
            seen.add(character.id)
            targets.append(character.id)
        if not targets:
            targets = [
                key for key in project.references.actor_views if str(key).strip()
            ]
        if not targets:
            raise ProjectValidationError(
                "project has no characters to generate reference images for"
            )
        return targets

    async def _generate_references(
        self,
        project: Project,
        actor: str | None,
        views: list[str] | None,
    ) -> Project:
        """Generate missing/explicit reference views, isolating per-view errors.

        ``front`` is always generated first and becomes the Seedream image
        input for ``side``/``back``/``closeup``. A failing view records its
        error and leaves every other view (and the job) alone.
        """
        requested = None if views is None else set(views)
        client = (
            self.seedream_factory(self.settings)
            if self.seedream_factory is not None
            else SeedreamClient(self.settings)
        )
        changed_actors: dict[str, set[str]] = {}
        try:
            for target in self._reference_targets(project, actor):
                gallery = self._actor_views_or_raise(project, target)
                canonical = self._canonical_actor_key(project, target, gallery)
                ordered = sorted(
                    gallery,
                    key=lambda view: _REFERENCE_VIEW_ORDER.get(
                        view.id, len(_REFERENCE_VIEW_ORDER)
                    ),
                )
                front = next(
                    (view for view in ordered if view.id == "front"), None
                )
                if requested is None:
                    selected = [view for view in ordered if view.image is None]
                else:
                    selected = [view for view in ordered if view.id in requested]
                if not selected:
                    continue

                actor_changed = False
                replaced_paths: set[str] = set()
                if front is not None and any(view is front for view in selected):
                    previous = front.image
                    if await self._generate_reference_view(
                        project, canonical, front, client
                    ):
                        actor_changed = True
                        replaced_paths.update(
                            path for path in (previous, front.image) if path is not None
                        )
                        # A new front invalidates every generated dependent
                        # view; dependents regenerated below clear it again.
                        self._mark_front_dependents_stale(gallery)
                        self._forget_legacy_actor_references(
                            project,
                            self._reference_actor_keys(project, target),
                        )
                    self.store.save(project)

                for view in selected:
                    if view.id == "front":
                        continue
                    images, reason = self._front_reference_images(project, front)
                    if images is None:
                        view.error = reason
                        project.updated_at = time.time()
                        self.store.save(project)
                        continue
                    previous = view.image
                    if await self._generate_reference_view(
                        project, canonical, view, client, images=images
                    ):
                        actor_changed = True
                        replaced_paths.update(
                            path for path in (previous, view.image) if path is not None
                        )
                    self.store.save(project)

                if actor_changed:
                    changed_actors.setdefault(target, set()).update(replaced_paths)

            if changed_actors:
                # Batch the invalidation so one generation job bumps each
                # affected shot at most once.
                for target, replaced_paths in changed_actors.items():
                    self._invalidate_reference_users(
                        project, target, replaced_paths
                    )
            return project
        finally:
            close = getattr(client, "aclose", None)
            if close is not None:
                try:
                    await close()
                except Exception:
                    log.warning("could not close Seedream client", exc_info=True)

    def _front_reference_images(
        self, project: Project, front: ReferenceView | None
    ) -> tuple[list[Path] | None, str | None]:
        """Return Seedream's reference input for a dependent view."""
        if front is None or not front.image:
            return None, "front reference image is missing; generate front first"
        if front.stale:
            return None, "front reference image is stale; regenerate front first"
        try:
            path = self.store.media_path(project.id, front.image)
        except ProjectError as exc:
            return None, f"front reference image is unavailable: {exc}"
        if not path.is_file():
            return (
                None,
                "front reference image file is missing; regenerate front first",
            )
        return [path], None

    async def _generate_reference_view(
        self,
        project: Project,
        actor_key: str,
        view: ReferenceView,
        client: Any,
        *,
        images: list[Path] | None = None,
    ) -> bool:
        """Generate and persist one view, converting failures into ``error``."""
        try:
            data = await client.generate(view.prompt, images=images)
            if not isinstance(data, bytes) or not data:
                raise ValueError("Seedream returned no image bytes")
            relative = self._reference_image_path(
                project, actor_key, view.id, "png"
            )
            destination = self.store.media_path(project.id, relative)
            destination.parent.mkdir(parents=True, exist_ok=True)
            destination.write_bytes(data)
        except Exception as exc:
            view.error = redact_absolute_paths(str(exc))
            project.updated_at = time.time()
            return False

        view.image = relative
        view.source = "generated"
        view.stale = False
        view.generated_at = time.time()
        view.error = None
        project.updated_at = time.time()
        return True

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
        if shot.keyframes is not None:
            self._archive_completed(project, project, "replan completed shot")
            self.store.save(project)
            engine = self._workflow_engine(project, store=self._workflow)
            await engine.plan_shot(self._workflow.load(project.id), shot_id)
            return self.store.load(project.id)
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
        if shot.keyframes is not None:
            # The shared engine validates the fixed first/optional-last frames.
            # Legacy actor/reference routing rules do not apply to this branch.
            return
        # Only reference-routed shots need the character reference gallery.
        # fl2va shots use their recorded first frame instead and must not be
        # blocked by missing character reference views.
        if shot.characters and not self._has_effective_first_frame(project, shot):
            self._require_character_fronts(project, shot)
        self._validate_reference_first_frame(project, shot)
        if (
            (shot.characters or shot.scene_reference_shots)
            and not self._has_first_frame_binding(shot)
        ):
            # Only reference-routed shots can exceed the provider reference limit.
            self._reference_generation_inputs(project, shot)

    @staticmethod
    def _has_first_frame_binding(shot: ProjectShot) -> bool:
        """Whether the plan or shot explicitly records a first-frame source."""
        if shot.reference_first_frame:
            return True
        plan = shot.plan
        return plan is not None and plan.first_frame_source is not None

    @staticmethod
    def _validate_reference_first_frame(project: Project, shot: ProjectShot) -> None:
        """Never route a stale actor view to H3 as an explicit first frame."""
        recorded = shot.reference_first_frame
        if not recorded:
            return
        for actor, views in project.references.actor_views.items():
            for view in views:
                if view.image == recorded and view.stale:
                    raise ProjectValidationError(
                        f"shot {shot.id}'s reference first frame is stale: "
                        f"{actor} ({view.id}); regenerate or import this view, "
                        "or clear the binding"
                    )

    def _missing_front_reference_reasons(
        self, project: Project, shot: ProjectShot
    ) -> list[str]:
        reasons: list[str] = []
        for actor in dict.fromkeys(shot.characters):
            views = project.references.actor_views.get(actor, ())
            front = next((view for view in views if view.id == "front"), None)
            if front is None or not front.image:
                reasons.append(f"{actor} (front reference image is missing)")
                continue
            if front.stale:
                reasons.append(f"{actor} (front reference image is stale)")
                continue
            try:
                path = self.store.media_path(project.id, front.image)
            except ProjectError as exc:
                reasons.append(
                    f"{actor} (front reference image is unavailable: {exc})"
                )
                continue
            if not path.is_file():
                reasons.append(f"{actor} (front reference image file is missing)")
        return reasons

    def _require_character_fronts(self, project: Project, shot: ProjectShot) -> None:
        """Block generation until every character has a current front view."""
        reasons = self._missing_front_reference_reasons(project, shot)
        if reasons:
            raise ProjectValidationError(
                f"shot {shot.id} requires a current front reference image for: "
                + "; ".join(reasons)
            )

    def _scene_reference_paths(
        self, project: Project, shot: ProjectShot
    ) -> tuple[list[Path], list[str]]:
        """Resolve earlier-shot frames used as scene reference images."""
        paths: list[Path] = []
        labels: list[str] = []
        for reference_id in shot.scene_reference_shots:
            source = next(
                (item for item in project.shots if item.id == reference_id), None
            )
            if source is None:
                raise ProjectValidationError(
                    f"shot {shot.id} scene reference {reference_id} does not exist"
                )
            if self._accepted_attempt(source) is None:
                raise ProjectValidationError(
                    f"shot {shot.id} scene reference {reference_id} has no current "
                    "accepted frame"
                )
            frame = self._selected_frame_path(project.id, source)
            if frame is None or not frame.is_file():
                raise ProjectValidationError(
                    f"shot {shot.id} scene reference {reference_id} frame is missing"
                )
            paths.append(frame)
            labels.append(f"{reference_id} (scene reference)")
        return paths, labels

    def _reference_generation_inputs(
        self, project: Project, shot: ProjectShot
    ) -> tuple[list[Path], str]:
        """Return ordered reference paths plus the prompt manifest.

        Ordering and stale filtering come from ``reference_views`` so H3 sees
        exactly the slots the manifest describes. Earlier-shot scene frames
        follow the actor views in the same reference list.
        """
        if not shot.characters and not shot.scene_reference_shots:
            return [], ""
        selected = reference_image_views(shot, project.references.actor_views)
        scene_images, scene_labels = self._scene_reference_paths(project, shot)
        total = len(selected) + len(scene_images)
        limit = 10 if self.settings.h3_provider == "seedance" else MAX_REFERENCE_IMAGES
        if total > limit:
            raise ProjectValidationError(
                f"shot {shot.id} requires {total} reference images; "
                f"at most {limit} are allowed for {self.settings.h3_provider}"
            )
        try:
            manifest = reference_manifest(
                shot, project.references.actor_views, scene_labels=scene_labels
            )
        except ValueError as exc:
            raise ProjectValidationError(str(exc)) from exc
        images: list[Path] = []
        for _, view in selected:
            assert view.image is not None  # only available views are selected
            images.append(self.store.media_path(project.id, view.image))
        images.extend(scene_images)
        return images, manifest

    def _generation_inputs(
        self, project: Project, shot: ProjectShot
    ) -> GenerationInputs:
        """Resolve the effective video route for ``shot`` at generation time.

        Priority: an explicit/inherited first frame keeps ``fl2va``; otherwise
        character shots use their current reference views via ``ref2va``; the
        rest stay ``t2va``. ``ShotPromptPlan.mode`` is deliberately advisory.
        """
        assert shot.plan is not None
        first_frame = self._recorded_first_frame(project, shot)
        if first_frame is None and shot.reference_first_frame:
            self._validate_reference_first_frame(project, shot)
            reference = self.store.media_path(project.id, shot.reference_first_frame)
            if not reference.is_file():
                raise ProjectConflict(
                    f"shot {shot.id}'s reference first frame is missing"
                )
            first_frame = reference
        if first_frame is not None:
            return GenerationInputs("fl2va", first_frame, [], "")

        reference_images, manifest = self._reference_generation_inputs(project, shot)
        if reference_images:
            return GenerationInputs("ref2va", None, reference_images, manifest)
        return GenerationInputs("t2va", None, [], "")

    def _next_attempt_number(
        self, project: Project, shot: ProjectShot | ShotState
    ) -> int:
        """Never reuse a number whose media survived shot removal or a crash."""
        numbers = {item.attempt for item in shot.attempts}
        shot_root = self.store.project_dir(project.id) / "shots"
        # Legacy routes use the raw id; the shared engine uses its safe-id path.
        # Scan both so seed pre-calculation and the engine allocate identically.
        for shot_dir in {shot_root / shot.id, shot_root / _safe_id(shot.id)}:
            if not shot_dir.is_dir():
                continue
            for path in shot_dir.iterdir():
                match = re.match(r"^attempt-(\d+)(?:\.|-)", path.name)
                if match:
                    numbers.add(int(match.group(1)))
        return max(numbers, default=0) + 1

    async def _generate(
        self, project: Project, shot_id: str, *, seed: int | None = None
    ) -> Project:
        shot_index, shot = self._find_shot(project, shot_id)
        if shot.keyframes is not None:
            self._validate_generate(project, shot_id)
            self._archive_completed(project, project, "generate after completion")
            self.store.save(project)
            attempt_no = self._next_attempt_number(project, shot)
            base_seed = (
                int(seed) - shot_index * 100 - attempt_no
                if seed is not None
                else 1101
            )
            engine = self._workflow_engine(
                project,
                store=self._workflow,
                video=True,
                base_seed=base_seed,
            )
            state = self._workflow.load(project.id)
            await engine.generate_video(state, shot_id)
            # Studio's generate command includes the existing video review, but
            # StudioPolicy stops at video_acceptance instead of accepting it.
            await engine.review_video(state, shot_id)
            return self.store.load(project.id)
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
            generation = self._generation_inputs(project, shot)
            first_frame = generation.first_frame
            plan_prompt = shot.plan.prompt
            if generation.reference_manifest:
                plan_prompt = f"{plan_prompt}\n\n{generation.reference_manifest}"
            plan_mode = {
                "fl2va": "i2v",
                "ref2va": "r2v",
                "t2va": "t2v",
            }[generation.mode]
            plan = clamp_plan(
                ShotPlan(
                    prompt=plan_prompt,
                    mode=plan_mode,
                    first_frame=str(first_frame) if first_frame else None,
                    reference_images=[
                        str(path) for path in generation.reference_images
                    ],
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

            async with _h3_generation_lock():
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
                generation_mode=generation.mode,
                reference_images=[
                    path.relative_to(self.store.project_dir(project.id)).as_posix()
                    for path in generation.reference_images
                ],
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
            performance = None
            if self.performance:
                if not self.performance_model.is_file():
                    performance = {
                        "status": "skipped",
                        "reason": f"performance model not found: {self.performance_model}",
                    }
                    log.warning("performance model not found: %s", self.performance_model)
                else:
                    try:
                        performance = await asyncio.to_thread(
                            analyze_performance, clip, self.performance_model
                        )
                    except Exception as exc:
                        performance = {
                            "status": "error",
                            "error": f"{type(exc).__name__}: {exc}",
                        }
                        log.warning(
                            "performance analysis failed for %s: %s", clip, exc
                        )
                attempt_record.performance = performance or {}
            review_context = self._generation_shot_context(project, shot)
            if performance is not None:
                review_context["performance"] = performance
            review = await self._get_director().review_shot(
                video_path=clip,
                shot_context=review_context,
                plan_prompt=plan.prompt,
                storyboard_prompt=shot.storyboard_prompt or plan.prompt,
                technical=attempt_record.technical,
                contact_sheet=contact_sheet,
                first_frame=first_frame,
                reference_images=generation.reference_images,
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

    @staticmethod
    def _source_less_continuity_error(shot: ProjectShot) -> str | None:
        plan = shot.plan
        if plan is None or plan.first_frame_source is not None:
            return None
        if (
            plan.effective_continuity != "hard_cut"
            or plan.mode not in {"t2v", "r2v"}
            or not plan.hard_cut
        ):
            return f"shot {shot.id} has inconsistent continuity; re-plan this shot"
        return None

    def _recorded_first_frame(
        self, project: Project, shot: ProjectShot
    ) -> Path | None:
        assert shot.plan is not None
        plan = shot.plan
        if plan.first_frame_source is None:
            reason = self._source_less_continuity_error(shot)
            if reason is not None:
                raise ProjectConflict(reason)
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
        # The shared command validates selected accepted attempts and owns the
        # workflow transition. Studio's port retains sound and atomic master/report
        # staging; the host's existing _commit_mix performs the durable stage save.
        state = self._workflow.from_project(project)
        engine = self._workflow_engine(
            project,
            store=None,
            mixer=_StudioMixPort(lambda: self._mix_media(project)),
        )
        result = await engine.mix(state)
        project.workflow_status = result.state.status
        project.workflow_gate = result.state.gate
        project.workflow_pause = result.state.pause
        return project

    async def _mix_media(self, project: Project) -> Project:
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
                    appearance=ch.appearance or ch.name or ch.id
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
        project.workflow_status = "complete"
        project.workflow_gate = None
        project.workflow_pause = None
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

            if (
                shot.keyframes is not None
                and attempt_no == shot.attempts[-1].attempt
                and not override_review
            ):
                frame_relative = f"shots/{shot_id}/attempt-{attempt_no:02}-last.jpg"
                if self.store.media_path(project.id, frame_relative).exists():
                    frame_relative = (
                        f"shots/{shot_id}/attempt-{attempt_no:02}-last-"
                        f"{uuid.uuid4().hex}.jpg"
                    )
                frame_path = self.store.media_path(project.id, frame_relative)
                was_complete = project.status == "complete"
                try:
                    # Do not publish acceptance if the immutable continuity
                    # artifact cannot be extracted; clean partial output too.
                    await asyncio.to_thread(
                        extract_last_frame,
                        self.store.media_path(project.id, selected.clip),
                        frame_path,
                    )
                    self._archive_completed(project, project, "accept after completion")
                    self.store.save(project)
                    engine = self._workflow_engine(project, store=self._workflow)
                    await engine.accept_video(self._workflow.load(project.id), shot_id)
                except BaseException:
                    frame_path.unlink(missing_ok=True)
                    raise
                accepted_project = self.store.load(project.id)
                accepted_shot = self._find_shot(accepted_project, shot_id)[1]
                accepted_attempt = accepted_shot.attempts[-1]
                accepted_shot.selected_frame = frame_relative
                accepted_attempt.technical["last_frame"] = frame_relative
                accepted_project.revision += 1
                accepted_project.updated_at = time.time()
                self.store.save(accepted_project)
                if was_complete:
                    self.store.withdraw_completed(project.id)
                return accepted_project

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
                shot.workflow_status = "accepted"
                shot.stale = False
                project.workflow_status = "running"
                project.workflow_gate = None
                project.workflow_pause = None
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
            for index, dependent in enumerate(project.shots):
                if dependent.id in invalidated:
                    continue
                predecessor = None
                if dependent.continuity == "from_shot":
                    predecessor = next(
                        (shot for shot in project.shots if shot.id == dependent.from_shot),
                        None,
                    )
                elif dependent.continuity == "continue_previous" and index > 0:
                    predecessor = project.shots[index - 1]
                reused_keyframe = bool(
                    dependent.keyframes is not None
                    and dependent.keyframes.first_source != "generated"
                    and predecessor is not None
                    and predecessor.id == source_id
                )
                legacy_frame = bool(
                    dependent.plan is not None
                    and dependent.plan.first_frame_source == source_id
                )
                if not reused_keyframe and not legacy_frame:
                    continue
                dependent.state_revision += 1
                dependent.selected_attempt = None
                dependent.selected_frame = None
                dependent.status = "needs_plan"
                dependent.plan_stale = True
                dependent.stale = True
                if reused_keyframe:
                    dependent.keyframes = None
                    dependent.plan = None
                    dependent.storyboard_prompt = None
                    dependent.workflow_status = "needs_keyframes"
                    dependent.workflow_gate = None
                    project.workflow_status = "running"
                    project.workflow_gate = None
                    project.workflow_pause = None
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

    def _agent_session_id(self, project_id: str) -> str | None:
        director = self.director
        getter = getattr(director, "session_id", None)
        if callable(getter):
            return getter(project_id)
        return None

    def _get_director(self) -> Any:
        if self.director is None:
            self.director = AgentDirector(self.settings)
        return self.director
