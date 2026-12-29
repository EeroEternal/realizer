"""Pydantic models for frontend-controlled Studio projects.

This module defines the persisted project document, its bounded edit schema, and
pure validated change application. Storage, jobs, and service orchestration are
implemented separately; generated media state is intentionally absent from change
models.
"""

from __future__ import annotations

import re
import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, ValidationError, model_validator

from .film_references import ReferenceAsset, ReferencePlan
from .reference_views import (
    ReferenceView,
    ensure_project_reference_views,
    migrate_legacy_actor_views,
)
from .reference_ids import shot_frame_reference_id
from .scene import ContinuityMode, PlanCharacter, ShotId
from .workflow.models import (
    KeyframeSet,
    ShotStatus,
    WorkflowGate,
    WorkflowPause,
    WorkflowStatus,
)
from .world import ShotMode, ShotPlan


class ProjectError(RuntimeError):
    """Base error for Studio project operations."""


class ProjectNotFound(ProjectError):
    """Raised when a requested project does not exist."""


class ProjectConflict(ProjectError):
    """Raised when an operation conflicts with current project state."""


class ProjectValidationError(ProjectError):
    """Raised when a project operation has invalid input or state."""


_QUOTED_ABSOLUTE_PATH = re.compile(
    r"""(['"])(?:[A-Za-z]:[\\/]|/|\\\\)[^'"]*\1"""
)
_FILE_URI = re.compile(
    r"file:(?://)?(?:[A-Za-z]:[\\/]|/)[^\s'\"<>|,;]+", re.IGNORECASE
)
_SPACED_MEDIA_PATH = re.compile(
    r"(?<![\w:/])(?:[A-Za-z]:[\\/]|/|\\\\)[^'\"<>|,;\n]*?"
    r"\.[A-Za-z0-9]{1,8}(?=$|[\s;,])"
)
_ABSOLUTE_PATH = re.compile(
    r"(?<![\w:/])(?:[A-Za-z]:[\\/]|/|\\\\)[^\s'\"<>|,;]+"
)


def redact_absolute_paths(value: str) -> str:
    """Replace absolute filesystem paths so errors can be exposed to clients."""
    if not isinstance(value, str) or not value:
        return value
    value = _QUOTED_ABSOLUTE_PATH.sub("<path>", value)
    value = _FILE_URI.sub("<path>", value)
    value = _SPACED_MEDIA_PATH.sub("<path>", value)
    return _ABSOLUTE_PATH.sub("<path>", value)


class ProjectScene(BaseModel):
    model_config = ConfigDict(extra="forbid")

    heading: str = ""
    location: str = ""
    time_of_day: str = "night"
    weather: str = ""
    style: str = ""
    objects: list[str] = Field(default_factory=list)


class ProjectScenePlan(BaseModel):
    title: str = "Untitled"
    logline: str = ""
    characters: list[PlanCharacter] = Field(default_factory=list)
    scenes: list[ProjectScene] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_character_ids(self):
        aliases = [character.id.casefold() for character in self.characters]
        if len(set(aliases)) != len(aliases):
            raise ValueError("character ids must be unique")
        return self


class ShotPromptPlan(BaseModel):
    prompt: str
    mode: ShotMode = "t2v"
    duration: int = 6
    ratio: str = "16:9"
    resolution: str = "768P"
    hard_cut: bool = True
    rationale: str = ""
    effective_continuity: ContinuityMode
    first_frame_source: ShotId | None = None
    first_frame_attempt: int | None = None


class ProjectAttempt(BaseModel):
    attempt: int
    seed: int
    clip: str
    contact_sheet: str | None = None
    state_revision: int = 0
    technical: dict[str, Any] = Field(default_factory=dict)
    technical_pass: bool = False
    review: dict[str, Any] = Field(default_factory=dict)
    performance: dict[str, Any] = Field(default_factory=dict)
    accepted: bool = False
    # Provenance of the H3 request that produced this attempt. Older attempts
    # predate dynamic routing and therefore keep both fields empty.
    generation_mode: Literal["fl2va", "ref2va", "t2va"] | None = None
    reference_images: list[str] = Field(default_factory=list)
    # Canonical shared-workflow provenance, additive to the legacy Studio fields.
    task: str | None = None
    plan: ShotPlan | None = None
    storyboard_prompt: str | None = None
    error: str | None = None
    created_at: float = Field(default_factory=time.time)


def _check_shot_continuity(continuity: ContinuityMode, from_shot: ShotId | None) -> None:
    if continuity == "from_shot" and not from_shot:
        raise ValueError("shot continuity 'from_shot' requires from_shot")


class ProjectShot(BaseModel):
    id: ShotId
    scene_index: int
    beat: str
    characters: list[str] = Field(default_factory=list)
    duration: int = 6
    dialogue: list[str] = Field(default_factory=list)
    screen_text: list[str] = Field(default_factory=list)
    shot_design: str = ""
    prompt_brief: str = ""
    continuity: ContinuityMode = "hard_cut"
    from_shot: ShotId | None = None
    reference_first_frame: str | None = None
    # Earlier accepted shots whose selected frame is sent as a reference
    # image for ref2va. This is independent of continuity/from_shot.
    scene_reference_shots: list[ShotId] = Field(default_factory=list)
    allow_static: bool = False
    plan: ShotPromptPlan | None = None
    storyboard_prompt: str | None = None
    continuity_warning: str | None = None
    attempts: list[ProjectAttempt] = Field(default_factory=list)
    selected_attempt: int | None = None
    selected_frame: str | None = None
    status: str = "needs_plan"
    state_revision: int = 0
    plan_stale: bool = False
    stale: bool = False
    keyframes: KeyframeSet | None = None
    workflow_status: ShotStatus = "needs_keyframes"
    workflow_gate: WorkflowGate | None = None

    @model_validator(mode="after")
    def check_continuity(self):
        _check_shot_continuity(self.continuity, self.from_shot)
        return self


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    at: float = Field(default_factory=time.time)


class ProjectJob(BaseModel):
    id: str
    kind: str
    shot_id: ShotId | None = None
    status: Literal["queued", "running", "succeeded", "failed"] = "queued"
    started_at: float = Field(default_factory=time.time)
    finished_at: float | None = None
    error: str | None = None


class ProjectMaster(BaseModel):
    clip: str
    contact_sheet: str | None = None
    technical: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)


class ProjectReferences(BaseModel):
    # Legacy single-image actor map, kept readable for old projects and clients.
    # New writes belong in actor_views; migration only fills a missing front.
    actors: dict[str, str] = Field(default_factory=dict)
    actor_views: dict[str, list[ReferenceView]] = Field(default_factory=dict)
    costumes: dict[str, str] = Field(default_factory=dict)
    scenes: dict[str, str] = Field(default_factory=dict)

    @model_validator(mode="after")
    def migrate_legacy_actor_references(self):
        migrate_legacy_actor_views(self.actor_views, self.actors)
        return self


class ProjectSound(BaseModel):
    original_db: float | None = Field(default=0.0, ge=-60, le=0)
    voices: dict[str, int] = Field(default_factory=dict)
    music: Literal["off", "warm", "mystery", "bright"] = "off"
    music_db: float = Field(default=-16.0, ge=-45, le=0)
    effects: bool = False
    enable_dubbing: bool = False


class ProjectColorGrade(BaseModel):
    contrast: float = Field(default=1.0, ge=0.5, le=1.5)
    saturation: float = Field(default=1.0, ge=0.0, le=2.0)
    gamma: float = Field(default=1.0, ge=0.5, le=2.0)
    split_tone: float = Field(default=0.0, ge=-0.3, le=0.3)


class ProjectEdit(BaseModel):
    id: str
    clip: str
    settings: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)


class Project(BaseModel):
    id: str
    title: str
    status: str = "draft"
    script: str
    revision: int = 0
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    scene_plan_stale: bool = False
    scene_plan: ProjectScenePlan | None = None
    shots: list[ProjectShot] = Field(default_factory=list)
    references: ProjectReferences = Field(default_factory=ProjectReferences)
    reference_plan: ReferencePlan | None = None
    reference_assets: list[ReferenceAsset] = Field(default_factory=list)
    workflow_status: WorkflowStatus = "running"
    workflow_gate: WorkflowGate | None = None
    workflow_pause: WorkflowPause | None = None
    sound: ProjectSound = Field(default_factory=ProjectSound)
    color_grade: ProjectColorGrade | None = None
    edits: list[ProjectEdit] = Field(default_factory=list)
    chat: list[ChatMessage] = Field(default_factory=list)
    active_job: ProjectJob | None = None
    last_job: ProjectJob | None = None
    master: ProjectMaster | None = None
    agent_session_id: str | None = None

    @model_validator(mode="after")
    def check_shot_references(self):
        seen: set[str] = set()
        seen_aliases: set[str] = set()
        characters = (
            {character.id for character in self.scene_plan.characters}
            if self.scene_plan is not None
            else set()
        )
        scene_count = len(self.scene_plan.scenes) if self.scene_plan is not None else 0

        for shot in self.shots:
            alias = shot.id.casefold()
            if alias in seen_aliases:
                raise ValueError(f"duplicate shot id: {shot.id}")
            seen_aliases.add(alias)
            if not 0 <= shot.scene_index < scene_count:
                raise ValueError(
                    f"shot {shot.id} scene_index {shot.scene_index} does not "
                    "reference a valid scene"
                )
            unknown = [name for name in shot.characters if name not in characters]
            if unknown:
                raise ValueError(
                    f"shot {shot.id} references unknown characters: {unknown}"
                )
            if shot.from_shot is not None and shot.from_shot not in seen:
                raise ValueError(
                    f"shot {shot.id} from_shot {shot.from_shot!r} must reference "
                    "an earlier shot"
                )
            unknown_scene_refs = [
                reference_id
                for reference_id in shot.scene_reference_shots
                if reference_id not in seen
            ]
            if unknown_scene_refs:
                raise ValueError(
                    f"shot {shot.id} scene_reference_shots must reference earlier "
                    f"shots: {unknown_scene_refs}"
                )
            if len(set(shot.scene_reference_shots)) != len(shot.scene_reference_shots):
                raise ValueError(
                    f"shot {shot.id} has duplicate scene_reference_shots"
                )
            seen.add(shot.id)
        return self

    @model_validator(mode="after")
    def migrate_reference_views(self):
        ensure_project_reference_views(self)
        return self


class ScenePlanChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    logline: str | None = None
    characters: list[PlanCharacter] | None = None
    scenes: list[ProjectScene] | None = None


class ShotPromptChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str | None = None
    mode: ShotMode | None = None
    duration: int | None = None
    ratio: str | None = None
    resolution: str | None = None
    hard_cut: bool | None = None
    rationale: str | None = None


class KeyframePromptChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    first_prompt: str | None = None
    last_prompt: str | None = None
    reference_image_ids: list[str] | None = None


class ShotChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_index: int | None = None
    beat: str | None = None
    characters: list[str] | None = None
    duration: int | None = None
    dialogue: list[str] | None = None
    screen_text: list[str] | None = None
    shot_design: str | None = None
    prompt_brief: str | None = None
    continuity: ContinuityMode | None = None
    from_shot: ShotId | None = None
    reference_first_frame: str | None = None
    scene_reference_shots: list[ShotId] | None = None
    allow_static: bool | None = None
    plan: ShotPromptChanges | None = None
    storyboard_prompt: str | None = None
    keyframes: KeyframePromptChanges | None = None


class NewShot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: ShotId
    scene_index: int
    beat: str
    characters: list[str] = Field(default_factory=list)
    duration: int
    dialogue: list[str] = Field(default_factory=list)
    screen_text: list[str] = Field(default_factory=list)
    shot_design: str = ""
    prompt_brief: str = ""
    continuity: ContinuityMode
    from_shot: ShotId | None = None
    scene_reference_shots: list[ShotId] = Field(default_factory=list)
    allow_static: bool = False
    plan: ShotPromptChanges | None = None
    storyboard_prompt: str | None = None

    @model_validator(mode="after")
    def check_continuity(self):
        _check_shot_continuity(self.continuity, self.from_shot)
        return self


class ProjectChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    script: str | None = None
    scene_plan: ScenePlanChanges | None = None
    sound: ProjectSound | None = None
    color_grade: ProjectColorGrade | None = None
    shots: dict[ShotId, ShotChanges] = Field(default_factory=dict)
    add_shots: list[NewShot] = Field(default_factory=list)
    remove_shots: list[ShotId] = Field(default_factory=list)
    shot_order: list[ShotId] | None = None


_PROJECT_EDIT_FIELDS = ("title", "script", "sound", "color_grade")
_SCENE_PLAN_EDIT_FIELDS = ("title", "logline", "characters", "scenes")
_SHOT_DESIGN_EDIT_FIELDS = (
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
    "reference_first_frame",
    "allow_static",
)
_SHOT_PROMPT_EDIT_FIELDS = (
    "prompt",
    "mode",
    "duration",
    "ratio",
    "resolution",
    "hard_cut",
    "rationale",
)
_SHOT_REFERENCE_EDIT_FIELDS = ("scene_reference_shots",)
_SHOT_KEYFRAME_EDIT_FIELDS = ("keyframes",)
_SHOT_EDIT_FIELDS = (
    _SHOT_DESIGN_EDIT_FIELDS
    + _SHOT_REFERENCE_EDIT_FIELDS
    + _SHOT_KEYFRAME_EDIT_FIELDS
    + ("plan", "storyboard_prompt")
)


def _editable_shot_dump(shot: ProjectShot) -> dict[str, Any]:
    dump = shot.model_dump(
        mode="json",
        include=set(_SHOT_EDIT_FIELDS) - set(_SHOT_KEYFRAME_EDIT_FIELDS),
    )
    dump["keyframes"] = (
        {
            "first_prompt": shot.keyframes.first_prompt,
            "last_prompt": shot.keyframes.last_prompt,
            "reference_image_ids": list(shot.keyframes.reference_image_ids),
        }
        if shot.keyframes is not None
        else None
    )
    return dump


def _editable_project_snapshot(project: Project) -> dict[str, Any]:
    return {
        "title": project.title,
        "script": project.script,
        "sound": project.sound.model_dump(mode="json"),
        "color_grade": (
            project.color_grade.model_dump(mode="json")
            if project.color_grade is not None
            else None
        ),
        "scene_plan": (
            project.scene_plan.model_dump(mode="json")
            if project.scene_plan is not None
            else None
        ),
        "shots": [
            (shot.id, _editable_shot_dump(shot)) for shot in project.shots
        ],
    }


def _materialize_prompt_plan(
    changes: ShotPromptChanges, shot: ProjectShot
) -> ShotPromptPlan:
    """Build persisted prompt state without trusting client-derived frame state."""
    effective_continuity: ContinuityMode = "hard_cut"
    first_frame_source = None
    if shot.continuity == "from_shot":
        # Unlike continue_previous, from_shot has no safe hard-cut fallback. Keeping
        # its source with no accepted attempt makes generation require a fresh plan.
        effective_continuity = "from_shot"
        first_frame_source = shot.from_shot

    return ShotPromptPlan(
        **changes.model_dump(exclude_unset=True),
        effective_continuity=effective_continuity,
        first_frame_source=first_frame_source,
        first_frame_attempt=None,
    )


def _apply_change_fields(project: Project, changes: ProjectChanges) -> None:
    for field in _PROJECT_EDIT_FIELDS:
        if field in changes.model_fields_set:
            setattr(project, field, getattr(changes, field))

    if changes.scene_plan is not None and changes.scene_plan.model_fields_set:
        if project.scene_plan is None:
            raise ProjectValidationError(
                "cannot apply scene_plan changes without an existing scene plan"
            )
        for field in changes.scene_plan.model_fields_set:
            setattr(
                project.scene_plan,
                field,
                getattr(changes.scene_plan, field),
            )

    shots_by_id = {shot.id: shot for shot in project.shots}
    for shot_id, shot_changes in changes.shots.items():
        shot = shots_by_id.get(shot_id)
        if shot is None:
            raise ProjectValidationError(f"unknown shot: {shot_id}")
        for field in (
            _SHOT_DESIGN_EDIT_FIELDS + _SHOT_REFERENCE_EDIT_FIELDS + ("storyboard_prompt",)
        ):
            if field in shot_changes.model_fields_set:
                setattr(shot, field, getattr(shot_changes, field))

        if "plan" in shot_changes.model_fields_set:
            if shot_changes.plan is None:
                shot.plan = None
            elif shot.plan is None:
                shot.plan = _materialize_prompt_plan(shot_changes.plan, shot)
            else:
                for field in shot_changes.plan.model_fields_set:
                    setattr(shot.plan, field, getattr(shot_changes.plan, field))

        if "keyframes" in shot_changes.model_fields_set:
            keyframe_changes = shot_changes.keyframes
            if keyframe_changes is None:
                raise ProjectValidationError(
                    f"shot {shot_id} keyframe changes must be an object"
                )
            if shot.keyframes is None:
                raise ProjectValidationError(
                    f"shot {shot_id} has no keyframes to edit"
                )
            first_prompt = keyframe_changes.first_prompt
            if first_prompt is not None and first_prompt.strip():
                if shot.keyframes.first_source != "generated":
                    raise ProjectValidationError(
                        f"shot {shot_id} first frame is reused; its prompt cannot be edited"
                    )
                shot.keyframes.first_prompt = first_prompt
            last_prompt = keyframe_changes.last_prompt
            if last_prompt is not None and last_prompt.strip():
                if shot.keyframes.mode != "first_last":
                    raise ProjectValidationError(
                        f"shot {shot_id} has no last keyframe to edit"
                    )
                shot.keyframes.last_prompt = last_prompt
            if (
                "reference_image_ids" in keyframe_changes.model_fields_set
                and keyframe_changes.reference_image_ids is not None
            ):
                allowed = {asset.id for asset in project.reference_assets}
                for source in project.shots:
                    allowed.add(shot_frame_reference_id(source.id, "first"))
                    allowed.add(shot_frame_reference_id(source.id, "last"))
                unknown = sorted(
                    set(keyframe_changes.reference_image_ids) - allowed
                )
                if unknown:
                    raise ProjectValidationError(
                        f"shot {shot_id} keyframe reference ids are unknown: "
                        + ", ".join(unknown)
                    )
                shot.keyframes.reference_image_ids = list(
                    keyframe_changes.reference_image_ids
                )

    known_ids = set(shots_by_id)
    removed_ids = set(changes.remove_shots)
    unknown_removed = removed_ids - known_ids
    if unknown_removed:
        raise ProjectValidationError(
            f"remove_shots contains unknown shots: {sorted(unknown_removed)}"
        )

    current_ids = {shot.id for shot in project.shots}
    current_aliases = {shot_id.casefold() for shot_id in current_ids}
    for new_shot in changes.add_shots:
        if new_shot.id.casefold() in current_aliases:
            raise ProjectValidationError(f"duplicate shot id: {new_shot.id}")
        shot = ProjectShot(**new_shot.model_dump(exclude={"plan"}))
        if new_shot.plan is not None:
            shot.plan = _materialize_prompt_plan(new_shot.plan, shot)
        project.shots.append(shot)
        current_ids.add(shot.id)
        current_aliases.add(shot.id.casefold())

    if removed_ids:
        remaining_shots = [
            shot for shot in project.shots if shot.id not in removed_ids
        ]
        for shot in remaining_shots:
            if shot.from_shot in removed_ids:
                raise ProjectValidationError(
                    f"shot {shot.id} references removed shot {shot.from_shot}"
                )
        project.shots = remaining_shots

    if changes.shot_order is not None:
        current_ids = [shot.id for shot in project.shots]
        requested_order = changes.shot_order
        if (
            len(requested_order) != len(current_ids)
            or len(set(requested_order)) != len(requested_order)
            or set(requested_order) != set(current_ids)
        ):
            raise ProjectValidationError(
                "shot_order must contain every current shot id exactly once"
            )
        shots_by_id = {shot.id: shot for shot in project.shots}
        project.shots = [shots_by_id[shot_id] for shot_id in requested_order]


def _frame_dependencies(shots: list[ProjectShot]) -> dict[str, str | None]:
    dependencies: dict[str, str | None] = {}
    predecessor = None
    for shot in shots:
        if shot.continuity == "continue_previous":
            dependencies[shot.id] = predecessor
        elif shot.continuity == "from_shot":
            dependencies[shot.id] = shot.from_shot
        else:
            dependencies[shot.id] = None
        predecessor = shot.id
    return dependencies


def _changed_character_ids(
    before: ProjectScenePlan | None, after: ProjectScenePlan | None
) -> set[str]:
    if before is None or after is None:
        return set()
    old_characters = {character.id: character for character in before.characters}
    new_characters = {character.id: character for character in after.characters}
    return {
        character_id
        for character_id in old_characters.keys() | new_characters.keys()
        if old_characters.get(character_id) != new_characters.get(character_id)
    }


def _changed_scene_indexes(
    before: ProjectScenePlan | None, after: ProjectScenePlan | None
) -> set[int]:
    if before is None or after is None:
        return set()
    changed: set[int] = set()
    for index in range(max(len(before.scenes), len(after.scenes))):
        old_scene = before.scenes[index] if index < len(before.scenes) else None
        new_scene = after.scenes[index] if index < len(after.scenes) else None
        if old_scene != new_scene:
            changed.add(index)
    return changed


def _invalidate_changed_shots(
    before: Project,
    after: Project,
    *,
    keyframe_edit_shots: frozenset[str] = frozenset(),
) -> None:
    old_shots = {shot.id: shot for shot in before.shots}
    old_dependencies = _frame_dependencies(before.shots)
    new_dependencies = _frame_dependencies(after.shots)
    changed_characters = _changed_character_ids(before.scene_plan, after.scene_plan)
    changed_scenes = _changed_scene_indexes(before.scene_plan, after.scene_plan)

    invalidated: set[str] = set()
    plan_invalidated: set[str] = set()
    prompt_invalidated: set[str] = set()
    keyframe_invalidated: set[str] = set()
    for shot in after.shots:
        old_shot = old_shots.get(shot.id)
        if old_shot is None:
            continue

        design_changed = any(
            getattr(old_shot, field) != getattr(shot, field)
            for field in _SHOT_DESIGN_EDIT_FIELDS
        )
        prompt_changed = (
            old_shot.plan != shot.plan
            or old_shot.storyboard_prompt != shot.storyboard_prompt
        )
        dependency_changed = old_dependencies.get(shot.id) != new_dependencies.get(
            shot.id
        )
        reference_changed = (
            old_shot.scene_reference_shots != shot.scene_reference_shots
        )
        keyframes_changed = (
            old_shot.keyframes != shot.keyframes
            or shot.id in keyframe_edit_shots
        )
        character_context_changed = bool(
            changed_characters.intersection(shot.characters)
        )
        scene_context_changed = shot.scene_index in changed_scenes

        if design_changed or prompt_changed or dependency_changed or reference_changed:
            invalidated.add(shot.id)
        if character_context_changed or scene_context_changed:
            invalidated.add(shot.id)
        if prompt_changed:
            prompt_invalidated.add(shot.id)
        if (
            design_changed
            or dependency_changed
            or character_context_changed
            or scene_context_changed
        ):
            plan_invalidated.add(shot.id)
        if shot.id in plan_invalidated or reference_changed:
            keyframe_invalidated.add(shot.id)

    for shot in after.shots:
        if shot.id not in invalidated:
            continue
        shot.state_revision += 1
        shot.selected_attempt = None
        shot.selected_frame = None
        shot.stale = True
        if shot.id in plan_invalidated:
            shot.plan_stale = True
        if shot.keyframes is not None:
            after.workflow_status = "running"
            after.workflow_gate = None
            after.workflow_pause = None
            shot.workflow_gate = None
            if shot.id in keyframe_invalidated:
                if keyframes_changed:
                    # The edit explicitly supplied new keyframe prompts or
                    # reference ids.  Preserve that authoritative keyframe edit
                    # instead of clearing it and letting the next planner
                    # silently restore the old references.
                    shot.plan_stale = True
                else:
                    shot.keyframes = None
                    shot.plan = None
                    shot.storyboard_prompt = None
                    shot.plan_stale = True
                    shot.status = "needs_plan"
                    shot.workflow_status = "needs_keyframes"
            elif shot.id in prompt_invalidated:
                if shot.plan is None:
                    # Clearing the plan is not a prompt edit: retain fixed
                    # frames, but require plan_shot before any generation.
                    shot.plan_stale = True
                    shot.status = "needs_plan"
                    shot.workflow_status = "needs_prompt"
                else:
                    # Saved prompt/storyboard edits are already the current plan.
                    # Invalidate video attempts while retaining fixed frames and
                    # allow generation with exactly the saved text.
                    shot.plan_stale = False
                    shot.workflow_status = "prompt_ready"


def apply_changes(project: Project, changes: ProjectChanges) -> Project:
    """Return a validated, changed copy without mutating ``project`` or files."""
    candidate = project.model_copy(deep=True)
    try:
        _apply_change_fields(candidate, changes)
        editable_changed = _editable_project_snapshot(
            project
        ) != _editable_project_snapshot(candidate)
        keyframe_edit_shots = frozenset(
            shot_id
            for shot_id, shot_changes in changes.shots.items()
            if "keyframes" in shot_changes.model_fields_set
            and shot_changes.keyframes is not None
        )
        _invalidate_changed_shots(
            project,
            candidate,
            keyframe_edit_shots=keyframe_edit_shots,
        )

        if editable_changed:
            candidate.revision += 1
            if candidate.scene_plan is not None and any(
                getattr(project, field) != getattr(candidate, field)
                for field in ("title", "script")
            ):
                candidate.scene_plan_stale = True
            if candidate.status == "complete":
                candidate.status = "scene_ready"

        # Dumping forces a fresh validation pass; model_validate(instance) alone
        # would trust the already-created instance under Pydantic's default config.
        return Project.model_validate(candidate.model_dump(mode="python"))
    except ValidationError as exc:
        raise ProjectValidationError(f"invalid project changes: {exc}") from exc


def _append_diff(
    entries: list[dict[str, Any]], path: str, before: Any, after: Any
) -> None:
    if before != after:
        entries.append({"path": path, "before": before, "after": after})


def diff_changes(
    project: Project, changes: ProjectChanges
) -> list[dict[str, Any]]:
    """Validate changes and return JSON-ready editable-field preview entries."""
    candidate = apply_changes(project, changes)
    entries: list[dict[str, Any]] = []

    for field in _PROJECT_EDIT_FIELDS:
        _append_diff(
            entries, field, getattr(project, field), getattr(candidate, field)
        )

    before_scene = (
        project.scene_plan.model_dump(mode="json")
        if project.scene_plan is not None
        else None
    )
    after_scene = (
        candidate.scene_plan.model_dump(mode="json")
        if candidate.scene_plan is not None
        else None
    )
    if before_scene is not None and after_scene is not None:
        for field in _SCENE_PLAN_EDIT_FIELDS:
            _append_diff(
                entries,
                f"scene_plan.{field}",
                before_scene[field],
                after_scene[field],
            )

    old_shots = {shot.id: _editable_shot_dump(shot) for shot in project.shots}
    new_shots = {shot.id: _editable_shot_dump(shot) for shot in candidate.shots}
    old_order = [shot.id for shot in project.shots]
    new_order = [shot.id for shot in candidate.shots]
    shot_ids = new_order + [shot_id for shot_id in old_order if shot_id not in new_shots]

    for shot_id in shot_ids:
        old_shot = old_shots.get(shot_id)
        new_shot = new_shots.get(shot_id)
        path = f"shots.{shot_id}"
        if old_shot is None or new_shot is None:
            _append_diff(entries, path, old_shot, new_shot)
            continue

        for field in _SHOT_DESIGN_EDIT_FIELDS + ("storyboard_prompt",):
            _append_diff(
                entries, f"{path}.{field}", old_shot[field], new_shot[field]
            )
        old_plan = old_shot["plan"]
        new_plan = new_shot["plan"]
        if old_plan is None or new_plan is None:
            _append_diff(entries, f"{path}.plan", old_plan, new_plan)
        else:
            for field in _SHOT_PROMPT_EDIT_FIELDS:
                _append_diff(
                    entries,
                    f"{path}.plan.{field}",
                    old_plan[field],
                    new_plan[field],
                )
        old_keyframes = old_shot.get("keyframes") or {}
        new_keyframes = new_shot.get("keyframes") or {}
        for field in ("first_prompt", "last_prompt", "reference_image_ids"):
            _append_diff(
                entries,
                f"{path}.keyframes.{field}",
                old_keyframes.get(field),
                new_keyframes.get(field),
            )

    if changes.shot_order is not None:
        _append_diff(entries, "shot_order", old_order, new_order)
    return entries
