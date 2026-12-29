"""Neutral workflow state, gates, pauses and attempt models.

The shared film workflow engine is host-agnostic: this module is the canonical
state both the automatic ``realizer-agent-film`` CLI and the interactive Studio
project into. Nothing here imports Studio project types; the existing planning,
review and reference/keyframe models are reused verbatim so persisted data from
both hosts keeps loading.

Pydantic models forbid unknown fields: new fields are added deliberately here
rather than silently collected at runtime.
"""

from __future__ import annotations

from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from ..film_references import (
    ImageReview,
    KeyframeAsset,
    ReferenceAsset,
    ReferencePlan,
)
from ..scene import ContinuityMode, ScriptPlan, ShotReview
from ..world import ShotPlan

WorkflowStatus = Literal["running", "awaiting_user", "paused", "failed", "complete"]
"""Lifecycle of one workflow run (a Studio project or an automation run)."""

KeyframeMode = Literal["first_last", "first_only"]
"""How a shot's keyframes are generated.

``first_last`` generates/reuses a first and last frame; ``first_only`` sends
only a first frame to the video model.
"""

FirstFrameSource = Literal["generated", "previous", "from_shot", "previous_video"]
"""Where a shot's first keyframe came from (``previous_video`` is the accepted
video last frame used by Studio's continuous ``first_only`` shots)."""

LastFrameSource = Literal["generated", "none"]
"""Whether the shot has a generated last keyframe."""

ShotStatus = Literal[
    "needs_keyframes",
    "keyframes_reviewed",
    "needs_prompt",
    "prompt_ready",
    "needs_video",
    "video_reviewed",
    "accepted",
    "failed",
]
"""Per-shot workflow stage. Legacy Studio shots stay ``needs_keyframes`` until
the user starts the new keyframe flow."""

WorkflowGateStage = Literal[
    "references_reviewed", "keyframes_reviewed", "video_acceptance"
]
"""The user gates a policy can return."""

WorkflowGateAction = Literal["retry", "edit", "continue", "accept"]
"""Actions a host may expose for a gate."""


class WorkflowGate(BaseModel):
    """A point where the workflow waits for an explicit user decision."""

    model_config = ConfigDict(extra="forbid")

    stage: WorkflowGateStage
    shot_id: str | None = None
    reason: str = ""
    actions: list[WorkflowGateAction] = Field(default_factory=list)
    # True when the gate is also a pause: image review exhausted its attempts
    # and the stage cannot continue without retry/edit.
    pause: bool = False


class WorkflowPause(BaseModel):
    """Structured pending or exhausted image-stage attempt payload.

    Mirrors the automation report's ``pause`` object so hosts can persist or
    serialize it unchanged: ``stage`` names the active/failing image stage,
    ``owner`` its asset/shot and ``attempt_history`` every generation+review
    attempt consumed by the current retry cycle.  A running state checkpoints
    the in-progress cycle here; a paused state retains its final failure.
    """

    model_config = ConfigDict(extra="forbid")

    stage: str
    shot_id: str | None = None
    image_id: str | None = None
    owner: str | None = None
    attempts: int = Field(default=0, ge=0)
    attempt_history: list[dict[str, Any]] = Field(default_factory=list)
    review: ImageReview | None = None
    error: str | None = None

    @model_validator(mode="after")
    def mirror_owner(self):
        # Reference-image pauses use both names historically; keyframe pauses
        # only carry the shot-level owner. Keep the two in sync.
        if self.image_id is None:
            self.image_id = self.owner
        elif self.owner is None:
            self.owner = self.image_id
        return self


class KeyframeSet(KeyframeAsset):
    """Neutral per-shot keyframe set with workflow mode and reviews.

    This is the existing automation ``KeyframeAsset`` shape plus the fields the
    workflow needs: ``mode`` (first+last versus first-only), the individual
    review verdicts and an optional last frame. Subclassing keeps older
    keyframe dumps loadable without translation.
    """

    model_config = ConfigDict(extra="forbid")

    mode: KeyframeMode = "first_last"
    first_frame: str | None = None
    last_frame: str | None = None
    first_source: FirstFrameSource = "generated"
    last_source: LastFrameSource = "generated"
    first_prompt: str | None = None
    last_prompt: str | None = None
    reference_image_ids: list[str] = Field(default_factory=list)
    # Advances only when replacement media/dependencies commit. Attempt and
    # review checkpoints retain the previous value so Studio persistence never
    # mistakes transient history for a keyframe replacement.
    committed_revision: int = Field(default=0, ge=0)
    first_review: ImageReview | None = None
    last_review: ImageReview | None = None


class VideoAttempt(BaseModel):
    """One generated (and possibly reviewed) video attempt for a shot."""

    model_config = ConfigDict(extra="forbid")

    attempt: int = Field(ge=1)
    seed: int | None = None
    task: str | None = None
    clip: str | None = None
    contact_sheet: str | None = None
    technical: dict[str, Any] = Field(default_factory=dict)
    technical_pass: bool = False
    # The plan and storyboard actually used for this attempt: video retries
    # replan the prompt while keeping the shot's keyframes fixed.
    plan: ShotPlan | None = None
    storyboard_prompt: str | None = None
    review: ShotReview | None = None
    accepted: bool = False
    error: str | None = None


class InspectionResult(BaseModel):
    """Neutral technical inspection of one generated clip."""

    model_config = ConfigDict(extra="forbid")

    contact_sheet: str | None = None
    technical: dict[str, Any] = Field(default_factory=dict)
    technical_pass: bool = False


class GeneratedVideo(BaseModel):
    """A generated clip plus the provider task id that produced it."""

    model_config = ConfigDict(extra="forbid")

    clip: str
    task: str | None = None


class ShotPlanResult(BaseModel):
    """What a shot planner returns: the plan and its storyboard prompt."""

    model_config = ConfigDict(extra="forbid")

    plan: ShotPlan
    storyboard_prompt: str | None = None


class ShotState(BaseModel):
    """Neutral state for one shot in the workflow.

    ``keyframes`` stays ``None`` for legacy Studio shots, which keep their
    existing ``t2va``/``ref2va``/``i2v`` route until the user starts the new
    keyframe flow.
    """

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    scene_index: int = Field(ge=0)
    characters: list[str] = Field(default_factory=list)
    continuity: ContinuityMode = "hard_cut"
    from_shot: str | None = None
    scene_reference_shots: list[str] = Field(default_factory=list)
    # Design fields mirror a PlanShot so the screenplay's shot list maps 1:1.
    beat: str = ""
    duration: int = Field(default=6, ge=1)
    dialogue: list[str] = Field(default_factory=list)
    screen_text: list[str] = Field(default_factory=list)
    shot_design: str = ""
    prompt_brief: str = ""
    allow_static: bool = False
    keyframes: KeyframeSet | None = None
    plan: ShotPlan | None = None
    storyboard_prompt: str | None = None
    attempts: list[VideoAttempt] = Field(default_factory=list)
    selected_attempt: int | None = None
    status: ShotStatus = "needs_keyframes"

    @field_validator("keyframes", mode="before")
    @classmethod
    def accept_keyframe_asset(cls, value: Any) -> Any:
        """Accept an existing automation ``KeyframeAsset`` value directly."""
        if isinstance(value, KeyframeAsset) and not isinstance(value, KeyframeSet):
            return value.model_dump()
        return value

    @model_validator(mode="after")
    def check_continuity(self):
        if self.continuity == "from_shot" and not self.from_shot:
            raise ValueError("shot continuity 'from_shot' requires from_shot")
        return self


class WorkflowState(BaseModel):
    """Canonical state of one film workflow run.

    The host owns persistence, credentials and jobs; this object owns the
    scene/reference plan, accepted reference assets, per-shot keyframes, plans,
    video attempts and the current workflow status/gate/pause.  While an image
    stage is running, ``pause`` checkpoints its current attempt history so a
    store reload can recover failed/rejected attempts before final exhaustion.
    """

    model_config = ConfigDict(extra="forbid")

    project_id: str = ""
    title: str = "Untitled"
    scene_plan: ScriptPlan | None = None
    reference_plan: ReferencePlan | None = None
    references: list[ReferenceAsset] = Field(default_factory=list)
    shots: list[ShotState] = Field(default_factory=list)
    status: WorkflowStatus = "running"
    gate: WorkflowGate | None = None
    pause: WorkflowPause | None = None
    revision: int = Field(default=0, ge=0)


class WorkflowResult(BaseModel):
    """A stage result: the new state plus an optional gate or pause."""

    model_config = ConfigDict(extra="forbid")

    state: WorkflowState
    gate: WorkflowGate | None = None
    pause: WorkflowPause | None = None
