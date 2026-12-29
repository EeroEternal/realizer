"""Control policies: automation auto-advance versus Studio user gates.

A policy answers one question per stage: does the workflow stop here and wait
for the user? Policies are pure: they read the in-memory
:class:`~realizer.workflow.models.WorkflowState` and
:class:`~realizer.workflow.models.WorkflowPause` and return a gate (or
``None``). They never touch the filesystem, providers or jobs; the engine and
the host own persistence and execution.
"""

from __future__ import annotations

from typing import TYPE_CHECKING, Protocol

from .models import WorkflowGate, WorkflowGateAction, WorkflowPause, WorkflowState

if TYPE_CHECKING:
    from ..config import Settings
    from ..studio import ShotQualityReport
    from ..world import ShotPlan


def technical_pass(
    report: ShotQualityReport, plan: ShotPlan | None, settings: Settings
) -> bool:
    """Apply the existing technical/seam acceptance predicate without I/O."""
    ok = bool(report.passed)
    if plan is not None and plan.first_frame and settings.h3_provider != "mock":
        if report.seam_psnr_db is None:
            return False
        ok = ok and report.seam_psnr_db >= settings.seam_psnr_warn
    return ok


_REFERENCE_ACTIONS: list[WorkflowGateAction] = ["retry", "edit", "continue"]
_REFERENCE_FAILURE_ACTIONS: list[WorkflowGateAction] = ["retry", "edit"]
_KEYFRAME_ACTIONS: list[WorkflowGateAction] = ["retry", "edit", "continue"]
_VIDEO_ACTIONS: list[WorkflowGateAction] = ["accept", "retry"]


class WorkflowPolicy(Protocol):
    """The gate decisions a host policy must provide.

    Implementations are pure and synchronous because gates are derived from
    state, not from I/O.
    """

    #: Whether a passing video review may be accepted without a user command.
    auto_accept_video: bool

    def after_references(self, state: WorkflowState) -> WorkflowGate | None:
        """Gate after every reference image was accepted and reviewed."""

    def after_keyframes(
        self, state: WorkflowState, shot_id: str
    ) -> WorkflowGate | None:
        """Gate after one shot's keyframes were accepted and reviewed."""

    def after_video(self, state: WorkflowState, shot_id: str) -> WorkflowGate | None:
        """Gate after one shot's video was generated and reviewed."""

    def image_failure(
        self, state: WorkflowState, pause: WorkflowPause
    ) -> WorkflowGate | None:
        """Gate for an image stage that exhausted its retry budget."""


class AutoPolicy:
    """Automation policy: advance through every stage and auto-accept video."""

    auto_accept_video: bool = True

    def after_references(self, state: WorkflowState) -> WorkflowGate | None:
        return None

    def after_keyframes(
        self, state: WorkflowState, shot_id: str
    ) -> WorkflowGate | None:
        return None

    def after_video(self, state: WorkflowState, shot_id: str) -> WorkflowGate | None:
        return None

    def image_failure(
        self, state: WorkflowState, pause: WorkflowPause
    ) -> WorkflowGate | None:
        return None


class StudioPolicy:
    """Studio policy: stop at explicit user gates and never auto-accept video."""

    auto_accept_video: bool = False

    def after_references(self, state: WorkflowState) -> WorkflowGate | None:
        return WorkflowGate(
            stage="references_reviewed",
            reason="Reference images are ready for review",
            actions=list(_REFERENCE_ACTIONS),
        )

    def after_keyframes(
        self, state: WorkflowState, shot_id: str
    ) -> WorkflowGate | None:
        return WorkflowGate(
            stage="keyframes_reviewed",
            shot_id=shot_id,
            reason=f"Keyframes for shot {shot_id!r} are ready for review",
            actions=list(_KEYFRAME_ACTIONS),
        )

    def after_video(self, state: WorkflowState, shot_id: str) -> WorkflowGate | None:
        return WorkflowGate(
            stage="video_acceptance",
            shot_id=shot_id,
            reason=f"Video for shot {shot_id!r} is ready for acceptance",
            actions=list(_VIDEO_ACTIONS),
        )

    def image_failure(
        self, state: WorkflowState, pause: WorkflowPause
    ) -> WorkflowGate | None:
        # Reference images are film-wide; keyframe failures name their shot.
        stage = "keyframes_reviewed" if pause.shot_id else "references_reviewed"
        return WorkflowGate(
            stage=stage,
            shot_id=pause.shot_id,
            reason=pause.error or f"{pause.stage} image was not accepted",
            actions=list(_REFERENCE_FAILURE_ACTIONS),
            pause=True,
        )
