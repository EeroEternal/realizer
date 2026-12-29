"""Shared, host-agnostic film workflow engine.

The automatic ``realizer-agent-film`` CLI and the interactive Studio are
hosts over one workflow: neutral state, ports, policies and (in later tasks)
stage execution. Hosts own credentials, persistence, jobs and UI; this package
owns the stage graph and the data it operates on.
"""

from __future__ import annotations

from . import ports
from .models import (
    FirstFrameSource,
    GeneratedVideo,
    InspectionResult,
    KeyframeMode,
    KeyframeSet,
    LastFrameSource,
    ShotPlanResult,
    ShotState,
    ShotStatus,
    VideoAttempt,
    WorkflowGate,
    WorkflowGateAction,
    WorkflowGateStage,
    WorkflowPause,
    WorkflowResult,
    WorkflowState,
    WorkflowStatus,
)
from .policies import AutoPolicy, StudioPolicy, WorkflowPolicy

__all__ = [
    "AutoPolicy",
    "FirstFrameSource",
    "GeneratedVideo",
    "InspectionResult",
    "KeyframeMode",
    "KeyframeSet",
    "LastFrameSource",
    "ShotPlanResult",
    "ShotState",
    "ShotStatus",
    "StudioPolicy",
    "VideoAttempt",
    "WorkflowGate",
    "WorkflowGateAction",
    "WorkflowGateStage",
    "WorkflowPause",
    "WorkflowPolicy",
    "WorkflowResult",
    "WorkflowState",
    "WorkflowStatus",
    "ports",
]
