"""Ports the workflow engine calls; adapters implement them.

The engine receives already-constructed ports. Hosts own credentials, event
loops, persistence and process lifetime, so nothing here imports a concrete
service: adapters in ``realizer.workflow.adapters`` translate these neutral
interfaces to ``AgentDirector``, ``SeedreamClient``, H3, ``inspect_clip``,
``mix_film`` and the project/report stores.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any, Protocol, Sequence

from ..film_references import (
    ImageReview,
    KeyframePlan,
    ReferenceAsset,
    ReferencePlan,
)
from ..scene import ScriptPlan, ShotReview
from ..world import ShotPlan
from .models import (
    FirstFrameSource,
    GeneratedVideo,
    InspectionResult,
    ShotPlanResult,
    ShotState,
    VideoAttempt,
    WorkflowState,
)


class ScenePlanner(Protocol):
    """Turn a screenplay into characters, scenes and planned shots."""

    async def plan_scene(
        self, script: str, *, constraints: dict[str, Any] | None = None
    ) -> ScriptPlan: ...


class ReferencePlanner(Protocol):
    """Plan the character views and scene images the film needs."""

    async def plan_references(self, plan: ScriptPlan) -> ReferencePlan: ...


class ImageGenerator(Protocol):
    """Generate one image from a prompt and optional reference images."""

    async def generate(
        self,
        prompt: str,
        *,
        images: Sequence[Path] | None = None,
        size: str | None = None,
    ) -> bytes: ...


class ImageReviewer(Protocol):
    """Review one generated image against its prompt and references."""

    async def review_image(
        self,
        *,
        image_path: Path,
        prompt: str,
        references: Sequence[Path],
        context: dict[str, Any],
        kind: str,
        attempt: int,
        policy: dict[str, Any] | None = None,
    ) -> ImageReview: ...


class KeyframePlanner(Protocol):
    """Plan a shot's first/last-frame prompts and reference selection."""

    async def plan_keyframes(
        self,
        *,
        shot: ShotState,
        scene_plan: ScriptPlan,
        references: Sequence[ReferenceAsset],
        first_frame_source: FirstFrameSource,
    ) -> KeyframePlan: ...


class ShotPlanner(Protocol):
    """Plan the video prompt from a shot's fixed keyframes."""

    async def plan_shot(
        self,
        *,
        shot: ShotState,
        scene_plan: ScriptPlan,
        first_frame: Path | None,
        last_frame: Path | None,
        feedback: str | None = None,
        previous: dict[str, Any] | None = None,
        previous_shots: list[dict[str, Any]] | None = None,
    ) -> ShotPlanResult: ...


class VideoGenerator(Protocol):
    """Generate one clip to ``clip_path`` and return its provider task id."""

    async def generate_video(
        self,
        *,
        plan: ShotPlan,
        clip_path: Path,
        seed: int | None = None,
    ) -> GeneratedVideo: ...


class VideoReviewer(Protocol):
    """Review one generated clip against its shot context and technical data."""

    async def review_video(
        self,
        *,
        state: WorkflowState,
        shot: ShotState,
        attempt: VideoAttempt,
    ) -> ShotReview: ...


class TechnicalInspector(Protocol):
    """Inspect a clip's technical properties before the video review."""

    async def inspect(
        self,
        *,
        state: WorkflowState,
        shot: ShotState,
        clip: Path,
        attempt: int,
    ) -> InspectionResult: ...


class Mixer(Protocol):
    """Assemble accepted clips into a master and return its timeline."""

    async def mix(
        self, *, state: WorkflowState, out_path: Path
    ) -> dict[str, Any]: ...


class WorkflowStore(Protocol):
    """Persist and reload the canonical workflow state."""

    def save(self, state: WorkflowState) -> None: ...

    def load(self, project_id: str) -> WorkflowState: ...
