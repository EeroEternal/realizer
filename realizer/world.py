"""World state and shot models.

The LLM "universe" is a small structured document that the director keeps
up to date; the DiT realizer only ever sees the shot plan derived from it.
"""

from __future__ import annotations

import time
import uuid
from typing import Literal

from pydantic import BaseModel, Field

ShotMode = Literal["t2v", "i2v", "r2v"]
ShotStatus = Literal[
    "planned", "submitted", "running", "ready", "failed", "cancelled", "superseded"
]


class Camera(BaseModel):
    position: str = "eye-level, first-person"
    movement: str = "slow dolly forward"


class Character(BaseModel):
    id: str
    description: str = ""
    appearance_ref: str | None = None


class Continuity(BaseModel):
    """What carries over from the previous clip into the next one."""

    style: str = "cinematic, 35mm film grain, natural light"
    last_clip: str | None = None
    last_frame: str | None = None


class WorldState(BaseModel):
    location: str
    time_of_day: str = "night"
    weather: str = "clear"
    camera: Camera = Field(default_factory=Camera)
    characters: list[Character] = Field(default_factory=list)
    objects: list[str] = Field(default_factory=list)
    narrative: str = ""
    continuity: Continuity = Field(default_factory=Continuity)
    turn: int = 0

    def touch(self) -> None:
        self.turn += 1


class ShotPlan(BaseModel):
    """One H3 request, already reduced to what the API accepts."""

    prompt: str
    mode: ShotMode = "t2v"
    first_frame: str | None = None
    last_frame: str | None = None
    reference_images: list[str] = Field(default_factory=list)
    reference_videos: list[str] = Field(default_factory=list)
    reference_audios: list[str] = Field(default_factory=list)
    duration: int | None = None
    resolution: str | None = None
    ratio: str | None = None
    # Explicit opt-out of continuity: cut to a brand new scene instead of
    # continuing from the previous clip's last frame.
    hard_cut: bool = False
    rationale: str = ""


class StatePatch(BaseModel):
    """Partial world update produced together with a plan."""

    location: str | None = None
    time_of_day: str | None = None
    weather: str | None = None
    camera_position: str | None = None
    camera_movement: str | None = None
    objects: list[str] | None = None
    narrative: str | None = None

    def apply(self, state: WorldState) -> None:
        if self.location:
            state.location = self.location
        if self.time_of_day:
            state.time_of_day = self.time_of_day
        if self.weather:
            state.weather = self.weather
        if self.camera_position:
            state.camera.position = self.camera_position
        if self.camera_movement:
            state.camera.movement = self.camera_movement
        if self.objects is not None:
            state.objects = self.objects
        if self.narrative:
            state.narrative = self.narrative


class DirectorDecision(BaseModel):
    patch: StatePatch = Field(default_factory=StatePatch)
    plan: ShotPlan
    source: str = "rule"
    warning: str | None = None


class Shot(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    session_id: str
    index: int
    intent: str
    plan: ShotPlan
    status: ShotStatus = "planned"
    task_id: str | None = None
    clip_path: str | None = None
    last_frame_path: str | None = None
    first_frame_path: str | None = None
    seam_psnr: float | None = None
    continuity_warning: str | None = None
    drift_note: str | None = None
    # A speculative shot is a guess at the user's next intent. It never touches
    # the world state until the user actually asks for it.
    speculative: bool = False
    patch: StatePatch | None = None
    # Measured usage and cost, present once the task has been queried with
    # response_format=flat.
    usage: dict | None = None
    cost_usd: float | None = None
    error: str | None = None
    created_at: float = Field(default_factory=time.time)
    finished_at: float | None = None

    @property
    def latency(self) -> float | None:
        if self.finished_at is None:
            return None
        return self.finished_at - self.created_at


class Session(BaseModel):
    id: str = Field(default_factory=lambda: uuid.uuid4().hex[:12])
    state: WorldState
    auto_advance: bool = False
    prefetch: bool = False
    max_speculative: int = 1
    max_shots: int = 12
    created_at: float = Field(default_factory=time.time)
