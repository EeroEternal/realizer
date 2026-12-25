"""Backend-agnostic Shot Control Plan (Issue #11 Priority #1: Realizer Context IR)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field, model_validator

from ..film_project import AxisSide, GazeDirection, Spec


class CameraControl(Spec):
    lens_mm: float = Field(default=50.0, ge=8.0, le=300.0)
    movement: str = "static"
    distance_m: tuple[float, float] | None = None
    aperture: float | None = Field(default=None, ge=1.0, le=22.0)
    focus: str | None = None


class ActorControl(Spec):
    identity: str = Field(min_length=1)
    costume: str = ""
    head_rotation_deg: tuple[float, float] | None = None
    axis_side: AxisSide | None = None
    gaze: GazeDirection | None = None
    portraits: list[str] = Field(default_factory=list, max_length=9)


class LightingControl(Spec):
    ambient_kelvin: int | None = Field(default=None, ge=1800, le=12000)
    key_kelvin: int | None = Field(default=None, ge=1800, le=12000)
    key_intensity: tuple[float, float] | None = None
    description: str = ""


class TimelineBeat(Spec):
    time: tuple[float, float]
    action: str = Field(min_length=1)
    lighting_cue: str | None = None

    @model_validator(mode="after")
    def check_order(self) -> TimelineBeat:
        if self.time[0] < 0 or self.time[1] <= self.time[0]:
            raise ValueError(f"invalid timeline interval: {self.time}")
        return self


class ShotControlPlan(Spec):
    """Canonical director-level IR compiled into backend-specific video generation requests."""

    shot_id: str = Field(min_length=1)
    duration: int = Field(default=5, ge=4, le=15)
    fps: int = Field(default=24, ge=12, le=60)
    scene_setting: str = ""
    subtext: str = ""
    raw_prompt: str | None = None
    camera: CameraControl = Field(default_factory=CameraControl)
    actor: ActorControl | None = None
    lighting: LightingControl = Field(default_factory=LightingControl)
    timeline: list[TimelineBeat] = Field(default_factory=list)
    first_frame: str | None = None
    last_frame: str | None = None
    reference_images: list[str] = Field(default_factory=list, max_length=9)
    prefer_schedule: bool = False
    preferred_mode: Literal["auto", "t2v", "i2v", "r2v"] = "auto"
    # L3 sampling controls (Issue #11: defaults calibrated from 72-clip FastH3 ablation).
    flow_shift: float | None = Field(default=None, ge=0.5, le=20.0)
    guidance_scale: float | None = Field(default=None, ge=1.0, le=20.0)
    negative_prompt: str | None = None
    text_embed_scale: float | None = Field(default=None, ge=0.1, le=3.0)
    prompt_blend_mode: Literal["blend", "replace"] = "blend"
    prompt_base_weight: float = Field(default=0.5, ge=0.0, le=2.0)

    @property
    def total_frames(self) -> int:
        return self.duration * self.fps

    def beat_frame_ranges(self) -> list[dict]:
        """Convert timeline seconds into 0-indexed frame intervals."""
        out = []
        for b in self.timeline:
            s_f = min(self.total_frames - 1, round(b.time[0] * self.fps))
            e_f = min(self.total_frames - 1, max(s_f, round(b.time[1] * self.fps) - 1))
            out.append({"start_frame": s_f, "end_frame": e_f, "action": b.action, "lighting_cue": b.lighting_cue})
        return out
