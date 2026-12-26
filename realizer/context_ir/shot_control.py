"""Backend-agnostic Shot Control Plan (Issue #11 & Issue #18 Protocol v1: Realizer Context IR)."""

from __future__ import annotations

from typing import Any, Literal

from pydantic import Field, model_validator

from ..film_project import AxisSide, GazeDirection, Spec

CONTROL_SCHEMA_VERSION = 1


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
    subject: str | None = None
    lighting_cue: str | None = None
    ramp_s: float = Field(default=0.25, ge=0.0, le=5.0)
    weight: float = Field(default=1.0, ge=0.0, le=2.0)

    @model_validator(mode="before")
    @classmethod
    def _accept_seconds_alias(cls, data: Any) -> Any:
        if isinstance(data, dict) and "seconds" in data and "time" not in data:
            copied = dict(data)
            copied["time"] = copied.pop("seconds")
            return copied
        return data

    @model_validator(mode="after")
    def check_order(self) -> TimelineBeat:
        if self.time[0] < 0 or self.time[1] <= self.time[0]:
            raise ValueError(f"invalid timeline interval: {self.time}")
        return self


class RegionControl(Spec):
    """Spatial region condition with explicit exclusion list and optional time window."""

    mask_id: str = Field(min_length=1)
    condition: str = Field(min_length=1)
    exclude: list[str] = Field(default_factory=list)
    box: tuple[float, float, float, float] | None = None
    keyframes: list[dict[str, Any]] = Field(default_factory=list)
    feather: float = Field(default=0.08, ge=0.0, le=0.5)
    strength: float = Field(default=1.0, ge=0.0, le=2.0)
    seconds: tuple[float, float] | None = None

    @model_validator(mode="after")
    def _validate_bounds(self) -> RegionControl:
        if self.box is not None:
            x1, y1, x2, y2 = self.box
            if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
                raise ValueError(f"invalid normalized region box: {self.box}")
        if self.seconds is not None:
            if self.seconds[0] < 0 or self.seconds[1] <= self.seconds[0]:
                raise ValueError(f"invalid region seconds interval: {self.seconds}")
        return self


class DiffusionPolicyParams(Spec):
    """Structured diffusion execution knobs chosen by rule or LLM director."""

    num_inference_steps: int | None = Field(default=None, ge=1, le=100)
    guidance_scale: float | None = Field(default=None, ge=1.0, le=20.0)
    flow_shift: float | None = Field(default=None, ge=0.5, le=20.0)
    text_embed_scale: float | None = Field(default=None, ge=0.1, le=3.0)
    prompt_blend_mode: Literal["blend", "replace"] | None = None
    prompt_blend_curve: Literal["constant", "linear", "cosine"] | None = None
    prompt_base_weight: float | None = Field(default=None, ge=0.0, le=2.0)
    negative_prompt: str | None = None
    prompt_schedule: list[dict[str, Any]] = Field(default_factory=list)
    layer_controls: list[dict[str, Any]] = Field(default_factory=list)
    attention_biases: list[dict[str, Any]] = Field(default_factory=list)
    enable_video_timeline: bool = False
    enable_spatial_regions: bool = False
    enable_kv_reuse: bool = False
    enable_mid_preview: bool = False


class BudgetPolicy(Spec):
    """Per-shot or per-run cost and retry budget constraints."""

    max_retakes: int = Field(default=2, ge=0, le=20)
    max_total_requests: int = Field(default=6, ge=1, le=100)
    max_gpu_seconds: float = Field(default=600.0, gt=0.0)
    max_llm_cost_usd: float = Field(default=1.0, ge=0.0)


class ShotControlPlan(Spec):
    """Canonical director-level IR compiled into backend-specific video generation requests."""

    schema_version: int = Field(default=CONTROL_SCHEMA_VERSION, ge=1)
    shot_id: str = Field(min_length=1)
    duration: int = Field(default=5, ge=4, le=15)
    fps: int = Field(default=24, ge=12, le=60)
    scene_setting: str = ""
    subtext: str = ""
    constraints: list[str] = Field(default_factory=list)
    reference_ids: list[str] = Field(default_factory=list, max_length=9)
    camera: CameraControl = Field(default_factory=CameraControl)
    actor: ActorControl | None = None
    lighting: LightingControl = Field(default_factory=LightingControl)
    timeline: list[TimelineBeat] = Field(default_factory=list)
    regions: list[RegionControl] = Field(default_factory=list)
    diffusion: DiffusionPolicyParams | None = None
    budget: BudgetPolicy | None = None
    first_frame: str | None = None
    last_frame: str | None = None
    reference_images: list[str] = Field(default_factory=list, max_length=9)
    prefer_schedule: bool = False
    preferred_mode: Literal["auto", "t2v", "i2v", "r2v"] = "auto"

    @classmethod
    def from_protocol_dict(
        cls,
        payload: dict[str, Any],
        *,
        asset_registry: dict[str, str] | None = None,
    ) -> ShotControlPlan:
        """Parse an Issue #18 upper-level JSON control plan and resolve reference_ids if provided."""
        data = dict(payload)
        if "duration_s" in data and "duration" not in data:
            data["duration"] = int(round(float(data.pop("duration_s"))))
        if "video_timeline" in data and "timeline" not in data:
            data["timeline"] = data.pop("video_timeline")
        ref_ids = list(data.get("reference_ids") or [])
        if asset_registry and ref_ids and not data.get("reference_images"):
            resolved = []
            missing = []
            for rid in ref_ids:
                if rid in asset_registry:
                    resolved.append(asset_registry[rid])
                else:
                    missing.append(rid)
            if missing:
                raise ValueError(f"unresolved reference_ids: {missing}")
            data["reference_images"] = resolved
        if data.get("diffusion") and isinstance(data["diffusion"], dict):
            if data["diffusion"].get("prompt_schedule"):
                data.setdefault("prefer_schedule", True)
        return cls.model_validate(data)

    @property
    def total_frames(self) -> int:
        return self.duration * self.fps

    def beat_frame_ranges(self) -> list[dict]:
        """Convert timeline seconds into 0-indexed frame intervals."""
        out = []
        for b in self.timeline:
            s_f = min(self.total_frames - 1, round(b.time[0] * self.fps))
            e_f = min(self.total_frames - 1, max(s_f, round(b.time[1] * self.fps) - 1))
            out.append(
                {
                    "start_frame": s_f,
                    "end_frame": e_f,
                    "subject": b.subject,
                    "action": b.action,
                    "lighting_cue": b.lighting_cue,
                    "ramp_s": b.ramp_s,
                    "weight": b.weight,
                }
            )
        return out
