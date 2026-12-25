"""Temporal lighting continuity planner (Issue #11 Section 4.5).

Models light source paths, color temperatures, and intensity curves over a shot's
timeline so both previsualization and post-generation flicker QA can distinguish
planned dramatic lighting transitions (e.g. approaching headlight sweep) from
unintended diffusion flicker.
"""

from __future__ import annotations

import json
import re
from pathlib import Path

from pydantic import Field, model_validator

from ..film_project import Point, Spec


class LightSource(Spec):
    light_id: str = Field(min_length=1)
    temperature_k: int = Field(default=3200, ge=1800, le=12000)
    position_start: Point = (0.0, -3.0, 4.0)
    position_end: Point = (0.0, -3.0, 4.0)
    intensity_curve: list[tuple[float, float]] = Field(default_factory=lambda: [(0.0, 0.5), (5.0, 0.5)])
    shadow_softness: float = Field(default=0.35, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def check_curve(self) -> LightSource:
        if not self.intensity_curve:
            raise ValueError("intensity_curve must have at least one keyframe")
        prev_t = -1.0
        for t, v in self.intensity_curve:
            if t < prev_t or t < 0.0:
                raise ValueError(f"intensity_curve timestamps must be non-decreasing >= 0: {self.intensity_curve}")
            if not (0.0 <= v <= 1.0):
                raise ValueError(f"intensity_curve values must be normalized in [0, 1]: {v}")
            prev_t = t
        return self

    def intensity_at(self, time_s: float) -> float:
        curve = self.intensity_curve
        if time_s <= curve[0][0]:
            return curve[0][1]
        if time_s >= curve[-1][0]:
            return curve[-1][1]
        for (t0, v0), (t1, v1) in zip(curve, curve[1:]):
            if t0 <= time_s <= t1:
                if t1 == t0:
                    return v1
                alpha = (time_s - t0) / (t1 - t0)
                return v0 + (v1 - v0) * alpha
        return curve[-1][1]


class LightingPlan(Spec):
    shot_id: str = Field(min_length=1)
    fps: int = Field(default=24, ge=12, le=60)
    duration_s: float = Field(gt=0.0)
    ambient_kelvin: int = Field(default=5600, ge=1800, le=12000)
    ambient_intensity: float = Field(default=0.35, ge=0.0, le=1.0)
    description: str = ""
    sources: list[LightSource] = Field(default_factory=list)
    planned_transitions: list[dict[str, object]] = Field(default_factory=list)

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        tmp.replace(path)
        return path


def evaluate_lighting_at(plan: LightingPlan, time_s: float) -> dict[str, float]:
    """Evaluate total normalized intensity and weighted color temperature at time_s."""
    total_w = plan.ambient_intensity
    weighted_k = plan.ambient_intensity * plan.ambient_kelvin
    key_sum = 0.0
    for src in plan.sources:
        val = src.intensity_at(time_s)
        key_sum += val
        total_w += val
        weighted_k += val * src.temperature_k
    eff_k = weighted_k / total_w if total_w > 1e-6 else float(plan.ambient_kelvin)
    return {
        "time_s": round(time_s, 4),
        "ambient_intensity": round(plan.ambient_intensity, 4),
        "key_intensity": round(key_sum, 4),
        "total_intensity": round(min(2.0, plan.ambient_intensity + key_sum), 4),
        "effective_kelvin": round(eff_k, 1),
    }


def planned_luma_allowance(
    plan: LightingPlan | None,
    start_frame: int,
    end_frame: int,
    *,
    frame_margin: int = 4,
) -> float:
    """Compute extra allowed 0-255 luma delta for an intentional lighting ramp across [start_frame, end_frame]."""
    if plan is None or not plan.sources:
        return 0.0
    t0 = max(0, start_frame - frame_margin) / plan.fps
    t1 = min(plan.duration_s, max(t0, (end_frame + frame_margin) / plan.fps))
    s0 = evaluate_lighting_at(plan, t0)
    s1 = evaluate_lighting_at(plan, t1)
    delta_intensity = abs(s1["total_intensity"] - s0["total_intensity"])
    # A full 0->1 normalized key light ramp corresponds to up to ~55 luma levels across its window.
    return round(delta_intensity * 55.0, 2)


_DYNAMIC_LIGHT_RE = re.compile(
    r"sweep|headlight|beam|flash|flicker|lightning|passing|sunrise|dim|brighten|approaching|扫光|车灯|光束|闪电|渐亮|渐暗",
    re.IGNORECASE,
)


def infer_lighting_plan(
    shot_id: str,
    description: str = "",
    *,
    duration: float = 5.0,
    fps: int = 24,
    ambient_kelvin: int | None = None,
    key_kelvin: int | None = None,
    key_intensity: tuple[float, float] | None = None,
) -> LightingPlan:
    """Construct a structured LightingPlan from Context IR / Shot lighting metadata."""
    text = (description or "").strip()
    amb_k = ambient_kelvin
    if amb_k is None:
        if re.search(r"night|moon|teal|rain|cold|blue|夜|冷", text, re.IGNORECASE):
            amb_k = 6500
        elif re.search(r"sunset|golden|amber|candle|warm|黄昏|暖", text, re.IGNORECASE):
            amb_k = 3600
        else:
            amb_k = 5600

    k_k = key_kelvin
    if k_k is None:
        if re.search(r"amber|gold|warm|tungsten|lantern|headlight|lamp|暖|琥珀|钨丝", text, re.IGNORECASE):
            k_k = 3200
        elif re.search(r"neon|cyan|moon|cold|霓虹|月光", text, re.IGNORECASE):
            k_k = 6800
        else:
            k_k = 4800

    if key_intensity is not None:
        v0, v1 = max(0.0, min(1.0, key_intensity[0])), max(0.0, min(1.0, key_intensity[1]))
    elif _DYNAMIC_LIGHT_RE.search(text):
        v0, v1 = 0.15, 0.85
    else:
        v0, v1 = 0.55, 0.55

    mid_t = round(duration * 0.5, 3)
    curve = [(0.0, v0), (mid_t, round((v0 + v1) / 2.0, 3)), (float(duration), v1)]
    src = LightSource(
        light_id="primary_key",
        temperature_k=k_k,
        position_start=(4.0, -2.0, 3.0),
        position_end=(1.5, -1.5, 2.2) if abs(v1 - v0) > 0.1 else (4.0, -2.0, 3.0),
        intensity_curve=curve,
        shadow_softness=0.35,
    )

    transitions: list[dict[str, object]] = []
    if abs(v1 - v0) >= 0.2:
        transitions.append(
            {
                "light_id": src.light_id,
                "start_frame": 0,
                "end_frame": max(1, int(round(duration * fps)) - 1),
                "intensity_delta": round(v1 - v0, 3),
                "reason": text or "planned key intensity ramp",
            }
        )

    return LightingPlan(
        shot_id=shot_id,
        fps=fps,
        duration_s=float(duration),
        ambient_kelvin=amb_k,
        ambient_intensity=0.35,
        description=text,
        sources=[src],
        planned_transitions=transitions,
    )
