"""Multi-Lever Automatic Repair Planner & Before/After Delta Ledger (Issue #11 §4.8 & §7)."""

from __future__ import annotations

from typing import Literal

from pydantic import Field

from ..film_project import Spec
from ..film_review import DIRECTIONS
from ..h3 import BACKEND_CAPABILITIES
from ..world import ShotPlan
from .failure_analyzer import FailureDiagnosis


class RepairPlan(Spec):
    action: Literal["none", "retake_with_repair"]
    primary_cause: str | None = None
    correction: str | None = None
    direction: str | None = None
    target_frames: tuple[int, int] | None = None
    param_adjustments: dict[str, object] = Field(default_factory=dict)
    rationale: str = ""
    retakes_remaining: int = Field(ge=0)


def _build_lighting_repair_schedule(cause: str, current_plan: ShotPlan) -> list[dict]:
    """Build a 2-stage progressive schedule so cosine blending actively stabilizes exposure."""
    first_line = (current_plan.prompt.splitlines()[0] if current_plan.prompt else "").strip()
    structure_anchor = first_line[:220] if first_line else "balanced cinema framing and steady ambient exposure"
    lighting_cue = DIRECTIONS.get(cause) or DIRECTIONS["lighting"]
    return [
        {
            "start": 0.0,
            "end": 0.45,
            "weight": 1.0,
            "prompt": f"{structure_anchor}. Stable camera framing and even base exposure.",
        },
        {
            "start": 0.45,
            "end": 1.0,
            "weight": 1.0,
            "prompt": f"{lighting_cue} Smooth highlight rolloff, subtle 35mm analog grain, zero flicker.",
        },
    ]


def build_repair_plan(
    diagnosis: FailureDiagnosis,
    current_plan: ShotPlan,
    *,
    provider: str,
    max_retakes: int,
    retakes_used: int,
) -> RepairPlan:
    """Turn a FailureDiagnosis into concrete prompt + diffusion parameter repairs."""
    remaining = max(0, max_retakes - retakes_used)
    if diagnosis.passed or remaining <= 0:
        return RepairPlan(
            action="none",
            primary_cause=diagnosis.primary_cause,
            rationale="take passed" if diagnosis.passed else "retake budget exhausted",
            retakes_remaining=remaining,
        )

    cause = diagnosis.primary_cause
    corr = cause if cause in DIRECTIONS else None
    direction = DIRECTIONS[corr] if corr else None
    target_frames = (
        (diagnosis.frame_issues[0].start_frame, diagnosis.frame_issues[0].end_frame)
        if diagnosis.frame_issues
        else None
    )

    if cause == "acting":
        for issue in diagnosis.frame_issues:
            if issue.dimension == "smile_onset":
                target_frames = (issue.start_frame, issue.end_frame)
                direction = (
                    "Start with relaxed cheeks, then gradually lift both lip corners "
                    "and soften the eyes. Hold a natural smile with lips closed."
                )
                break
            if issue.dimension == "mouth_open":
                target_frames = (issue.start_frame, issue.end_frame)
                direction = (
                    "Keep the lips gently closed throughout. Convey emotion through the eyes, "
                    "cheeks and subtle head movement without speaking."
                )
                break

    if cause == "identity":
        for issue in diagnosis.frame_issues:
            if issue.dimension == "face_shape":
                target_frames = (issue.start_frame, issue.end_frame)
                direction = (
                    "Preserve the reference portrait's natural cheek width and forehead-to-chin height. "
                    "Keep the facial proportions stable through expression changes and head turns."
                )
                break

    from ..film_director_qa import CUES

    for issue in diagnosis.frame_issues:
        if issue.dimension.startswith("director_"):
            cue = CUES.get(issue.dimension.removeprefix("director_"))
            if cue and cue[0] == cause:
                target_frames = (issue.start_frame, issue.end_frame)
                direction = cue[1]
                break

    caps = BACKEND_CAPABILITIES.get(provider, {})
    supports_l3 = bool(caps.get("supports_prompt_schedule") and caps.get("supports_text_embed_scale"))
    # Only emit L3 inference parameter adjustments on real L3-capable engines (e.g., omni),
    # leaving offline mock / cloud endpoints clean and free of unsupported param churn.
    adjustments: dict[str, object] = {}
    rationale_parts: list[str] = []
    if corr:
        rationale_parts.append(f"apply director cue '{corr}'")

    if supports_l3 and provider != "mock" and cause:
        if cause == "physics":
            # 72-clip ablation: hard replace scheduling destabilizes high-motion physics;
            # drop aggressive schedules or soften to blend(0.6) with steady flow_shift=5.5.
            if current_plan.prompt_schedule:
                adjustments["prompt_schedule"] = []
                rationale_parts.append("cleared destabilizing prompt_schedule per 72-clip ablation")
            adjustments["flow_shift"] = 5.5
            adjustments["text_embed_scale"] = 1.0
            adjustments["prompt_blend_mode"] = "blend"
            adjustments["prompt_base_weight"] = 0.6
        elif cause in ("lighting", "color_match"):
            adjustments["flow_shift"] = 5.5
            adjustments["text_embed_scale"] = 1.0
            adjustments["prompt_blend_mode"] = "blend"
            adjustments["prompt_base_weight"] = 0.5
            adjustments["prompt_blend_curve"] = "cosine"
            if not current_plan.prompt_schedule:
                adjustments["prompt_schedule"] = _build_lighting_repair_schedule(cause, current_plan)
            rationale_parts.append(
                "stabilized lighting via 2-stage schedule + cosine blend(0.5) & flow_shift=5.5"
            )
        elif cause == "continuity":
            adjustments["flow_shift"] = 5.5
            adjustments["text_embed_scale"] = 0.95
            adjustments["prompt_blend_mode"] = "blend"
            adjustments["prompt_base_weight"] = 0.65
            rationale_parts.append("strengthened opening-frame anchor dominance (base_weight=0.65)")
        elif cause in ("identity", "wardrobe", "acting", "framing", "setting", "eyeline"):
            # 72-clip cafe_dialogue ablation: blend(0.5) + text_embed_scale=1.08 improves close-up stability
            adjustments["text_embed_scale"] = 1.08
            adjustments["prompt_blend_mode"] = "blend"
            adjustments["prompt_base_weight"] = 0.5
            rationale_parts.append("boosted semantic/identity adherence (text_embed_scale=1.08, blend=0.5)")

    return RepairPlan(
        action="retake_with_repair",
        primary_cause=cause,
        correction=corr,
        direction=direction,
        target_frames=target_frames,
        param_adjustments=adjustments,
        rationale="; ".join(rationale_parts) or "retry with new seed",
        retakes_remaining=remaining - 1,
    )


def apply_repair_to_plan(base_plan: ShotPlan, repair: RepairPlan) -> ShotPlan:
    """Return a repaired copy of base_plan without mutating the original brief."""
    if repair.action == "none":
        return base_plan
    updates: dict[str, object] = dict(repair.param_adjustments)
    if repair.direction:
        updates["prompt"] = f"{base_plan.prompt}\n{repair.direction}"
    return base_plan.model_copy(update=updates) if updates else base_plan


def summarize_before_after(before_take: dict, after_take: dict, *, cause: str | None = None) -> dict:
    """Compute traceable before/after quality metric deltas across a repair iteration."""
    b_diag = (before_take.get("diagnosis") or {}).get("metrics") or {}
    a_diag = (after_take.get("diagnosis") or {}).get("metrics") or {}

    def _delta(key: str) -> float | None:
        bv, av = b_diag.get(key), a_diag.get(key)
        if bv is None or av is None:
            return None
        return round(float(av) - float(bv), 3)

    b_score = before_take.get("score")
    a_score = after_take.get("score")
    score_delta = (
        round(float(a_score) - float(b_score), 2)
        if b_score is not None and a_score is not None
        else None
    )
    warp_delta = _delta("mean_warp_error")
    luma_spike_delta = _delta("max_luma_spike")
    seam_delta = _delta("seam_psnr_db")

    improved = bool(
        (after_take.get("eligible") and not before_take.get("eligible"))
        or (score_delta is not None and score_delta > 0)
        or (warp_delta is not None and warp_delta < 0)
        or (luma_spike_delta is not None and luma_spike_delta < 0)
    )
    return {
        "before_take": before_take.get("name"),
        "after_take": after_take.get("name"),
        "repair_cause": cause,
        "before_eligible": bool(before_take.get("eligible")),
        "after_eligible": bool(after_take.get("eligible")),
        "before_score": b_score,
        "after_score": a_score,
        "score_delta": score_delta,
        "warp_error_delta": warp_delta,
        "face_ratio_error_delta": _delta("face_ratio_error"),
        "luma_spike_delta": luma_spike_delta,
        "seam_psnr_delta": seam_delta,
        "improved": improved,
    }
