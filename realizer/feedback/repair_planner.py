"""Structured condition repair planner & before/after evaluator (Issue #11 §4.8)."""

from __future__ import annotations

from typing import Any

from pydantic import Field

from ..film_project import Spec
from ..film_review import DIRECTIONS, FrameIssue
from ..h3 import BACKEND_CAPABILITIES
from ..memory import FilmMemory
from ..world import ShotPlan


class RepairDecision(Spec):
    """Traceable repair plan applied to a retake attempt."""

    action: str = Field(min_length=1)
    correction: str | None = None
    direction: str | None = None
    target_frames: list[int] | None = None
    parameter_changes: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    retakes_remaining: int = Field(ge=0)


def plan_structured_repair(
    base_plan: ShotPlan,
    frame_issues: list[FrameIssue],
    *,
    correction_hint: str | None = None,
    provider: str = "omni",
    memory: FilmMemory | None = None,
    actor_names: list[str] | None = None,
    scene_id: str | None = None,
    max_retakes: int = 0,
    retakes_used: int = 0,
    enable_ref2va: bool = True,
    max_per_actor: int | None = None,
) -> tuple[ShotPlan, RepairDecision]:
    """Produce a capability-safe revised ShotPlan + explicit RepairDecision.

    Combines deterministic diffusion-parameter stabilization (proven by Issue #11
    72-clip ablation) with controlled prompt DIRECTIONS and FilmMemory reference refresh.
    """
    remaining = max(0, max_retakes - retakes_used)
    corr = correction_hint if correction_hint in DIRECTIONS else None
    target_frames: list[int] | None = None
    primary: FrameIssue | None = frame_issues[0] if frame_issues else None
    if corr is None and primary is not None:
        corr = primary.correction if primary.correction in DIRECTIONS else "lighting"
    if primary is not None:
        target_frames = [primary.start_frame, primary.end_frame]

    if remaining <= 0 or (corr is None and not frame_issues):
        return base_plan, RepairDecision(
            action="none",
            correction=corr,
            direction=DIRECTIONS[corr] if corr in DIRECTIONS else None,
            target_frames=target_frames,
            rationale="no repairable issue or retake budget exhausted",
            retakes_remaining=remaining,
        )

    updates: dict[str, Any] = {}
    changes: dict[str, Any] = {}
    caps = BACKEND_CAPABILITIES.get(provider, {})

    if corr in DIRECTIONS:
        updates["prompt"] = f"{base_plan.prompt}\n{DIRECTIONS[corr]}"
        changes["prompt_direction"] = corr

    # Structural L3 diffusion stabilization for flicker / motion warp defects
    if corr in ("lighting", "physics", "color_match") and caps.get("supports_prompt_schedule"):
        if base_plan.prompt_schedule and base_plan.prompt_blend_mode == "replace":
            updates["prompt_blend_mode"] = "blend"
            updates["prompt_base_weight"] = 0.5
            changes["prompt_blend_mode"] = "replace -> blend(0.5)"
        if base_plan.text_embed_scale is not None and base_plan.text_embed_scale > 1.0:
            updates["text_embed_scale"] = 1.0
            changes["text_embed_scale"] = f"{base_plan.text_embed_scale} -> 1.0"
        if base_plan.flow_shift is not None and retakes_used >= 1:
            new_shift = round(max(4.5, min(6.5, base_plan.flow_shift - 0.5)), 2)
            if new_shift != base_plan.flow_shift:
                updates["flow_shift"] = new_shift
                changes["flow_shift"] = f"{base_plan.flow_shift} -> {new_shift}"

    # Identity / wardrobe / setting drift: upgrade Ref2VA reference bundle from FilmMemory
    # (strictly respecting enable_ref2va, per-actor reference caps, and mutual exclusion).
    eff_max_per_actor = max_per_actor if max_per_actor is not None else (2 if provider == "omni" else 3)
    if (
        enable_ref2va
        and corr in ("identity", "wardrobe", "setting")
        and memory is not None
        and not base_plan.first_frame
        and not base_plan.last_frame
        and "r2v" in caps.get("modes", ())
        and int(caps.get("max_reference_images", 0)) > 0
    ):
        bundled = memory.bundle_shot_references(
            list(actor_names or []),
            scene_id,
            max_total=int(caps["max_reference_images"]),
            max_per_actor=eff_max_per_actor,
        )
        if bundled and bundled != base_plan.reference_images:
            updates["mode"] = "r2v"
            updates["reference_images"] = bundled
            changes["reference_images"] = f"refreshed {len(bundled)} verified memory references"

    revised = base_plan.model_copy(update=updates) if updates else base_plan
    decision = RepairDecision(
        action="retake_with_repair",
        correction=corr,
        direction=DIRECTIONS[corr] if corr in DIRECTIONS else None,
        target_frames=target_frames,
        parameter_changes=changes,
        rationale=(
            primary.repair_action
            if primary is not None
            else (DIRECTIONS[corr] if corr in DIRECTIONS else "retry with fresh seed")
        ),
        retakes_remaining=max(0, remaining - 1),
    )
    return revised, decision


def build_before_after_comparison(before_take: dict[str, Any], after_take: dict[str, Any]) -> dict[str, Any]:
    """Quantitatively compare a rejected take against its repaired retake."""
    before_flow = before_take.get("flow_qa") or {}
    after_flow = after_take.get("flow_qa") or {}
    before_insp = before_take.get("inspection") or {}
    after_insp = after_take.get("inspection") or {}

    b_warp = before_flow.get("mean_warp_error")
    a_warp = after_flow.get("mean_warp_error")
    warp_delta_pct = None
    if isinstance(b_warp, (int, float)) and isinstance(a_warp, (int, float)) and b_warp > 1e-6:
        warp_delta_pct = round(((a_warp - b_warp) / b_warp) * 100.0, 2)

    b_score = before_take.get("score")
    a_score = after_take.get("score")
    score_delta = (
        round(float(a_score) - float(b_score), 2)
        if isinstance(b_score, (int, float)) and isinstance(a_score, (int, float))
        else None
    )

    improved = bool(
        (after_take.get("eligible") and not before_take.get("eligible"))
        or (warp_delta_pct is not None and warp_delta_pct < 0)
        or (score_delta is not None and score_delta > 0)
    )
    return {
        "before_take": before_take.get("name"),
        "after_take": after_take.get("name"),
        "repair": after_take.get("repair"),
        "before_score": b_score,
        "after_score": a_score,
        "score_delta": score_delta,
        "before_mean_warp_error": b_warp,
        "after_mean_warp_error": a_warp,
        "warp_error_delta_pct": warp_delta_pct,
        "before_max_luma_spike": before_flow.get("max_luma_spike"),
        "after_max_luma_spike": after_flow.get("max_luma_spike"),
        "before_seam_psnr_db": before_insp.get("seam_psnr_db"),
        "after_seam_psnr_db": after_insp.get("seam_psnr_db"),
        "improved": improved,
    }
