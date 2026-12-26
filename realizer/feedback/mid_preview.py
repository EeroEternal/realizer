"""Phase 7: Mid-Denoising Preview, Feedback, Checkpoint Resume & Cost-Benefit Gate.

Disabled by default (`enabled=False`). Evaluates whether intermediate `x0_pred` previews
reliably predict final composition/exposure, decides `continue | modify_plan | rollback | abort`,
and gates activation strictly on measured net benefit vs full retake across Turbo & multi-step configs.
"""

from __future__ import annotations

from typing import Any, Literal

import numpy as np
from pydantic import Field

from ..film_project import Spec

PreviewAction = Literal["continue", "modify_plan", "rollback", "abort"]


class MidPreviewConfig(Spec):
    """Configuration for experimental Phase 7 mid-denoising preview (disabled by default)."""

    enabled: bool = False
    checkpoint_steps: list[int] = Field(default_factory=lambda: [2])
    decode_stride: int = Field(default=4, ge=1, le=32)
    min_composition_score: float = Field(default=55.0, ge=0.0, le=100.0)
    min_luma: float = Field(default=12.0, ge=0.0, le=255.0)
    max_luma: float = Field(default=245.0, ge=0.0, le=255.0)
    allow_modify_plan: bool = True
    allow_rollback: bool = True
    allow_abort: bool = True
    max_extra_latency_ratio: float = Field(default=0.25, ge=0.0, le=2.0)


class PreviewAssessment(Spec):
    step_index: int = Field(ge=0)
    total_steps: int = Field(ge=1)
    mean_luma: float
    contrast_std: float
    edge_structure_score: float = Field(ge=0.0, le=100.0)
    composition_score: float = Field(ge=0.0, le=100.0)
    preview_reliable: bool
    issues: list[str] = Field(default_factory=list)


class MidPreviewDecision(Spec):
    action: PreviewAction
    checkpoint_id: str | None = None
    rollback_to_checkpoint_id: str | None = None
    remaining_plan_patch: dict[str, Any] = Field(default_factory=dict)
    rationale: str = ""
    assessment: PreviewAssessment


def assess_x0_preview_frames(
    preview_frames: np.ndarray,
    *,
    step_index: int,
    total_steps: int,
    target_luma_range: tuple[float, float] = (12.0, 245.0),
) -> PreviewAssessment:
    """Assess intermediate decoded x0_pred frames for composition & exposure reliability."""
    arr = np.asarray(preview_frames, dtype=np.float32)
    if arr.max() <= 1.5:
        arr = np.clip(arr * 255.0, 0.0, 255.0)
    if arr.ndim == 3:
        arr = arr[None, ...]
    luma = 0.299 * arr[..., 0] + 0.587 * arr[..., 1] + 0.114 * arr[..., 2]
    mean_luma = float(luma.mean())
    contrast_std = float(luma.std())

    # Spatial gradient magnitude as structural coherence proxy
    gx = np.abs(np.diff(luma, axis=2)).mean() if luma.shape[2] > 1 else 0.0
    gy = np.abs(np.diff(luma, axis=1)).mean() if luma.shape[1] > 1 else 0.0
    grad = float(0.5 * (gx + gy))
    edge_score = round(min(100.0, grad * 4.0), 2)

    issues: list[str] = []
    if mean_luma < target_luma_range[0]:
        issues.append(f"underexposed preview (mean_luma={mean_luma:.1f})")
    elif mean_luma > target_luma_range[1]:
        issues.append(f"overexposed preview (mean_luma={mean_luma:.1f})")
    if contrast_std < 8.0:
        issues.append(f"collapsed/flat preview (contrast_std={contrast_std:.1f})")

    progress = 0.0 if total_steps <= 1 else step_index / float(total_steps - 1)
    # Earlier than 25% of denoising, x0 previews are noisy and less reliable; at >=25%,
    # even a flat/collapsed frame is a genuine signal that should trigger intervention.
    preview_reliable = progress >= 0.25

    exposure_score = min(100.0, 2.0 * mean_luma, 2.0 * (255.0 - mean_luma))
    contrast_score = min(100.0, contrast_std * 2.2)
    comp_score = round(0.4 * exposure_score + 0.3 * contrast_score + 0.3 * edge_score, 2)

    return PreviewAssessment(
        step_index=step_index,
        total_steps=total_steps,
        mean_luma=round(mean_luma, 2),
        contrast_std=round(contrast_std, 2),
        edge_structure_score=edge_score,
        composition_score=comp_score,
        preview_reliable=preview_reliable,
        issues=issues,
    )


class MidDenoiseController:
    """Decides continue / modify_plan / rollback / abort at denoising checkpoints."""

    def __init__(self, config: MidPreviewConfig | None = None) -> None:
        self.config = config or MidPreviewConfig()

    def decide(
        self,
        assessment: PreviewAssessment,
        *,
        checkpoint_id: str,
        previous_checkpoint_id: str | None = None,
        previous_score: float | None = None,
    ) -> MidPreviewDecision:
        if not self.config.enabled:
            return MidPreviewDecision(
                action="continue",
                checkpoint_id=checkpoint_id,
                rationale="mid-denoising preview disabled; continuing unmodified",
                assessment=assessment,
            )

        if not assessment.preview_reliable:
            return MidPreviewDecision(
                action="continue",
                checkpoint_id=checkpoint_id,
                rationale="preview too early/unreliable to intervene safely; continuing",
                assessment=assessment,
            )

        # Severe collapse -> abort early to save remaining GPU steps
        if assessment.composition_score < 20.0 and self.config.allow_abort:
            return MidPreviewDecision(
                action="abort",
                checkpoint_id=checkpoint_id,
                rationale=(
                    f"severe composition collapse (score={assessment.composition_score:.1f}); "
                    "aborting early to save GPU seconds"
                ),
                assessment=assessment,
            )

        # Sharp regression vs prior checkpoint -> rollback
        if (
            previous_checkpoint_id is not None
            and previous_score is not None
            and assessment.composition_score < previous_score - 15.0
            and self.config.allow_rollback
        ):
            return MidPreviewDecision(
                action="rollback",
                checkpoint_id=checkpoint_id,
                rollback_to_checkpoint_id=previous_checkpoint_id,
                remaining_plan_patch={"text_embed_scale": 1.0, "prompt_blend_curve": "cosine"},
                rationale=(
                    f"composition regressed from {previous_score:.1f} to {assessment.composition_score:.1f}; "
                    f"rolling back to {previous_checkpoint_id}"
                ),
                assessment=assessment,
            )

        # Recoverable framing/lighting issue -> adjust remaining steps
        if assessment.composition_score < self.config.min_composition_score and self.config.allow_modify_plan:
            patch: dict[str, Any] = {
                "prompt_blend_mode": "blend",
                "prompt_blend_curve": "cosine",
                "prompt_base_weight": 0.6,
                "text_embed_scale": 1.05,
            }
            return MidPreviewDecision(
                action="modify_plan",
                checkpoint_id=checkpoint_id,
                remaining_plan_patch=patch,
                rationale=(
                    f"borderline mid-preview (score={assessment.composition_score:.1f} < "
                    f"{self.config.min_composition_score:.1f}); tightening cosine blend for remaining steps"
                ),
                assessment=assessment,
            )

        return MidPreviewDecision(
            action="continue",
            checkpoint_id=checkpoint_id,
            rationale=f"mid-preview healthy (score={assessment.composition_score:.1f}); continuing",
            assessment=assessment,
        )


def compare_mid_intervention_vs_full_retake(
    *,
    config_name: Literal["turbo_4step", "multistep_8step", "multistep_12step"],
    full_retake_success_rate: float,
    full_retake_gpu_s: float,
    mid_success_rate: float,
    mid_gpu_s: float,
    mid_preview_overhead_s: float,
    max_overhead_ratio: float = 0.25,
) -> dict[str, Any]:
    """Evaluate whether mid-denoising intervention beats full retake; keep OFF if no net gain."""
    success_gain = round(mid_success_rate - full_retake_success_rate, 4)
    cost_per_success_full = full_retake_gpu_s / max(full_retake_success_rate, 1e-4)
    cost_per_success_mid = (mid_gpu_s + mid_preview_overhead_s) / max(mid_success_rate, 1e-4)
    cost_savings_s = round(cost_per_success_full - cost_per_success_mid, 3)
    overhead_ratio = round(mid_preview_overhead_s / max(mid_gpu_s, 1e-4), 4)

    recommend_enable = bool(
        (success_gain > 0.02 or cost_savings_s > 0.0)
        and success_gain >= -0.01
        and overhead_ratio <= max_overhead_ratio
    )
    return {
        "config_name": config_name,
        "full_retake_success_rate": full_retake_success_rate,
        "mid_success_rate": mid_success_rate,
        "success_gain": success_gain,
        "cost_per_success_full_s": round(cost_per_success_full, 3),
        "cost_per_success_mid_s": round(cost_per_success_mid, 3),
        "cost_savings_per_success_s": cost_savings_s,
        "preview_overhead_ratio": overhead_ratio,
        "recommend_enable": recommend_enable,
        "decision": "enable_experimental" if recommend_enable else "keep_disabled",
    }
