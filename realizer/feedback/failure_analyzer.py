"""Unified Failure Analyzer for Closed-Loop Film Review (Issue #11 §4.8 & §7).

Combines technical inspection, motion-compensated optical-flow flicker checks,
cross-cut color continuity, wardrobe checks, and multimodal LLM reviews into
frame-localized issues and a deterministic primary root cause.
"""

from __future__ import annotations

from pydantic import Field

from ..film_project import Spec
from ..film_review import DIRECTIONS, FrameIssue, VisionReview
from ..studio import ShotQualityReport


class FailureDiagnosis(Spec):
    shot_index: int = Field(ge=1)
    take_name: str = Field(min_length=1)
    passed: bool
    primary_cause: str | None = None
    causes: list[str] = Field(default_factory=list)
    failure_reasons: list[str] = Field(default_factory=list)
    preserve_constraints: list[str] = Field(default_factory=list)
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)
    frame_issues: list[FrameIssue] = Field(default_factory=list)
    metrics: dict[str, float | None] = Field(default_factory=dict)
    summary: str = ""


def _add_cause(causes: list[str], cause: str | None) -> None:
    if cause and cause not in causes:
        causes.append(cause)


def analyze_take_failure(
    *,
    shot_index: int,
    take_name: str,
    report: ShotQualityReport,
    graded: dict,
    total_frames: int,
    eligible: bool,
    flow_check: dict | None = None,
    shape_check: dict | None = None,
    acting_check: dict | None = None,
    director_issues: list[FrameIssue] | None = None,
    color_check: dict | None = None,
    wardrobe_results: dict | None = None,
    vision: VisionReview | None = None,
    failures: list[str] | None = None,
    explicit_correction: str | None = None,
    max_luma_jump: float | None = None,
    seam_psnr_threshold: float | None = None,
    preserve_constraints: list[str] | None = None,
) -> FailureDiagnosis:
    """Distill all quality probes on one take into localized FrameIssues and root causes."""
    last_f = max(0, total_frames - 1)
    issues: list[FrameIssue] = []
    causes: list[str] = []

    # 1. Optical-flow motion-compensated flicker / warp issues (exact frame ranges)
    if flow_check:
        raw_flow_issues = flow_check.get("frame_issues") or []
        for item in raw_flow_issues:
            fi = item if isinstance(item, FrameIssue) else FrameIssue.model_validate(item)
            issues.append(fi)
            _add_cause(causes, fi.correction or fi.dimension)

    for check in (shape_check, acting_check):
        for item in (check or {}).get("frame_issues", []):
            issue = FrameIssue.model_validate(item)
            issues.append(issue)
            _add_cause(causes, issue.correction)

    for issue in director_issues or []:
        issues.append(issue)
        _add_cause(causes, issue.correction)

    # 2. Opening-frame seam continuity check
    seam = report.seam_psnr_db
    if seam_psnr_threshold is not None and seam is not None and seam < seam_psnr_threshold:
        issues.append(
            FrameIssue(
                start_frame=0,
                end_frame=min(12, last_f),
                dimension="continuity",
                evidence=f"Opening seam PSNR {seam:.2f} dB < {seam_psnr_threshold:.1f} dB",
                repair_action="Anchor first frame tightly with blend-mode scheduling (base_weight=0.65).",
                correction="continuity",
            )
        )
        _add_cause(causes, "continuity")

    # 3. Lighting jump from technical inspection
    luma_jump = None
    if isinstance(report.lighting, dict) and report.lighting.get("max_luma_jump") is not None:
        luma_jump = float(report.lighting["max_luma_jump"])
        if max_luma_jump is not None and luma_jump > max_luma_jump:
            issues.append(
                FrameIssue(
                    start_frame=0,
                    end_frame=last_f,
                    dimension="lighting",
                    evidence=f"Mean luma jump {luma_jump:.2f} > limit {max_luma_jump:.2f}",
                    repair_action="Stabilize exposure with cosine blend scheduling and steady lighting cue.",
                    correction="lighting",
                )
            )
            _add_cause(causes, "lighting")

    # 4. Cross-cut color / exposure drift against previous shot in same scene
    if color_check and not color_check.get("passed", True):
        issues.append(
            FrameIssue(
                start_frame=0,
                end_frame=min(24, last_f),
                dimension="color_match",
                evidence="; ".join(color_check.get("notes") or ["cross-cut color/exposure drift"]),
                repair_action="Match color temperature and exposure baseline of the preceding shot in this scene.",
                correction="color_match",
            )
        )
        _add_cause(causes, "color_match")

    # 5. Wardrobe consistency check
    if wardrobe_results:
        for actor, res in wardrobe_results.items():
            if not res.get("passed", True):
                issues.append(
                    FrameIssue(
                        start_frame=0,
                        end_frame=last_f,
                        dimension="wardrobe",
                        evidence=f"{actor}: wardrobe match score {res.get('score')} below threshold",
                        repair_action="Reinforce costume description and reference conditioning.",
                        correction="wardrobe",
                    )
                )
                _add_cause(causes, "wardrobe")

    # 6. Multimodal VisionReview findings
    if vision is not None:
        if vision.correction in DIRECTIONS:
            issues.append(
                FrameIssue(
                    start_frame=0,
                    end_frame=last_f,
                    dimension=vision.correction,
                    evidence=f"Vision review ({vision.correction}): {vision.reason}",
                    repair_action=DIRECTIONS[vision.correction],
                    correction=vision.correction,
                )
            )
            _add_cause(causes, vision.correction)

    # 7. Explicit correction override or generic technical fallback
    if explicit_correction in DIRECTIONS:
        if explicit_correction not in causes:
            causes.insert(0, explicit_correction)
    elif not eligible and not causes:
        if not report.passed:
            _add_cause(causes, "physics")
            issues.append(
                FrameIssue(
                    start_frame=0,
                    end_frame=last_f,
                    dimension="physics",
                    evidence="; ".join(report.notes or failures or ["technical quality gate failed"]),
                    repair_action="Regenerate with stabilized flow_shift and blend conditioning.",
                    correction="physics",
                )
            )
        else:
            _add_cause(causes, "framing")

    primary = explicit_correction if explicit_correction in DIRECTIONS else (causes[0] if causes else None)
    metrics: dict[str, float | None] = {
        "face_ratio_error": (shape_check.get("worst_window") or {}).get("mean_error")
        if shape_check and shape_check["status"] != "unverified"
        else None,
        "score": float(graded["score"]) if graded.get("score") is not None else None,
        "seam_psnr_db": float(seam) if seam is not None else None,
        "max_luma_jump": luma_jump,
        "motion_score": float(report.motion_score),
        "mean_warp_error": float(flow_check["mean_warp_error"])
        if flow_check and flow_check.get("mean_warp_error") is not None
        else None,
        "max_luma_spike": float(flow_check["max_luma_spike"])
        if flow_check and flow_check.get("max_luma_spike") is not None
        else None,
        "color_luma_diff": float(color_check["luma_diff"])
        if color_check and color_check.get("luma_diff") is not None
        else None,
        "color_temp_diff": float(color_check["temp_diff"])
        if color_check and color_check.get("temp_diff") is not None
        else None,
    }
    summary = (
        f"Shot {shot_index} {take_name}: passed"
        if eligible
        else f"Shot {shot_index} {take_name}: failed (primary={primary or 'unknown'}, issues={len(issues)})"
    )
    failure_reasons: list[str] = []
    for f_msg in failures or []:
        if f_msg and f_msg not in failure_reasons:
            failure_reasons.append(str(f_msg))
    for fi in issues:
        if fi.evidence and fi.evidence not in failure_reasons:
            failure_reasons.append(fi.evidence)

    # Confidence is higher when corroborated by objective probes (flow/seam/luma) or vision
    probe_signals = sum(
        1
        for flag in (
            flow_check is not None,
            seam is not None,
            luma_jump is not None,
            vision is not None,
            color_check is not None,
        )
        if flag
    )
    confidence = round(min(1.0, 0.55 + 0.12 * probe_signals), 3) if issues else (1.0 if eligible else 0.5)

    return FailureDiagnosis(
        shot_index=shot_index,
        take_name=take_name,
        passed=eligible,
        primary_cause=primary,
        causes=causes,
        failure_reasons=failure_reasons,
        preserve_constraints=list(preserve_constraints or []),
        confidence=confidence,
        frame_issues=issues,
        metrics=metrics,
        summary=summary,
    )
