"""Multi-signal take failure analyzer with lighting-plan awareness (Issue #11 §4.8 & §5)."""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field

from ..cinematography import LightingPlan, planned_luma_allowance
from ..film_project import Spec
from ..film_review import (
    DIRECTIONS,
    FrameIssue,
    VisionReview,
    color_continuity_check,
    optical_flow_flicker_check,
)
from ..studio import ShotQualityReport

_VIDEO_SUFFIXES = {".mp4", ".mov", ".mkv", ".webm", ".avi"}
_IMAGE_SUFFIXES = {".png", ".jpg", ".jpeg", ".webp"}


class TakeDiagnosis(Spec):
    """Structured diagnostic verdict combining CV probes, lighting plan, and vision review."""

    passed: bool
    flow_qa: dict[str, Any] | None = None
    color_check: dict[str, Any] | None = None
    frame_issues: list[FrameIssue] = Field(default_factory=list)
    primary_correction: str | None = None
    suppressed_planned_transitions: list[str] = Field(default_factory=list)
    failure_notes: list[str] = Field(default_factory=list)


def _is_real_video(path: Path) -> bool:
    return path.is_file() and path.suffix.lower() in _VIDEO_SUFFIXES and path.stat().st_size > 1024


def _is_real_image(path: Path | None) -> bool:
    return path is not None and path.is_file() and path.suffix.lower() in _IMAGE_SUFFIXES and path.stat().st_size > 64


def analyze_take(
    clip_path: Path,
    report: ShotQualityReport,
    *,
    fps: int = 24,
    lighting_plan: LightingPlan | None = None,
    prev_scene_frame: Path | None = None,
    curr_opening_frame: Path | None = None,
    vision: VisionReview | None = None,
    run_flow_qa: bool = True,
    max_warp_error: float = 12.0,
    max_luma_spike: float = 14.0,
    max_luma_jump: float | None = None,
    require_seam: bool = False,
    seam_db: float = 25.0,
    enforce_flow_gate: bool = False,
) -> TakeDiagnosis:
    """Fuse technical, optical-flow, color-continuity, and vision diagnostics into FrameIssues."""
    total_frames = max(1, int(round(max(report.video_duration_s, 1.0) * fps)))
    frame_issues: list[FrameIssue] = []
    suppressed: list[str] = []
    failure_notes: list[str] = []
    primary_correction: str | None = None

    def set_correction(corr: str | None) -> None:
        nonlocal primary_correction
        if primary_correction is None and corr in DIRECTIONS:
            primary_correction = corr

    # 1. Seam continuity check on opening frame
    if require_seam and (report.seam_psnr_db is None or report.seam_psnr_db < seam_db):
        val = f"{report.seam_psnr_db:.2f}dB" if report.seam_psnr_db is not None else "missing"
        frame_issues.append(
            FrameIssue(
                start_frame=0,
                end_frame=min(4, total_frames - 1),
                dimension="continuity",
                evidence=f"Opening seam PSNR {val} < {seam_db:.1f}dB threshold",
                repair_action="Re-anchor opening frame with fl2va and preserve opening lighting/pose.",
                correction="continuity",
            )
        )
        set_correction("continuity")

    # 2. Shot-level max_luma_jump check (respecting planned lighting transitions)
    if max_luma_jump is not None and report.passed:
        jump = float((report.lighting or {}).get("max_luma_jump", 0.0))
        if jump > max_luma_jump:
            frame_issues.append(
                FrameIssue(
                    start_frame=0,
                    end_frame=total_frames - 1,
                    dimension="lighting",
                    evidence=f"Sampled luma jump {jump:.1f} exceeds shot max_luma_jump={max_luma_jump:.1f}",
                    repair_action="Stabilize exposure with blend-mode schedule (base_weight=0.5) and lighting cue.",
                    correction="lighting",
                )
            )
            failure_notes.append(f"luma jump {jump} above {max_luma_jump}")
            set_correction("lighting")

    # 3. Motion-compensated dense optical-flow flicker probe (Issue #11 Priority #2)
    flow_qa: dict[str, Any] | None = None
    if run_flow_qa and report.passed and _is_real_video(clip_path):
        raw_flow = optical_flow_flicker_check(
            clip_path,
            max_warp_error=max_warp_error,
            max_luma_spike=max_luma_spike,
        )
        filtered_issues: list[FrameIssue] = []
        for fi in raw_flow.get("frame_issues", []):
            allowance = planned_luma_allowance(lighting_plan, fi.start_frame, fi.end_frame)
            if fi.dimension == "lighting" and allowance > 0.0:
                peak_ld = float(raw_flow.get("max_luma_spike") or 0.0)
                if peak_ld <= max_luma_spike + allowance:
                    suppressed.append(
                        f"Frames {fi.start_frame}..{fi.end_frame}: luma delta {peak_ld:.2f} within planned lighting allowance (+{allowance:.1f})"
                    )
                    continue
            filtered_issues.append(fi)
        decode_failed = raw_flow.get("method") == "error"
        flow_passed = bool(raw_flow.get("passed", True) or not filtered_issues) and len(filtered_issues) == 0 and not decode_failed
        if decode_failed:
            filtered_issues.append(
                FrameIssue(
                    start_frame=0,
                    end_frame=total_frames - 1,
                    dimension="physics",
                    evidence="Optical-flow QA decode failed (method=error); video could not be verified",
                    repair_action="Re-generate clip and verify decoded video stream integrity.",
                    correction="physics",
                )
            )
            flow_passed = False
        elif not raw_flow.get("passed", True) and not filtered_issues and not suppressed:
            filtered_issues.append(
                FrameIssue(
                    start_frame=0,
                    end_frame=total_frames - 1,
                    dimension="physics",
                    evidence=f"Optical-flow QA reported passed=False ({raw_flow.get('method')}) without localized frames",
                    repair_action="Re-generate clip and verify temporal continuity.",
                    correction="physics",
                )
            )
            flow_passed = False

        flow_qa = {
            "passed": flow_passed,
            "mean_warp_error": raw_flow.get("mean_warp_error"),
            "max_luma_spike": raw_flow.get("max_luma_spike"),
            "method": raw_flow.get("method"),
            "issue_count": len(filtered_issues),
        }
        if not flow_passed:
            frame_issues.extend(filtered_issues)
            set_correction(filtered_issues[0].correction if filtered_issues else "physics")
            if enforce_flow_gate:
                if decode_failed:
                    failure_notes.append(
                        "optical-flow QA failed: unable to decode video for temporal verification (method=error)"
                    )
                else:
                    failure_notes.append(
                        f"optical-flow QA failed: mean_warp_error={flow_qa['mean_warp_error']}, "
                        f"max_luma_spike={flow_qa['max_luma_spike']} ({len(filtered_issues)} anomalous ranges)"
                    )

    # 4. Cross-cut color & exposure continuity check against previous shot in same scene
    color_check: dict[str, Any] | None = None
    if _is_real_image(prev_scene_frame) and _is_real_image(curr_opening_frame):
        try:
            color_check = color_continuity_check(prev_scene_frame, curr_opening_frame)  # type: ignore[arg-type]
            if not color_check["passed"]:
                frame_issues.append(
                    FrameIssue(
                        start_frame=0,
                        end_frame=min(8, total_frames - 1),
                        dimension="color_match",
                        evidence="; ".join(color_check["notes"]),
                        repair_action="Match color temperature and exposure to the preceding shot in the same scene.",
                        correction="color_match",
                    )
                )
                set_correction("color_match")
        except Exception:
            color_check = None

    # 5. Vision LLM review correction takes precedence when explicitly present
    if vision is not None and vision.correction in DIRECTIONS:
        primary_correction = vision.correction
        frame_issues.append(
            FrameIssue(
                start_frame=0,
                end_frame=total_frames - 1,
                dimension=vision.correction,
                evidence=f"Vision review: {vision.reason[:200]}",
                repair_action=DIRECTIONS[vision.correction],
                correction=vision.correction,
            )
        )

    passed = bool(report.passed and not failure_notes)
    return TakeDiagnosis(
        passed=passed,
        flow_qa=flow_qa,
        color_check=color_check,
        frame_issues=frame_issues,
        primary_correction=primary_correction,
        suppressed_planned_transitions=suppressed,
        failure_notes=failure_notes,
    )
