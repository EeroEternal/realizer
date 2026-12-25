import subprocess
from pathlib import Path

import pytest
from PIL import Image

from realizer.context_ir import (
    ActorControl,
    CameraControl,
    LightingControl,
    ShotControlPlan,
    TimelineBeat,
    compile_shot_control,
)
from realizer.film_review import (
    build_review_record,
    grade,
    optical_flow_flicker_check,
    plan_repair,
)
from realizer.h3 import H3Error
from realizer.media import ffmpeg_path
from realizer.studio import ShotQualityReport


def _make_img(path: Path) -> str:
    Image.new("RGB", (64, 64), (100, 120, 140)).save(path)
    return str(path)


def test_context_ir_compiles_for_cloud_and_omni(tmp_path: Path):
    p1 = _make_img(tmp_path / "actor_front.png")
    ir = ShotControlPlan(
        shot_id="S012",
        duration=6,
        fps=24,
        scene_setting="rainy midnight tram platform",
        subtext="alert yet calm",
        camera=CameraControl(lens_mm=85, movement="dolly_in", distance_m=(4.5, 2.8), aperture=2.0, focus="actor_left_eye"),
        actor=ActorControl(identity="actor_001", costume="black_coat", head_rotation_deg=(0, 35), axis_side="left", gaze="right", portraits=[p1]),
        lighting=LightingControl(ambient_kelvin=6500, key_kelvin=3200, key_intensity=(0.1, 0.85)),
        timeline=[
            TimelineBeat(time=(0, 2), action="train approaching"),
            TimelineBeat(time=(2, 4), action="woman slowly turns her head"),
            TimelineBeat(time=(4, 6), action="warm light crosses her face"),
        ],
        prefer_schedule=True,
    )
    assert ir.total_frames == 144
    ranges = ir.beat_frame_ranges()
    assert ranges[1]["start_frame"] == 48 and ranges[2]["start_frame"] == 96

    # Cloud H3 supports r2v -> routes portrait to reference_images, explicitly reports ignored prompt_schedule
    compiled_h3 = compile_shot_control(ir, provider="h3")
    assert compiled_h3.plan.mode == "r2v" and compiled_h3.plan.reference_images == [p1]
    assert any("prompt_schedule" in r for r in compiled_h3.fallback_reasons)

    # Local Omni auto-adapts portrait to text-only with explicit adaptation note (never silent)
    compiled_omni = compile_shot_control(ir, provider="omni")
    assert compiled_omni.plan.mode == "t2v" and not compiled_omni.plan.reference_images
    assert any("lacks Ref2VA" in a for a in compiled_omni.dropped_or_adapted)
    assert len(compiled_omni.plan.prompt_schedule) == 2

    # Forcing r2v on Omni raises H3Error explicitly
    ir_forced = ir.model_copy(update={"preferred_mode": "r2v"})
    with pytest.raises(H3Error, match="does not support"):
        compile_shot_control(ir_forced, provider="omni")


def test_optical_flow_flicker_detects_jump_and_plans_repair(tmp_path: Path):
    smooth = tmp_path / "smooth.mp4"
    flicker = tmp_path / "flicker.mp4"

    # Smooth constant video -> passes flicker probe
    subprocess.run(
        [
            ffmpeg_path(), "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x405060:s=240x136:r=24:d=2",
            "-c:v", "libx264", "-pix_fmt", "yuv420p", str(smooth),
        ],
        check=True,
    )
    res_smooth = optical_flow_flicker_check(smooth)
    assert res_smooth["passed"] is True and not res_smooth["frame_issues"]

    # Abrupt dark -> bright flash at t=1.0s -> caught with exact frame range + repair plan
    subprocess.run(
        [
            ffmpeg_path(), "-y", "-v", "error",
            "-f", "lavfi", "-i", "color=c=0x101010:s=240x136:r=24:d=1",
            "-f", "lavfi", "-i", "color=c=0xF0F0F0:s=240x136:r=24:d=1",
            "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map", "[v]", "-c:v", "libx264", "-pix_fmt", "yuv420p", str(flicker),
        ],
        check=True,
    )
    res_flicker = optical_flow_flicker_check(flicker)
    assert res_flicker["passed"] is False and len(res_flicker["frame_issues"]) >= 1
    assert res_flicker["max_luma_spike"] > 100.0

    repair = plan_repair(res_flicker["frame_issues"], max_retakes=2, retakes_used=0)
    assert repair["action"] == "retake_with_direction"
    assert repair["correction"] == "lighting" and repair["retakes_remaining"] == 1

    # Package full before/after review record
    rep = ShotQualityReport(
        clip_path=str(flicker), name="take1", passed=False,
        video_duration_s=2.0, audio_duration_s=0.0, width=240, height=136,
        mean_luma=120.0, motion_score=5.0, av_sync_drift_s=0.0, contact_sheet_path="s.png",
        seam_psnr_db=None,
    )
    rec = build_review_record(
        grade(rep, None, require_seam=False, seam_db=25.0),
        shot_index=1,
        total_frames=48,
        frame_issues=res_flicker["frame_issues"],
        max_retakes=2,
        retakes_used=0,
        before_after={"before_max_luma_spike": res_flicker["max_luma_spike"], "after_max_luma_spike": res_smooth["max_luma_spike"]},
    )
    assert rec["can_retry"] is True and rec["before_after"]["after_max_luma_spike"] == 0.0
