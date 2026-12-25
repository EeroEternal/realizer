from pathlib import Path

from PIL import Image

from realizer.film_animatic import (
    build_contact_sheet,
    build_storyboard_frames,
    infer_layout,
    render_animatic,
)
from realizer.film_performance import eyeline_match_check, mean_gaze_x
from realizer.film_project import Project
from realizer.film_review import DIRECTIONS, color_continuity_check, grade
from realizer.studio import ShotQualityReport, inspect_clip


def sample_project() -> Project:
    return Project.model_validate(
        {
            "title": "午夜雨电车",
            "sound": {"music": "mystery", "room_tone_db": -24},
            "actors": {"Courier": {"appearance": "short dark hair", "costume": "dark raincoat"}},
            "scenes": {
                "alley": {
                    "title": "霓虹雨巷",
                    "setting": "wet neon alley at midnight rain",
                    "room_tone": "rain",
                    "reverb": "street",
                },
                "tram": {
                    "title": "电车车厢",
                    "setting": "warm tram cabin interior",
                    "room_tone": "cabin",
                    "reverb": "small_room",
                },
            },
            "shots": [
                {
                    "scene": "alley",
                    "cast": {"Courier": {}},
                    "prompt": "Courier walks out holding a briefcase in the rain",
                    "subtext": "alert yet composed",
                    "axis_side": "left",
                    "gaze": "right",
                    "target_duration": 1.5,
                    "camera": {"lens_mm": 35, "movement": "Push in"},
                },
                {
                    "scene": "alley",
                    "cast": {"Courier": {}},
                    "prompt": "Close-up of Courier looking at a holographic letter",
                    "axis_side": "right",
                    "gaze": "left",
                    "target_duration": 1.2,
                    "audio_lead_s": -0.4,
                    "camera": {"lens_mm": 85, "movement": "Static"},
                },
                {
                    "scene": "tram",
                    "cast": {"Courier": {}},
                    "prompt": "Courier sits inside the warm cabin",
                    "target_duration": 1.5,
                    "camera": {"lens_mm": 50, "movement": "Pull out"},
                },
            ],
        }
    )


def test_infer_layout_and_storyboard_grid(tmp_path: Path):
    proj = sample_project()
    l0 = infer_layout(proj, proj.shots[0])
    assert l0.location == "street" and l0.light == "rain" and l0.focus == "left" and l0.framing == "medium"
    l1 = infer_layout(proj, proj.shots[1])
    assert l1.framing == "close" and l1.focus == "right" and l1.prop == "letter"
    l2 = infer_layout(proj, proj.shots[2])
    assert l2.location == "room"

    override_img = tmp_path / "custom.png"
    Image.new("RGB", (640, 360), (20, 40, 80)).save(override_img)
    entries = build_storyboard_frames(proj, tmp_path / "boards", overrides={1: override_img})
    assert len(entries) == 3
    assert entries[0]["source"] == "override"
    assert entries[1]["source"] == "storyboard"
    grid = build_contact_sheet([Path(e["slate"]) for e in entries], tmp_path / "grid.png", cols=3)
    assert grid.is_file()
    w, h = Image.open(grid).size
    assert w > 1200 and h > 240


def test_render_animatic_end_to_end(tmp_path: Path):
    proj = sample_project()
    plan = render_animatic(proj, tmp_path / "animatic", include_audio=True)
    video = Path(plan["video_path"])
    assert video.is_file()
    assert Path(plan["storyboard_grid"]).is_file()
    assert (tmp_path / "animatic" / "animatic_plan.json").is_file()
    # 1.5s (36f) + 1.2s (29f) + 1.5s (36f) = 101 frames
    assert plan["frames"] == 101
    check = inspect_clip(video, name="animatic", allow_static=True)
    assert check.passed and check.audio_duration_s > 3.5


def test_eyeline_match_check_and_grade():
    assert "eyeline" in DIRECTIONS and "color_match" in DIRECTIONS
    g_right = mean_gaze_x([{"gaze_x": 0.22}, {"gaze_x": 0.25}, {"gaze_x": None}])
    g_left = mean_gaze_x([{"gaze_x": -0.18}, {"gaze_x": -0.21}])
    assert g_right == 0.235 and g_left == -0.195

    ok = eyeline_match_check(g_right, g_left, prev_expected="right", curr_expected="left")
    assert ok["status"] == "match" and ok["correction"] is None

    bad = eyeline_match_check(g_right, g_right, prev_expected="right", curr_expected="left")
    assert bad["status"] == "mismatch" and bad["correction"] == "eyeline"

    report = ShotQualityReport(
        clip_path="a.mp4",
        name="a",
        passed=True,
        video_duration_s=5.0,
        audio_duration_s=5.0,
        width=1280,
        height=720,
        mean_luma=120.0,
        motion_score=5.0,
        av_sync_drift_s=0.0,
        contact_sheet_path="sheet.png",
        seam_psnr_db=34.0,
    )
    graded = grade(report, None, require_seam=True, seam_db=25.0, eyeline=bad)
    assert graded["eligible"] is False
    assert any("eyeline" in n or "gaze" in n for n in graded["notes"])


def test_color_continuity_check(tmp_path: Path):
    warm_a = tmp_path / "warm_a.png"
    warm_b = tmp_path / "warm_b.png"
    cool_dark = tmp_path / "cool_dark.png"
    Image.new("RGB", (128, 72), (160, 120, 90)).save(warm_a)
    Image.new("RGB", (128, 72), (155, 118, 92)).save(warm_b)
    Image.new("RGB", (128, 72), (40, 70, 130)).save(cool_dark)

    same = color_continuity_check(warm_a, warm_b)
    assert same["passed"] is True and same["correction"] is None

    drift = color_continuity_check(warm_a, cool_dark)
    assert drift["passed"] is False and drift["correction"] == "color_match"
    assert drift["luma_diff"] > 38.0 and drift["temp_diff"] > 22.0
