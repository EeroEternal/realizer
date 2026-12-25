from pathlib import Path

import pytest

from realizer.film_edit import Finish, caption, lettering, plan


def sample():
    return {
        "timeline": {
            "frames": 240,
            "cuts": [{"start_frame": n, "frames": 120} for n in [0, 120]],
            "sound": {"lines": [{"actor": "甲", "text": "来了", "start": 5, "end": 6}]},
        },
        "project": {"shots": [{"camera": {"lens_mm": 50}}] * 2},
        "shots": [
            {
                "selected": "b",
                "takes": [{"name": "a", "score": 91}, {"name": "b", "score": 86}],
            }
        ]
        * 2,
    }


def test_cut_grid_respects_manual_winner_and_retimes_captions(tmp_path: Path):
    result = plan(sample(), Finish(pace="brisk"))
    first, second = result["shots"]
    assert first["take"] == "b" and first["zoom"] == 1
    assert second["zoom"] == 1.13 and second["end"] == result["frames"] == 214
    assert first["end"] == second["start"] == 107
    assert result["lines"][0]["start"] == pytest.approx(107 / 24)
    lettering(tmp_path, "第一束光", result, 1280, 720)
    ass = (tmp_path / "titles.ass").read_text()
    assert ass.rindex("Style: ") < ass.index("[Events]") < ass.index("Dialogue: ")
    assert "00:00:04,458" in (tmp_path / "dialogue.srt").read_text()


def test_literal_captions_and_options(tmp_path):
    text = caption("{\\p1}\nDialogue: X", 50)
    assert "{" not in text and "\n" not in text and "\\p" not in text
    result = plan(sample(), Finish(titles=False, subtitles=False, framing="original"))
    lettering(tmp_path, "影片", result, 720, 1280)
    assert "Dialogue:" not in (tmp_path / "titles.ass").read_text()
    assert result["shots"][1]["zoom"] == 1
    assert (tmp_path / "dialogue.srt").exists()


def test_smart_trim_and_jl_cut_planning():
    data = sample()
    data["project"]["shots"] = [
        {"camera": {"lens_mm": 35}, "target_duration": 3.0},
        {"camera": {"lens_mm": 85}, "audio_lead_s": -0.6},
    ]
    result = plan(
        data,
        Finish(smart_trim=True, trim_head_frames=6, trim_tail_frames=6, j_l_cut_s=-0.4),
    )
    first, second = result["shots"]
    # Shot 1: 120 frames trimmed by 6 head -> starts at 6, capped to target_duration 3.0s = 72 frames
    assert first["source_start"] == 6 and first["source_end"] == 78
    assert first["start"] == 0 and first["end"] == 72
    assert first["audio_lead_s"] == 0.0
    # Shot 2: 120 frames trimmed 6 head + 6 tail = 108 frames, keeps shot-level -0.6s J-cut
    assert second["source_start"] == 126 and second["source_end"] == 234
    assert second["start"] == 72 and second["end"] == 180 == result["frames"]
    assert second["audio_lead_s"] == -0.6


def test_finish_with_smart_trim_jl_cut_grain_and_halation(tmp_path: Path):
    import subprocess
    from realizer.film_edit import finish
    from realizer.media import ffmpeg_path

    src = tmp_path / "master.mp4"
    subprocess.run(
        [
            ffmpeg_path(),
            "-y",
            "-f",
            "lavfi",
            "-i",
            "color=c=navy:s=320x180:r=24:d=4",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:sample_rate=48000:duration=4",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            str(src),
        ],
        check=True,
        capture_output=True,
    )
    report = {
        "master": {"width": 320, "height": 180},
        "timeline": {
            "frames": 96,
            "cuts": [
                {"start_frame": 0, "frames": 48},
                {"start_frame": 48, "frames": 48},
            ],
            "sound": {"lines": []},
        },
        "project": {
            "title": "P0 Film",
            "shots": [
                {"camera": {"lens_mm": 35}, "target_duration": 1.2},
                {"camera": {"lens_mm": 85}, "audio_lead_s": -0.35},
            ],
        },
        "shots": [
            {"selected": "a", "takes": [{"name": "a", "score": 90}]},
            {"selected": "a", "takes": [{"name": "a", "score": 92}]},
        ],
    }
    out = tmp_path / "out"
    out.mkdir()
    edit = finish(
        src,
        out,
        report,
        Finish(
            smart_trim=True,
            trim_head_frames=6,
            trim_tail_frames=6,
            j_l_cut_s=-0.3,
            film_grain=6,
            halation=True,
            titles=False,
            subtitles=False,
            transition="cut",
        ),
    )
    assert (out / "film.mp4").is_file()
    # Shot 1 trimmed to 1.2s (29 frames), shot 2 trimmed 48-12=36 frames -> 65 frames total
    assert edit["frames"] == 65
