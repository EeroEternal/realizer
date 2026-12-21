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
