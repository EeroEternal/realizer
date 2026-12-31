import pytest

pytest.importorskip("cv2")

from realizer.film_mouth_eval import summarize


def test_motion_uses_common_frames_without_time_shift():
    ref = [0, 0.3, 0.1, 0.2, 0.4]
    result = summarize(
        ref, [[0, 0.3, 0.1, 0.2, None], [0.3, 0, 0.2, 0.1, 0.4], [0] * 5]
    )
    assert result["matched"] == 4
    assert result["valid"] == [5, 4, 5, 5]
    exact, shifted, still = result["takes"]
    assert exact["gap_mae"] == 0
    assert exact["gap_correlation"] == pytest.approx(1)
    assert shifted["gap_mae"] == pytest.approx(0.2)
    assert still["gap_correlation"] is None


def test_no_mouth_ranking_on_missing_or_static_reference():
    result = summarize([0.2, 0, 0.2], [[None, 0, 0.2]])
    assert result["status"] == "insufficient_coverage" and not result["takes"]
    assert summarize([0.1] * 4, [[0.3] * 4])["status"] == "static_reference"
    with pytest.raises(ValueError):
        summarize([0.2, 0, 0.2], [[0.1]])


@pytest.mark.parametrize(
    "rate, count, problem", [(30, 3, "frame rate"), (24, 2, "missing frame 2")]
)
def test_compare_checks_timing_and_releases_capture(monkeypatch, rate, count, problem):
    from contextlib import nullcontext

    from realizer import film_mouth_eval as ev

    released = []

    class Capture:
        def __init__(self, path):
            self.path = path
            self.remaining = 3 if path == "ref" else count

        def get(self, key):
            return 24 if self.path == "ref" else rate

        def read(self):
            self.remaining -= 1
            return self.remaining >= 0, ev.np.zeros((2, 2, 3), dtype=ev.np.uint8)

        def release(self):
            released.append(self.path)

    monkeypatch.setattr(ev.cv2, "VideoCapture", Capture)
    monkeypatch.setattr(ev, "solo_landmarks", lambda *args: None)
    monkeypatch.setattr(ev, "detector", nullcontext)
    with pytest.raises(ValueError, match=problem):
        ev.compare("ref", ["alt"], 3)
    assert released == ["ref", "alt"]
