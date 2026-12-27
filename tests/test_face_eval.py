import pytest

pytest.importorskip("cv2")
pytest.importorskip("PIL")

from realizer.film_face_eval import summarize


def test_paired_displacement_uses_same_frames():
    matches = [[(0.1, 20), (0.6, 40)], [(0.6, 10), (0.8, 30)], [(0.8, 30), (0.7, 20)]]
    report = summarize(["base", "candidate"], 6, [5, 4], matches)
    assert report["matched"] == 3
    candidate = report["takes"][1]
    assert candidate["appearance_median"] == 0.7
    assert candidate["paired_delta_median"] == 0.2
    assert candidate["sharpness_median"] == 30
    assert candidate["detected"] == 4


def test_missing_faces_do_not_receive_a_score():
    report = summarize(["old", "new"], 2, [2, 0], [])
    assert report["matched"] == 0
    assert "appearance_median" not in report["takes"][1]
