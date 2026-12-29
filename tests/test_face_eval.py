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


def test_low_tail_and_consecutive_windows():
    rows = [[(0.5, 20), (v, 15)] for v in (0.8, 0.1, 0.2, 0.6, 0.5)]
    report = summarize(
        ["base", "new"],
        6,
        [6, 5],
        rows,
        frame_ids=[1, 4, 10, 13, 16],
        stride=3,
        width=2,
    )
    new = report["takes"][1]
    assert new["appearance_p10"] == 0.14
    assert new["paired_improved"] == new["paired_declined"] == 2
    assert new["weakest_run"] == {
        "start_frame": 10,
        "last_sample_frame": 13,
        "mean": 0.4,
        "samples": 2,
    }


def test_no_complete_run_when_faces_are_intermittent():
    rows = [[(0.5, 20)]] * 3
    report = summarize(["base"], 5, [3], rows, frame_ids=[0, 2, 4], width=2)
    assert report["takes"][0]["weakest_run"] is None


def test_cut_similarity_checks_boundary_and_coverage():
    import numpy as np

    from realizer.film_face_eval import cut_similarity

    same = np.array([1.0, 0.0])
    other = np.array([0.0, 1.0])
    assert cut_similarity([same] * 6, [same] * 7) == 1
    assert cut_similarity([same] * 6, [other] * 7) == 0
    assert cut_similarity([same] * 6 + [None], [same] * 7) is None
    assert cut_similarity([same] * 6, [same, None, None, same]) is None
