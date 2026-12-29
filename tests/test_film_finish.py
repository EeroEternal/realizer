import numpy as np
import pytest

from realizer import film_finish


def test_detail_track_interpolation_and_feather(monkeypatch):
    track = film_finish.DetailTrack([[1, 20, 22], [5, 40, 22]], (64, 48), 7, 16)
    assert track.region(0) is None
    assert track.region(6) is None
    assert track.region(3) == np.s_[6:38, 14:46]
    frame = np.full((48, 64, 3), 100, np.uint8)
    output = frame.copy()
    coverage = np.zeros((48, 64), np.float32)
    monkeypatch.setattr(
        film_finish, "restore", lambda patch, *_: patch.astype(np.float32) + 50
    )
    track.apply(3, frame, output, None, 1, coverage)
    assert np.all(output[22, 30] == 116)
    assert np.array_equal(output[:7], frame[:7])
    assert np.all(frame == 100)
    other = film_finish.DetailTrack([[1, 20, 22], [5, 20, 22]], (64, 48), 7, 16)
    other.apply(3, frame, output, None, 0.5, coverage)
    assert np.all(output[22, 30] == 116)
    assert np.all(output[22, 20] == 108)


@pytest.mark.parametrize(
    "keys",
    [
        [[0, 20, 20]],
        [[0, 20, 20], [0, 30, 30]],
        [[0, 20, 20], [2.5, 20, 20]],
        [[0, 20, 20], [3, 63, 30]],
        [[0, 20, 20], [7, 20, 20]],
        [[0, 20, 20], [3, np.nan, 30]],
    ],
)
def test_detail_track_rejects_invalid_keys(keys):
    with pytest.raises(ValueError):
        film_finish.DetailTrack(keys, (64, 48), 7, 16)


def test_stability_rejects_scene_changes_and_occlusions():
    gray = np.full((48, 48), 100, np.uint8)
    current = np.full((48, 48, 3), 100, np.float32)
    old = np.full_like(gray, 109, dtype=np.float32)
    assert film_finish.stabilize_luma(gray, current, (gray + 60, old), 0.5) is current
    prior = gray.copy()
    prior[15:30, 15:30] = 200
    result = film_finish.stabilize_luma(gray, current, (prior, old), 0.5)
    assert np.all(result[20, 20] == 100)
    assert np.allclose(film_finish.stabilize_luma(gray, current, (gray, old), 0.5), 104)
    assert np.abs(result - current).max() <= 4


def test_stability_rejects_inconsistent_flow(monkeypatch):
    gray = np.full((48, 48), 100, np.uint8)
    current = np.full((48, 48, 3), 100, np.float32)
    old = np.full((48, 48), 105, np.float32)
    flow = np.zeros((48, 48, 2), np.float32)
    flow[:, :, 0] = 3
    monkeypatch.setattr(film_finish.cv2, "calcOpticalFlowFarneback", lambda *_: flow)
    result = film_finish.stabilize_luma(gray, current, (gray, old), 0.6)
    np.testing.assert_array_equal(result, current)
    fields = iter([flow, -flow])
    monkeypatch.setattr(
        film_finish.cv2, "calcOpticalFlowFarneback", lambda *_: next(fields)
    )
    result = film_finish.stabilize_luma(gray, current, (gray, old), 0.6)
    assert np.all(result[:, :-3] == 103)
    assert np.all(result[:, -3:] == 100)


@pytest.mark.parametrize("amount,tracks", [(0.1, None), (-0.01, []), (0.7, [])])
def test_stability_needs_tracks_and_valid_amount(tmp_path, amount, tracks):
    with pytest.raises(ValueError, match="stability"):
        film_finish.finish(
            tmp_path, tmp_path / "out.mp4", None, tracks=tracks, stability=amount
        )
