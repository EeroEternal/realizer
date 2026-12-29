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
