import numpy as np
import pytest

from realizer import film_face_restore as fr


def face():
    points = np.full((478, 2), 256, dtype=np.float32)
    points[[33, 133]] = fr.TEMPLATE[0]
    points[[263, 362]] = fr.TEMPLATE[1]
    points[[1, 61, 291]] = fr.TEMPLATE[2:]
    points[[13, 14, 78, 308, 82, 312, 87, 317]] = [256, 371]
    points[[159, 145]] = fr.TEMPLATE[0]
    points[[386, 374]] = fr.TEMPLATE[1]
    points[100:104] = [[70, 60], [440, 60], [440, 460], [70, 460]]
    return points


def test_alignment_and_mask():
    p = face()
    transform = fr.alignment(p * 1.2 + 50)
    np.testing.assert_allclose(
        (p * 1.2 + 50) @ transform[:, :2].T + transform[:, 2], p, atol=0.001
    )
    mask = fr.face_mask(p)
    assert mask[0, 0, 0] == 0
    assert mask[371, 256, 0] < mask[240, 193, 0] < mask[300, 180, 0]
    with pytest.raises(ValueError, match="degenerate"):
        fr.alignment(p * 0)


def test_region_offsets_and_bounds(monkeypatch):
    def detect(rgb, reader):
        assert rgb.shape == (70, 100, 3)
        return face()

    monkeypatch.setattr(fr, "solo_landmarks", detect)
    rgb = np.zeros((100, 200, 3), np.uint8)
    np.testing.assert_allclose(
        fr.locate(rgb, None, (31, 20, 100, 70)), face() + [31, 20]
    )
    with pytest.raises(ValueError, match="outside"):
        fr.locate(rgb, None, (31, 40, 100, 70))


def test_missing_face_and_invalid_strength():
    frame = np.zeros((512, 512, 3), np.uint8)
    with pytest.raises(ValueError, match="frame 0"):
        list(fr.restore_frames([frame], lambda rgb: None, None, 0.5))
    with pytest.raises(ValueError, match="strength"):
        list(fr.restore_frames([], None, None, 1.2))


def test_restoration_preserves_frame_order_edges_and_background():
    def frames():
        for value in [40, 80, 120, 160, 200]:
            yield np.full((512, 512, 3), value, np.uint8)

    out = list(
        fr.restore_frames(
            frames(), lambda rgb: face(), lambda im: im.astype(np.float32) + 30, 0.8
        )
    )
    assert len(out) == 5
    for before, after in zip(frames(), out):
        np.testing.assert_array_equal(before[:25], after[:25])
        assert after[300, 180, 0] > after[371, 256, 0] > before[371, 256, 0]


def test_zero_strength_is_identity():
    frame = np.full((512, 512, 3), 63, np.uint8)
    (result,) = fr.restore_frames(
        [frame], lambda rgb: face(), lambda im: im.astype(np.float32) + 30, 0
    )
    np.testing.assert_array_equal(result, frame)
