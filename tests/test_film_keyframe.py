import cv2
import numpy as np
import pytest

from realizer import film_keyframe as k


def test_rank_across_takes():
    a = k.Candidate("first", 8, 0.7, 0.9, 300, 6)
    b = k.Candidate("other", 7, 0.7, 0.9, 300, 2)
    assert k.choose([a, b]) == b
    assert k.choose([b, a]) == b
    assert k.choose([a]) == a
    with pytest.raises(ValueError, match="no eligible"):
        k.choose([])


def landmarks():
    f = np.zeros((478, 2), np.float32)
    f[[33, 133, 362, 263]] = [[10, 25], [20, 25], [40, 25], [50, 25]]
    f[[159, 386], 1] = 3
    f[61, 0] = 20
    f[1] = [30, 30]
    return f


def test_reject_blink_and_open_mouth():
    face = landmarks()
    assert k.resting(face)
    face[159, 1] = 1
    assert not k.resting(face)
    face = landmarks()
    face[13, 1] = 3
    assert not k.resting(face)


def test_center_frame_motion_and_lossless_export(tmp_path, monkeypatch):
    path = tmp_path / "take.avi"
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), 24, (80, 64))
    if not writer.isOpened():
        pytest.skip("FFV1 unavailable")
    for i in range(14):
        writer.write(np.full((64, 80, 3), i * 4, np.uint8))
    writer.release()
    monkeypatch.setattr(k, "solo_landmarks", lambda *_: landmarks())
    monkeypatch.setattr(k, "extract_landmarks", lambda *_: (np.ones(2), "front", 300))
    rows = list(k.candidates(path, None, None, np.eye(2)))
    assert [r.frame for r in rows] == [6, 7]
    assert rows[0].motion == 4
    dest = tmp_path / "out.png"
    k.export(rows[1], dest)
    assert np.all(cv2.imread(str(dest)) == 28)
    with pytest.raises(FileExistsError):
        k.export(rows[0], dest)
