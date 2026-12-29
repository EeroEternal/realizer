import cv2
import numpy as np
import pytest

from examples.compare_i2v import common_frames


@pytest.mark.parametrize("width,fps,count", [(864, 24, 124), (848, 12.5, 65)])
def test_frozen_timeline(tmp_path, width, fps, count):
    source = tmp_path / "input.mkv"
    dest = tmp_path / "aligned.mkv"
    writer = cv2.VideoWriter(
        str(source), cv2.VideoWriter_fourcc(*"FFV1"), fps, (width, 480)
    )
    if not writer.isOpened():
        pytest.skip("OpenCV FFV1 encoder unavailable")
    margin = (width - 848) // 2
    for i in range(count):
        frame = np.full((480, width, 3), 255, np.uint8)
        frame[:, margin : margin + 848] = i
        writer.write(frame)
    writer.release()
    common_frames(source, dest)
    cap = cv2.VideoCapture(str(dest))
    try:
        for i in range(65):
            ok, frame = cap.read()
            assert ok and frame.shape == (480, 848, 3)
            assert np.all(frame == round(i * fps / 12.5))
        assert not cap.grab()
    finally:
        cap.release()
