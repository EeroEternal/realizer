import numpy as np
import pytest

cv2 = pytest.importorskip("cv2")

from realizer.film_dialogue_patch import LIPS, composite, patch_frame


def face(cx=100, cy=100, width=60):
    points = np.zeros((478, 2), np.float32)
    angles = np.linspace(-np.pi, np.pi, len(LIPS), endpoint=False)
    points[LIPS] = np.stack(
        [cx + width * np.cos(angles) / 2, cy + width * np.sin(angles) / 6], axis=1
    )
    return points


def test_moves_only_lips_and_matches_surrounding_color():
    frame = np.full((200, 200, 3), 100, np.uint8)
    # A different crop and exposure, plus a spurious line across the donor's eyes.
    donor = np.full((160, 170, 3), 155, np.uint8)
    donor[35:38] = 0
    donor[77:84, 60:81] = 85
    original = donor.copy()
    patch_frame(frame, donor, face(), face(70, 80, 40))
    assert (frame[100, 100] == 30).all()
    assert (frame[:90] == 100).all()
    assert (frame[:, :75] == 100).all()
    np.testing.assert_array_equal(original, donor)


def test_same_take_preserves_detail():
    frame = np.random.default_rng(10).integers(0, 256, (200, 200, 3), dtype=np.uint8)
    original = frame.copy()
    patch_frame(frame, original, face(), face())
    np.testing.assert_array_equal(frame, original)


@pytest.mark.parametrize("points", [face(width=10), face(cx=12), face(cy=190)])
def test_invalid_mouth_does_not_modify_input(points):
    frame = np.zeros((200, 200, 3), np.uint8)
    with pytest.raises(ValueError):
        patch_frame(frame, frame + 10, face(), points)
    assert not frame.any()


def test_existing_output_protected(tmp_path):
    out = tmp_path / "approved.mkv"
    out.write_bytes(b"keep")
    with pytest.raises(FileExistsError):
        composite(tmp_path / "a", tmp_path / "b", out)
    assert out.read_bytes() == b"keep"


@pytest.mark.parametrize("delay,expected", [(1, [0, 0, 1, 2]), (-1, [1, 2, 3, 4])])
def test_delay_moves_only_donor(tmp_path, monkeypatch, delay, expected):
    from contextlib import nullcontext

    from realizer import film_dialogue_patch as mod

    def write(path, n, donor):
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"FFV1"), 24, (200, 200)
        )
        if not writer.isOpened():
            pytest.skip("OpenCV FFV1 encoder unavailable")
        for i in range(n):
            f = np.full((200, 200, 3), 100, np.uint8)
            if donor:
                f[95:105, 90:110] = 30 + 10 * i
            else:
                f[:10, :10] = 10 * i
            writer.write(f)
        writer.release()

    monkeypatch.setattr(mod, "detector", nullcontext)
    monkeypatch.setattr(mod, "locate", lambda *_: face())
    source = tmp_path / "source.mkv"
    donor = tmp_path / "donor.mkv"
    out = tmp_path / "out.mkv"
    write(source, 4, False)
    write(donor, 5, True)
    composite(source, donor, out, delay_frames=delay)
    cap = cv2.VideoCapture(str(out))
    for i, k in enumerate(expected):
        ok, frame = cap.read()
        assert ok
        assert int(frame[100, 100, 0]) == pytest.approx(30 + 10 * k, abs=3)
        assert int(frame[0, 0, 0]) == pytest.approx(10 * i, abs=3)
    assert not cap.grab()
    cap.release()
    failed = tmp_path / "failed.mkv"
    with pytest.raises(ValueError, match="missing frame"):
        composite(source, donor, failed, delay_frames=-2)
    assert not failed.exists()


def test_window_keeps_other_frames_and_uses_source_clock(tmp_path, monkeypatch):
    from contextlib import nullcontext

    from realizer import film_dialogue_patch as mod

    source, donor, out = (
        tmp_path / name for name in ("src.mkv", "donor.mkv", "out.mkv")
    )
    for path in [source, donor]:
        writer = cv2.VideoWriter(
            str(path), cv2.VideoWriter_fourcc(*"FFV1"), 24, (200, 200)
        )
        if not writer.isOpened():
            pytest.skip("OpenCV FFV1 encoder unavailable")
        for i in range(12):
            frame = np.full((200, 200, 3), 100, np.uint8)
            if path == donor:
                frame[95:105, 90:110] = 10 * i
            writer.write(frame)
        writer.release()
    monkeypatch.setattr(mod, "detector", nullcontext)
    monkeypatch.setattr(mod, "locate", lambda *_: face())
    composite(source, donor, out, delay_frames=1, window=(2, 10))
    cap = cv2.VideoCapture(str(out))
    values = [int(cap.read()[1][100, 100, 0]) for _ in range(12)]
    cap.release()
    assert values[:2] + values[-2:] == [100] * 4
    assert values[5:7] == [40, 50]
    assert 10 < values[2] < 100
    assert 80 < values[9] < 100
