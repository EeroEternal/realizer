import json

import numpy as np
import pytest

from realizer.film_finish_water import WaterPass, composite


def test_channel_order_and_no_reapplication():
    alpha = np.array([[[0, 0], [255, 0], [0, 255], [255, 255]]], np.uint8)
    frame = np.zeros((1, 4, 3), np.uint8)
    samples = np.array([[[0, 0, 0], [90, 60, 40]]] * 3, np.uint8)
    foam = np.array([240, 220, 210], np.uint8)
    composite(frame, alpha, samples, foam, 1, 1)
    assert frame.tolist() == [[[0, 0, 0], [40, 60, 90], [210, 220, 240], [210, 220, 240]]]
    old = frame.copy()
    composite(frame, alpha, samples, foam, 1, 1)
    assert np.array_equal(frame, old)


def test_existing_partial_foam_and_shifted_boat():
    frame = np.array([[[70] * 3, [220] * 3, [200, 180, 0]]], np.uint8)
    samples = np.array([[[20] * 3, [80] * 3]] * 3, np.uint8)
    alpha = np.array([[[255, 255]] * 3], np.uint8)
    composite(frame, alpha, samples, np.full(3, 220, np.uint8), 0, 0.5)
    assert frame.tolist() == [[[120] * 3, [220] * 3, [200, 180, 0]]]


def test_water_loader_alignment_and_empty_frame(tmp_path):
    manifest = [{"fps": 24, "water_effects": {"channels": ["reflection", "foam"]}}]
    (tmp_path / "manifest.json").write_text(json.dumps(manifest))
    alpha = np.zeros((3, 2, 4, 2), np.uint8)
    alpha[0, 1, 1, 0] = alpha[2, 0, 2, 0] = 255
    samples = np.zeros((2, 2, 3), np.uint8)
    samples[:, 1, 0] = [32, 64]
    path = tmp_path / "water.npz"
    np.savez(path, alpha=alpha)
    with pytest.raises(ValueError, match="regenerate"):
        WaterPass(tmp_path, (4, 2), 3, 24, 1, 0)
    np.savez(path, alpha=alpha, samples=samples, foam_rgb=np.zeros(3, np.uint8))
    for size, n, fps, gain in [
        ((2, 4), 3, 24, 1),
        ((4, 2), 4, 24, 1),
        ((4, 2), 3, 25, 1),
        ((4, 2), 3, 24, 1.1),
    ]:
        with pytest.raises(ValueError):
            WaterPass(tmp_path, size, n, fps, gain, 0)
    layer = WaterPass(tmp_path, (4, 2), 3, 24, 1, 0)
    for i, v in [(2, 64), (1, 0), (0, 32)]:
        frame = np.zeros((2, 4, 3), np.uint8)
        layer.apply(i, frame)
        assert frame.sum() == v
    np.savez(path, alpha=alpha, samples=samples[:1], foam_rgb=np.zeros(3, np.uint8))
    with pytest.raises(ValueError, match="samples"):
        WaterPass(tmp_path, (4, 2), 3, 24, 1, 0)
