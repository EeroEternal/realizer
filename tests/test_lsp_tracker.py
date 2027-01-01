"""Tests for realizer.lsp_tracker dynamic face/mouth/object mask tracking."""

from __future__ import annotations

import numpy as np
import pytest

from realizer.lsp_tracker import (
    simplify_box_track,
    track_object_box,
)


def test_simplify_box_track_linear_and_occlusion_runs():
    boxes: dict[int, list[float] | None] = {}
    # Linear drift across frames 0..10
    for f in range(11):
        x0 = 0.10 + 0.02 * f
        boxes[f] = [x0, 0.20, x0 + 0.15, 0.45]
    # Occluded frames 11..14
    for f in range(11, 15):
        boxes[f] = None
    # New segment 15..20
    for f in range(15, 21):
        x0 = 0.40 + 0.01 * (f - 15)
        boxes[f] = [x0, 0.25, x0 + 0.15, 0.50]

    kfs = simplify_box_track(boxes, start=0, stop=21, tol=0.005)
    # First linear run compresses to 2 endpoints, occlusion has 2 endpoints, second run has 2 endpoints
    assert len(kfs) == 6
    assert kfs[0]["frame"] == 0 and kfs[1]["frame"] == 10
    assert kfs[2] == {"frame": 11, "occluded": True}
    assert kfs[3] == {"frame": 14, "occluded": True}
    assert kfs[4]["frame"] == 15 and kfs[5]["frame"] == 20


def test_track_object_box_follows_moving_target_and_detects_occlusion():
    rng = np.random.default_rng(1947)
    frames, h, w = 22, 128, 192
    # Fixed textured background + high-contrast patterned moving square
    bg = rng.integers(30, 70, size=(h, w, 3), dtype=np.uint8)
    patch = np.zeros((32, 32, 3), dtype=np.uint8)
    patch[::4, :, :] = 230
    patch[:, ::4, :] = 210
    patch[8:24, 8:24, 0] = 250
    patch[12:20, 12:20, 1] = 20

    seq = []
    gt_centers = {}
    for f in range(frames):
        im = bg.copy()
        x = 24 + f * 5
        y = 40 + (f // 3) * 2
        if 11 <= f <= 13:
            # Complete occlusion by dark solid bar
            im[:, x - 8 : x + 40] = 10
        else:
            im[y : y + 32, x : x + 32] = patch
            gt_centers[f] = (x + 16, y + 16)
        seq.append(im)

    seed_box = [24 / w, 40 / h, 56 / w, 72 / h]
    res = track_object_box(
        seq,
        start=0,
        stop=frames,
        seed_box=seed_box,
        seed_frame=0,
        reference_frame=0,
        min_score=0.55,
    )
    assert res.mode == "object"
    assert res.video_shape == (frames, h, w)
    # Occluded middle frames detected
    for f in (11, 12, 13):
        assert f in res.occluded_frames
    # Visible frames before occlusion tracked tightly within 6 pixels
    for f in range(0, 11):
        b = res.boxes[f]
        assert b is not None
        cx = 0.5 * (b[0] + b[2]) * w
        cy = 0.5 * (b[1] + b[3]) * h
        gx, gy = gt_centers[f]
        assert abs(cx - gx) < 6.0 and abs(cy - gy) < 6.0

    labels = res.to_labels(reference_frame=0)
    assert labels.shape == (frames, h, w) and labels.dtype == np.uint8
    assert (labels[0] == 2).any()
    assert (labels[5] == 1).any()
    assert (labels[12] == 1).sum() == 0
    assert len(res.box_keyframes) >= 2
