import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from realizer.film_capture import join
from realizer.film_capture_edit import Building, shell
from realizer.film_capture_lock import StaticLock


def make_part(root, part, *, invalid=False):
    folder = root / f"segment-{part:03}"
    folder.mkdir()
    building = Building(corner=(0, 0, 10), size=(5, 5, 1), spacing=1, color=(0, 0, 0))
    xyz, _ = shell(building)
    # The camera faces the roof from above. A one-unit movement shifts one pixel.
    rt = np.array([[1, 0, 0, 0], [0, -1, 0, 5], [0, 0, -1, 21]])
    moved = rt.copy()
    moved[0, 3] = 1
    camera = {
        "K": np.diag([10, 10, 1]).tolist(),
        "world_to_camera": [rt.tolist()] + [moved.tolist()] * 123,
    }
    row = {"camera": camera, "lock_object": "box", "edit": {"add": {"box": building.model_dump()}}}
    (folder / "manifest.json").write_text(json.dumps([row]))
    pixels = []
    ids = []
    offsets = [0]
    for frame in range(124):
        for i, (x, y, z) in enumerate(xyz):
            if z != 11:
                continue
            col, row = int(x), int(5 - y)
            if (col, row) == ((0, 0) if frame == 0 else (2, 2)):
                continue
            pixels.append(640 * row + col + int(frame > 0))
            ids.append(i)
        offsets.append(len(ids))
    if invalid:
        ids[-1] = len(xyz)
    np.savez(folder / "static-lock.npz", pixels=pixels, ids=ids, offsets=offsets)


def test_reproject_only_shared_visible_pixels_across_segments(tmp_path):
    make_part(tmp_path, 1)
    make_part(tmp_path, 2)
    lock = StaticLock(tmp_path, 0.5)
    first = np.zeros((384, 640, 3), np.uint8)
    first[:5, :5, 0] = np.arange(5) * 40 + 20
    blank = np.zeros_like(first)
    assert lock.apply(first, 0) is first
    for i in (1, 123, 124, 246):
        out = lock.apply(blank, i)
        assert out[1, 2, 0] == 30
        assert not out[0, 1].any()  # hidden in the first view
        assert not out[2, 3].any()  # now hidden
        assert not out[:, 6:].any()
        assert not out[5:].any()
        assert not blank.any()


def test_lock_rejects_invalid_surface_and_strength(tmp_path):
    make_part(tmp_path, 1, invalid=True)
    with pytest.raises(ValueError, match="static lock samples"):
        StaticLock(tmp_path, 1).apply(np.zeros((384, 640, 3), np.uint8), 0)
    for strength in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="lock strength"):
            join(tmp_path / "sequence.json", tmp_path / "joined.mp4", lock_strength=strength)


def test_full_tower_evaluation_skips_duplicate_boundary(tmp_path):
    from examples.eval_capture_sequence import lock_masks, tower_metrics

    make_part(tmp_path, 1)
    image = np.zeros((384, 640, 3), np.uint8)
    image[:4, :3] = 210
    images = [image] * 124
    metrics = tower_metrics(images, images, lock_masks(tmp_path / "segment-001", 1))
    assert metrics["samples"] == 123
    assert metrics["max_px"] == 0
