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


def test_distinct_building_textures_and_segment_order(tmp_path):
    for part in (1, 2):
        make_part(tmp_path, part)
        folder = tmp_path / f"segment-{part:03}"
        path = folder / "manifest.json"
        row = json.loads(path.read_text())[0]
        added = row["edit"]["add"]
        added["second"] = {**added["box"], "corner": [10, 0, 10]}
        row["extra_locks"] = ["second"]
        if part == 2:
            row["lock_object"], row["extra_locks"] = "second", ["box"]
        path.write_text(json.dumps([row]))
        with np.load(folder / "static-lock.npz") as data:
            np.savez(folder / "static-lock-1.npz", **{**data, "pixels": data["pixels"] + 10})
    lock = StaticLock(tmp_path, 1)
    ref = np.zeros((384, 640, 3), np.uint8)
    ref[:, :5, 0] = 90
    ref[:, 10:15, 1] = 170
    lock.apply(ref, 0)
    blank = np.zeros_like(ref)
    out = lock.apply(blank, 1)
    assert out[1, 2].tolist() == [90, 0, 0]
    assert out[1, 12].tolist() == [0, 170, 0]
    assert not out[2, 13].any()
    with pytest.raises(ValueError, match="inconsistent"):
        lock.apply(blank, 124)


def test_measured_reprojection_rejects_holes_depth_edges_and_occlusion(tmp_path):
    make_part(tmp_path, 1)
    path = tmp_path / "segment-001" / "manifest.json"
    row = json.loads(path.read_text())[0]
    row.pop("lock_object")
    row["lock_static"] = True
    path.write_text(json.dumps([row]))
    depth = np.lib.format.open_memmap(
        path.parent / "static-depth.npy", mode="w+", shape=(124, 384, 640), dtype=np.float32
    )
    depth[:2, :8, :8] = 10
    depth[0, 2, 2] = 0
    depth[0, 5, 5] = 8
    depth[1, 3, 3] = 0
    depth[2, 0, 0] = np.nan
    lock = StaticLock(tmp_path, 0, 0.5)
    ref = np.zeros((384, 640, 3), np.uint8)
    ref[:, :8, 0] = np.arange(8) * 20
    lock.apply(ref, 0)
    blank = np.zeros_like(ref)
    out = lock.apply(blank, 1)
    assert out[1, 5, 0] == 40
    assert not out[1, 2].any()
    assert not out[4, 5].any()
    assert not out[3, 3].any()
    assert not out[8:].any()
    with pytest.raises(ValueError, match="invalid static depth"):
        lock.apply(blank, 2)
    with pytest.raises(ValueError, match="lock strength"):
        join(path, tmp_path / "bad.mp4", static_strength=1.5)


def test_keyframes_fill_only_missing_samples_across_parts(tmp_path):
    for part in (1, 2):
        make_part(tmp_path, part)
        folder = tmp_path / f"segment-{part:03}"
        path = folder / "manifest.json"
        row = json.loads(path.read_text())[0]
        row["lock_static"] = True
        path.write_text(json.dumps([row]))
        depth = np.lib.format.open_memmap(
            folder / "static-depth.npy", mode="w+", shape=(124, 384, 640), dtype=np.float32
        )
        depth[:2, 10:20, :10] = 10
        depth[0, 11, 1] = 0
        depth[1, 15, 5] = 0
        if part == 2:
            depth[1, 18, 8] = 4
    lock = StaticLock(tmp_path, 0.5, 0.5)
    blank = np.zeros((384, 640, 3), np.uint8)
    lock.add_key(blank + 100, 0)
    lock.add_key(blank + 200, 124)
    lock.apply(blank, 0)
    out = lock.apply(blank, 1)
    assert out[0, 1, 0] == 100  # first-view facade hole
    assert out[1, 2, 0] == 50  # first view wins, no double blend
    assert out[2, 3, 0] == 0  # currently occluded
    assert out[11, 2, 0] == 50  # extra measured view uses half strength
    assert out[13, 3, 0] == 50
    assert out[15, 5, 0] == 0
    lock.fallback_scale = 1
    assert lock.apply(blank, 1)[11, 2, 0] == 100
    with pytest.raises(ValueError, match="fallback scale"):
        StaticLock(tmp_path, 1, 1, fallback_scale=1.5)


def test_join_keyframe_validation_and_shared_boundary(tmp_path, monkeypatch):
    from realizer import film_capture

    info = {
        "fps": 24,
        "frames": 247,
        "segments": [],
        "bridges": [{"start": 62, "end": 185, "manifest": "bridge-001/manifest.json"}],
    }
    for i in range(2):
        make_part(tmp_path, i + 1)
        info["segments"].append(
            {
                "start": 123 * i,
                "end": 123 * (i + 1),
                "manifest": f"segment-{i + 1:03}/manifest.json",
            }
        )
    seq = tmp_path / "sequence.json"
    seq.write_text(json.dumps(info))
    target = tmp_path / "out.mp4"
    for keys in ([0], [-1], [247], [90, 80], [123, 123]):
        with pytest.raises(ValueError, match="keyframes"):
            join(seq, target, lock_strength=1, lock_keyframes=keys)
    with pytest.raises(ValueError, match="keyframes"):
        join(seq, target, lock_keyframes=[123])

    def frames(path):
        value = {"segment-001": 40, "segment-002": 70, "bridge-001": 150}[path.parent.name]
        for _ in range(124):
            yield np.full((384, 640, 3), value, np.uint8)

    seen = []
    original = StaticLock.add_key

    def record(self, frame, index):
        seen.append((index, int(frame[0, 0, 0])))
        original(self, frame, index)

    monkeypatch.setattr(film_capture, "read_segment", frames)
    monkeypatch.setattr(StaticLock, "add_key", record)
    join(seq, target, bridge_clip="guide.mp4", lock_strength=1, lock_keyframes=[123, 246])
    assert seen == [(0, 40), (123, 150), (246, 70)]


def test_building_first_visible_in_later_key(tmp_path):
    make_part(tmp_path, 1)
    path = tmp_path / "segment-001" / "static-lock.npz"
    with np.load(path) as saved:
        first = saved["offsets"][1]
        offsets = np.maximum(saved["offsets"] - first, 0)
        pixels, ids = saved["pixels"][first:], saved["ids"][first:]
    np.savez(path, pixels=pixels, ids=ids, offsets=offsets)
    blank = np.zeros((384, 640, 3), np.uint8)
    with pytest.raises(ValueError, match="visible"):
        StaticLock(tmp_path, 1).apply(blank, 0)
    lock = StaticLock(tmp_path, 1)
    lock.add_key(blank, 0)
    lock.add_key(blank + 220, 123)
    assert lock.apply(blank, 0) is blank
    assert lock.apply(blank, 1)[0, 1, 0] == 220


def test_detail_is_bounded_and_excludes_depth_edges_and_holes():
    from realizer.film_capture_lock import static_texture

    depth = np.full((25, 25), 10, np.float32)
    depth[2, 2] = 0
    depth[18, 18] = 7
    image = np.full((25, 25, 3), 40, np.uint8)
    image[2, 2] = 255
    image[18, 18] = 255
    image[10, 10] = 180
    texture, score = static_texture(image, depth, 1, True)
    assert np.array_equal(texture[:4, :4], image[:4, :4])
    assert np.array_equal(texture[16:, 16:], image[16:, 16:])
    assert score[2, 2] == score[18, 18] == 0
    assert score[10, 10] > 0
    assert texture[10, 10, 0] == 192
    assert image[10, 10, 0] == 180
    assert static_texture(image, depth, 0, False)[0] is image


def test_quality_selection_compares_valid_views_before_blending(tmp_path):
    make_part(tmp_path, 1)
    path = tmp_path / "segment-001" / "manifest.json"
    row = json.loads(path.read_text())[0]
    row["lock_static"] = True
    path.write_text(json.dumps([row]))
    depth = np.lib.format.open_memmap(
        path.parent / "static-depth.npy", mode="w+", shape=(124, 384, 640), dtype=np.float32
    )
    depth[:3, :40, :40] = 10
    depth[2, 10, 15] = 5
    depth[1, 12, 15] = 0
    blank = np.zeros((384, 640, 3), np.uint8)
    sharp = blank.copy()
    sharp[:, 15:] = 200
    for select in (False, True):
        lock = StaticLock(tmp_path, 0, 0.5, select=select)
        lock.add_key(blank + 60, 0)
        lock.add_key(sharp, 2)
        out = lock.apply(blank, 1)
        assert out[20, 15, 0] == (50 if select else 30)
        assert out[10, 15, 0] == 30  # later source is at a different depth
        assert out[12, 15, 0] == 0  # current frame is masked
        assert out[20, 32, 0] == 30  # equal scores retain the first source
        assert not blank.any()
    with pytest.raises(ValueError, match="static detail"):
        StaticLock(tmp_path, 0, 1, detail=float("nan"))
    with pytest.raises(ValueError, match="positive static strength"):
        join(path, tmp_path / "out.mp4", static_detail=0.5)
    with pytest.raises(ValueError, match="additional lock keyframes"):
        join(path, tmp_path / "out.mp4", static_select=True, static_strength=1)


def test_temporal_detail_aligns_motion_and_does_not_feed_back(tmp_path):
    lock = StaticLock(tmp_path, 0, 1, temporal=0.5)
    projection = np.diag([10.0, 10.0, 1.0]) @ np.eye(3, 4)
    moved = projection.copy()
    moved[0, 3] = 10  # one pixel at depth 10
    depth = np.full((24, 32), 10, np.float32)
    supported = depth > 0
    first = np.full((24, 32, 3), 80, np.uint8)
    first[10, 10] = 120
    original = first.copy()
    lock.stabilize(first, 123, projection, depth, supported)
    assert np.array_equal(first, original)
    second = np.full_like(first, 100)
    lock.stabilize(second, 124, moved, depth, supported)
    assert second[10, 11, 0] == 104  # bounded correction at the projected pixel
    assert second[10, 10, 0] < 100
    assert second[3, 3, 0] == 100  # brightness change retained
    third = np.full_like(first, 100)
    lock.stabilize(third, 125, moved, depth, supported)
    assert (third == 100).all()  # no recursive accumulation
    lock.stabilize(first, 130, projection, depth, supported)
    assert np.array_equal(first, original)  # discontinuity drops history


def test_temporal_detail_respects_source_and_current_masks(tmp_path):
    depth = np.full((24, 32), 10, np.float32)
    view = np.eye(3, 4)
    first = np.full((24, 32, 3), 80, np.uint8)
    first[10, 10] = 120
    for reason in ("source", "target", "depth", "hole"):
        lock = StaticLock(tmp_path, 0, 1, temporal=1)
        source = depth > 0
        current = depth > 0
        z = depth.copy()
        if reason == "source":
            source[11, 11] = False
        elif reason == "target":
            current[10, 10] = False
        elif reason == "depth":
            z[:] = 8
        else:
            z[10, 11] = 0
        lock.stabilize(first, 0, view, z, source)
        out = np.full_like(first, 80)
        lock.stabilize(out, 1, view, depth, current)
        assert out[10, 10, 0] == 80
    for weight in (-0.1, 1.1, float("nan")):
        with pytest.raises(ValueError, match="temporal detail"):
            StaticLock(tmp_path, 0, 1, temporal=weight)
    with pytest.raises(ValueError, match="positive static strength"):
        join(tmp_path / "sequence.json", tmp_path / "out.mp4", temporal_detail=0.5)


def test_temporal_evaluator_compensates_translation(tmp_path, monkeypatch):
    from examples import eval_capture_temporal as evaluation

    monkeypatch.setattr(evaluation, "FRAMES", 2)
    monkeypatch.setattr(evaluation, "HEIGHT", 24)
    monkeypatch.setattr(evaluation, "WIDTH", 32)
    seq = tmp_path / "sequence.json"
    seq.write_text(json.dumps({"fps": 24, "frames": 2, "segments": [{}]}))
    first = np.zeros((24, 32, 3), np.uint8)
    first[10, 10] = 80

    class Clip:
        def __init__(self, path):
            self.frames = iter([first, np.roll(first, 1, axis=1) if path == "aligned" else first])

        def isOpened(self):
            return True

        def get(self, prop):
            return 24

        def read(self):
            return True, next(self.frames)

        def grab(self):
            return False

        def release(self):
            pass

    def locate(self, index):
        projection = np.eye(3, 4)
        projection[0, 3] = index
        return index, projection, np.ones((24, 32), np.float32)

    monkeypatch.setattr(evaluation.cv2, "VideoCapture", Clip)
    monkeypatch.setattr(StaticLock, "locate", locate)
    result = evaluation.evaluate(seq, ["aligned", "stationary"])
    assert result["aligned"]["relative_error"] == 0
    assert result["aligned"]["reverse_mae"] == result["aligned"]["symmetric_mae"] == 0
    assert result["stationary"]["aligned_laplacian_mae"] > 0
    assert result["aligned"]["samples"] == result["stationary"]["samples"] == 31 * 23


def test_bidirectional_detail_rejects_occlusions_per_neighbor(tmp_path):
    from realizer.film_capture_lock import DetailHistory

    lock = StaticLock(tmp_path, 0, 1, temporal=0.5, bidirectional=True)
    depth = np.full((16, 20), 10, np.float32)
    view = np.eye(3, 4)
    previous = DetailHistory(0, view, depth.copy(), np.full_like(depth, 12))
    current = DetailHistory(1, view, depth, np.zeros_like(depth))
    following = DetailHistory(2, view, depth.copy(), np.full_like(depth, -4))
    previous.depth[3, 3] = 0
    following.depth[6, 6] = 5
    previous.depth[8, 8] = following.depth[8, 8] = 0
    current.depth[10, 10] = 0
    out = np.full((16, 20, 3), 100, np.uint8)
    lock.blend_detail(out, current, (previous, following))
    assert out[1, 1, 0] == 101  # clip each neighbor before averaging
    assert out[3, 3, 0] == 98
    assert out[6, 6, 0] == 104
    assert out[8, 8, 0] == out[10, 10, 0] == 100


def test_bidirectional_stream_delays_one_frame_and_flushes_once(tmp_path, monkeypatch):
    lock = StaticLock(tmp_path, 0, 1, temporal=1, bidirectional=True)
    depth = np.full((16, 20), 10, np.float32)
    view = np.eye(3, 4)

    def prepare(frame, index):
        out = frame.copy()
        lock.stabilize(out, index, view, depth, depth > 0)
        return out

    monkeypatch.setattr(lock, "apply", prepare)
    plain = np.full((16, 20, 3), 100, np.uint8)
    sharp = plain.copy()
    sharp[8, 9] = 140
    assert lock.push(plain, 0) is None
    with pytest.raises(ValueError, match="consecutive"):
        lock.push(plain, 2)
    assert np.array_equal(lock.push(plain, 1), plain)
    assert lock.push(sharp, 2)[8, 9, 0] == 104
    assert lock.flush()[8, 9, 0] == 132
    assert lock.flush() is None
    assert lock.push(sharp, 0) is None
    assert np.array_equal(lock.flush(), sharp)
    with pytest.raises(ValueError, match="positive temporal detail"):
        join(tmp_path / "none.json", tmp_path / "out.mp4", bidirectional=True)
