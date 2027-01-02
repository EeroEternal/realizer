import json

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from examples.eval_capture_flight import validate
from realizer.film_camera_eval import projection_samples
from realizer.film_capture_camera import Survey


def test_flight_validation_matches_decoded_times_across_segments(tmp_path):
    pose = {"C": [0, 0, 0], "R": np.eye(3).tolist(), "f": 320, "cx": 320, "cy": 192}
    poses = {"0": pose, "300": {**pose, "C": [300, 0, 0]}}
    meta = {"width": 640, "height": 384, "fps": 25, "poses": poses, "units": "arbitrary"}
    (tmp_path / "world.json").write_text(json.dumps(meta))
    survey = Survey(poses, 640, 384, 25)
    original = survey.path(0, 2)
    matched = survey.path(0, 2, match_reference=True)
    times = np.rint(original["source_frames"]).astype(int).tolist()
    assert matched["source_frames"] == times
    assert times[12] == 12 and times[36] == 38
    assert np.allclose(np.array(matched["poses"])[:, 1], times)
    with pytest.raises(ValueError, match="outside calibrated"):
        survey.path(44, 2, match_reference=True)
    reference = {"fps": 24, "boundaries": [0, 128.125, 256.25], "source_frames": times}
    (tmp_path / "reference.json").write_text(json.dumps(reference))
    parts = []
    for i in range(2):
        start = i * 123
        folder = tmp_path / f"segment-{i + 1:03}"
        folder.mkdir()
        camera = {
            k: v[start : start + 124] if k != "K" else v
            for k, v in matched.items()
            if k in ("source_frames", "world_to_camera", "K")
        }
        path = folder / "manifest.json"
        row = {"camera": camera, "lock_static": True}
        path.write_text(json.dumps([row]))
        parts.append(
            {"start": start, "end": start + 123, "manifest": str(path.relative_to(tmp_path))}
        )
    sequence = tmp_path / "sequence.json"
    sequence.write_text(json.dumps({"frames": 247, "fps": 24, "segments": parts}))
    assert validate(tmp_path, sequence, tmp_path)["path_length"] == pytest.approx(256)
    camera["world_to_camera"][3][0][3] += 0.1
    path.write_text(json.dumps([row]))
    with pytest.raises(ValueError, match="unedited survey"):
        validate(tmp_path, sequence, tmp_path)


def test_projection_offset_skips_leading_frames(monkeypatch):
    class Clip:
        def __init__(self, path):
            self.index = 0

        def grab(self):
            self.index += 1
            return self.index <= 4

        def read(self):
            assert self.index >= 2
            return self.grab(), np.zeros((12, 20, 3), np.uint8)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Clip)
    assert len(list(projection_samples("test", [[]], frames=2, offset=2))) == 1
    with pytest.raises(ValueError, match="offset"):
        list(projection_samples("test", [[]], frames=2, offset=5))


def test_reference_overlay_preserves_plate_and_depth_tested_additions(tmp_path, monkeypatch):
    from realizer.film_capture_background import Background
    from realizer.film_capture_edit import Edit

    class Clip:
        def __init__(self, path):
            self.i = 0

        def read(self):
            self.i += 1
            return True, np.full((384, 640, 3), [self.i, 20, 30], np.uint8)

        def release(self):
            pass

    def unexpected(*args):
        pytest.fail("a matched overlay must not reproject the original cloud")

    monkeypatch.setattr(cv2, "VideoCapture", Clip)
    (tmp_path / "reference.json").write_text(json.dumps({"source_frames": [0, 1]}))
    views = [np.eye(3, 4), np.eye(3, 4)]
    views[1][0, 3] = 1
    camera = {"K": np.eye(3), "source_frames": [0, 1], "world_to_camera": views}
    plate = Background(tmp_path, camera, None, Edit(), unexpected)
    owners = np.array([0, 1])
    index = np.full((384, 640), -1, np.int32)
    index[0, :2] = [0, 1]
    for i in (0, 0, 1):
        rgb = np.full((384, 640, 3), 170, np.uint8)
        mask = plate.fill(i, views[i], rgb, index, overlay_owners=owners)
        assert np.array_equal(mask, index < 0)
        assert rgb[0, 0].tolist() == rgb[0, 2].tolist() == [30, 20, i + 1]
        assert rgb[0, 1].tolist() == [170] * 3
    with pytest.raises(ValueError, match="unchanged camera"):
        plate.fill(1, views[0], rgb, index, overlay_owners=owners)
    plate.close()


def test_small_boat_templates_skip_occlusion_and_detect_displacement():
    from examples.eval_capture_sequence import boat_template_hits

    blank = np.zeros((48, 64, 3), np.uint8)
    guide = blank.copy()
    guide[15:18, 25:30] = np.random.default_rng(2).integers(0, 256, (3, 5, 3), np.uint8)
    masks = np.zeros((124, 48, 64), np.uint8)
    masks[:5, 15:18, 25:30] = 1
    masks[4, 16:] = 0
    images = [blank] * 124
    images[1] = np.roll(guide, 2, axis=1)
    images[2] = np.roll(guide, 6, axis=1)
    eligible, hits = boat_template_hits(images, [guide] * 124, masks)
    assert eligible == {1, 2, 3}
    assert hits == {1}


def test_boat_composite_only_uses_visible_masks_and_keeps_shared_frame(tmp_path, monkeypatch):
    from contextlib import contextmanager

    from examples import finish_capture_boats as boats

    monkeypatch.setattr(boats, "FRAMES", 3)
    monkeypatch.setattr(boats, "WIDTH", 4)
    monkeypatch.setattr(boats, "HEIGHT", 3)
    parts = []
    for n in range(2):
        folder = tmp_path / f"segment-{n + 1:03}"
        folder.mkdir()
        manifest = folder / "manifest.json"
        row = {"edit": {"boats": {"a": {}}}, "object_anchor": {"name": "a", "masks": "a.npz"}}
        manifest.write_text(json.dumps([row]))
        mask = np.zeros((3, 3, 4), np.uint8)
        mask[1:, 1, n] = 1
        np.savez(folder / "a.npz", visible=mask)
        parts.append({"manifest": folder.name + "/manifest.json", "start": n * 2, "end": n * 2 + 2})
    sequence = tmp_path / "sequence.json"
    sequence.write_text(json.dumps({"segments": parts, "frames": 5, "fps": 24}))
    blank = np.zeros((3, 4, 3), np.uint8)

    class Clip:
        def __init__(self, source):
            pass

        def isOpened(self):
            return True

        def get(self, prop):
            return 24

        def read(self):
            return True, blank.copy()

        def grab(self):
            return False

        def release(self):
            pass

    @contextmanager
    def encode_raw(path, credit):
        with path.open("wb") as f:
            yield f

    monkeypatch.setattr(boats, "encode", encode_raw)
    monkeypatch.setattr(boats, "read_segment", lambda path: [blank + 200] * 3)
    monkeypatch.setattr(cv2, "VideoCapture", Clip)
    target = tmp_path / "joined.mp4"
    audit = boats.finish(sequence, "clip", target, 0.5)
    out = np.fromfile(target, np.uint8).reshape(5, 3, 4, 3)
    assert audit["changed"] == audit["visible"] == 4
    assert out[1:3, 1, 0].min() == out[3:, 1, 1].min() == 100
    assert np.count_nonzero(out) == 12

    class ColoredClip(Clip):
        def __init__(self, source):
            self.donor = source == "donor"
            self.index = 0

        def read(self):
            self.index += 1
            frame = blank + 128
            if self.donor:
                frame[:, :, 0] += 10 * self.index
            return True, frame

        def grab(self):
            return self.index != 5

    monkeypatch.setattr(cv2, "VideoCapture", ColoredClip)
    monkeypatch.setattr(boats, "read_segment", lambda path: pytest.fail("unexpected guide read"))
    target = tmp_path / "chroma.mp4"
    audit = boats.finish(sequence, "clip", target, 1, chroma_source="donor")
    out = np.fromfile(target, np.uint8).reshape(5, 3, 4, 3)
    assert audit["changed"] == 4
    assert np.count_nonzero((out != 128).any(axis=-1)) == 4
    assert out[1, 1, 0, 2] < out[2, 1, 0, 2] < out[3, 1, 1, 2] < out[4, 1, 1, 2]
    gray = cv2.cvtColor(out.reshape(-1, 4, 3), cv2.COLOR_RGB2GRAY)
    assert np.abs(gray.astype(float) - 128).max() <= 1
