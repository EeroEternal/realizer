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
