import json
import shutil
from types import SimpleNamespace

import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from realizer.film_cast import build_profile, face_view, sample_frames
from realizer.film_project import Project
from realizer.media import MediaError, render_placeholder


def face(nose=150, confidence=0.95):
    return np.array([90, 15, 120, 150, 120, 65, 180, 65, nose, 85, 130, 110, 170, 110, confidence])


@pytest.mark.parametrize(
    ("nose", "view"), [(150, "front"), (137, "screen_left"), (163, "screen_right"), (158, None)]
)
def test_view(nose, view):
    assert face_view(face(nose), 320, 180) == view
    clipped = face(nose)
    clipped[1] = -8
    assert face_view(clipped, 320, 180) is None


def report():
    return {
        "project": {
            "actors": {
                "Lin": {"appearance": "short hair", "costume": "yellow", "lines": {"old": "/old.wav"}}
            },
            "shots": [{"cast": {"Lin": {}, "Bo": {}}}, {"cast": {"Lin": {}}}],
        },
        "master": {"width": 320, "height": 180},
        "status": "complete",
        "shots": [
            {},
            {
                "selected": "take-02",
                "takes": [
                    {"name": "take-01", "status": "rejected"},
                    {"name": "take-02", "status": "selected"},
                ],
            },
        ],
        "timeline": {
            "fps": 24,
            "frames": 24,
            "cuts": [{"start_frame": 0, "frames": 12}, {"start_frame": 12, "frames": 12}],
        },
    }


def test_solo_winners_only():
    data = report()
    assert list(sample_frames(data, "Lin")) == [(2, "take-02", i) for i in range(13, 24, 2)]
    data["shots"][1]["selected"] = "take-01"
    with pytest.raises(ValueError, match="selected"):
        list(sample_frames(data, "Lin"))
    data["status"] = "failed"
    with pytest.raises(ValueError, match="completed"):
        list(sample_frames(data, "Lin"))


def test_export_relocate_and_reuse(tmp_path, monkeypatch):
    cv2 = pytest.importorskip("cv2")
    source = tmp_path / "report.json"
    source.write_text(json.dumps(report()))
    model = tmp_path / "model.onnx"
    model.touch()
    render_placeholder(tmp_path / "master.mp4", duration=1, size="320x180")
    detections = iter([None, [face(), face()], [face(165, 0.81)], [face()], [face(135)], None])

    def detect(image):
        # Give the synthetic face region sufficient contrast regardless of test clip content.
        image[:, ::2] = 245
        image[:, 1::2] = 20
        return None, next(detections)

    detector = SimpleNamespace(detect=detect)
    monkeypatch.setattr(cv2, "FaceDetectorYN", SimpleNamespace(create=lambda *args: detector))
    out = tmp_path / "archive"
    profile = build_profile(source, "Lin", model, out)
    assert json.loads(profile.read_text())["views"] == {
        "front": "front.jpg",
        "screen_left": "screen_left.jpg",
    }
    assert json.loads((out / "samples.json").read_text())["front"]["frame"] == 19
    with Image.open(out / "front.jpg") as frame:
        assert frame.size == (320, 180)
    with pytest.raises(FileExistsError):
        build_profile(source, "Lin", model, out)
    shutil.move(out, tmp_path / "relocated")
    manifest = tmp_path / "next.json"
    actor = {"profile": "relocated/actor.json", "primary_view": "screen_left", "costume": "blue"}
    project = {
        "title": "next",
        "actors": {"Lin": actor},
        "shots": [{"prompt": "turn", "cast": {"Lin": {}}, "min_identity": 80, "portrait_of": "Lin"}],
    }
    manifest.write_text(json.dumps(project))
    loaded = Project.load(manifest).actors["Lin"]
    assert loaded.appearance == "short hair" and loaded.costume == "blue" and not loaded.lines
    assert loaded.portraits == [
        tmp_path / "relocated" / name for name in ("screen_left.jpg", "front.jpg")
    ]
    actor["primary_view"] = "screen_right"
    manifest.write_text(json.dumps(project))
    with pytest.raises(ValidationError, match="missing profile view"):
        Project.load(manifest)
    detections = iter([None] * 6)
    with pytest.raises(MediaError, match="no usable"):
        build_profile(source, "Lin", model, out)
    assert not out.exists()
