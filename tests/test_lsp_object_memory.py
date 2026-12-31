"""Offline object anchors for occlusion and scene returns."""

import hashlib
import json

import pytest
from PIL import Image

from realizer.film_lsp_objects import evaluate_objects, main
from realizer.film_project import Shot
from realizer.memory import FilmMemory, ObjectFeature, ObjectObservation, SceneMemory


@pytest.fixture
def memory():
    memory = FilmMemory()
    for index, scene in enumerate(("gate", "window", "gate"), 1):
        memory.scenes.record_approved_shot(index, Shot(scene=scene, prompt="茶未凉"))
    return memory


@pytest.fixture
def image(tmp_path):
    path = tmp_path / "cup.png"
    Image.new("RGB", (4, 4), "white").save(path)
    return path


def cup(image, **overrides):
    data = dict(
        object_id="cup", shot_index=1, frame_index=2, view="front", visibility=0.9,
        bbox=(0.2, 0.3, 0.5, 0.7), reference_image=str(image),
        feature=ObjectFeature(model_version="test-v1", values=(0.25, 0.75)),
    )
    return ObjectObservation(**{**data, **overrides})


def lookup(memory, **overrides):
    query = dict(scene_id="gate", object_id="cup", shot_index=1, frame_index=6,
                 view="front", model_version="test-v1")
    return memory.scenes.object_anchor(**{**query, **overrides})


def test_occlusion_and_return_after_resume(memory, image, tmp_path):
    first = cup(image)
    hidden = cup(image, frame_index=4, visibility=0, bbox=None, feature=None, reference_image=None)
    later = cup(image, frame_index=7, bbox=(0.1, 0.3, 0.4, 0.7))
    memory.scenes.record_objects("gate", 1, [later, hidden, first, cup(image, object_id="pot")])
    memory.scenes.record_objects("window", 2, [cup(image, shot_index=2)])
    memory.scenes.record_objects("gate", 3, [cup(image, shot_index=3)])
    path = tmp_path / "memory.json"
    memory.save(path)
    restored = FilmMemory.load(path)
    assert restored.to_dict() == memory.to_dict()
    assert lookup(restored, frame_index=2) is None
    assert lookup(restored, object_id="missing") is None
    assert lookup(restored, scene_id="window") is None
    assert lookup(restored).source == first
    assert lookup(restored).reason == "feature"
    assert lookup(restored, shot_index=3, frame_index=0).source == later
    assert restored.collect_ref2va_bundle(Shot(scene="gate", prompt="院门")) == []


@pytest.mark.parametrize(("query", "reason"), [
    ({"view": "side"}, "view_mismatch"),
    ({"model_version": "test-v2"}, "model_mismatch"),
    ({}, "no_feature"),
])
def test_image_fallback(memory, image, query, reason):
    source = cup(image) if query else cup(image, feature=None)
    memory.scenes.record_objects("gate", 1, [source])
    result = lookup(memory, **query)
    assert result.reason == reason
    assert result.image == image
    assert result.source.feature is None
    assert lookup(memory).source == source
    image.unlink()
    assert lookup(memory, **query) is None


def test_replacement_and_approval(memory, image):
    source = cup(image)
    scenes = memory.scenes
    scenes.record_objects("gate", 1, [source])
    for index, items in [(1, [source, source]), (2, [cup(image, shot_index=2)]), (3, [source])]:
        with pytest.raises(ValueError):
            scenes.record_objects("gate", index, items)
        assert lookup(memory).source == source
    scenes.record_objects("gate", 1, [cup(image, frame_index=3)])
    assert lookup(memory, frame_index=3) is None
    scenes.record_approved_shot(1, Shot(scene="gate", prompt="新拍摄"))
    assert lookup(memory) is None


def test_legacy_and_invalid_history(image):
    payload = {"gate": {"scene_id": "gate", "approved_shots": [1]}}
    assert SceneMemory.from_dict(payload).records["gate"].objects == []
    for items in [[cup(image, shot_index=2)], [cup(image)] * 2]:
        payload["gate"]["objects"] = [item.model_dump() for item in items]
        with pytest.raises(ValueError):
            SceneMemory.from_dict(payload)


@pytest.mark.parametrize("invalid", [
    {"visibility": 0}, {"visibility": 1.1}, {"visibility": True}, {"bbox": None},
    {"bbox": (0, 0, 0, 1)}, {"bbox": (0, 0, 1.1, 1)}, {"frame_index": -1},
    {"feature": {"model_version": "v1", "values": [float("nan")]}},
    {"feature": {"model_version": " ", "values": [1]}},
])
def test_invalid_observation(image, invalid):
    with pytest.raises(ValueError):
        cup(image, **invalid)


@pytest.fixture
def continuity(memory, image, tmp_path):
    hidden = cup(image, frame_index=4, visibility=0, bbox=None, feature=None, reference_image=None)
    memory.scenes.record_objects("gate", 1, [cup(image), hidden])
    path = tmp_path / "memory.json"
    memory.save(path)
    detection = dict(bbox=[0, 0, 0.5, 1], view="front",
                     feature=dict(model_version="test-v1", values=[-3, 1]))
    case = dict(scene_id="gate", object_id="cup", shot_index=1, frame_index=6,
                event="occlusion", expected_bbox=[0, 0, 1, 1], detections=[detection])
    return path, tmp_path / "cases.json", case


def write_cases(path, *cases):
    path.write_text(json.dumps(dict(model_version="FastH3-test", seed=47, cases=cases)))


def test_continuity_cli(continuity, capsys):
    path, annotations, case = continuity
    back = dict(case, event="return", shot_index=3, frame_index=0,
                expected_bbox=[0, 0, 0.5, 1],
                detections=[dict(case["detections"][0],
                                 feature=dict(model_version="test-v1", values=[1, 3]))])
    write_cases(annotations, case, back, dict(case, frame_index=7, detections=[]),
                dict(case, frame_index=8, detections=case["detections"] * 2))
    before = path.read_bytes()
    main([str(path), str(annotations)])
    report = json.loads(capsys.readouterr().out)
    assert path.read_bytes() == before
    assert report["seed"] == 47
    assert report["memory_sha256"] == hashlib.sha256(before).hexdigest()
    assert report["annotations_sha256"] == hashlib.sha256(annotations.read_bytes()).hexdigest()
    assert report["summary"]["occlusion"] == {
        "frames": 3, "missing": 1, "duplicate": 1,
        "iou": {"scored": 1, "mean": 0.5}, "cosine": {"scored": 1, "mean": pytest.approx(0)},
    }
    cut = report["summary"]["return"]
    assert cut["frames"] == 1
    assert cut["iou"]["mean"] == 1
    assert cut["cosine"]["mean"] == pytest.approx(1)
    assert [r["reason"] for r in report["frames"]] == [
        "feature", "feature", "missing", "duplicate",
    ]
    assert all(r["source"] == [1, 2] for r in report["frames"])


@pytest.mark.parametrize(("change", "reason"), [
    ({"feature": None}, "missing_feature"),
    ({"view": "side"}, "view_mismatch"),
    ({"feature": dict(model_version="v2", values=[1, 3])}, "model_mismatch"),
    ({"feature": dict(model_version="test-v1", values=[1])}, "dimension_mismatch"),
    ({"feature": dict(model_version="test-v1", values=[0, 0])}, "zero_vector"),
])
def test_unscored_appearance_preserves_position(continuity, change, reason, image):
    path, annotations, case = continuity
    case["detections"][0].update(change)
    write_cases(annotations, case)
    report = evaluate_objects(path, annotations)
    row = report["frames"][0]
    assert row["reason"] == reason and row["reference_image"] == str(image)
    assert row["iou"] == 0.5 and row["cosine"] is None
    assert report["summary"]["occlusion"]["cosine"] == {"scored": 0, "mean": None}
    assert report["summary"]["return"]["frames"] == 0


@pytest.mark.parametrize("change", [
    {"event": "return", "shot_index": 2}, {"frame_index": 4}, {"frame_index": 2},
    {"expected_bbox": [0, 0, 0, 1]}, {"object_id": "unknown"}, {"shot_index": 3},
])
def test_invalid_continuity(continuity, change):
    path, annotations, case = continuity
    write_cases(annotations, dict(case, **change))
    with pytest.raises(ValueError):
        evaluate_objects(path, annotations)


def test_duplicate_continuity_frame(continuity):
    path, annotations, case = continuity
    write_cases(annotations, case, case)
    with pytest.raises(ValueError, match="duplicate object frame"):
        evaluate_objects(path, annotations)


def test_missing_fallback_image(continuity, image):
    path, annotations, case = continuity
    image.unlink()
    case["detections"][0]["feature"] = None
    write_cases(annotations, case)
    row = evaluate_objects(path, annotations)["frames"][0]
    assert row["reason"] == "fallback_unavailable"
    assert "reference_image" not in row and row["cosine"] is None
