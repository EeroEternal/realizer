import json
import shutil
from contextlib import nullcontext

import pytest

pytest.importorskip("cv2")
np = pytest.importorskip("numpy")

from realizer import film_lsp_person as person
from realizer.film_lsp_media import encode_video


def samples():
    return {
        arm: [dict(vector=np.array([1., 0.]), blink=b, jaw=b, brow=0., smile=0.)
              for b in (0., 0., .7, .5, .2, .8, .1)]
        for arm in person.ARMS
    }


def test_common_anchor_and_motion():
    rows = samples()
    for row in rows["identity"]:
        row["vector"] = np.array([0., 1.])
    for row in rows["both"]:
        row["blink"] = row["jaw"] = 0.
    result = person._paired(rows, 1, 7, 0)
    assert result["status"] == "measured"
    metrics = result["metrics"]
    assert metrics["identity"]["identity_median"] == 0
    assert metrics["off"]["identity_median"] == 1
    assert metrics["off"]["blink_spans"] == [[2, 4], [5, 6]]
    assert metrics["both"]["blink_spans"] == []
    assert metrics["off"]["mean_absolute_step"]["jaw"] == pytest.approx(.5)
    assert metrics["both"]["mean_absolute_step"]["jaw"] == 0


def test_gaps_break_blinks_and_motion_for_all_arms():
    rows = samples()
    rows["mouth"][3] = None
    result = person._paired(rows, 1, 7, 0)
    assert result["status"] == "inconclusive"
    assert result["missing_frames"]["mouth"] == [3]
    assert result["common_frames"] == [1, 2, 4, 5, 6]
    assert result["adjacent_pairs"] == 3
    assert result["metrics"]["off"]["blink_spans"] == [[5, 6]]
    assert result["metrics"]["off"]["mean_absolute_step"]["jaw"] == pytest.approx(2 / 3)
    rows["off"][0] = None
    result = person._paired(rows, 2, 5, 0)
    assert not result["reference_detected"]
    for metric in result["metrics"].values():
        assert metric["identity_median"] is metric["worst_frame"] is None
        assert metric["blink_spans"] is metric["mean_absolute_step"]["jaw"] is None


def plan():
    return dict(model_revision="fixture", generation_input="zeros", prompt="test",
                scheduler="none", precision="uint8", steps=1, layer=0, identity=.4,
                mouth=.5, frames=5, width=64, height=32, fps=24, start=1, stop=5,
                runs=[dict(seed=1947, reference_frame=0, checkpoint_sha256="a"*64,
                           regions_sha256="b"*64)])


@pytest.mark.parametrize("changes", [
    {"start": 5}, {"stop": 6}, {"frames": 6}, {"identity": 0}, {"mouth": 1.1},
    {"runs": plan()["runs"] * 2}, {"runs": [dict(plan()["runs"][0], reference_frame=5)]},
])
def test_invalid_plan(changes):
    with pytest.raises(ValueError):
        person.Plan.model_validate(plan() | changes)


@pytest.mark.skipif(not all(map(shutil.which, ("ffmpeg", "ffprobe"))), reason="needs FFmpeg")
def test_compare_and_bind_reviews(tmp_path, monkeypatch):
    folder = tmp_path / "1947"
    folder.mkdir()
    for arm in person.ARMS:
        with encode_video(None, folder / f"{arm}.mkv", "24", 64, 32) as stream:
            stream.write(bytes(5 * 32 * 64 * 3))
    for asset in ("face.task", "sface.onnx"):
        (tmp_path / asset).touch()
    monkeypatch.setattr(person, "models", lambda: tmp_path)
    monkeypatch.setattr(person, "version", lambda name: "fixture")
    monkeypatch.setattr(person, "detector", lambda **kwargs: nullcontext())
    monkeypatch.setattr(person, "sface_encoder", lambda: None)
    monkeypatch.setattr(person, "_samples", lambda path, *_: samples()[path.stem][:5])
    path = tmp_path / "plan.json"
    data = plan()
    review = dict(reviewer="A", playback_rate=1, sha256=person._sha256(folder / "off.mkv"),
                  abnormal_blink=[], unnatural_expression=[], lip_mismatch=None,
                  frozen_face=[dict(start=1, stop=4, evidence="僵硬"),
                               dict(start=3, stop=5, evidence="持续")])
    data["runs"][0]["off"] = review
    path.write_text(json.dumps(data))
    result = person.compare(path)["runs"][0]
    assert result["clips"]["off"]["affected_frames"] == dict(
        frozen_face=4, abnormal_blink=0, lip_mismatch=None, unnatural_expression=0)
    assert result["clips"]["both"]["affected_frames"] is None
    assert result["metrics"]["mouth"]["blink_spans"] == [[2, 4]]
    review["sha256"] = "0" * 64
    path.write_text(json.dumps(data))
    with pytest.raises(ValueError, match="SHA-256"):
        person.compare(path)
    path.write_text(json.dumps(plan()))
    (folder / "identity.mkv").unlink()
    (folder / "identity.mkv").hardlink_to(folder / "off.mkv")
    with pytest.raises(ValueError, match="reused"):
        person.compare(path)


def test_two_frames_cannot_establish_complete_blink():
    result = person._paired(samples(), 1, 3, 0)
    assert result["status"] == "inconclusive"
    assert result["metrics"]["off"]["blink_spans"] is None
    assert result["metrics"]["off"]["mean_absolute_step"]["jaw"] == .7
