import json

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from PIL import Image
from safetensors.torch import save_file

from engine.h3_sequence import SequenceGuides

SIZE = {"frames": 120, "width": 32, "height": 32}


def make(tmp_path):
    parts = []
    frames = [Image.new("RGB", (32, 32), color) for color in ("red", "green", "blue")]
    for i in range(2):
        folder = tmp_path / f"segment-{i + 1:03}"
        folder.mkdir()
        parts.append(
            {"start": i * 123, "end": (i + 1) * 123, "manifest": folder.name + "/manifest.json"}
        )
        transport = torch.arange(4).repeat(37, 1)
        transport[1] = torch.tensor([2, -1, 0, 1])
        save_file(
            {
                "guide": torch.full((37, 96), float(i + 1)),
                "weights": torch.ones(37, 1),
                "transport": transport,
            },
            str(folder / "sweep.safetensors"),
            metadata={
                "format_version": "realizer-geometry-1",
                "frames": "124",
                "width": "32",
                "height": "32",
            },
        )
        frames[i].save(folder / "frame001.png")
        frames[i + 1].save(folder / "frame124.png")
    path = tmp_path / "sequence.json"
    path.write_text(json.dumps({"frames": 247, "fps": 24, "segments": parts}))
    return path, frames


def test_sequence_displacement_visibility_and_request_isolation(tmp_path):
    path, (a, b, c) = make(tmp_path)
    seq = SequenceGuides(path)
    prev, _, _ = seq.prepare({"segment": 1, "capture_tail": True}, a, b, **SIZE)
    sample = prev.guide.clone()
    sample[-1] += torch.arange(96)
    assert prev.boundary_step(sample, 0.8) is sample and prev.tail is None
    assert prev.boundary_step(sample, 1) is sample
    key = seq.store(1, prev, c)
    settings = {"segment": 2, "continuation": key, "carry_strength": 0.5, "boundary_mix": 1}
    cur, image, n = seq.prepare(settings, b, c, **SIZE)
    assert n == 2 and image.tobytes() == c.tobytes()
    assert cur.boundary_step(sample, 0.9) is sample
    result = cur.boundary_step(sample, 1)
    torch.testing.assert_close(result[0], sample[0] + torch.arange(96) * 0.5)
    torch.testing.assert_close(result[1, 0::4], sample[1, 0::4] + torch.arange(2, 96, 4) * 0.375)
    assert torch.equal(result[1, 1::4], sample[1, 1::4])
    assert torch.equal(result[4:], sample[4:])
    fresh, ref, _ = seq.prepare({"segment": 2}, b, c, **SIZE)
    assert fresh.boundary_step(sample, 1) is sample and ref is b
    assert fresh.guide.eq(2).all()
    for _ in range(4):
        seq.store(1, prev, b)
    with pytest.raises(ValueError, match="expired"):
        seq.prepare(settings, b, c, **SIZE)


def test_sequence_rejects_unrelated_or_incomplete_handoffs(tmp_path):
    path, (a, b, c) = make(tmp_path)
    seq = SequenceGuides(path)
    prev, _, _ = seq.prepare({"segment": 1, "capture_tail": True}, a, b, **SIZE)
    with pytest.raises(RuntimeError, match="captured"):
        seq.store(1, prev, c)
    for params in [
        {},
        {"segment": True},
        {"segment": 0},
        {"segment": 1, "carry_strength": 1},
        {"segment": 1, "boundary_mix": float("nan")},
        {"segment": 1, "capture_tail": 1},
    ]:
        with pytest.raises(ValueError):
            seq.prepare(params, a, b, **SIZE)
    with pytest.raises(ValueError, match="following"):
        seq.prepare({"segment": 2, "capture_tail": True}, b, c, **SIZE)
    with pytest.raises(ValueError, match="anchors"):
        seq.prepare({"segment": 2}, a, c, **SIZE)
    a.save(tmp_path / "segment-002/frame001.png")
    with pytest.raises(ValueError, match="boundaries"):
        SequenceGuides(path)


def test_sequence_bridges_are_opt_in_and_isolated_from_handoffs(tmp_path):
    path, (a, _b, c) = make(tmp_path)
    info = json.loads(path.read_text())
    info["bridges"] = [{"start": 62, "end": 185, "manifest": "bridge-001/manifest.json"}]
    path.write_text(json.dumps(info))
    folder = tmp_path / "bridge-001"
    folder.mkdir()
    (folder / "sweep.safetensors").hardlink_to(tmp_path / "segment-002/sweep.safetensors")
    with pytest.raises(ValueError, match="bridge index"):
        SequenceGuides(path).prepare({"bridge": 1}, a, c, **SIZE)
    seq = SequenceGuides(path, bridges=True)
    guide, image, segment = seq.prepare({"bridge": 1, "strength": 0.95}, a, c, **SIZE)
    assert guide.guide.eq(2).all() and image is a and segment is None and not guide.capture_tail
    for settings in (
        {"bridge": True},
        {"bridge": 2},
        {"bridge": 1, "capture_tail": True},
        {"bridge": 1, "segment": 1},
    ):
        with pytest.raises(ValueError):
            seq.prepare(settings, a, c, **SIZE)
    with pytest.raises(ValueError, match="anchors"):
        seq.prepare({"bridge": 1}, a, None, **SIZE)
    info["bridges"][0]["start"] += 1
    path.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="bridge layout"):
        SequenceGuides(path, bridges=True)
