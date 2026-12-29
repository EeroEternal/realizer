"""Small functional checks for H3 adapters, without the 30B weights."""

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file
from torch import nn

from engine.h3_layers import (
    Branches,
    add_camera,
    face_weights,
    load_camera,
    make_camera,
    validate_lora,
)


def toy():
    m = nn.Module()
    m.proj_out = nn.Linear(8, 4)
    m.transformer_blocks = nn.ModuleList([nn.Identity(), nn.Identity()])
    for block in m.transformer_blocks:
        block.ff = nn.Module()
        first = nn.Module()
        first.proj = nn.Linear(8, 16)
        block.ff.net = nn.ModuleList([first, nn.Identity(), nn.Linear(16, 8)])
        block.attn = nn.Module()
        for s in ("q", "k", "v"):
            setattr(block.attn, "to_" + s, nn.Linear(8, 8, bias=False))
        block.attn.to_out = nn.ModuleList([nn.Linear(8, 8, bias=False)])
    return m.requires_grad_(False)


def test_low_rank_export_and_detach(tmp_path):
    m = toy()
    branches = Branches(m, [0, 1], 8, "actor")
    x = torch.randn(1, 4, 8)
    layer = m.transformer_blocks[1].attn.to_v
    original = layer(x)
    branches.attach(m)
    torch.testing.assert_close(layer(x), original)
    y = layer(x)
    y.square().sum().backward()
    assert all(p.grad is None for p in m.parameters())
    assert any(
        p.grad is not None and p.grad.abs().sum() > 0 for p in branches.parameters()
    )
    with torch.no_grad():
        for b in branches.branches.values():
            b.b.weight.fill_(0.03)
    state = branches.export()
    prefix = "transformer_blocks.1.attn.to_v.lora_"
    delta = state[prefix + "B.default.weight"] @ state[prefix + "A.default.weight"]
    torch.testing.assert_close(layer(x), x @ (layer.weight + delta).T)
    branches.detach()
    torch.testing.assert_close(layer(x), original)
    path = tmp_path / "lora.safetensors"
    meta = {
        "kind": "actor",
        "format_version": "realizer-layers-1",
        "partition": "transformer",
        "alpha": "8",
        "layers": "0,1",
    }
    save_file(state, str(path), metadata=meta)
    assert validate_lora(str(path), m) == ("actor", 8)
    state.popitem()
    save_file(state, str(path), metadata=meta)
    with pytest.raises(ValueError):
        validate_lora(str(path), m)


def test_camera_shards_match_unsharded():
    head = make_camera(8, 4)
    x = torch.randn(1, 24, 8)
    rows = torch.arange(11, 22)
    rays = torch.randn(11, 6)
    full = add_camera(x, rows, rays, head)
    parts = [add_camera(x[:, i : i + 8], rows, rays, head, i) for i in range(0, 24, 8)]
    torch.testing.assert_close(torch.cat(parts, dim=1), full)
    torch.testing.assert_close(x[:, :11], full[:, :11])
    torch.testing.assert_close(x[:, 22:], full[:, 22:])
    assert not torch.equal(x[:, 11:22], full[:, 11:22])


@pytest.mark.parametrize("relative", [True, False])
def test_camera_training_and_inference_agree(tmp_path, relative):
    m = toy()
    b = Branches(m, [0, 1], 8, "camera")
    x = torch.randn(1, 12, 8)
    b.camera = (torch.arange(5, 12), torch.randn(7, 6))
    b.attach(m)
    torch.testing.assert_close(m.transformer_blocks[0](x), x)
    with torch.no_grad():
        b.branches["0"][-1].weight.fill_(0.025)
    y = m.transformer_blocks[0](x)
    b.detach()
    path = tmp_path / "camera.safetensors"
    save_file(
        b.export(),
        str(path),
        metadata={
            "kind": "camera",
            "format_version": "realizer-camera-relative-1"
            if relative
            else "realizer-layers-1",
            "partition": "transformer",
            "alpha": "8",
            "layers": "0,1",
        },
    )
    heads = load_camera(str(path), m)
    assert heads.relative_rays is relative
    torch.testing.assert_close(y, add_camera(x, *b.camera, heads["0"]))
    torch.testing.assert_close(m.transformer_blocks[0](x), x)


def test_cinema_ff_roundtrip(tmp_path):
    m = toy()
    b = Branches(m, [0, 1], 16, "cinema", ff=True)
    meta = {
        "kind": "cinema",
        "format_version": "realizer-layers-1",
        "partition": "transformer",
        "alpha": "16",
        "layers": "0,1",
    }
    path = str(tmp_path / "cinema.safetensors")
    save_file(b.export(), path, metadata=meta)
    assert validate_lora(path, m) == ("cinema", 12)
    with pytest.raises(ValueError):
        load_camera(path, m)
    with pytest.raises(ValueError):
        Branches(m, [1, 1], 16, "actor")


def test_face_weights_follow_coordinates_across_frames():
    positions = torch.cartesian_prod(
        torch.arange(2), torch.arange(3), torch.arange(4)
    ).flip(0)
    weights = face_weights(positions, [0, 0, 0.5, 0.35], 6)
    assert weights.mean().item() == pytest.approx(1)
    expected = (positions[:, 1] == 0) & (positions[:, 2] < 2)
    assert torch.equal(weights > 1, expected)
    assert (weights.max() / weights.min()).item() == pytest.approx(6)
    for box in ([0, 0, 1, 1], [0, 0, 0.001, 0.001], [0, 0, 1, 2]):
        with pytest.raises(ValueError):
            face_weights(positions, box, 6)


def test_relative_rays_no_static_injection_and_direction():
    from engine.h3_camera import token_rays

    positions = torch.cartesian_prod(torch.arange(3), torch.arange(2), torch.arange(4))

    def track(distance):
        return {
            "lens_mm": 32,
            "poses": [[1, 0, -5, 0, 0, 0, 0], [3, distance, -5, 0, distance, 0, 0]],
        }

    locked = token_rays(track(0), positions, relative=True)
    assert locked.count_nonzero() == 0
    right = token_rays(track(1), positions, relative=True)
    assert not right[:8].any() and right[-8:].any()
    torch.testing.assert_close(right, -token_rays(track(-1), positions, relative=True))
    with pytest.raises(ValueError, match="time-major"):
        token_rays(track(1), positions.flip(0), relative=True)
