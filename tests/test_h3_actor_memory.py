"""Exercise the trainable branch and the production packed-token path without H3 weights."""

from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file
from torch import nn

from engine.h3_layers import (
    ActorMemory,
    Branches,
    ReferenceMemory,
    actor_mask,
    actor_spec,
    adaptive_actor_gain,
    add_actor,
    load_actor,
    local_actor,
)


def test_moving_mask_and_shards():
    pos = torch.cartesian_prod(torch.arange(3), torch.arange(2), torch.arange(4))
    region = {"box": [0, 0, 0.5, 1], "end_box": [0.5, 0, 1, 1]}
    mask = actor_mask(pos, region)
    assert mask.view(3, 2, 4)[:, 0].tolist() == [
        [1, 1, 0, 0],
        [0, 1, 1, 0],
        [0, 0, 1, 1],
    ]
    assert not actor_mask(pos, dict(region, strength=0)).any()
    rows = torch.arange(5, 29)
    head = ActorMemory(16, 8)
    x = torch.randn(2, 32, 16, dtype=torch.bfloat16)
    nn.init.normal_(head.out.weight)
    full = add_actor(x, local_actor(rows, mask, 0, 32), head)
    shards = [
        add_actor(x[:, i : i + 4], local_actor(rows, mask, i, 4), head)
        for i in range(0, 32, 4)
    ]
    torch.testing.assert_close(torch.cat(shards, dim=1), full)
    assert torch.equal((full != x).any(dim=(0, 2)).nonzero().flatten(), rows[mask > 0])


@pytest.mark.parametrize(
    "bad",
    [
        None,
        {},
        {"box": [0, 0, 0, 1]},
        {"box": [0, 0, 1, 1], "strength": float("nan")},
        {"box": [0, 0, 1, 1], "end_box": False},
        {"box": [0, 0, 1, 1], "adaptive": 1},
        {"box": [0, False, 1, 1]},
    ],
)
def test_region_validation(bad):
    with pytest.raises(ValueError):
        actor_spec(bad)


class Block(nn.Module):
    def forward(self, hidden_states, *args):
        return hidden_states

    def get_adaln(self, *args):
        return ()


@pytest.mark.parametrize("references", [0, 4, 8])
def test_hook_gradient_export_and_fast_forward(tmp_path, monkeypatch, references):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "engine"))
    from fast_dit import FastH3Transformer
    from h3_layers import load_actor as runtime_load_actor

    model = nn.Module()
    model.transformer_blocks = nn.ModuleList([Block()])
    model.proj_out = nn.Linear(16, 16, bias=False)
    nn.init.eye_(model.proj_out.weight)
    model.requires_grad_(False)
    gated = references == 8
    branch = Branches(
        model, [0], 8, "actor_memory", references=references, learned_gate=gated
    )
    if gated:
        branch.actor_time = torch.tensor(0.0)
    if references:
        branch.branches["0"].references.normal_()
    branch.actor = (torch.tensor([4]), torch.tensor([0.75]))
    branch.attach(model)
    x = torch.randn(1, 6, 16)
    block = model.transformer_blocks[0]
    assert torch.equal(block(x), x)
    optimizer = torch.optim.AdamW(branch.parameters(), lr=0.01)
    for _ in range(2):
        optimizer.zero_grad()
        block(hidden_states=x).square().sum().backward()
        optimizer.step()
    assert all(
        p.grad is not None and p.grad.abs().sum() > 0 for p in branch.parameters()
    )
    expected = block(x)
    branch.detach()
    assert torch.equal(block(x), x)
    assert not torch.equal(expected, x)
    path = tmp_path / "memory.safetensors"
    meta = {
        "format_version": "realizer-actor-memory-1",
        "kind": "actor_memory",
        "partition": "transformer",
        "alpha": "8",
        "layers": "0",
    }
    if references:
        meta.update(
            format_version="realizer-actor-memory-3"
            if gated
            else "realizer-actor-memory-2",
            references=str(references),
        )
    save_file(branch.export(), str(path), metadata=meta)
    model.actor_layers = runtime_load_actor(str(path), model)
    model.sp_size = 1
    model.sp_rank = 0
    model.proj_in = model.audio_proj_in = model.context_embedder = (
        model.audio_proj_out
    ) = model.proj_out
    model.token_refiner = model.time_proj = nn.Identity()
    model.time_embedder = nn.Identity()
    model.time_embedder.linear_1 = nn.Linear(1, 1)
    model.rope = lambda pos: (pos, pos)
    model.norm_out = lambda h, *args: h
    video = torch.tensor([1, 3, 4, 5])
    args = {
        "hidden_states": x[:, video],
        "audio_hidden_states": x[:, 2:3],
        "encoder_hidden_states": x[:, :1],
        "timestep": torch.zeros(1),
        "timestep_indices": torch.zeros(6, dtype=torch.long),
        "token_tags": torch.zeros(6, dtype=torch.long),
        "position_ids": torch.zeros(6, 3),
        "video_indices": video,
        "audio_indices": torch.tensor([2]),
        "text_indices": torch.tensor([0]),
        "return_dict": False,
    }
    base, _ = FastH3Transformer.forward(model, **args)
    assert torch.equal(base, x[:, video])
    result, audio = FastH3Transformer.forward(
        model, attention_kwargs={"actor_weights": torch.tensor([0, 0.75, 0])}, **args
    )
    torch.testing.assert_close(result, expected[:, video])
    assert torch.equal(audio, x[:, 2:3])
    args.update(
        timestep=torch.tensor([0.5, 0.999]),
        timestep_indices=torch.tensor([0, 1, 1, 0, 0, 0]),
    )
    opts = {"actor_weights": torch.tensor([0, 0.75, 0]), "actor_adaptive": True}
    if references:
        result, audio = FastH3Transformer.forward(model, attention_kwargs=opts, **args)
        expected = add_actor(
            x, branch.actor, branch.branches["0"], timestep=torch.tensor(0.5)
        )
        torch.testing.assert_close(result, expected[:, video])
        assert torch.equal(audio, x[:, 2:3])
    else:
        with pytest.raises(ValueError, match="reference memory"):
            FastH3Transformer.forward(model, attention_kwargs=opts, **args)
    save_file(
        branch.export(), str(path), metadata=dict(meta, partition="transformer_ref")
    )
    with pytest.raises(ValueError):
        load_actor(str(path), model)


def test_trainer_exports_only_on_validation_gain(monkeypatch, tmp_path):
    from types import SimpleNamespace

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "engine"))
    import train_h3_layers as trainer

    class ToyDiT(nn.Module):
        device = torch.device("cpu")
        dtype = torch.float32
        is_gradient_checkpointing = False

        def __init__(self):
            super().__init__()
            self.proj_out = nn.Linear(8, 8)
            self.transformer_blocks = nn.ModuleList([Block()])

        def enable_gradient_checkpointing(self):
            self.is_gradient_checkpointing = True

        def disable_gradient_checkpointing(self):
            self.is_gradient_checkpointing = False

        def forward(self, hidden_states, **kwargs):
            h = self.transformer_blocks[0](hidden_states)
            return (h - hidden_states,)

    def prepare(*args):
        pos = torch.cartesian_prod(torch.arange(2), torch.arange(4), torch.arange(4))
        empty = torch.empty(0, dtype=torch.long)
        return (
            torch.ones(32, 8),
            torch.zeros(1, 1, 8),
            pos,
            torch.zeros(32, dtype=torch.long),
            torch.arange(32),
            empty,
            empty,
        )

    monkeypatch.setattr(trainer, "prepare", prepare)
    model = ToyDiT()
    rows = [
        {
            "video": f"{i}.mp4",
            "face_box": [0, 0, 0.5, 1],
            "end_face_box": [0.5, 0, 1, 1],
        }
        for i in range(2)
    ]
    path = tmp_path / "actor.safetensors"

    def train(lr):
        return trainer.train(
            SimpleNamespace(audio_latent_channels=8),
            None,
            None,
            model,
            rows,
            path,
            "actor_memory",
            rank=8,
            layers=[0],
            steps=5,
            lr=lr,
            face_weight=5,
            feature_weight=0.05,
        )

    assert not train(0)["exported"] and not path.exists()
    result = train(0.01)
    assert result["exported"] and result["best"] < result["baseline"]
    assert "0" in load_actor(str(path), model)
    assert not model.is_gradient_checkpointing
    assert not model.transformer_blocks[0]._forward_pre_hooks


def test_reference_memory_roundtrip_and_shards(tmp_path):
    torch.manual_seed(3101)
    model = nn.Module()
    model.proj_out = nn.Linear(16, 8)
    model.transformer_blocks = nn.ModuleList([Block()])
    branches = Branches(model, [0], 8, "actor_memory", references=4)
    head = branches.branches["0"]
    head.references.normal_()
    x = torch.randn(1, 8, 16)
    rows = torch.tensor([1, 3, 5, 7])
    weights = torch.tensor([0.5, 0.0, 0.25, 1.0])
    sel = local_actor(rows, weights, 0, 8)
    assert torch.equal(add_actor(x, sel, head), x)
    nn.init.normal_(head.out.weight)
    updated = add_actor(x, sel, head)
    updated.square().sum().backward()
    assert not head.references.requires_grad
    assert all(p.grad is not None and p.grad.norm() > 0 for p in head.parameters())
    path = tmp_path / "memory.safetensors"
    meta = {
        "kind": "actor_memory",
        "partition": "transformer",
        "alpha": "8",
        "layers": "0",
        "format_version": "realizer-actor-memory-2",
        "references": "4",
    }
    save_file(branches.export(), path, metadata=meta)
    saved = load_actor(path, model)["0"]
    out = torch.cat(
        [
            add_actor(x[:, i : i + 4], local_actor(rows, weights, i, 4), saved)
            for i in [0, 4]
        ],
        dim=1,
    )
    torch.testing.assert_close(out, updated)
    assert torch.equal(out[:, [0, 2, 3, 4, 6]], x[:, [0, 2, 3, 4, 6]])
    head.references.zero_()
    assert not torch.equal(add_actor(x, sel, head), updated)
    head.references[0, 0] = float("nan")
    save_file(branches.export(), path, metadata=meta)
    with pytest.raises(ValueError, match="nonfinite"):
        load_actor(path, model)


def test_face_bank_train_only_and_quadrants(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "engine"))
    from train_h3_reference import face_patches, reference_indices

    rows = [
        {"split": "test", "emotion": "HAP"},
        {"split": "train", "emotion": "HAP"},
        {"split": "train", "emotion": "NEU"},
        {"split": "validation", "emotion": "ANG"},
        {"split": "train", "emotion": "HAP"},
    ]
    assert reference_indices(rows) == [1, 2]
    with pytest.raises(ValueError):
        reference_indices(rows[:2])
    tokens = torch.arange(8).reshape(8, 1)
    result = face_patches(tokens, torch.ones(8), (2, 2, 2))
    torch.testing.assert_close(result[:, 0], torch.tensor([2.0, 3.0, 4.0, 5.0]))
    with pytest.raises(ValueError):
        face_patches(tokens, torch.zeros(8), (2, 2, 2))


def test_reference_latents_tied_to_input_and_offset(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "engine"))
    import train_h3_reference as ref

    clip = tmp_path / "source.mkv"
    clip.write_bytes(b"test")
    row = {
        "video": str(clip),
        "prompt": "smile",
        "offset": 0,
        "emotion": "NEU",
        "split": "train",
    }
    assert ref.reference_indices([row], single=True) == [0]
    monkeypatch.setattr(ref, "load_models", lambda _: ())
    monkeypatch.setattr(ref, "prepare", lambda row: [torch.ones(1) for _ in range(7)])
    cache = tmp_path / "features"
    ref.extract([row], tmp_path, cache)
    ref.extract([row], tmp_path, cache)
    with pytest.raises(ValueError, match="stale"):
        ref.extract([{**row, "offset": 1}], tmp_path, cache)
    clip.write_bytes(b"replacement")
    with pytest.raises(ValueError, match="stale"):
        ref.extract([row], tmp_path, cache)


def test_adaptive_gate_and_cap():
    head = ReferenceMemory(2, 2, 2)
    head.references[:, 0] = 1
    x = torch.tensor([[[-1.0, 0.0], [0.5, 3**0.5 / 2], [1.0, 0.0], [0.5, 3**0.5 / 2]]])
    peak = torch.tensor(0.5)
    for time, level in [
        (peak, 1.0),
        (torch.tensor(0.0), 0.25),
        (torch.tensor(1.0), 0.25),
    ]:
        gate = adaptive_actor_gain(x, head.references, time)
        torch.testing.assert_close(
            gate.flatten(), torch.tensor([0.0, level, 0.0, level])
        )
    nn.init.eye_(head.value.weight)
    nn.init.eye_(head.out.weight)
    rows = torch.arange(3)
    weights = torch.ones(3)
    full = add_actor(x, (rows, weights), head, timestep=peak)
    torch.testing.assert_close(
        (full - x).norm(dim=-1), torch.tensor([[0.0, 0.05, 0.0, 0.0]])
    )
    shards = [
        add_actor(
            x[:, i : i + 2], local_actor(rows, weights, i, 2), head, timestep=peak
        )
        for i in (0, 2)
    ]
    torch.testing.assert_close(torch.cat(shards, dim=1), full)


def test_temporal_error_preserves_target_motion(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "engine"))
    from train_h3_reference import temporal_error

    mask = torch.tensor([1, 0, 1, 0, 1, 0])
    err = torch.ones(6, 2)
    err[3] = 9
    assert temporal_error(err, mask, (3, 1, 2)) == 0
    err[2] = 3
    assert temporal_error(err, mask, (3, 1, 2)) == 4


def test_memory_follows_returning_face_in_packed_order():
    pos = torch.cartesian_prod(torch.arange(5), torch.arange(2), torch.arange(4))
    left, right = [0, 0, 0.5, 1], [0.5, 0, 1, 1]
    region = {"track_boxes": [left, right, left], "strength": 0.5, "adaptive": True}
    mask = actor_mask(pos, region)
    assert mask.view(5, 2, 4)[:, 0].tolist() == [
        [0.5, 0.5, 0, 0],
        [0, 0.5, 0.5, 0],
        [0, 0, 0.5, 0.5],
        [0, 0.5, 0.5, 0],
        [0.5, 0.5, 0, 0],
    ]
    order = torch.randperm(len(pos))
    torch.testing.assert_close(actor_mask(pos[order], region), mask[order])
    torch.testing.assert_close(
        actor_mask(pos, {"track_boxes": [left, right]}),
        actor_mask(pos, {"box": left, "end_box": right}),
    )


@pytest.mark.parametrize(
    "boxes",
    [
        None,
        [],
        [[0, 0, 1, 1]],
        [[0, 0, 1, 1]] * 513,
        [[0, 0, 1, 1], [0, 0, float("inf"), 1]],
        [[0, 0, 1, 1], [0, 0, 1e-7, 1]],
    ],
)
def test_invalid_memory_track(boxes):
    with pytest.raises(ValueError):
        actor_spec({"track_boxes": boxes})


def test_endpoint_and_track_conflict_and_replay(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "engine"))
    from eval_actor_track import evaluate

    left, mid, right = [0, 0, 0.5, 1], [0.25, 0, 0.75, 1], [0.5, 0, 1, 1]
    with pytest.raises(ValueError):
        actor_spec({"track_boxes": [left, right], "box": left})
    result = evaluate([left, mid, right, mid, left], stride=2, height=2, width=4)
    assert result["held_frames"] == 2
    assert result["tracked"] == {"outside_fraction": 0, "coverage": 1}
    assert result["endpoints"]["outside_fraction"] == pytest.approx(0.5)
