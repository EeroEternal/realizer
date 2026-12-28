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
    actor_mask,
    actor_spec,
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


def test_hook_gradient_export_and_fast_forward(tmp_path, monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "engine"))
    from fast_dit import FastH3Transformer

    model = nn.Module()
    model.transformer_blocks = nn.ModuleList([Block()])
    model.proj_out = nn.Linear(16, 16, bias=False)
    nn.init.eye_(model.proj_out.weight)
    model.requires_grad_(False)
    branch = Branches(model, [0], 8, "actor_memory")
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
    save_file(branch.export(), str(path), metadata=meta)
    model.actor_layers = load_actor(str(path), model)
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
