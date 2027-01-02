"""Placement and state transfer checks without GPU hardware."""

import sys
from contextlib import nullcontext
from types import SimpleNamespace

import pytest

from engine.magi2_four_gpu import FourGpuSession, layer_device


def test_balanced_expert_shards():
    assert [layer_device(i) for i in range(2, 38)] == [i // 9 for i in range(36)]
    for i in (-1, 40):
        with pytest.raises(ValueError):
            layer_device(i)


def test_forward_crosses_boundaries_and_returns_to_adapter(monkeypatch):
    class Tensor:
        def __init__(self, device, value=0):
            self.device = device
            self.value = value

        def to(self, device):
            return self if self.device == device else Tensor(device, self.value)

        def copy_(self, other):
            self.value = other.value

    class Bank:
        frozen = False

        def __init__(self, ram, vram, device):
            self.device = device

        def used_gib(self):
            return 0, 0

    calls = []

    class Base:
        files = tuple(range(41))
        cfg = interrupt = None
        options = SimpleNamespace(prefetch=False)

        def on_layer(self):
            calls.append("layer")

        def close(self):
            calls.append("closed")

    def run(path, i, state, rope, ctx, cfg, options, interrupt, bank):
        assert path == i + 1
        assert (
            state.device
            == bank.device
            == rope.device
            == ctx.perm.device
            == ctx.inv_perm.device
        )
        assert state.device.index == layer_device(i)
        assert bank.frozen == (state.value >= 40)
        state.value += 1

    stream = SimpleNamespace(StreamingTransformer=Base, HostCache=Bank, run_layer=run)
    stream.ShardWarmer = lambda enabled, workers: nullcontext(
        SimpleNamespace(enabled=False, finish_layer=lambda path: None)
    )
    cuda = SimpleNamespace(device_count=lambda: 4, device=nullcontext)
    torch = SimpleNamespace(cuda=cuda, device=lambda kind, i: SimpleNamespace(index=i))
    monkeypatch.setitem(sys.modules, "torch", torch)
    monkeypatch.setitem(sys.modules, "backend", SimpleNamespace(stream=stream))
    origin = torch.device("cuda", 0)
    hidden = Tensor(origin)
    ctx = SimpleNamespace(perm=Tensor(origin), inv_perm=Tensor(origin))
    with FourGpuSession().open() as model:
        for _ in range(2):
            model._run_layers(hidden, Tensor(origin), ctx)
    assert hidden.value == 80
    assert ctx.perm.device == ctx.inv_perm.device == hidden.device == origin
    assert calls == ["layer"] * 80 + ["closed"]
