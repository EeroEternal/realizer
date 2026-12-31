import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

import h3_lsp_program as program


@pytest.fixture
def run(monkeypatch):
    def unexpected(*args, **kwargs):
        pytest.fail("invalid proposal reached replay")

    monkeypatch.setattr(program, "replay_packed_prompt", unexpected)
    labels = torch.zeros(5, 32, 64, dtype=torch.uint8)
    labels[:, :, :32] = 1
    prompt = torch.ones(1, 2, 16)
    return {
        "regions": {"face": labels},
        "limits": program.Limits(8, max_strength=0.5, max_steps=3, max_delta=0.01),
        "start": 1,
        "stop": 5,
        "video_shape": labels.shape,
        "index": 1,
        "scheduler": SimpleNamespace(timesteps=range(4)),
        "audio_scheduler": None,
        "transformer": None,
        "block_state": SimpleNamespace(prompt_embeds=prompt),
        "edit_prompt_embeds": -prompt,
    }


PLAN = {
    "op": "local_prompt_smooth",
    "region": "face",
    "start": 2,
    "stop": 5,
    "strength": 0.5,
    "predictions": 6,
    "steps": 3,
    "max_delta": 0.01,
}


@pytest.mark.parametrize(
    "change",
    [
        {"op": "eval"},
        {"op": []},
        {"op": "local_prompt"},
        {"region": "../face"},
        {"region": {}},
        {"strength": True},
        {"strength": 0},
        {"strength": 0.51},
        {"strength": float("nan")},
        {"predictions": 5},
        {"predictions": 9},
        {"predictions": 6.0},
        {"start": 0},
        {"start": True},
        {"stop": 6},
        {"start": 5},
        {"start": 3},
        {"steps": False},
        {"steps": 4},
        {"max_delta": 0},
        {"max_delta": 0.02},
        {"max_delta": float("inf")},
        {"include_retake": True},
        {"device": "cuda"},
        {"code": "print(1)"},
    ],
)
def test_reject_before_replay(run, change):
    with pytest.raises(ValueError):
        program.execute_program(json.dumps(PLAN | change), **run)


@pytest.mark.parametrize(
    "source",
    [
        None,
        "null",
        "{}",
        "[]",
        "not JSON",
        "[" * 1010 + "]" * 1010,
        " " * 2049,
        '{"region":"other",' + json.dumps(PLAN)[1:],
    ],
)
def test_reject_malformed_program(run, source):
    with pytest.raises(ValueError):
        program.execute_program(source, **run)


def test_check_visibility_before_replay(run):
    labels = run["regions"]["face"]
    labels[:, :, 32:] = 3
    with pytest.raises(ValueError, match="boundary"):
        program.execute_program(json.dumps(PLAN), **run)
    labels[3, 0, 0] = 2
    with pytest.raises(ValueError, match="editable"):
        program.execute_program(json.dumps(PLAN), **run)


def test_smoothing_requires_host_opt_in(run):
    run["limits"] = program.Limits(6)
    with pytest.raises(ValueError, match="smoothing"):
        program.execute_program(json.dumps(PLAN), **run)


@pytest.mark.parametrize(
    "change",
    [
        {"max_steps": 6},
        {"max_predictions": True},
        {"max_strength": float("nan")},
        {"max_delta": 1.1},
    ],
)
def test_invalid_limits(change):
    with pytest.raises(ValueError):
        program.Limits(**({"max_predictions": 6} | change))
