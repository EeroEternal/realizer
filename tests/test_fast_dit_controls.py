import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")

ENGINE_DIR = str(Path(__file__).resolve().parents[1] / "engine")
if ENGINE_DIR not in sys.path:
    sys.path.insert(0, ENGINE_DIR)

from fast_dit import DiffusionControlState, align_text_embed, parse_prompt_schedule  # noqa: E402


def test_parse_prompt_schedule_clamps_and_sorts():
    segs = parse_prompt_schedule(
        [
            {"start": 0.4, "end": 1.2, "prompt": "fine raindrop texture", "weight": 1.2},
            {"start": -0.2, "end": 0.4, "prompt": "wide framing composition"},
            {"start": 0.1, "end": 0.2, "prompt": "   "},
        ]
    )
    assert len(segs) == 2
    assert segs[0].start == 0.0 and segs[0].end == 0.4
    assert segs[1].start == 0.4 and segs[1].end == 1.0 and segs[1].weight == 1.2


def test_align_text_embed_pads_and_truncates():
    base = torch.ones((1, 4, 8), dtype=torch.float32)
    padded = align_text_embed(base, target_len=6, dtype=torch.float32, device=torch.device("cpu"))
    assert padded.shape == (1, 6, 8)
    assert float(padded[:, 4:, :].abs().sum()) == 0.0

    truncated = align_text_embed(base, target_len=2, dtype=torch.float32, device=torch.device("cpu"))
    assert truncated.shape == (1, 2, 8)


def test_diffusion_control_state_steps_and_blends():
    segs = parse_prompt_schedule(
        [
            {"start": 0.0, "end": 0.5, "prompt": "structure", "weight": 1.0},
            {"start": 0.5, "end": 1.0, "prompt": "detail", "weight": 1.0},
        ]
    )
    segs[0].embed = torch.full((1, 4, 8), 2.0)
    segs[1].embed = torch.full((1, 4, 8), 6.0)

    ctrl = DiffusionControlState()
    ctrl.reset(total_steps=3, text_embed_scale=1.25, schedule=segs)
    base = torch.zeros((1, 4, 8))

    # Step 0 -> progress 0.0 -> only seg 0 (value 2.0)
    h0, s0 = ctrl.resolve_encoder_hidden_states(base)
    assert s0 == 1.25 and torch.allclose(h0, torch.full((1, 4, 8), 2.0))

    # Step 1 -> progress 0.5 -> overlap of seg 0 (2.0) and seg 1 (6.0) -> weighted average 4.0
    h1, s1 = ctrl.resolve_encoder_hidden_states(base)
    assert s1 == 1.25 and torch.allclose(h1, torch.full((1, 4, 8), 4.0))

    # Step 2 -> progress 1.0 -> only seg 1 (value 6.0)
    h2, s2 = ctrl.resolve_encoder_hidden_states(base)
    assert s2 == 1.25 and torch.allclose(h2, torch.full((1, 4, 8), 6.0))
