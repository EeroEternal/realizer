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
    ctrl.reset(total_steps=3, text_embed_scale=1.25, schedule=segs, blend_mode="replace")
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

    summary = ctrl.trace_summary()
    assert summary["transformer_calls"] == 3
    assert summary["overlap_count"] == 1
    assert summary["fallback_count"] == 0


def test_diffusion_control_state_fallback_and_progressive_blend():
    segs = parse_prompt_schedule(
        [
            {"start": 0.5, "end": 1.0, "prompt": "late texture", "weight": 1.0},
        ]
    )
    segs[0].embed = torch.full((1, 6, 8), 4.0)  # intentionally longer than base_len=4

    ctrl = DiffusionControlState()
    ctrl.reset(
        total_steps=3,
        text_embed_scale=1.0,
        schedule=segs,
        requested_steps=2,
        blend_mode="blend",
        base_weight=1.0,
    )
    base = torch.full((1, 4, 8), 2.0)

    # Step 0 (progress 0.0): outside window -> fallback to base with no_active_segment
    h0, _ = ctrl.resolve_encoder_hidden_states(base)
    assert torch.allclose(h0, base)

    # Step 1 (progress 0.5): blends base (2.0 * 1.0) + truncated seg0 (4.0 * 1.0) = 3.0
    h1, _ = ctrl.resolve_encoder_hidden_states(base)
    assert torch.allclose(h1, torch.full((1, 4, 8), 3.0))

    summary = ctrl.trace_summary()
    assert summary["requested_steps"] == 2 and summary["effective_steps"] == 3
    assert summary["fallback_count"] == 1
    assert summary["steps"][0]["fallback_reason"] == "no_active_segment"
    assert summary["steps"][1]["alignments"][0] == {"segment": 0, "src_len": 6, "target_len": 4}


def test_diffusion_control_state_progressive_blend_curves():
    segs = parse_prompt_schedule([{"start": 0.0, "end": 1.0, "prompt": "fine grain", "weight": 1.0}])
    segs[0].embed = torch.full((1, 4, 8), 10.0)
    base = torch.zeros((1, 4, 8))

    for curve in ("linear", "cosine"):
        ctrl = DiffusionControlState()
        ctrl.reset(
            total_steps=5,
            schedule=segs,
            blend_mode="blend",
            base_weight=0.5,
            blend_curve=curve,
        )
        vals = [float(ctrl.resolve_encoder_hidden_states(base)[0].mean()) for _ in range(5)]
        # Step 0 keeps 100% base (0.0); final step reaches (1 - base_weight) * detail = 5.0 monotonically
        assert vals[0] == pytest.approx(0.0, abs=1e-5)
        assert vals[-1] == pytest.approx(5.0, abs=1e-4)
        assert all(vals[i] <= vals[i + 1] + 1e-6 for i in range(len(vals) - 1))
        summary = ctrl.trace_summary()
        assert summary["blend_curve"] == curve
        assert summary["steps"][0]["effective_alpha"] == 0.0
        assert summary["steps"][-1]["effective_alpha"] == pytest.approx(0.5, abs=1e-4)


def test_lighting_repair_plan_executes_cosine_blend_in_fast_dit():
    from realizer.feedback import FailureDiagnosis, apply_repair_to_plan, build_repair_plan
    from realizer.world import ShotPlan

    base_plan = ShotPlan(prompt="rainy platform medium shot", mode="i2v", first_frame="f.png", duration=5)
    diag = FailureDiagnosis(shot_index=1, take_name="take-01", passed=False, primary_cause="lighting", causes=["lighting"])
    repair = build_repair_plan(diag, base_plan, provider="omni", max_retakes=2, retakes_used=0)
    repaired = apply_repair_to_plan(base_plan, repair)

    assert repaired.prompt_blend_curve == "cosine"
    segs = parse_prompt_schedule(repaired.prompt_schedule)
    assert len(segs) == 2
    segs[0].embed = torch.full((1, 4, 8), 4.0)
    segs[1].embed = torch.full((1, 4, 8), 8.0)

    ctrl = DiffusionControlState()
    ctrl.reset(
        total_steps=5,
        text_embed_scale=repaired.text_embed_scale or 1.0,
        schedule=segs,
        blend_mode=repaired.prompt_blend_mode or "blend",
        base_weight=repaired.prompt_base_weight if repaired.prompt_base_weight is not None else 0.5,
        blend_curve=repaired.prompt_blend_curve or "constant",
    )
    base = torch.zeros((1, 4, 8))
    outs = [float(ctrl.resolve_encoder_hidden_states(base)[0].mean()) for _ in range(5)]
    summary = ctrl.trace_summary()
    assert summary["fallback_count"] == 0
    assert summary["blend_curve"] == "cosine"
    assert outs[0] == pytest.approx(0.0, abs=1e-5)
    assert outs[-1] == pytest.approx(4.0, abs=1e-4)  # 0.5 * 0 + 0.5 * 8.0 = 4.0
    assert outs[-1] > outs[1] > outs[0]

