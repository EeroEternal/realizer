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


def test_phase4_layer_controls_attention_bias_and_bit_exact_disabled_baseline():
    """Phase 4: Verify disabled path is bit-exact, layer/bias rules fire, and sparse SDPA matches dense."""
    import torch.nn as nn
    from fast_dit import (
        FastH3Block,
        _chunked_text_biased_sdpa,
        parse_attention_biases,
        parse_layer_controls,
    )

    # 1. Single-step, encode_failed, actual_timestep & condition_branch telemetry
    segs = parse_prompt_schedule([{"start": 0.0, "end": 1.0, "prompt": "detail"}])
    segs[0].encode_failed = True
    lrules = parse_layer_controls([{"start_layer": 2, "end_layer": 4, "attn_scale": 1.15}])
    brules = parse_attention_biases([{"start_layer": 2, "end_layer": 2, "token_start": 0, "token_end": 3, "bias": 1.5}])

    ctrl = DiffusionControlState()
    ctrl.reset(
        total_steps=1,
        schedule=segs,
        layer_controls=lrules,
        attention_biases=brules,
    )
    h, _ = ctrl.resolve_encoder_hidden_states(
        torch.zeros((1, 4, 8)), actual_timestep=0.875, condition_branch="cond"
    )
    assert torch.allclose(h, torch.zeros((1, 4, 8)))
    summ = ctrl.trace_summary()
    assert summ["steps"][0]["fallback_reason"] == "encode_failed"
    assert summ["steps"][0]["actual_timestep"] == pytest.approx(0.875)
    assert summ["steps"][0]["condition_branch"] == "cond"
    assert summ["steps"][0]["active_layers"] == [2, 3, 4]
    assert summ["steps"][0]["attn_bias_layers"] == [2]
    assert summ["fast_attn_fallback_steps"] == 1
    assert len(summ["steps"][0]["sp_plan_digest"]) == 16

    # 2. Chunked sparse text-column SDPA matches dense masked attention numerically
    torch.manual_seed(42)
    q = torch.randn((1, 2, 12, 8))
    k = torch.randn((1, 2, 12, 8))
    v = torch.randn((1, 2, 12, 8))
    text_indices = torch.tensor([0, 1, 2, 3], dtype=torch.long)
    bias_rules = [{"token_start": 1, "token_end": 3, "bias": 2.0}]

    chunked_out = _chunked_text_biased_sdpa(q, k, v, text_indices, bias_rules, chunk_size=5)
    dense_mask = torch.zeros((1, 1, 12, 12))
    dense_mask[:, :, :, 1:3] = 2.0
    dense_out = torch.nn.functional.scaled_dot_product_attention(q, k, v, attn_mask=dense_mask)
    assert torch.allclose(chunked_out, dense_out, atol=1e-5)

    # 3. FastH3Block bit-exact when controls disabled vs measurable intervention when enabled
    class _DummyAttn(nn.Module):
        def __init__(self, dim: int = 16, heads: int = 2):
            super().__init__()
            self.heads = heads
            self.head_dim = dim // heads
            self.to_q = nn.Linear(dim, dim, bias=False)
            self.to_k = nn.Linear(dim, dim, bias=False)
            self.to_v = nn.Linear(dim, dim, bias=False)
            self.to_out = nn.ModuleList([nn.Linear(dim, dim, bias=True)])
            self.norm_q = nn.Identity()
            self.norm_k = nn.Identity()

    class _DummyProj(nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.proj = nn.Linear(dim, dim * 2, bias=False)

    class _DummyFF(nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.net = nn.ModuleList([_DummyProj(dim), nn.Identity(), nn.Linear(dim, dim, bias=False)])

    class _DummyAdaLN(nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.linear = nn.Linear(dim, dim * 6)

        def forward(self, x):
            return tuple(self.linear(x).chunk(6, dim=-1))

    class _DummyBlock(nn.Module):
        def __init__(self, dim: int = 16):
            super().__init__()
            self.norm1 = nn.LayerNorm(dim)
            self.norm2 = nn.LayerNorm(dim)
            self.attn = _DummyAttn(dim)
            self.ff = _DummyFF(dim)
            self.adaln_proj = _DummyAdaLN(dim)

    torch.manual_seed(7)
    fb = FastH3Block(_DummyBlock(16), sp_group=None, use_fp8=False)
    x = torch.randn((1, 8, 16))
    mod = tuple(torch.randn((3, 16)) * 0.1 for _ in range(6))
    adaln_idx = torch.zeros(8, dtype=torch.long)

    base_out = fb(x, mod, adaln_idx, None)
    noop_out = fb.forward_controlled(x, mod, adaln_idx, None, layer_mod={"attn_scale": 1.0, "mlp_scale": 1.0})
    assert torch.equal(base_out, noop_out)

    ctrl_out = fb.forward_controlled(
        x,
        mod,
        adaln_idx,
        None,
        layer_mod={"attn_scale": 1.5, "mlp_scale": 0.8},
        text_indices=torch.tensor([0, 1, 2]),
        attn_bias_rules=[{"token_start": 0, "token_end": 2, "bias": 1.5}],
    )
    assert not torch.allclose(base_out, ctrl_out, atol=1e-4)


def test_phase5_spatiotemporal_modulation_isolates_time_space_and_preserves_audio():
    """Phase 5: Verify timeline & spatial region modulation affects only target (t,h,w) tokens."""
    from fast_dit import _compute_video_spatiotemporal_delta

    # 3 latent frames x 4x4 spatial grid = 48 video tokens
    coords = []
    for t in (0.0, 5.0, 10.0):
        for h in (0.0, 1.0, 2.0, 3.0):
            for w in (0.0, 1.0, 2.0, 3.0):
                coords.append([t, h, w])
    position_ids = torch.tensor(coords, dtype=torch.float32)
    video_indices = torch.arange(len(coords), dtype=torch.long)
    video_embeds = torch.zeros((1, len(coords), 8))
    base_text = torch.zeros((1, 4, 8))
    ev_pool = torch.full((1, 1, 8), 2.0)

    out, stats = _compute_video_spatiotemporal_delta(
        video_embeds,
        base_text,
        position_ids,
        video_indices,
        timeline_rules=[{"start_s": 4.0, "end_s": 6.0, "duration_s": 6.0, "ramp_s": 0.0, "weight": 0.5, "pooled_embed": ev_pool}],
        region_rules=[
            {
                "mask_id": "right_bg",
                "box": (0.6, 0.0, 1.0, 1.0),
                "exclude_boxes": [(0.0, 0.0, 0.4, 1.0)],
                "feather": 0.0,
                "strength": 0.5,
                "start_frac": 0.0,
                "end_frac": 1.0,
                "pooled_embed": torch.full((1, 1, 8), 4.0),
            }
        ],
    )
    assert stats["audio_untouched"] is True
    assert stats["timeline_tokens"] == 16  # only final latent frame (t=10.0)
    assert stats["region_tokens"] > 0
    # Frame 0 left side (excluded, outside timeline) stays 0.0!
    assert float(out[0, 0].abs().sum()) == 0.0
    # Frame 2 right side gets both timeline + region modulation!
    assert float(out[0, -1].mean()) > 1.5


def test_phase7_h3_x0_pred_and_checkpoint_resume_equivalence():
    """Phase 7: Verify MiniMax-H3 data-ward x0 formula and bit-exact checkpoint restore."""
    from fast_dit import DenoiseCheckpointManager, compute_h3_x0_pred

    sample = torch.full((1, 4, 2, 2), 1.0)
    vel = torch.full((1, 4, 2, 2), 2.0)
    # MiniMax-H3 uses x0 = x_t + (1 - t) * v
    x0 = compute_h3_x0_pred(sample, vel, timestep=0.25)
    assert torch.allclose(x0, torch.full((1, 4, 2, 2), 2.5))

    # Simulate 4-step continuous run vs interrupted-and-resumed run at step 2
    def _step_fn(lat: torch.Tensor, gen: torch.Generator) -> torch.Tensor:
        noise = torch.randn(lat.shape, generator=gen) * 0.1
        return lat * 0.9 + noise

    # Continuous reference
    g_ref = torch.Generator(device="cpu").manual_seed(1234)
    lat_ref = torch.ones((1, 4, 4))
    for _ in range(4):
        lat_ref = _step_fn(lat_ref, g_ref)

    # Checkpointed & resumed run
    mgr = DenoiseCheckpointManager()
    g_run = torch.Generator(device="cpu").manual_seed(1234)
    lat_run = torch.ones((1, 4, 4))
    ctrl = DiffusionControlState()
    ctrl.reset(total_steps=4)
    for step in range(2):
        lat_run = _step_fn(lat_run, g_run)
        ctrl.resolve_encoder_hidden_states(torch.zeros((1, 2, 4)))
    mgr.capture(
        checkpoint_id="step-2",
        step_index=2,
        latents=lat_run,
        control_state=ctrl,
        generator=g_run,
    )
    # Perturb state, then restore checkpoint and finish remaining 2 steps
    _ = _step_fn(lat_run, g_run)
    ckpt = mgr.restore("step-2", device=torch.device("cpu"), control_state=ctrl, generator=g_run)
    lat_resumed = ckpt.latents.clone()
    for _ in range(2):
        lat_resumed = _step_fn(lat_resumed, g_run)

    assert torch.equal(lat_ref, lat_resumed)
    assert ctrl.step_index == 2


def test_phase4_unbounded_layer_indices_rejected():
    """Reviewer P1: Out-of-bounds or huge layer indices must be rejected before dict expansion."""
    from fast_dit import LayerControlRule, parse_attention_biases, parse_layer_controls

    with pytest.raises(ValueError, match="out of bounds"):
        parse_layer_controls([{"start_layer": 0, "end_layer": 10_000_000, "attn_scale": 1.1}], num_layers=50)
    with pytest.raises(ValueError, match="out of bounds"):
        parse_layer_controls([{"start_layer": -1, "end_layer": 4, "attn_scale": 1.1}], num_layers=50)
    with pytest.raises(ValueError, match="out of bounds"):
        parse_layer_controls([{"start_layer": 10, "end_layer": 5, "attn_scale": 1.1}], num_layers=50)
    with pytest.raises(ValueError, match="out of bounds"):
        parse_attention_biases([{"start_layer": 0, "end_layer": 50, "token_start": 0, "token_end": 8, "bias": 1.0}], num_layers=50)

    # Even direct rule injection into DiffusionControlState is blocked before active_layer_plan expands
    ctrl = DiffusionControlState()
    ctrl.reset(total_steps=4, num_layers=50)
    ctrl.layer_controls.append(LayerControlRule(start_layer=0, end_layer=999_999, attn_scale=1.1))
    with pytest.raises(ValueError, match="out of bounds"):
        ctrl.active_layer_plan(0.5)


def test_phase4_sp_plan_digest_covers_all_controls_and_detects_rank_mismatch():
    """Reviewer P1: SP plan digest must change on schedule/timeline/region edits and catch rank drift."""
    from fast_dit import (
        SpatialRegionRule,
        VideoTimelineRule,
        compute_plan_digest,
        verify_worker_plan_digest,
    )

    def _digest_for(**overrides) -> tuple[str, dict]:
        ctrl = DiffusionControlState()
        segs = parse_prompt_schedule(
            overrides.get("schedule", [{"start": 0.0, "end": 1.0, "prompt": "rainy station", "weight": 1.0}])
        )
        tl = overrides.get(
            "timeline",
            [VideoTimelineRule(start_s=2.0, end_s=4.0, duration_s=6.0, action="turn head", subject="A", weight=0.3)],
        )
        rg = overrides.get(
            "regions",
            [SpatialRegionRule(mask_id="bg", condition="warm headlights", box=(0.5, 0.1, 1.0, 0.9), strength=0.25)],
        )
        ctrl.reset(
            total_steps=4,
            schedule=segs,
            enable_video_timeline=overrides.get("enable_tl", True),
            video_timeline=tl,
            enable_spatial_regions=overrides.get("enable_rg", True),
            spatial_regions=rg,
        )
        lp = ctrl.active_layer_plan(0.5)
        canon = ctrl.canonical_step_plan(1, 0.5, lp)
        return compute_plan_digest(canon), canon

    d_base, c_base = _digest_for()
    d_sched, _ = _digest_for(schedule=[{"start": 0.0, "end": 1.0, "prompt": "different prompt", "weight": 1.0}])
    d_tl, _ = _digest_for(
        timeline=[VideoTimelineRule(start_s=3.0, end_s=5.0, duration_s=6.0, action="look camera", subject="A", weight=0.3)]
    )
    d_rg, _ = _digest_for(
        regions=[SpatialRegionRule(mask_id="bg", condition="cold neon", box=(0.2, 0.1, 0.8, 0.9), strength=0.4)]
    )

    assert len({d_base, d_sched, d_tl, d_rg}) == 4
    assert verify_worker_plan_digest(d_base, c_base) == d_base
    with pytest.raises(RuntimeError, match="SP plan digest mismatch"):
        verify_worker_plan_digest(d_sched, c_base)

    # Reviewer Round 3: changing SpatialRegionRule.keyframes (with identical static box) MUST change digest
    rg_kf_a = [
        SpatialRegionRule(
            mask_id="bg",
            condition="warm headlights",
            box=(0.5, 0.1, 1.0, 0.9),
            keyframes=[{"time_s": 0.0, "box": [0.5, 0.1, 0.9, 0.9]}, {"time_s": 4.0, "box": [0.6, 0.1, 1.0, 0.9]}],
            strength=0.25,
        )
    ]
    rg_kf_b = [
        SpatialRegionRule(
            mask_id="bg",
            condition="warm headlights",
            box=(0.5, 0.1, 1.0, 0.9),
            keyframes=[{"time_s": 0.0, "box": [0.5, 0.1, 0.9, 0.9]}, {"time_s": 4.0, "box": [0.2, 0.1, 0.7, 0.9]}],
            strength=0.25,
        )
    ]
    d_kf_a, _ = _digest_for(regions=rg_kf_a)
    d_kf_b, _ = _digest_for(regions=rg_kf_b)
    assert d_kf_a != d_kf_b

    # Reviewer Round 3: sub-1e-4 schedule boundary shift across progress=0.5 MUST change digest
    d_sub_lo, _ = _digest_for(schedule=[{"start": 0.0, "end": 0.49999, "prompt": "rainy station", "weight": 1.0}])
    d_sub_hi, _ = _digest_for(schedule=[{"start": 0.0, "end": 0.50001, "prompt": "rainy station", "weight": 1.0}])
    assert d_sub_lo != d_sub_hi


def test_phase4_overlapping_layer_controls_composed_bounds_rejected():
    """Reviewer Round 3: Overlapping individually valid rules whose product exceeds safe bounds must fail."""
    from fast_dit import LayerControlRule

    # Two overlapping rules: 2.0 * 2.0 = 4.0 > 2.5 -> rejected before inference!
    r1 = LayerControlRule(start_layer=10, end_layer=20, start_progress=0.0, end_progress=1.0, attn_scale=2.0)
    r2 = LayerControlRule(start_layer=15, end_layer=25, start_progress=0.2, end_progress=0.8, attn_scale=2.0)
    ctrl = DiffusionControlState()
    with pytest.raises(ValueError, match="exceeds safe bounds"):
        ctrl.reset(total_steps=4, num_layers=50, layer_controls=[r1, r2])

    # Non-overlapping progress windows (each 2.0 <= 2.5) are valid!
    r_early = LayerControlRule(start_layer=10, end_layer=20, start_progress=0.0, end_progress=0.4, attn_scale=2.0)
    r_late = LayerControlRule(start_layer=10, end_layer=20, start_progress=0.5, end_progress=1.0, attn_scale=2.0)
    ctrl_ok = DiffusionControlState()
    ctrl_ok.reset(total_steps=4, num_layers=50, layer_controls=[r_early, r_late])
    lp = ctrl_ok.active_layer_plan(0.2)
    assert lp["layer_mods"][10]["attn_scale"] == pytest.approx(2.0)


def test_phase7_checkpoint_full_control_rollback_equivalence_after_plan_modification():
    """Reviewer P1: Restoring after modifying schedule/layer/bias/timeline/region recovers exact output."""
    from fast_dit import (
        AttentionBiasRule,
        DenoiseCheckpointManager,
        LayerControlRule,
        SpatialRegionRule,
        VideoTimelineRule,
    )

    def _make_initial_ctrl() -> DiffusionControlState:
        segs = parse_prompt_schedule([{"start": 0.0, "end": 1.0, "prompt": "original", "weight": 1.0}])
        segs[0].embed = torch.full((1, 4, 8), 3.0)
        tl = [VideoTimelineRule(start_s=2.0, end_s=4.0, duration_s=6.0, action="turn", embed=torch.full((1, 2, 8), 1.5))]
        rg = [SpatialRegionRule(mask_id="bg", condition="headlight", box=(0.5, 0.1, 1.0, 0.8), embed=torch.full((1, 2, 8), 2.5))]
        ctrl = DiffusionControlState()
        ctrl.reset(
            total_steps=4,
            num_layers=50,
            text_embed_scale=1.05,
            schedule=segs,
            blend_mode="blend",
            base_weight=0.5,
            blend_curve="cosine",
            layer_controls=[LayerControlRule(start_layer=10, end_layer=12, attn_scale=1.1)],
            attention_biases=[AttentionBiasRule(start_layer=20, end_layer=21, token_start=0, token_end=2, bias=1.2)],
            enable_video_timeline=True,
            video_timeline=tl,
            enable_spatial_regions=True,
            spatial_regions=rg,
        )
        return ctrl

    def _step_with_controls(lat: torch.Tensor, ctrl: DiffusionControlState, gen: torch.Generator) -> torch.Tensor:
        base = torch.ones((1, 4, 8))
        h, scale = ctrl.resolve_encoder_hidden_states(base)
        lp = ctrl.active_layer_plan(ctrl.step_trace[-1]["progress"])
        attn_m = lp["layer_mods"].get(10, {}).get("attn_scale", 1.0)
        tl_v = float(ctrl.video_timeline[0].embed.mean()) if (ctrl.enable_video_timeline and ctrl.video_timeline) else 0.0
        rg_v = float(ctrl.spatial_regions[0].embed.mean()) if (ctrl.enable_spatial_regions and ctrl.spatial_regions) else 0.0
        noise = torch.randn(lat.shape, generator=gen) * 0.05
        return lat * 0.9 + noise + 0.01 * (float(h.mean()) * scale * attn_m + tl_v + rg_v)

    # 1. Continuous reference run
    c_ref = _make_initial_ctrl()
    g_ref = torch.Generator(device="cpu").manual_seed(777)
    lat_ref = torch.ones((1, 4, 4))
    for _ in range(4):
        lat_ref = _step_with_controls(lat_ref, c_ref, g_ref)

    # 2. Run 2 steps, capture checkpoint, heavily mutate ALL controls, step (diverged branch), rollback & finish
    mgr = DenoiseCheckpointManager()
    c_run = _make_initial_ctrl()
    g_run = torch.Generator(device="cpu").manual_seed(777)
    lat_run = torch.ones((1, 4, 4))
    for _ in range(2):
        lat_run = _step_with_controls(lat_run, c_run, g_run)
    mgr.capture(checkpoint_id="ckpt-2", step_index=2, latents=lat_run, control_state=c_run, generator=g_run)

    # Mutate every single control subsystem
    c_run.text_embed_scale = 2.5
    c_run.blend_curve = "linear"
    c_run.schedule = parse_prompt_schedule([{"start": 0.0, "end": 1.0, "prompt": "mutated", "weight": 0.5}])
    c_run.schedule[0].embed = torch.full((1, 4, 8), 99.0)
    c_run.layer_controls = [LayerControlRule(start_layer=10, end_layer=12, attn_scale=2.0)]
    c_run.attention_biases = []
    c_run.enable_video_timeline = False
    c_run.video_timeline = []
    c_run.enable_spatial_regions = False
    c_run.spatial_regions = []
    lat_diverged = _step_with_controls(lat_run, c_run, g_run)
    assert not torch.allclose(lat_diverged, lat_ref)

    # Restore checkpoint and complete steps 2..3
    ckpt = mgr.restore("ckpt-2", device=torch.device("cpu"), control_state=c_run, generator=g_run)
    assert c_run.text_embed_scale == pytest.approx(1.05)
    assert c_run.blend_curve == "cosine"
    assert len(c_run.schedule) == 1 and c_run.schedule[0].prompt == "original"
    assert len(c_run.layer_controls) == 1 and c_run.layer_controls[0].attn_scale == pytest.approx(1.1)
    assert len(c_run.attention_biases) == 1 and c_run.attention_biases[0].bias == pytest.approx(1.2)
    assert c_run.enable_video_timeline is True and len(c_run.video_timeline) == 1
    assert c_run.enable_spatial_regions is True and len(c_run.spatial_regions) == 1

    lat_restored = ckpt.latents.clone()
    for _ in range(2):
        lat_restored = _step_with_controls(lat_restored, c_run, g_run)

    assert torch.equal(lat_ref, lat_restored)


def test_phase5_spatial_region_keyframes_interpolate_across_video_time():
    """Verify SpatialRegionRule.keyframes dynamically shift the active spatial mask across video time."""
    from fast_dit import _compute_video_spatiotemporal_delta

    # 3 latent frames (t=0, 5, 10 -> t_norm=0.0, 0.5, 1.0) x 2x4 spatial grid (w_norm = 0, 1/3, 2/3, 1)
    coords = []
    for t in (0.0, 5.0, 10.0):
        for h in (0.0, 1.0):
            for w in (0.0, 1.0, 2.0, 3.0):
                coords.append([t, h, w])
    position_ids = torch.tensor(coords, dtype=torch.float32)
    video_indices = torch.arange(len(coords), dtype=torch.long)
    video_embeds = torch.zeros((1, len(coords), 4))
    base_text = torch.zeros((1, 2, 4))

    # Keyframe box moves from left [0.0, 0.35] at t=0s to right [0.65, 1.0] at t=6s
    out, stats = _compute_video_spatiotemporal_delta(
        video_embeds,
        base_text,
        position_ids,
        video_indices,
        region_rules=[
            {
                "mask_id": "moving_light",
                "box": (0.0, 0.0, 0.35, 1.0),
                "keyframes": [
                    {"time_s": 0.0, "box": [0.0, 0.0, 0.35, 1.0]},
                    {"time_s": 6.0, "box": [0.65, 0.0, 1.0, 1.0]},
                ],
                "duration_s": 6.0,
                "feather": 0.0,
                "strength": 1.0,
                "start_frac": 0.0,
                "end_frac": 1.0,
                "pooled_embed": torch.ones((1, 1, 4)),
            }
        ],
    )
    assert stats["audio_untouched"] is True
    # Frame 0 (t_norm=0): left column (idx 0) active, right column (idx 3) inactive
    assert float(out[0, 0].mean()) == pytest.approx(1.0)
    assert float(out[0, 3].mean()) == pytest.approx(0.0)
    # Frame 2 (t_norm=1): left column (idx 16) inactive, right column (idx 19) active!
    assert float(out[0, 16].mean()) == pytest.approx(0.0)
    assert float(out[0, 19].mean()) == pytest.approx(1.0)



@pytest.mark.parametrize("height,width", [(30, 54), (48, 84), (31, 53)])
def test_distributed_vae_gathers_equal_sizes_without_losing_edges(monkeypatch, height, width):
    from fast_dit import gather_vae_tiles

    full = torch.arange(height * width).reshape(1, 1, 1, height, width)
    heights = [height // 2, height - height // 2]
    widths = [width * (i + 1) // 4 - width * i // 4 for i in range(4)]
    tiles = [tile.contiguous() for row in full.split(heights, -2) for tile in row.split(widths, -1)]
    received = {}

    def gather(tile, output, dst):
        assert dst == 0
        assert tile.shape[-2:] == (max(heights), max(widths))
        received[rank] = tile
        if output is not None:
            assert rank == 0
            for idx, slot in enumerate(output):
                slot.copy_(received[idx])

    monkeypatch.setattr(torch.distributed, "gather", gather)
    for rank in reversed(range(8)):
        result = gather_vae_tiles(tiles[rank], rank, heights, widths)
        if rank:
            assert result is None
        else:
            torch.testing.assert_close(result, full)


@pytest.mark.parametrize("seed", [1947, 1948, 1949])
def test_checkpoint_branches_replay_audio_video_and_isolate_edits(seed):
    from fast_dit import DenoiseCheckpointManager

    manager = DenoiseCheckpointManager()
    device = torch.device("cpu")
    generator = torch.Generator().manual_seed(seed)
    control = DiffusionControlState(step_index=1, step_trace=[{"weights": [1.0]}])
    video = torch.arange(8, dtype=torch.float32)
    audio = torch.arange(4, dtype=torch.float32)
    saved = manager.capture(
        checkpoint_id="window", step_index=1, latents=video, audio_latents=audio,
        scheduler_step_index=1, timesteps=[0.0, 0.5], sigmas=[1.0, 0.5],
        generator=generator, control_state=control,
    )
    saved.latents.zero_()
    saved.control_snapshot["step_trace"].clear()
    expected_video = video + 0.5 * torch.randn(video.shape, generator=generator)
    expected_audio = audio + torch.randn(audio.shape)
    caller_cpu = torch.get_rng_state()
    caller_generator = generator.get_state()

    with manager.branch("window", device=device) as edited:
        state = edited.checkpoint
        state.latents.zero_()
        state.audio_latents.zero_()
        state.sigmas.clear()
        state.timesteps.clear()
        state.scheduler_step_index = 0
        state.control_snapshot.clear()
        edited.control.step_trace[0]["weights"].clear()
        torch.rand(10, generator=edited.generator)
        torch.rand(10)

    with manager.branch("window", device=device) as replay:
        state = replay.checkpoint
        assert state.timesteps == [0.0, 0.5]
        assert state.scheduler_step_index == replay.control.step_index == 1
        assert replay.control.step_trace == control.step_trace
        sigma = state.sigmas[state.scheduler_step_index]
        state.latents.add_(sigma * torch.randn(video.shape, generator=replay.generator))
        state.audio_latents.add_(torch.randn(audio.shape))
        assert torch.equal(state.latents, expected_video)
        assert torch.equal(state.audio_latents, expected_audio)
    assert torch.equal(torch.get_rng_state(), caller_cpu)
    assert torch.equal(generator.get_state(), caller_generator)
    assert manager.list_ids() == ["window"]


def test_checkpoint_branch_error_restores_rng_and_releases_working_copy():
    import weakref

    from fast_dit import DenoiseCheckpointManager

    manager = DenoiseCheckpointManager()
    device = torch.device("cpu")
    manager.capture(checkpoint_id="gate", step_index=0, latents=torch.ones(2))
    expected = torch.rand(2)
    caller = torch.get_rng_state()
    with pytest.raises(RuntimeError, match="abort"):
        with manager.branch("gate", device=device) as branch:
            ref = weakref.ref(branch.checkpoint.latents)
            branch.checkpoint.latents.zero_()
            torch.rand(5)
            raise RuntimeError("abort")
    del branch
    assert ref() is None
    assert torch.equal(torch.get_rng_state(), caller)
    with manager.branch("gate", device=device) as replay:
        assert replay.generator is None
        assert replay.checkpoint.audio_latents is None
        assert torch.equal(replay.checkpoint.latents, torch.ones(2))
        assert torch.equal(torch.rand(2), expected)
    with pytest.raises(KeyError, match="unknown denoise checkpoint"):
        with manager.branch("missing", device=device):
            pytest.fail("unexpected branch")
    with pytest.raises(ValueError, match="backend"):
        with manager.branch("gate", device=torch.device("cuda")):
            pytest.fail("unexpected branch")
    assert torch.equal(torch.get_rng_state(), caller)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_checkpoint_cuda_branch_rng_and_allocation_cleanup():
    from fast_dit import DenoiseCheckpointManager

    device = torch.device("cuda", torch.cuda.current_device())
    manager = DenoiseCheckpointManager()
    generator = torch.Generator(device=device).manual_seed(1947)
    manager.capture(
        checkpoint_id="cuda", step_index=0, latents=torch.ones(16, device=device),
        audio_latents=torch.ones(8, device=device), generator=generator,
    )
    expected = torch.rand(16, device=device, generator=generator)
    expected_global = torch.rand(8, device=device)
    caller = torch.cuda.get_rng_state(device)
    allocated = torch.cuda.memory_allocated(device)
    with manager.branch("cuda", device=device) as branch:
        assert branch.checkpoint.latents.device == branch.checkpoint.audio_latents.device == device
        assert torch.equal(torch.rand(16, device=device, generator=branch.generator), expected)
        assert torch.equal(torch.rand(8, device=device), expected_global)
    del branch
    assert torch.equal(torch.cuda.get_rng_state(device), caller)
    assert torch.cuda.memory_allocated(device) == allocated
