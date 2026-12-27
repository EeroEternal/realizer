"""Comprehensive unit & integration tests for Issue #18 (Phases 3-8 & Controlled Ablations)."""

from __future__ import annotations

import asyncio
import json
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from realizer import film
from realizer.config import Settings
from realizer.context_ir import (
    RegionKeyframe,
    RegionMaskTracker,
    ShotControlPlan,
    align_h3_frames,
    compile_shot_control,
    compile_video_timeline,
    compose_region_mask,
    estimate_attention_memory_bytes,
    h3_latent_frame_times_s,
    h3_rope_time_grid,
    h3_video_latent_frames,
    measure_action_onset_error,
    measure_region_adherence_and_crosstalk,
    seconds_to_latent_window,
)
from realizer.experiments import (
    ExperimentThresholds,
    build_round1_matrix,
    build_spatiotemporal_matrix,
    run_ablation_suite,
)
from realizer.feedback import (
    BudgetGuard,
    DefaultStrategyPolicy,
    FailureDiagnosis,
    FixedRuleStrategyPolicy,
    LLMDirectorStrategyPolicy,
    MidDenoiseController,
    MidPreviewConfig,
    RetakeLoopController,
    assess_x0_preview_frames,
    compare_mid_intervention_vs_full_retake,
    strategy_signature,
)
from realizer.film_project import Project
from realizer.film_review import FrameIssue
from realizer.h3 import (
    CONTROL_PROTOCOL_VERSION,
    H3Error,
    OmniClient,
    validate_against_capabilities,
)
from realizer.memory import (
    CacheBindingKey,
    ConsistencyFeatureCache,
    ExperienceStore,
    evaluate_cross_shot_consistency,
    evaluate_experience_uplift,
    sanitize_asset_ids,
)
from realizer.world import ShotPlan


def _make_img(path: Path, color: tuple[int, int, int] = (90, 110, 130)) -> str:
    Image.new("RGB", (64, 64), color).save(path)
    return str(path)


# =============================================================================
# Control Protocol v1 & Capability Negotiation
# =============================================================================


def test_protocol_v1_rainy_station_parsing_and_capability_validation(tmp_path: Path):
    actor_img = _make_img(tmp_path / "actor_A_front.png", (40, 40, 50))
    station_img = _make_img(tmp_path / "station_night.png", (20, 30, 55))

    protocol_payload = {
        "schema_version": 1,
        "shot_id": "S012",
        "duration_s": 6,
        "fps": 24,
        "constraints": ["保持演员 A 的身份和黑色风衣", "保持摄影机位置"],
        "reference_ids": ["actor_A_front", "station_night"],
        "diffusion": {
            "flow_shift": 5.5,
            "text_embed_scale": 1.0,
            "prompt_blend_mode": "blend",
            "prompt_blend_curve": "cosine",
            "prompt_base_weight": 0.5,
            "prompt_schedule": [
                {"start": 0.0, "end": 0.45, "prompt": "稳定中景，站台构图"},
                {"start": 0.45, "end": 1.0, "prompt": "雨丝细节，黑色织物纹理"},
            ],
            "enable_video_timeline": True,
            "enable_spatial_regions": True,
        },
        "video_timeline": [
            {"seconds": [0, 2], "subject": "A", "action": "看向站台"},
            {"seconds": [2, 4], "subject": "A", "action": "转头"},
            {"seconds": [4, 6], "subject": "A", "action": "看向镜头"},
        ],
        "regions": [
            {
                "mask_id": "background_track",
                "condition": "暖色车灯扫过",
                "box": [0.45, 0.1, 0.98, 0.85],
                "exclude": ["A"],
            }
        ],
        "budget": {"max_retakes": 2},
    }

    ir = ShotControlPlan.from_protocol_dict(
        protocol_payload,
        asset_registry={"actor_A_front": actor_img, "station_night": station_img},
    )
    assert ir.schema_version == 1
    assert ir.duration == 6
    assert len(ir.timeline) == 3
    assert len(ir.regions) == 1
    assert ir.constraints == ["保持演员 A 的身份和黑色风衣", "保持摄影机位置"]

    # Compile for Omni: supports r2v + cosine blend + video_timeline + spatial_regions
    comp_omni = compile_shot_control(ir, provider="omni")
    assert comp_omni.plan.mode == "r2v"
    assert comp_omni.plan.prompt_blend_curve == "cosine"
    assert comp_omni.plan.enable_video_timeline is True
    assert comp_omni.plan.enable_spatial_regions is True
    assert len(comp_omni.plan.video_timeline) == 3
    assert comp_omni.fallback_reasons == []

    # Compile for Cloud H3: explicitly records every downgraded advanced control (no silent drops)
    comp_h3 = compile_shot_control(ir, provider="h3")
    joined_fb = " | ".join(comp_h3.fallback_reasons)
    assert "prompt_schedule" in joined_fb
    assert "video_timeline" in joined_fb
    assert "spatial_regions" in joined_fb

    # Required capability failure rejects BEFORE submission
    with pytest.raises(H3Error, match="lacks required capability 'supports_video_timeline'"):
        validate_against_capabilities(
            comp_h3.plan, "h3", required_capabilities=["supports_video_timeline"]
        )

    # Parameter range check rejects out-of-range flow_shift on omni
    bad_plan = ShotPlan(prompt="test", mode="t2v", flow_shift=19.5)
    with pytest.raises(H3Error, match="outside supported range"):
        validate_against_capabilities(bad_plan, "omni")

    # Unbounded / out-of-range layer_controls & attention_biases rejected BEFORE dispatch
    bad_layers = ShotPlan(
        prompt="test",
        mode="t2v",
        layer_controls=[{"start_layer": 0, "end_layer": 10_000_000, "attn_scale": 1.1}],
    )
    with pytest.raises(H3Error, match="outside supported"):
        validate_against_capabilities(bad_layers, "omni")

    bad_bias_layer = ShotPlan(
        prompt="test",
        mode="t2v",
        attention_biases=[{"start_layer": 0, "end_layer": 55, "token_start": 0, "token_end": 4, "bias": 1.0}],
    )
    with pytest.raises(H3Error, match="outside supported"):
        validate_against_capabilities(bad_bias_layer, "omni")

    # Overlapping individually valid layer_controls whose composed product exceeds safe bounds rejected pre-dispatch
    bad_overlap = ShotPlan(
        prompt="test",
        mode="t2v",
        layer_controls=[
            {"start_layer": 10, "end_layer": 20, "start_progress": 0.0, "end_progress": 1.0, "attn_scale": 2.0},
            {"start_layer": 15, "end_layer": 25, "start_progress": 0.2, "end_progress": 0.8, "attn_scale": 2.0},
        ],
    )
    with pytest.raises(H3Error, match="outside safe bounds"):
        validate_against_capabilities(bad_overlap, "omni")


def test_omni_client_fetches_live_capabilities_and_records_phase4_headers(tmp_path: Path):
    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "status": "healthy",
                    "engine": "fast_h3_standalone",
                    "protocol_version": CONTROL_PROTOCOL_VERSION,
                    "model": "MiniMax-H3",
                    "lora": "turbo_4step.safetensors",
                    "world_size": 8,
                    "capabilities": {"supports_layer_control": True, "num_transformer_layers": 40},
                },
            )
        return httpx.Response(
            200,
            content=b"video-bytes",
            headers={
                "X-Protocol-Version": CONTROL_PROTOCOL_VERSION,
                "X-Model": "MiniMax-H3",
                "X-LoRA": "turbo_4step.safetensors",
                "X-E2E-Seconds": "19.500",
                "X-Peak-VRAM-GB": "42.310",
                "X-Fast-Attn-Fallback": "1",
            },
        )

    settings = Settings(
        h3_provider="omni",
        h3_api_key="top-secret-key-999",
        omni_base_url="http://omni.local",
        data_dir=str(tmp_path / "data"),
    )
    client = OmniClient(settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    caps = asyncio.run(client.fetch_capabilities())
    assert caps["protocol_version"] == CONTROL_PROTOCOL_VERSION
    assert caps["world_size"] == 8
    assert caps["capabilities"]["num_transformer_layers"] == 40

    plan = ShotPlan(
        prompt="rainy station",
        mode="t2v",
        duration=5,
        layer_controls=[{"start_layer": 10, "end_layer": 20, "attn_scale": 1.1}],
        enable_video_timeline=True,
        video_timeline=[{"seconds": [0.0, 2.0], "action": "look at platform"}],
    )
    tid = asyncio.run(client.create(plan, seed=101))
    info = asyncio.run(client.query(tid))
    assert info.audit is not None
    assert "top-secret-key-999" not in json.dumps(info.audit)
    assert info.audit["effective_params"]["peak_vram_gb"] == "42.310"
    assert info.audit["effective_params"]["fast_attn_fallback"] == "1"


# =============================================================================
# Phase 3: LLM Autonomous Planning, Retake Loop, Guardrails & Recovery
# =============================================================================


def test_phase3_closed_loop_first_fail_llm_revise_retake_approve():
    """Verify: first take fails -> LLM revises diffusion params -> retake passes -> approved."""
    base_plan = ShotPlan(prompt="rainy station courier turns head", mode="t2v", duration=6)
    budget = BudgetGuard(max_retakes=2, max_total_requests=4, max_gpu_seconds=200.0, max_llm_cost_usd=0.5)

    llm_calls: list[dict] = []

    async def fake_llm(messages: list[dict]) -> str:
        payload = json.loads(messages[1]["content"])
        llm_calls.append(payload)
        if payload["stage"] == "initial_plan":
            return json.dumps(
                {
                    "diffusion": {
                        "flow_shift": 6.0,
                        "text_embed_scale": 1.0,
                        "prompt_blend_mode": "blend",
                        "prompt_blend_curve": "constant",
                        "prompt_base_weight": 0.5,
                    },
                    "prompt_override": "should be ignored in diffusion-only mode",
                    "keep_seed": False,
                    "expected_improvement": "initial balanced diffusion",
                    "stop_conditions": ["budget_exhausted"],
                    "preserve_constraints": ["keep black coat"],
                    "rationale": "start with steady shift=6.0",
                }
            )
        # Revision after flicker/lighting failure: keep seed fixed to isolate strategy gain!
        return json.dumps(
            {
                "diffusion": {
                    "flow_shift": 5.2,
                    "text_embed_scale": 1.08,
                    "prompt_blend_mode": "blend",
                    "prompt_blend_curve": "cosine",
                    "prompt_base_weight": 0.6,
                },
                "keep_seed": True,
                "expected_improvement": "reduce headlight flicker via cosine blend and lower flow_shift",
                "stop_conditions": ["budget_exhausted", "no_improvement_streak"],
                "preserve_constraints": ["keep black coat", "keep camera static"],
                "rationale": "cosine blend + shift=5.2 stabilizes exposure transitions",
            }
        )

    policy = LLMDirectorStrategyPolicy(
        Settings(),
        allow_prompt_rewrite=False,
        llm_fn=fake_llm,
    )
    ctrl = RetakeLoopController(policy, provider="omni", budget=budget)

    async def sim_backend(attempt: int, plan: ShotPlan, seed: int) -> dict:
        if attempt == 1:
            diag = FailureDiagnosis(
                shot_index=1,
                take_name="take-01",
                passed=False,
                primary_cause="lighting",
                causes=["lighting"],
                failure_reasons=["luma spike at frames 48..72"],
                preserve_constraints=["keep black coat"],
                confidence=0.92,
                frame_issues=[
                    FrameIssue(
                        start_frame=48,
                        end_frame=72,
                        dimension="lighting",
                        evidence="luma spike +24.0 at frames 48..72",
                        repair_action="stabilize exposure with cosine blend",
                        correction="lighting",
                        confidence=0.92,
                    )
                ],
                metrics={"score": 52.0, "max_luma_spike": 24.0},
            )
            return {"eligible": False, "score": 52.0, "gpu_seconds": 28.0, "diagnosis": diag}
        # Attempt 2 uses revised cosine blend -> passes!
        assert plan.prompt_blend_curve == "cosine"
        assert plan.flow_shift == pytest.approx(5.2)
        assert plan.prompt == base_plan.prompt  # diffusion-only: prompt_override was blocked!
        diag = FailureDiagnosis(
            shot_index=1,
            take_name="take-02",
            passed=True,
            confidence=0.95,
            metrics={"score": 84.5, "max_luma_spike": 4.1},
        )
        return {"eligible": True, "score": 84.5, "gpu_seconds": 29.0, "diagnosis": diag}

    result = asyncio.run(
        ctrl.run_shot(
            shot_index=1,
            base_plan=base_plan,
            seed_base=101,
            generate_and_review=sim_backend,
        )
    )
    assert result["status"] == "approved"
    assert result["approved_take"] == "take-02"
    assert len(result["attempts"]) == 2
    assert len(result["failed_samples"]) == 1
    # Take 2 kept the same seed (101) and changed strategy -> attributed strictly to strategy_only!
    diff2 = result["attempts"][1]["diff"]
    assert diff2["retake_attribution"] == "strategy_only"
    assert diff2["seed_changed"] is False
    assert diff2["strategy_changed"] is True
    assert "flow_shift" in diff2["changed_params"]
    assert result["attempts"][1]["before_after"]["improved"] is True
    assert result["attempts"][0]["warnings"]  # recorded ignored prompt_override


def test_phase3_guardrails_timeout_invalid_duplicate_stall_budget_and_dry_run():
    base_plan = ShotPlan(prompt="lighthouse beam over dark sea", mode="t2v", duration=5)
    diag = FailureDiagnosis(shot_index=1, take_name="take-01", passed=False, primary_cause="lighting", causes=["lighting"])

    # 1. Timeout -> fallback to rule
    async def slow_llm(_):
        await asyncio.sleep(0.2)
        return "{}"

    pol_timeout = LLMDirectorStrategyPolicy(Settings(), on_failure="fallback_rule", llm_timeout_s=0.02, llm_fn=slow_llm)
    prop_t = asyncio.run(
        pol_timeout.plan_initial(
            base_plan=base_plan, shot_ir=None, provider="omni", seed=101, budget=BudgetGuard()
        )
    )
    assert prop_t.fallback_triggered is True
    assert prop_t.source == "llm_fallback_rule"

    # 2. Invalid / out-of-range LLM output with on_failure="stop" -> stops cleanly
    async def bad_llm(_):
        return json.dumps({"diffusion": {"flow_shift": 99.0}})

    pol_stop = LLMDirectorStrategyPolicy(Settings(), on_failure="stop", llm_fn=bad_llm)
    prop_s = asyncio.run(
        pol_stop.plan_initial(
            base_plan=base_plan, shot_ir=None, provider="omni", seed=101, budget=BudgetGuard()
        )
    )
    assert prop_s.stop_recommended is True
    assert "outside supported range" in (prop_s.stop_reason or "")

    # 3. Duplicate strategy detection on retake
    async def dup_llm(_):
        return json.dumps({"diffusion": {"flow_shift": 5.5}})

    last_p = base_plan.model_copy(update={"flow_shift": 5.5, "strategy_source": "llm", "policy_version": "group_c_llm_v1"})
    pol_dup = LLMDirectorStrategyPolicy(Settings(), on_failure="stop", llm_fn=dup_llm)
    prop_d = asyncio.run(
        pol_dup.plan_retake(
            base_plan=base_plan,
            last_plan=last_p,
            last_seed=101,
            next_seed=102,
            diagnosis=diag,
            history=[{"attempt": 1, "score": 50.0, "signature": strategy_signature(last_p)}],
            provider="omni",
            budget=BudgetGuard(max_retakes=2),
        )
    )
    assert prop_d.stop_recommended is True
    assert "duplicate strategy" in (prop_d.stop_reason or "")

    # 4. Consecutive no-improvement streak -> stops without even calling LLM
    called = {"n": 0}

    async def counting_llm(_):
        called["n"] += 1
        return "{}"

    pol_stall = LLMDirectorStrategyPolicy(Settings(), max_no_improve_streak=2, llm_fn=counting_llm)
    prop_stall = asyncio.run(
        pol_stall.plan_retake(
            base_plan=base_plan,
            last_plan=last_p,
            last_seed=102,
            next_seed=103,
            diagnosis=diag,
            history=[
                {"attempt": 1, "score": 60.0},
                {"attempt": 2, "score": 58.0},
                {"attempt": 3, "score": 57.0},
            ],
            provider="omni",
            budget=BudgetGuard(max_retakes=4),
        )
    )
    assert prop_stall.stop_recommended is True
    assert "no_improvement_streak" in (prop_stall.stop_reason or "")
    assert called["n"] == 0

    # 5. Dry-run returns plan without calling generator
    ctrl = RetakeLoopController(FixedRuleStrategyPolicy(), provider="omni", budget=BudgetGuard())
    dry = asyncio.run(ctrl.run_shot(shot_index=1, base_plan=base_plan, seed_base=101, dry_run=True))
    assert dry["dry_run"] is True and dry["status"] == "dry_run_planned" and dry["attempts"] == []

    # 6. Default policy (Group A) uses seed_only attribution on retake
    def_pol = DefaultStrategyPolicy()
    p_a0 = asyncio.run(def_pol.plan_initial(base_plan=base_plan, shot_ir=None, provider="omni", seed=101, budget=BudgetGuard()))
    p_a1 = asyncio.run(
        def_pol.plan_retake(
            base_plan=base_plan,
            last_plan=p_a0.plan,
            last_seed=101,
            next_seed=102,
            diagnosis=diag,
            history=[],
            provider="omni",
            budget=BudgetGuard(max_retakes=2),
        )
    )
    assert p_a1.diff is not None and p_a1.diff.retake_attribution == "seed_only"


def test_phase3_film_dry_run_and_separate_unconfirmed_ledger_on_asset_or_lora_change(tmp_path: Path):
    """Verify dry-run, asset-version/LoRA reuse invalidation, and separate unconfirmed_tasks.json."""
    ref_img = tmp_path / "actor.png"
    _make_img(ref_img, (40, 50, 60))

    project = Project.model_validate(
        {
            "title": "Phase 3 Recovery",
            "seed": 300,
            "actors": {"A": {"appearance": "black raincoat", "portraits": [str(ref_img)]}},
            "shots": [
                {"prompt": "shot one", "cast": {"A": {}}, "takes": 1, "allow_static": True, "threshold": 10},
                {"prompt": "shot two", "cast": {"A": {}}, "takes": 1, "allow_static": True, "threshold": 10},
            ],
        }
    )

    # 1. Dry run outputs validated plan without generating clips
    dry_out = tmp_path / "dry_out"
    plan_path = asyncio.run(
        film.produce(project, dry_out, Settings(h3_provider="mock"), policy_mode="default", dry_run=True)
    )
    assert plan_path.name == "dry_run_plan.json" and plan_path.is_file()
    dry_data = json.loads(plan_path.read_text())
    assert dry_data["status"] == "dry_run" and len(dry_data["shots"]) == 2
    assert not (dry_out / "shot-001").exists()

    # 2. Separate unconfirmed_tasks.json is reconciled EVEN IF global LoRA / asset version changes!
    rec_out = tmp_path / "rec_out"
    rec_out.mkdir()
    # Write a report from old LoRA + separate unconfirmed_tasks.json for shot 2
    old_report = {
        "provider": "mock",
        "steps": None,
        "flow_shift": None,
        "vision_model": None,
        "generation_config": film._generation_config(
            Settings(h3_provider="mock"), provider="mock", vision=False, lora="old_lora.safetensors"
        ),
        "project": project.model_dump(mode="json"),
        "shots": [
            {
                "scene": None,
                "anchor_shot": None,
                "seed_base": 300,
                "asset_fingerprints": film._shot_asset_fingerprints(project, project.shots[0]),
                "selected": "take-01",
                "takes": [{"name": "take-01", "status": "selected", "eligible": True, "inspection": {"clip_path": "x.mp4"}}],
            }
        ],
    }
    (rec_out / "report.json").write_text(json.dumps(old_report))
    (rec_out / "unconfirmed_tasks.json").write_text(
        json.dumps(
            {
                "1": {
                    "shot_index": 2,
                    "seed_base": 312,
                    "takes": [{"name": "take-01", "seed": 312, "status": "uncertain", "error": "lost connection"}],
                }
            }
        )
    )

    # Change asset bytes AND change LoRA -> Shot 1 invalidated, Shot 2 unconfirmed task STILL preserved!
    _make_img(ref_img, (200, 10, 10))
    comp, inc, tail = film._load_resumed_state(
        rec_out,
        project,
        Settings(h3_provider="mock"),
        vision=False,
        auto_flow_qa=False,
        lora="new_lora.safetensors",
    )
    assert comp == {} and inc == {}
    assert 1 in tail and tail[1]["takes"][0]["status"] == "uncertain"


# =============================================================================
# Phase 5: Video Timeline Mapping, Dynamic Region Tracking & Anti-Crosstalk
# =============================================================================


def test_phase5_h3_frame_latent_rope_mapping_and_dynamic_region_tracker():
    # Exact MiniMax-H3 alignment: 144 frames (6s@24fps) -> 17*9+5 = 158? wait: 17*8+5=141, 17*9+5=158
    assert align_h3_frames(120) == 124  # 17*7 + 5
    assert h3_video_latent_frames(124) == 37  # 5*7 + 2
    assert align_h3_frames(144) == 158  # 17*9 + 5
    assert h3_video_latent_frames(158) == 47  # 5*9 + 2

    rope = h3_rope_time_grid(6)
    # Non-uniform (1, 4, 4, 4, 4) * 5/3 increments
    assert rope[0] == 0.0
    assert rope[1] == pytest.approx(5.0 / 3.0, abs=1e-4)
    assert rope[2] == pytest.approx(5.0 / 3.0 + 20.0 / 3.0, abs=1e-4)

    grid = h3_latent_frame_times_s(6.0, fps=24)
    assert grid["aligned_frames"] == 158 and grid["num_latent_frames"] == 47

    win = seconds_to_latent_window(2.0, 4.0, duration_s=6.0, fps=24, ramp_s=0.25)
    assert win["pixel_frames"] == [48, 95]
    assert len(win["latent_indices"]) >= 5
    # Early frame 0 should have zero weight for [2s, 4s] event
    assert win["latent_weights"][0] == 0.0

    # Dynamic tracker with occlusion hold + smooth recovery
    tracker = RegionMaskTracker(
        [
            RegionKeyframe(time_s=0.0, box=(0.1, 0.2, 0.3, 0.6), occluded=False, confidence=1.0),
            RegionKeyframe(time_s=1.0, box=(0.2, 0.2, 0.4, 0.6), occluded=False, confidence=1.0),
            RegionKeyframe(time_s=2.0, box=(0.3, 0.2, 0.5, 0.6), occluded=True, confidence=0.9),
            RegionKeyframe(time_s=3.0, box=(0.4, 0.2, 0.6, 0.6), occluded=False, confidence=1.0),
        ],
        recovery_blend_frames=2,
    )
    seq = tracker.track_sequence([0.0, 1.0, 2.0, 2.5, 3.0, 3.5])
    assert seq[2]["occluded"] is True and seq[3]["occluded"] is True
    assert seq[3]["confidence"] < seq[2]["confidence"]
    assert seq[4]["occluded"] is False and seq[4]["recovering"] is True

    # Exclusion subtraction prevents crosstalk on protected actor box
    bg_mask = compose_region_mask(
        64,
        64,
        target_box=(0.2, 0.1, 0.95, 0.9),
        exclude_boxes=[(0.2, 0.2, 0.5, 0.8)],
        feather=0.06,
    )
    # Center of excluded actor should be near zero; far background should be near 1.0
    assert float(bg_mask[32, 22]) < 0.05
    assert float(bg_mask[32, 54]) > 0.90

    # Memory reduction check: sparse text-span vs dense full attention matrix
    mem = estimate_attention_memory_bytes(32000, 128, mode="sparse_text_span")
    assert mem["reduction_factor"] > 100.0

    # Onset error & crosstalk metrics
    energies = [0.5] * 50 + [8.0] * 40 + [1.0] * 54
    onset = measure_action_onset_error(energies, expected_onset_s=2.0, fps=24.0)
    assert onset["onset_error_s"] <= 0.15

    base_f = np.full((64, 64, 3), 50.0, dtype=np.float32)
    ctrl_f = base_f.copy()
    ctrl_f[bg_mask > 0.5] += 40.0
    ct = measure_region_adherence_and_crosstalk(base_f, ctrl_f, bg_mask)
    assert ct["inside_region_delta"] > 20.0
    assert ct["crosstalk_ratio"] < 0.1


# =============================================================================
# Phase 6: Cross-Shot Consistency Cache & Evaluation
# =============================================================================


def test_phase6_consistency_cache_binding_eviction_invalidation_and_eval():
    cache = ConsistencyFeatureCache(max_entries=2, max_mb=1.0, min_source_quality=65.0)
    k1 = CacheBindingKey(
        model_id="MiniMax-H3",
        lora_id="turbo_4step",
        shot_version="v1",
        entity_kind="character",
        entity_id="actor_A",
        asset_fingerprint="fp_aaa",
        layer_indices=(8, 16),
    )
    tensors = {8: {"k": np.ones((1, 4, 8), dtype=np.float32)}}

    # Unapproved or low-quality takes are rejected (no error inheritance)
    assert cache.put(k1, tensors, source_shot_index=1, quality_score=80.0, approved=False) is False
    assert cache.put(k1, tensors, source_shot_index=1, quality_score=40.0, approved=True) is False

    # Approved high-quality take is stored and resolved
    assert cache.put(k1, tensors, source_shot_index=1, quality_score=82.0, approved=True) is True
    hit = cache.resolve_or_fallback(
        model_id="MiniMax-H3",
        lora_id="turbo_4step",
        shot_version="v1",
        entity_kind="character",
        entity_id="actor_A",
        asset_fingerprint="fp_aaa",
        layer_indices=(8, 16),
        requested_strength=0.8,  # clamped to max_reuse_strength <= 0.45
        native_ref_images=["actor_A.png"],
    )
    assert hit["cache_hit"] is True and hit["mode"] == "selective_kv_reuse"
    assert hit["reuse_strength"] <= 0.45

    # LoRA mismatch misses and cleanly falls back to native Ref2VA
    miss = cache.resolve_or_fallback(
        model_id="MiniMax-H3",
        lora_id="different_lora",
        shot_version="v1",
        entity_kind="character",
        entity_id="actor_A",
        asset_fingerprint="fp_aaa",
        layer_indices=(8, 16),
        native_ref_images=["actor_A.png"],
    )
    assert miss["cache_hit"] is False and miss["mode"] == "ref2va"

    # Explicit invalidation by asset fingerprint clears entry
    assert cache.invalidate(asset_fingerprint="fp_aaa") == 1

    # Evaluator detects pose-lock on static frames vs healthy motion
    ref = [np.full((32, 32, 3), 100, dtype=np.uint8)]
    frozen = [np.full((32, 32, 3), 100, dtype=np.uint8) for _ in range(4)]
    ev_locked = evaluate_cross_shot_consistency("shot_reverse_shot", ref, frozen)
    assert ev_locked["pose_locked"] is True and ev_locked["recommend_native_ref2va_fallback"] is True

    moving = [np.full((32, 32, 3), 95 + i * 5, dtype=np.uint8) for i in range(4)]
    ev_ok = evaluate_cross_shot_consistency("scene_return", ref, moving)
    assert ev_ok["pose_locked"] is False and ev_ok["identity_wardrobe_score"] > 0.0


# =============================================================================
# Phase 7: Mid-Denoising Preview Controller & Cost-Benefit Gate
# =============================================================================


def test_phase7_mid_preview_disabled_by_default_decisions_and_cost_gate():
    # Disabled by default -> always continues unmodified
    default_ctrl = MidDenoiseController()
    assert default_ctrl.config.enabled is False

    # Collapsed dark frame -> abort when enabled
    dark = np.full((2, 32, 32, 3), 5.0, dtype=np.float32)
    a_dark = assess_x0_preview_frames(dark, step_index=4, total_steps=8)
    # Contrast < 5 makes dark unreliable; test slightly noisy dark collapse
    rng = np.random.default_rng(7)
    collapsed = np.clip(6.0 + rng.normal(0, 6.0, size=(2, 32, 32, 3)), 0, 255).astype(np.float32)
    a_col = assess_x0_preview_frames(collapsed, step_index=4, total_steps=8)
    en_ctrl = MidDenoiseController(MidPreviewConfig(enabled=True))
    d_abort = en_ctrl.decide(a_col, checkpoint_id="ckpt-4")
    assert d_abort.action in ("abort", "modify_plan")

    # Regression vs prior checkpoint -> rollback
    good_grad = np.tile(np.linspace(40, 200, 32, dtype=np.float32)[None, :, None], (32, 1, 3))
    a_mid = assess_x0_preview_frames(good_grad, step_index=5, total_steps=8)
    d_rb = en_ctrl.decide(a_mid, checkpoint_id="ckpt-5", previous_checkpoint_id="ckpt-3", previous_score=99.0)
    assert d_rb.action == "rollback" and d_rb.rollback_to_checkpoint_id == "ckpt-3"

    # Turbo 4-step overhead outweighs tiny gain -> keep_disabled; multi-step large gain -> enable_experimental
    turbo_cmp = compare_mid_intervention_vs_full_retake(
        config_name="turbo_4step",
        full_retake_success_rate=0.75,
        full_retake_gpu_s=30.0,
        mid_success_rate=0.76,
        mid_gpu_s=30.0,
        mid_preview_overhead_s=12.0,
    )
    assert turbo_cmp["decision"] == "keep_disabled"

    multi_cmp = compare_mid_intervention_vs_full_retake(
        config_name="multistep_12step",
        full_retake_success_rate=0.60,
        full_retake_gpu_s=90.0,
        mid_success_rate=0.80,
        mid_gpu_s=80.0,
        mid_preview_overhead_s=8.0,
    )
    assert multi_cmp["decision"] == "enable_experimental"


# =============================================================================
# Phase 8: Experience Store, Policy Rollback & 36-Clip Ablation Runner
# =============================================================================


def test_phase8_experience_store_negative_retention_capability_gate_and_rollback(tmp_path: Path):
    store = ExperienceStore(tmp_path / "exp.json")
    store.register_policy_version("v2", description="cosine blend tuning", activate=True)

    # Record both winning AND regressed/failed attempts (with raw paths sanitized to asset IDs)
    rec_win = store.record(
        scene_type="station_turn",
        failure_cause="lighting",
        provider="omni",
        model="MiniMax-H3",
        lora="turbo_4step",
        param_adjustments={"flow_shift": 5.2, "prompt_blend_curve": "cosine", "prompt_base_weight": 0.5},
        outcome="improved",
        score_delta=18.5,
        warp_error_delta=-4.2,
        gpu_seconds=25.0,
        asset_ids=["/secret/private/dir/actor_a.png", "https://private.internal/token=abc"],
    )
    store.record(
        scene_type="station_turn",
        failure_cause="lighting",
        provider="omni",
        model="MiniMax-H3",
        lora="turbo_4step",
        param_adjustments={"prompt_blend_mode": "replace", "text_embed_scale": 1.6},
        outcome="regressed",
        score_delta=-14.0,
        gpu_seconds=26.0,
        notes="hard replace + high text scale caused flickering",
    )

    # Verify asset sanitization (no private paths or URLs persisted)
    assert all("/" not in aid and "http" not in aid and "token=" not in aid for aid in rec_win.asset_ids)

    # Retrieve for omni -> gets positive fix AND negative warning
    hits_omni = store.retrieve(
        scene_type="station_turn",
        failure_cause="lighting",
        provider="omni",
        model="MiniMax-H3",
        lora="turbo_4step",
        budget=BudgetGuard(max_retakes=2, max_gpu_seconds=100.0),
    )
    assert len(hits_omni["recommended_fixes"]) == 1
    assert len(hits_omni["negative_warnings"]) == 1
    assert hits_omni["negative_warnings"][0]["outcome"] == "regressed"

    # Retrieve for cloud h3 -> filters out omni-only cosine blend fix!
    hits_h3 = store.retrieve(
        scene_type="station_turn",
        failure_cause="lighting",
        provider="h3",
        model="MiniMax-H3",
        lora="turbo_4step",
        budget=BudgetGuard(max_retakes=2),
    )
    assert len(hits_h3["recommended_fixes"]) == 0
    assert len(hits_h3["filtered_incompatible"]) == 1

    # Policy rollback + reproduction manifest
    store.rollback_policy_version("v1", reason="regression on holdout")
    assert store.active_policy_version == "v1"
    manifest = store.export_repro_manifest("v2")
    assert manifest["record_count"] == 2
    assert manifest["outcome_breakdown"]["improved"] == 1
    assert manifest["outcome_breakdown"]["regressed"] == 1

    # Holdout uplift calculation
    uplift = evaluate_experience_uplift(
        [{"first_take_passed": False, "approved": True, "retakes_used": 2, "total_cost_usd": 0.6, "total_gpu_seconds": 90}],
        [{"first_take_passed": True, "approved": True, "retakes_used": 0, "total_cost_usd": 0.2, "total_gpu_seconds": 30}],
    )
    assert uplift["deltas"]["first_take_pass_rate_delta"] == pytest.approx(1.0)
    assert uplift["deltas"]["avg_retakes_delta"] == pytest.approx(-2.0)


def test_phase8_ablation_runner_36_clip_matrix_dry_run_and_mock_execution(tmp_path: Path):
    # Canonical 3 scenes x 4 seeds x 3 strategies = 36 clips
    mat = build_round1_matrix()
    assert len(mat) == 36
    assert len({r["scene_id"] for r in mat}) == 3
    assert len({r["seed"] for r in mat}) == 4
    assert len({r["group"] for r in mat}) == 3

    # Phase 5 spatiotemporal ablation matrix
    p5 = build_spatiotemporal_matrix(scene_id="station_turn", seeds=(101, 202))
    assert len(p5) == 8
    assert {r["variant"] for r in p5} == {
        "P5_text_only",
        "P5_denoise_schedule",
        "P5_video_timeline",
        "P5_timeline_and_region",
    }

    # Dry-run full 36-clip matrix with injected deterministic LLM policy
    async def mock_llm(messages: list[dict]) -> str:
        return json.dumps(
            {
                "diffusion": {
                    "flow_shift": 5.5,
                    "text_embed_scale": 1.05,
                    "prompt_blend_mode": "blend",
                    "prompt_blend_curve": "cosine",
                    "prompt_base_weight": 0.5,
                },
                "rationale": "dry-run autonomous strategy",
            }
        )

    dry_rep = asyncio.run(
        run_ablation_suite(
            tmp_path / "ablation_dry",
            provider="mock",
            dry_run=True,
            llm_policy_fn=mock_llm,
        )
    )
    assert dry_rep["matrix_size"] == 36
    assert (tmp_path / "ablation_dry" / "blind_pack" / "blind_manifest.json").is_file()
    assert (tmp_path / "ablation_dry" / "blind_pack" / "blind_key.json").is_file()
    assert (tmp_path / "ablation_dry" / "blind_pack" / "blind_rating_sheet.csv").is_file()

    # Live mock execution on 1 scene x 1 seed x 3 strategies with ExperienceStore
    exp_store = ExperienceStore(tmp_path / "exp_store.json")
    live_rep = asyncio.run(
        run_ablation_suite(
            tmp_path / "ablation_live",
            provider="mock",
            scenes=("station_turn",),
            seeds=(101,),
            max_retakes=1,
            dry_run=False,
            thresholds=ExperimentThresholds(min_pass_score=10.0),
            llm_policy_fn=mock_llm,
            experience_store=exp_store,
        )
    )
    assert live_rep["matrix_size"] == 3
    for row in live_rep["runs"]:
        checkpoint = tmp_path / "ablation_live" / "clips" / row["run_id"] / "result.json"
        assert json.loads(checkpoint.read_text()) == row
    assert set(live_rep["summary"]["group_stats"].keys()) == {
        "A_default",
        "B_fixed_rule",
        "C_llm_autonomous",
    }
    assert live_rep["summary"]["paired_c_vs_b"]["pairs"] == 1


def test_phase3_llm_token_usage_cost_and_thinking_empty_content_handling(monkeypatch):
    """Verify real OpenAI-compatible usage accounting (including thinking tokens) and safe fallback."""
    from realizer.director import complete_chat_with_usage
    from realizer.feedback.director_policy import (
        BudgetGuard,
        LLMDirectorStrategyPolicy,
        estimate_llm_cost_usd,
    )

    # 1. Cost estimation accounts for Gemini thinking tokens (total - prompt)
    cost = estimate_llm_cost_usd(
        "gemini-4-neon",
        {"prompt_tokens": 1000, "completion_tokens": 100, "reasoning_tokens": 400, "total_tokens": 1500},
    )
    # 1000 * 1.25e-6 + 500 * 10.0e-6 = 0.00125 + 0.005 = 0.00625
    assert cost == pytest.approx(0.00625, abs=1e-6)

    # 2. complete_chat_with_usage parses usage and rejects None content (thinking budget exhaustion)
    class _FakeResp:
        def __init__(self, status_code: int, payload: dict):
            self.status_code = status_code
            self._payload = payload
            self.text = json.dumps(payload)

        def json(self):
            return self._payload

    responses = [
        _FakeResp(
            200,
            {
                "choices": [{"finish_reason": "stop", "message": {"content": '{"diffusion": {"flow_shift": 5.2}, "rationale": "ok"}'}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 50, "total_tokens": 650},
            },
        ),
        _FakeResp(
            200,
            {
                "choices": [{"finish_reason": "length", "message": {"content": None}}],
                "usage": {"prompt_tokens": 500, "completion_tokens": 0, "total_tokens": 564},
            },
        ),
    ]

    class _FakeClient:
        def __init__(self, *args, **kwargs):
            pass

        async def __aenter__(self):
            return self

        async def __aexit__(self, *args):
            return False

        async def post(self, *args, **kwargs):
            return responses.pop(0)

    monkeypatch.setattr("realizer.director.httpx.AsyncClient", _FakeClient)
    cfg = Settings(
        llm_base_url="https://example.invalid/v1",
        llm_api_key="not-a-real-key",
        llm_model="gemini-4-neon",
    )
    policy = LLMDirectorStrategyPolicy(cfg, on_failure="fallback_rule")
    budget = BudgetGuard(max_retakes=2, max_total_requests=4, max_llm_cost_usd=0.5)
    base_plan = ShotPlan(prompt="rainy station shot", mode="t2v", duration=6)

    prop_ok = asyncio.run(
        policy.plan_initial(base_plan=base_plan, shot_ir=None, provider="omni", seed=101, budget=budget)
    )
    assert prop_ok.source == "llm"
    assert prop_ok.fallback_triggered is False
    assert prop_ok.plan.flow_shift == pytest.approx(5.2)
    assert prop_ok.llm_usage == {
        "prompt_tokens": 500,
        "completion_tokens": 50,
        "reasoning_tokens": 100,
        "total_tokens": 650,
    }
    assert prop_ok.llm_cost_usd == pytest.approx(0.002125, abs=1e-6)
    assert budget.llm_total_tokens_used == 650

    # Empty content (thinking token exhaustion) must trigger clean fallback instead of AttributeError
    prop_fb = asyncio.run(
        policy.plan_initial(base_plan=base_plan, shot_ir=None, provider="omni", seed=102, budget=budget)
    )
    assert prop_fb.source == "llm_fallback_rule"
    assert prop_fb.fallback_triggered is True
    assert any("empty content" in w for w in prop_fb.warnings)


def test_phase8_release_gate_flags_luma_spike_flicker_regression():
    """Regression: release_gate.no_flicker_regression must fail when mean_luma_spike exceeds allowance."""
    from realizer.experiments.ablation_runner import ExperimentThresholds, summarize_paired_results

    th = ExperimentThresholds(
        min_pass_rate_gain_over_rule=0.05,
        max_allowed_flicker_regression=1.0,
        max_gpu_seconds_per_shot=240.0,
        max_llm_cost_per_shot_usd=0.10,
    )
    runs = [
        {
            "run_id": "s1__B",
            "scene_id": "station_turn",
            "seed": 101,
            "group": "B_fixed_rule",
            "approved": False,
            "first_take_eligible": False,
            "first_take_score": 93.0,
            "final_score": 93.0,
            "final_warp_error": 3.936,
            "final_luma_spike": 6.897,
            "final_seam_psnr_db": 36.2,
            "retakes_used": 1,
            "total_gpu_seconds": 52.0,
            "total_llm_cost_usd": 0.0,
        },
        {
            "run_id": "s1__C",
            "scene_id": "station_turn",
            "seed": 101,
            "group": "C_llm_autonomous",
            "approved": True,
            "first_take_eligible": True,
            "first_take_score": 95.0,
            "final_score": 95.0,
            "final_warp_error": 4.925,  # +0.989 <= 1.0 (OK)
            "final_luma_spike": 9.385,  # +2.488 > 1.0 (REGRESSION!)
            "final_seam_psnr_db": 36.3,
            "retakes_used": 0,
            "total_gpu_seconds": 60.0,
            "total_llm_cost_usd": 0.03,
        },
    ]
    summ = summarize_paired_results(runs, thresholds=th)
    gate = summ["release_gate"]
    assert gate["c_beats_b_pass_rate"] is True
    assert gate["within_cost_ceiling"] is True
    assert gate["warp_error_delta_vs_b"] == pytest.approx(0.989, abs=1e-3)
    assert gate["luma_spike_delta_vs_b"] == pytest.approx(2.488, abs=1e-3)
    assert gate["no_warp_error_regression"] is True
    assert gate["no_luma_spike_regression"] is False
    assert gate["no_flicker_regression"] is False
    assert gate["recommendation"] == "keep_experimental"


def test_phase8_flicker_safe_turbo_guardrails_clamp_and_retake_clear():
    """Verify v2 anti-flicker Turbo guardrails clamp over-stepping/high flow_shift and clear schedule on flicker retake."""
    base_plan = ShotPlan(
        prompt="lighthouse beam sweeping over dark storm sea",
        mode="i2v",
        duration=5,
        first_frame="/tmp/anchor.png",
    )
    settings = Settings(omni_steps=4, omni_flow_shift=6.0)

    # 1. Aggressive LLM output (8 steps, shift=9.5, replace mode, base_weight=0.35, 3 segments)
    async def aggressive_llm(_messages: list[dict]) -> str:
        return json.dumps(
            {
                "diffusion": {
                    "num_inference_steps": 8,
                    "flow_shift": 9.5,
                    "text_embed_scale": 1.25,
                    "prompt_blend_mode": "replace",
                    "prompt_blend_curve": "constant",
                    "prompt_base_weight": 0.35,
                    "prompt_schedule": [
                        {"start": 0.0, "end": 0.33, "weight": 1.0, "prompt": "seg 1"},
                        {"start": 0.33, "end": 0.66, "weight": 1.0, "prompt": "seg 2"},
                        {"start": 0.66, "end": 1.0, "weight": 1.0, "prompt": "seg 3"},
                    ],
                },
                "keep_seed": False,
                "expected_improvement": "test aggressive params",
                "stop_conditions": ["budget_exhausted"],
                "preserve_constraints": ["keep lighthouse"],
                "rationale": "testing guardrail clamping",
            }
        )

    policy = LLMDirectorStrategyPolicy(settings, llm_fn=aggressive_llm, flicker_safe_turbo=True)
    prop = asyncio.run(
        policy.plan_initial(
            base_plan=base_plan,
            shot_ir=None,
            provider="omni",
            seed=101,
            budget=BudgetGuard(),
        )
    )
    assert prop.fallback_triggered is False
    assert prop.policy_version == "group_c_llm_v2_antiflicker"
    assert prop.plan.num_inference_steps == 4
    assert prop.plan.flow_shift == pytest.approx(6.5)
    assert prop.plan.text_embed_scale == pytest.approx(1.08)
    assert prop.plan.prompt_blend_mode == "blend"
    assert prop.plan.prompt_blend_curve == "cosine"
    assert prop.plan.prompt_base_weight >= 0.65
    assert len(prop.plan.prompt_schedule) == 2
    assert prop.plan.prompt_schedule[0]["end"] == prop.plan.prompt_schedule[1]["start"]
    assert any("anti-flicker" in w or "Turbo LoRA guard" in w for w in prop.warnings)

    # 2. Retake after severe luma_spike (> 6.0): must clear prompt_schedule and cap text_embed_scale <= 1.0
    flicker_diag = FailureDiagnosis(
        shot_index=1,
        take_name="take-01",
        passed=False,
        primary_cause="lighting",
        causes=["lighting"],
        metrics={"score": 90.0, "max_luma_spike": 18.4, "warp_error": 5.2},
    )
    retake = asyncio.run(
        policy.plan_retake(
            base_plan=base_plan,
            last_plan=prop.plan,
            last_seed=101,
            next_seed=102,
            diagnosis=flicker_diag,
            history=[{"attempt": 1, "score": 90.0, "signature": strategy_signature(prop.plan)}],
            provider="omni",
            budget=BudgetGuard(max_retakes=2),
        )
    )
    assert retake.fallback_triggered is False
    assert retake.plan.prompt_schedule == []
    assert retake.plan.text_embed_scale <= 1.0
    assert retake.plan.num_inference_steps == 4
    assert any("cleared prompt_schedule" in w for w in retake.warnings)


@pytest.mark.parametrize("steps,enabled,guarded", [(4, True, True), (8, True, False), (4, False, False)])
def test_turbo_retake_scope_and_motion_seed(steps, enabled, guarded):
    async def propose(messages):
        assert ("Anti-flicker" in messages[0]["content"]) == guarded
        return json.dumps({
            "keep_seed": True,
            "diffusion": {
                "num_inference_steps": 2,
                "flow_shift": 7.0,
                "text_embed_scale": 1.2,
                "prompt_schedule": [{"start": 0, "end": 1, "prompt": "rain"}],
            },
        })

    policy = LLMDirectorStrategyPolicy(Settings(omni_steps=steps), llm_fn=propose, flicker_safe_turbo=enabled)
    base = ShotPlan(mode="t2v", duration=5, prompt="rainy station")
    for cause, spike in [("physics", 2.0), ("lighting", 9.0)]:
        diagnosis = FailureDiagnosis(
            shot_index=1, take_name="take-01", passed=False, primary_cause=cause,
            causes=[cause], metrics={"max_luma_spike": spike},
        )
        proposal = asyncio.run(policy.plan_retake(
            base_plan=base, last_plan=base, last_seed=101, next_seed=102,
            diagnosis=diagnosis, history=[{"attempt": 1, "score": 70, "signature": strategy_signature(base)}],
            provider="omni", budget=BudgetGuard(max_retakes=1),
        ))
        assert not proposal.fallback_triggered
        assert proposal.seed == (102 if guarded and cause == "physics" else 101)
        assert proposal.plan.num_inference_steps == (4 if guarded else 2)
        assert bool(proposal.plan.prompt_schedule) == (not guarded or cause == "physics")
        if guarded and cause == "physics":
            assert proposal.plan.prompt_blend_mode == "blend"
            assert proposal.plan.prompt_blend_curve == "cosine"


def test_release_gate_requires_complete_metrics_and_per_shot_budget():
    from realizer.experiments.ablation_runner import summarize_paired_results

    runs = [
        dict(scene_id="station_turn", seed=seed, group=group, approved=group.startswith("C"),
             final_score=95, final_warp_error=2, final_luma_spike=2,
             total_gpu_seconds=50, total_llm_cost_usd=0.01)
        for seed in (101, 202) for group in ("B_fixed_rule", "C_llm_autonomous")
    ]

    def recommendation(rows):
        return summarize_paired_results(rows)["release_gate"]["recommendation"]

    assert recommendation(runs) == "ready_for_holdout_validation"
    assert recommendation(runs[1:]) == "keep_experimental"
    for change in ({"final_luma_spike": None}, {"final_warp_error": None},
                   {"total_gpu_seconds": 200}, {"total_llm_cost_usd": 0.06}):
        assert recommendation([*runs[:-1], {**runs[-1], **change}]) == "keep_experimental"


@pytest.mark.parametrize("route", ["fl2v", "ref2va"])
def test_live_ablation_requires_route_assets(tmp_path, route):
    with pytest.raises(ValueError, match="requires anchor images"):
        asyncio.run(run_ablation_suite(tmp_path, route=route, anchors_dir=tmp_path))


def test_gemini_review_hides_groups_and_checks_both_orders(tmp_path):
    from realizer.experiments.blind_review import review

    rows = []
    for group in ("B_fixed_rule", "C_llm_autonomous"):
        path = tmp_path / f"{group}.mp4"
        path.write_bytes(group[0].encode())
        rows.append(dict(group=group, scene_id="station_turn", seed=101, attempts=[{"clip_path": str(path)}]))
    report = tmp_path / "ablation_report.json"
    report.write_text(json.dumps({"runs": rows}))
    orders = []

    def judge(request):
        import base64

        assert b"B_fixed_rule" not in request.content and b"C_llm_autonomous" not in request.content
        parts = json.loads(request.content)["contents"][0]["parts"]
        order = b"".join(base64.b64decode(p["inlineData"]["data"]) for p in parts if "inlineData" in p)
        orders.append(order)
        vote = json.dumps({"winner": "1", "reason": "first position bias"})
        return httpx.Response(200, json={"candidates": [{"content": {"parts": [{"text": vote}]}}]})

    with httpx.Client(transport=httpx.MockTransport(judge)) as client:
        result = review(report, client, "test")
        assert sorted(orders) == [b"BC", b"CB"]
        assert result["counts"] == {"inconsistent": 1}
        report.write_text(json.dumps({"runs": rows[:1]}))
        with pytest.raises(ValueError, match="paired"):
            review(report, client, "test")
        assert len(orders) == 2
