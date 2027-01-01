import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
Scheduler = pytest.importorskip(
    "diffusers.schedulers.scheduling_minimax_h3"
).MiniMaxH3Scheduler
Model = pytest.importorskip(
    "diffusers.models.transformers.transformer_minimax_h3"
).MiniMaxH3Transformer3DModel
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from fast_dit import FastH3Transformer, _mix_video_references
from h3_latent_opt import optimize_local
from h3_lsp_program import Limits, execute_program
from h3_packed_replay import PersonGuide, replay_packed_prompt


@pytest.fixture
def packed(request):
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(1947)
        base = Model(
            num_attention_heads=2,
            attention_head_dim=16,
            hidden_size=32,
            num_layers=1,
            num_refiner_layers=1,
            ffn_dim=64,
            text_dim=16,
            freq_dim=16,
            time_embed_hidden_dim=32,
            time_embed_dim=16,
            rope_freq_dim=2,
        )
        model = FastH3Transformer(
            base, None, use_fp8=False, compile_blocks=False
        ).eval()
        video, audio = Scheduler(shift=3), Scheduler(shift=2)
        for scheduler in (video, audio):
            scheduler.set_timesteps(4)
        pos = torch.zeros(10, 3)
        pos[6:, 0] = torch.tensor([0, 0, 1, 1])
        pos[6:, 2] = torch.tensor([0, 1, 0, 1])
        layout = {
            "position_ids": pos,
            "token_tags": torch.tensor([0, 0, 1, 2, 2, 2, 1, 1, 1, 1]),
            "text_indices": torch.arange(2),
            "video_indices": torch.tensor([2, 6, 7, 8, 9]),
            "audio_indices": torch.arange(3, 6),
        }
        plan = []
        for vt, at in zip(video.timesteps, audio.timesteps, strict=True):
            levels = torch.full((10,), vt)
            levels[2:4] = 1
            levels[4:6] = at
            plan.append(torch.unique(levels, return_inverse=True))
        torch.random.default_generator.manual_seed(getattr(request, "param", 1947))
        state = SimpleNamespace(
            latents=torch.randn(5, 96),
            audio_latents=torch.randn(3, 32),
            num_condition_video_rows=1,
            num_condition_audio_rows=1,
            prompt_embeds=torch.randn(1, 2, 16),
            attention_kwargs=None,
            row_timestep_plan=plan,
            denoiser_input_fields=layout,
        )
        labels = torch.zeros(5, 32, 64, dtype=torch.uint8)
        labels[:, :, :32] = 1
        return {
            "transformer": model,
            "block_state": state,
            "scheduler": video,
            "audio_scheduler": audio,
            "labels": labels,
            "video_shape": tuple(labels.shape),
            "start": 0,
            "stop": 5,
            "edit_prompt_embeds": -state.prompt_embeds,
            "index": 1,
        }


@torch.no_grad()
def advance(run, i):
    state = run["block_state"]
    times, rows = state.row_timestep_plan[i]
    dv, da = run["transformer"](
        hidden_states=state.latents[None],
        audio_hidden_states=state.audio_latents[None],
        encoder_hidden_states=state.prompt_embeds,
        timestep=times,
        timestep_indices=rows,
        return_dict=False,
        **state.denoiser_input_fields,
    )
    for key, x, velocity in (
        ("scheduler", state.latents, dv),
        ("audio_scheduler", state.audio_latents, da),
    ):
        sched = run[key]
        x[1:] = sched.step(
            velocity[0, 1:].float(), sched.timesteps[i], x[1:]
        ).prev_sample


@pytest.mark.parametrize("packed", [1947, 1948, 1949], indirect=True)
def test_prompt_replay_matches_live_fast_transformer(packed):
    advance(packed, 0)
    state = packed["block_state"]
    video, audio = state.latents.clone(), state.audio_latents.clone()
    ref, local = replay_packed_prompt(**packed)
    _, noop = replay_packed_prompt(
        **{**packed, "edit_prompt_embeds": state.prompt_embeds}
    )
    assert torch.equal(video, state.latents)
    assert torch.equal(audio, state.audio_latents)
    assert packed["scheduler"].step_index == packed["audio_scheduler"].step_index == 1
    for i in range(1, len(state.row_timestep_plan)):
        advance(packed, i)
    for expected, actual, unchanged in zip(
        (state.latents[1:], state.audio_latents[1:]), ref, noop, strict=True
    ):
        assert torch.equal(expected, actual)
        assert torch.equal(expected, unchanged)
    assert torch.equal(local[1], ref[1])
    assert torch.equal(local[0][1::2], ref[0][1::2])
    assert not torch.equal(local[0][::2], ref[0][::2])


def test_reject_misaligned_inputs(packed):
    with pytest.raises(ValueError, match="edit prompt"):
        replay_packed_prompt(
            **{**packed, "edit_prompt_embeds": packed["edit_prompt_embeds"][:, :1]}
        )
    with pytest.raises(ValueError, match="position order"):
        replay_packed_prompt(
            **{
                **packed,
                "video_shape": (5, 64, 32),
                "labels": packed["labels"].transpose(1, 2),
            }
        )
    advance(packed, 0)
    packed["block_state"].row_timestep_plan[-1][0].add_(1)
    with pytest.raises(ValueError, match="row plan"):
        replay_packed_prompt(**packed)


@pytest.mark.parametrize("packed", [1947, 1948, 1949], indirect=True)
def test_retake_matches_independent_full_mask_replay(packed):
    advance(packed, 0)
    packed["stop"] = 2
    original, local, retake = replay_packed_prompt(**packed, include_retake=True)
    expected_pair = replay_packed_prompt(**packed)
    _, full = replay_packed_prompt(
        **{**packed, "labels": torch.ones_like(packed["labels"]), "stop": 5}
    )
    for actual, expected in zip(
        (original, local, retake), (*expected_pair, full), strict=True
    ):
        assert torch.equal(actual[0], expected[0])
        assert torch.equal(actual[1], original[1])
    assert torch.equal(local[0][1:], original[0][1:])
    assert not torch.equal(retake[0][1], original[0][1])
    assert not torch.equal(retake[0][2:], original[0][2:])


@pytest.fixture
def tracked(packed):
    packed["labels"][:2] = 2
    packed["labels"][2:] = 1
    packed["start"] = 2
    state = packed["block_state"]
    packed["edit_prompt_embeds"] = state.prompt_embeds
    state.attention_kwargs = {"text_embed_scale": 1.0}
    advance(packed, 0)
    return torch.tensor([[[1, 2]], [[2, 1]]], dtype=torch.uint8)


def test_person_attention_uses_only_matching_packed_rows(packed, tracked):
    guide = PersonGuide(tracked, 0, 0, identity=0.25, mouth=0.5)
    refs = guide.prepare(packed["labels"], 2, 5, torch.arange(6, 10), 1)[0]
    v = torch.arange(10.0).reshape(1, 1, 10, 1)
    out = _mix_video_references(torch.zeros_like(v), v, v, v, refs)
    assert out.flatten().tolist() == [0.0] * 8 + [3.5, 1.5]


@pytest.mark.parametrize("packed", [1947, 1948, 1949], indirect=True)
def test_person_guide_is_local_and_branch_isolated(packed, tracked):
    baseline, _ = replay_packed_prompt(**packed)
    for identity, mouth, changed in [
        (0, 0, []),
        (0.3, 0, [3]),
        (0, 0.4, [2]),
        (0.3, 0.4, [2, 3]),
    ]:
        ref, local = replay_packed_prompt(
            **packed, person_guide=PersonGuide(tracked, 0, 0, identity, mouth)
        )
        assert torch.equal(ref[0], baseline[0])
        assert torch.equal(ref[1], baseline[1])
        assert torch.equal(local[1], baseline[1])
        assert torch.equal(local[0][:2], baseline[0][:2])
        # Subsequent global attention can spread changes among editable cells.
        for row in changed:
            assert not torch.equal(local[0][row], ref[0][row])
        if not changed:
            assert torch.equal(local[0], ref[0])
    assert packed["block_state"].attention_kwargs == {"text_embed_scale": 1.0}


@pytest.mark.parametrize(
    "field,value",
    [
        ("identity", float("nan")),
        ("mouth", -0.1),
        ("identity", 1.01),
        ("layer", 1),
        ("reference_bin", -1),
        ("reference_bin", True),
        ("regions", torch.ones(2, 2, 1, dtype=torch.uint8)),
        ("regions", torch.full((2, 1, 2), 3, dtype=torch.uint8)),
    ],
)
def test_person_guide_validation(packed, tracked, field, value):
    kwargs = {"regions": tracked, "reference_bin": 0, "layer": 0, "identity": 0.3}
    kwargs[field] = value
    with pytest.raises(ValueError):
        replay_packed_prompt(**packed, person_guide=PersonGuide(**kwargs))


def test_person_guide_rejects_occlusion_and_retake(packed, tracked):
    guide = PersonGuide(tracked, 0, 0, identity=0.3)
    with pytest.raises(ValueError, match="retake"):
        replay_packed_prompt(**packed, person_guide=guide, include_retake=True)
    packed["labels"][0, 0, 0] = 3
    with pytest.raises(ValueError, match="protected"):
        replay_packed_prompt(**packed, person_guide=guide)
    packed["labels"][0, 0, 0] = 2
    packed["labels"][4, 0, -1] = 3
    with pytest.raises(ValueError, match="editable target"):
        replay_packed_prompt(**packed, person_guide=guide)


@pytest.mark.parametrize("identity,mouth,row", [(0.3, 0, 3), (0, 0.4, 2)])
def test_last_step_single_layer_changes_only_selected_row(
    packed, tracked, identity, mouth, row
):
    last = len(packed["scheduler"].timesteps) - 1
    for i in range(1, last):
        advance(packed, i)
    packed["index"] = last
    ref, local = replay_packed_prompt(
        **packed, person_guide=PersonGuide(tracked, 0, 0, identity, mouth)
    )
    assert (local[0] != ref[0]).any(dim=1).nonzero().flatten().tolist() == [row]


@pytest.mark.parametrize("packed", [1947, 1948, 1949], indirect=True)
@torch.inference_mode()
def test_optimize_replay_without_model_gradients(packed):
    advance(packed, 0)
    reference, local = replay_packed_prompt(**packed)
    before = local[0].clone()
    (video, audio), report = optimize_local(
        reference,
        local,
        labels=packed["labels"],
        video_shape=packed["video_shape"],
        start=0,
        stop=5,
        max_delta=0.01,
    )
    assert torch.equal(local[0], before)
    assert torch.equal(video[1::2], reference[0][1::2])
    assert torch.equal(audio, reference[1])
    assert audio.data_ptr() != local[1].data_ptr()
    assert all(p.grad is None for p in packed["transformer"].parameters())
    assert report["boundary_after"] < report["boundary_before"]
    assert 0 < report["actual_max_delta"] <= 0.01
    assert report["elapsed_seconds"] > 0
    assert report["cuda_peak_allocated_bytes"] is None


def _program_run(packed):
    run = packed.copy()
    run["regions"] = {"face": run.pop("labels")}
    run["limits"] = Limits(6, max_steps=3, max_delta=0.01)
    return run


@pytest.mark.parametrize("packed", [1947, 1948, 1949], indirect=True)
@torch.inference_mode()
def test_program_matches_explicit_replay_and_optimization(packed):
    advance(packed, 0)
    plan = {
        "op": "local_prompt_smooth",
        "region": "face",
        "start": 0,
        "stop": 5,
        "strength": 1,
        "predictions": 6,
        "steps": 3,
        "max_delta": 0.01,
    }
    predictions = []
    with packed["transformer"].register_forward_pre_hook(
        lambda module, args: predictions.append(1)
    ):
        ref, local, candidate, audit = execute_program(
            json.dumps(plan), **_program_run(packed)
        )
    expected = replay_packed_prompt(**packed)
    optimized, report = optimize_local(
        *expected,
        labels=packed["labels"],
        video_shape=packed["video_shape"],
        start=0,
        stop=5,
        steps=3,
        max_delta=0.01,
    )
    for actual, wanted in zip(
        (ref, local, candidate), (*expected, optimized), strict=True
    ):
        assert torch.equal(actual[0], wanted[0])
        assert torch.equal(actual[1], expected[0][1])
    assert json.loads(json.dumps(audit, allow_nan=False))["program"] == plan
    assert audit["optimization"]["losses"] == report["losses"]
    assert audit["predictions"] == len(predictions) == 4
    assert audit["editable_tokens"] == 2


def test_program_narrows_scope_and_blends_prompt(packed):
    advance(packed, 0)
    run = _program_run(packed)
    run["regions"]["right"] = 1 - packed["labels"]
    plan = {
        "op": "local_prompt",
        "region": "right",
        "start": 2,
        "stop": 5,
        "strength": 0.5,
        "predictions": 6,
    }
    ref, local, candidate, audit = execute_program(json.dumps(plan), **run)
    expected = replay_packed_prompt(
        **{
            **packed,
            "labels": run["regions"]["right"],
            "start": 2,
            "edit_prompt_embeds": torch.zeros_like(packed["edit_prompt_embeds"]),
        }
    )
    assert candidate is None and "optimization" not in audit
    assert audit["editable_tokens"] == 1
    assert torch.equal(local[0], expected[1][0])
    assert torch.equal(local[0][:3], ref[0][:3])
    assert not torch.equal(local[0][3], ref[0][3])
    assert torch.equal(local[1], ref[1])


@pytest.mark.parametrize("packed", [1947, 1948, 1949], indirect=True)
def test_joint_losses_on_packed_replay(packed):
    from h3_latent_losses import LatentGoals

    packed["labels"][:, :, 32:] = 2
    advance(packed, 0)
    reference, local = replay_packed_prompt(**packed)
    mask = torch.tensor([[[True, False]]] * 2)
    axis = torch.zeros(96)
    axis[0] = 1
    goals = LatentGoals(
        identity=0.5,
        lip_sync=0.01,
        motion=0.25,
        geometry=0.25,
        protection=1,
        face=mask,
        mouth=mask,
        lip_axis=axis,
        lip_target=reference[0][::2, 0].float(),
        geometry_pairs=torch.tensor([[0, 2]]),
    )
    (video, audio), report = optimize_local(
        reference,
        local,
        labels=packed["labels"],
        video_shape=packed["video_shape"],
        start=0,
        stop=5,
        max_delta=0.01,
        goals=goals,
    )
    assert report["losses"][-1] < report["losses"][0]
    assert report["boundary_after"] <= report["boundary_before"]
    assert 0 < report["actual_max_delta"] <= 0.01
    assert torch.equal(video[1::2], reference[0][1::2])
    assert torch.equal(audio, reference[1])
    assert all(p.grad is None for p in packed["transformer"].parameters())


@torch.inference_mode()
def test_shot_iteration_uses_actual_cost_and_retains_optimized_best(packed):
    from h3_lsp_iteration import Review, iterate_shot

    advance(packed, 0)
    run = _program_run(packed)
    plan = {
        "op": "local_prompt",
        "region": "face",
        "start": 0,
        "stop": 5,
        "strength": 1,
        "predictions": 6,
    }
    smooth = json.dumps(
        plan | {"op": "local_prompt_smooth", "steps": 3, "max_delta": 0.01}
    )
    original, local, optimized, _ = execute_program(smooth, **run)
    assert not torch.equal(local[0], optimized[0])
    scores = iter([0.6, 0.95])
    calls = []
    with packed["transformer"].register_forward_pre_hook(
        lambda module, args: calls.append(1)
    ):
        result = iterate_shot(
            original,
            [json.dumps(plan), smooth, "invalid"],
            baseline_score=0.1,
            baseline_quality=0.9,
            target=0.9,
            prediction_budget=8,
            review=lambda _: Review(next(scores), 0.9, (True,)),
            **run,
        )
    assert result.audit["stop_reason"] == "target"
    assert result.audit["best_round"] == 2
    assert result.audit["predictions"] == len(calls) == 8
    assert "optimization" in result.audit["rounds"][1]
    assert torch.equal(result.original[0], original[0])
    assert torch.equal(result.best[0], optimized[0])
    assert torch.equal(result.best[1], original[1])


def test_person_guide_multi_layer_and_validation(packed, tracked):
    guide = PersonGuide(tracked, 0, (0, 2, 4), identity=0.25, mouth=0.5)
    prepared = guide.prepare(packed["labels"], 2, 5, torch.arange(6, 10), 5)
    assert set(prepared.keys()) == {0, 2, 4}
    assert prepared[0] is prepared[2] is prepared[4]
    assert len(prepared[0]) == 2
    for bad_layer in ([], (), (0, 0), (True,), (0, 5), (-1, 0), "0"):
        bad = PersonGuide(tracked, 0, bad_layer, identity=0.25)
        with pytest.raises(ValueError, match="layer"):
            bad.prepare(packed["labels"], 2, 5, torch.arange(6, 10), 5)


def test_prompt_scale_amplifies_local_edit_and_validates(packed):
    advance(packed, 0)
    ref1, local1 = replay_packed_prompt(**packed, prompt_scale=1.0)
    ref2, local2 = replay_packed_prompt(**packed, prompt_scale=2.5)
    assert torch.equal(ref1[0], ref2[0])
    assert torch.equal(ref1[1], ref2[1])
    assert torch.equal(local2[0][1::2], ref2[0][1::2])
    assert torch.equal(local2[1], ref2[1])
    assert not torch.equal(local2[0][::2], local1[0][::2])
    for bad in (0, -1.0, 4.1, float("nan"), float("inf"), True):
        with pytest.raises(ValueError, match="prompt_scale"):
            replay_packed_prompt(**packed, prompt_scale=bad)
