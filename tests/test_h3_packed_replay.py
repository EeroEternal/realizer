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
from fast_dit import FastH3Transformer
from h3_packed_replay import replay_packed_prompt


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
