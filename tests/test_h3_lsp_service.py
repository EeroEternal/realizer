"""Unit tests for engine/h3_lsp_service.py (checkpoint store, specs, hook, repair)."""

from __future__ import annotations

import sys
from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parent))
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from h3_lsp_service import (
    LspCheckpoint,
    LspCheckpointStore,
    _splice_pcm_window,
    build_labels_from_boxes,
    build_labels_from_track,
    build_person_guide_from_spec,
    capture_pre_step_hook,
    interpolate_box_keyframes,
    parse_audio_window,
    parse_lsp_checkpoint_request,
    parse_optimize_spec,
    run_lsp_repair,
)


def _dummy_ckpt(key: str = "k1") -> LspCheckpoint:
    return LspCheckpoint(
        key=key,
        step_index=1,
        total_steps=4,
        video_shape=(5, 32, 64),
        fps=24,
        nlf=2,
        lh=2,
        lw=4,
        num_audio_latents=2,
        nv=0,
        na=0,
        base_prompt="test prompt",
        model_name="MiniMax-H3",
        partition="transformer",
        task_mode="t2va",
        latents=torch.zeros(4, 96),
        audio_latents=torch.zeros(4, 32),
        prompt_embeds=torch.zeros(1, 2, 16),
        denoiser_input_fields={},
        row_timestep_plan=(),
        scheduler_timesteps=torch.tensor([0.9, 0.6, 0.3, 0.1]),
        scheduler_sigmas=torch.tensor([0.1, 0.4, 0.7, 0.9, 0.0]),
        scheduler_step_index=1,
        audio_scheduler_timesteps=torch.tensor([0.9, 0.6, 0.3, 0.1]),
        audio_scheduler_sigmas=torch.tensor([0.1, 0.4, 0.7, 0.9, 0.0]),
        audio_scheduler_step_index=1,
    )


def test_checkpoint_store_lru_and_delete():
    store = LspCheckpointStore(max_entries=2)
    store.put(_dummy_ckpt("a"))
    store.put(_dummy_ckpt("b"))
    assert store.get("a") is not None  # 'a' becomes MRU
    store.put(_dummy_ckpt("c"))  # evicts 'b'
    assert store.get("b") is None
    assert [m["key"] for m in store.list_meta()] == ["c", "a"]
    assert store.delete("a") is True
    assert store.delete("missing") is False
    assert len(store) == 1


def test_parse_lsp_checkpoint_request_defaults_and_validation():
    assert parse_lsp_checkpoint_request(None, num_steps=24) == (False, 0, "")
    assert parse_lsp_checkpoint_request({"enabled": False}, num_steps=24) == (False, 0, "")
    en, idx, key = parse_lsp_checkpoint_request({"enabled": True}, num_steps=24)
    assert en is True and idx == 8 and key.startswith("lsp-")
    assert parse_lsp_checkpoint_request({"enabled": True, "step_index": 6, "key": "shot20"}, num_steps=24) == (
        True,
        6,
        "shot20",
    )
    for bad in (
        "bad",
        {"enabled": True, "step_index": -1},
        {"enabled": True, "step_index": 24},
        {"enabled": True, "step_index": True},
        {"enabled": True, "key": "../etc"},
        {"enabled": True, "key": "a/b"},
    ):
        with pytest.raises(ValueError):
            parse_lsp_checkpoint_request(bad, num_steps=24)


def test_build_labels_and_person_guide_multi_layer():
    labels_np = build_labels_from_boxes(
        (22, 64, 96),
        start=6,
        stop=19,
        box=[0.33, 0.0, 0.67, 1.0],
        protected_boxes=[[0.0, 0.0, 0.33, 1.0]],
        reference_frame=1,
    )
    assert labels_np.dtype == np.uint8 and labels_np.shape == (22, 64, 96)
    assert (labels_np[1, :, 32:64] == 2).all()
    assert (labels_np[10, :, 32:64] == 1).all()
    assert (labels_np[10, :, 0:32] == 2).all()

    guide = build_person_guide_from_spec(
        {
            "reference_frame": 1,
            "layers": [0, 2, 4],
            "identity": 0.45,
            "mouth": 0.15,
            "mouth_box": [0.33, 0.5, 0.67, 1.0],
        },
        labels=torch.from_numpy(labels_np),
        start=6,
        stop=19,
        video_shape=(22, 64, 96),
        layer_count=6,
    )
    assert guide.layer == (0, 2, 4)
    assert guide.identity == 0.45
    assert guide.mouth == 0.15
    assert (guide.regions == 2).any()


def test_parse_optimize_spec():
    grid = torch.tensor([[[1, 2]], [[1, 2]]], dtype=torch.uint8)
    assert parse_optimize_spec(None, grid=grid) == (False, 0, 0.0, None)
    en, steps, md, goals = parse_optimize_spec(
        {"enabled": True, "steps": 4, "max_delta": 0.05, "identity": 0.5, "motion": 0.25, "protection": 1.0},
        grid=grid,
    )
    assert en is True and steps == 4 and md == 0.05 and goals is not None
    assert goals.identity == 0.5 and goals.motion == 0.25 and goals.protection == 1.0
    for bad in (
        {"enabled": True, "steps": 0},
        {"enabled": True, "steps": 6},
        {"enabled": True, "max_delta": 0.0},
        {"enabled": True, "identity": 1.5},
    ):
        with pytest.raises(ValueError):
            parse_optimize_spec(bad, grid=grid)


def test_capture_pre_step_hook_snapshots_and_restores_class():
    class FakeDenoiser:
        def __call__(self, components, block_state, i, t):
            return components, block_state

    orig_call = FakeDenoiser.__call__
    denoiser = FakeDenoiser()
    pipe = SimpleNamespace(
        patch_size=(1, 2, 2),
        audio_channels=2,
        scheduler=SimpleNamespace(
            timesteps=torch.tensor([0.9, 0.5, 0.1]),
            sigmas=torch.tensor([0.1, 0.5, 0.9, 0.0]),
            step_index=1,
        ),
        audio_scheduler=SimpleNamespace(
            timesteps=torch.tensor([0.9, 0.5, 0.1]),
            sigmas=torch.tensor([0.1, 0.5, 0.9, 0.0]),
            step_index=1,
        ),
        blocks=SimpleNamespace(
            sub_blocks={
                "denoise": SimpleNamespace(
                    sub_blocks={
                        "t2va": SimpleNamespace(
                            sub_blocks={"denoise": SimpleNamespace(sub_blocks={"denoiser": denoiser})}
                        )
                    }
                )
            }
        ),
    )
    state = SimpleNamespace(
        latents=torch.ones(4, 96),
        audio_latents=torch.zeros(4, 32),
        num_condition_video_rows=0,
        num_condition_audio_rows=0,
        prompt_embeds=torch.zeros(1, 2, 16),
        denoiser_input_fields={"token_tags": torch.zeros(10, dtype=torch.long)},
        row_timestep_plan=[(torch.tensor([0.5]), torch.zeros(10, dtype=torch.long))],
    )
    store = LspCheckpointStore(max_entries=2)
    meta = {
        "video_shape": (5, 32, 64),
        "fps": 24,
        "base_prompt": "hello",
        "model_name": "MiniMax-H3",
        "partition": "transformer",
        "task_mode": "t2va",
    }
    with capture_pre_step_hook(pipe, step_index=1, store=store, key="s1", meta=meta) as cap:
        denoiser(pipe, state, 0, torch.tensor(0.9))
        assert "s1" not in cap
        denoiser(pipe, state, 1, torch.tensor(0.5))
        assert "s1" in cap
    assert FakeDenoiser.__call__ is orig_call
    saved = store.get("s1")
    assert saved is not None
    assert saved.video_shape == (5, 32, 64)
    assert saved.step_index == 1


def test_run_lsp_repair_end_to_end_tiny_transformer():
    Scheduler = pytest.importorskip(
        "diffusers.schedulers.scheduling_minimax_h3"
    ).MiniMaxH3Scheduler
    Model = pytest.importorskip(
        "diffusers.models.transformers.transformer_minimax_h3"
    ).MiniMaxH3Transformer3DModel
    from fast_dit import FastH3Transformer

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
        tr = FastH3Transformer(base, None, use_fp8=False, compile_blocks=False).eval()
        sched = Scheduler(shift=3)
        aud_sched = Scheduler(shift=2)
        sched.set_timesteps(4)
        aud_sched.set_timesteps(4)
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
        for vt, at in zip(sched.timesteps, aud_sched.timesteps, strict=True):
            levels = torch.full((10,), vt)
            levels[2:4] = 1
            levels[4:6] = at
            plan.append(torch.unique(levels, return_inverse=True))
        video = torch.randn(5, 96)
        audio = torch.randn(3, 32)
        prompt = torch.randn(1, 2, 16)
        edit = -prompt

    # Advance 1 step so step_index == 1 matches a real mid-denoise snapshot
    with torch.no_grad():
        times, rows = plan[0]
        dv, da = tr(
            hidden_states=video[None],
            audio_hidden_states=audio[None],
            encoder_hidden_states=prompt,
            timestep=times,
            timestep_indices=rows,
            return_dict=False,
            **layout,
        )
        video[1:] = sched.step(dv[0, 1:].float(), sched.timesteps[0], video[1:]).prev_sample
        audio[1:] = aud_sched.step(da[0, 1:].float(), aud_sched.timesteps[0], audio[1:]).prev_sample

    ckpt = LspCheckpoint(
        key="tiny",
        step_index=1,
        total_steps=len(sched.timesteps),
        video_shape=(5, 32, 64),
        fps=24,
        nlf=2,
        lh=2,
        lw=4,
        num_audio_latents=1,
        nv=1,
        na=1,
        base_prompt="orig",
        model_name="MiniMax-H3",
        partition="transformer",
        task_mode="t2va",
        latents=video.clone(),
        audio_latents=audio.clone(),
        prompt_embeds=prompt.clone(),
        denoiser_input_fields=layout,
        row_timestep_plan=tuple(plan),
        scheduler_timesteps=sched.timesteps.clone(),
        scheduler_sigmas=sched.sigmas.clone(),
        scheduler_step_index=sched.step_index,
        audio_scheduler_timesteps=aud_sched.timesteps.clone(),
        audio_scheduler_sigmas=aud_sched.sigmas.clone(),
        audio_scheduler_step_index=aud_sched.step_index,
    )

    class FakeVAE:
        dtype = torch.float32
        config = SimpleNamespace(latents_mean=[0.0] * 24, latents_std=[1.0] * 24)

        def decode(self, lat, return_dict=False):
            return (torch.zeros(1, 3, 5, 32, 64),)

    class FakeAudioVAE:
        dtype = torch.float32
        config = SimpleNamespace(latents_mean=[0.0] * 32, latents_std=[1.0] * 32, sampling_rate=32000)

        def decode(self, lat, return_dict=False):
            return (torch.zeros(2, 1, 6400),)

    fake_pipe = SimpleNamespace(
        patch_size=(1, 2, 2),
        vae_latent_channels=24,
        audio_channels=2,
        pixel_mean=[0.0, 0.0, 0.0],
        pixel_std=[1.0, 1.0, 1.0],
        scheduler=sched,
        audio_scheduler=aud_sched,
    )
    labels = torch.zeros(5, 32, 64, dtype=torch.uint8)
    labels[:, :, :32] = 1
    labels[:, :, 32:] = 2

    rgb, aud, audit = run_lsp_repair(
        ckpt,
        transformer=tr,
        vae=FakeVAE(),
        audio_vae=FakeAudioVAE(),
        pipe=fake_pipe,
        edit_prompt_embeds=edit,
        labels=labels,
        start=0,
        stop=5,
        prompt_scale=2.0,
        optimize_spec={"enabled": True, "steps": 2, "max_delta": 0.02, "protection": 1.0},
        device=torch.device("cpu"),
    )
    assert rgb.shape == (5, 32, 64, 3) and rgb.dtype == np.uint8
    assert aud is not None and aud.shape == (2, 6400)
    assert audit["outside_latent_max_abs"] == 0.0
    assert audit["audio_latent_max_abs"] == 0.0
    assert audit["inside_latent_max_abs"] > 0.0
    assert audit["optimize_enabled"] is True
    assert audit["opt_report"] is not None
    assert audit["audio_unlocked"] is False
    assert audit["outside_audio_latent_max_abs"] == 0.0


def test_dynamic_track_labels_mouth_person_guide_and_pcm_splice():
    shape = (22, 64, 128)
    kfs = [
        {"frame": 0, "box": [0.0, 0.0, 0.25, 1.0]},
        {"frame": 10, "box": [0.25, 0.0, 0.5, 1.0]},
        {"frame": 14, "occluded": True},
        {"frame": 16, "box": [0.5, 0.0, 0.75, 1.0]},
        {"frame": 21, "box": [0.75, 0.0, 1.0, 1.0]},
    ]
    track = interpolate_box_keyframes(kfs, frames=22, width=128, height=64)
    assert track[0] == (0, 0, 32, 64)
    assert track[5][0] == 16  # midpoint between 0 and 32
    assert track[14] is None  # occluded

    labels_np = build_labels_from_track(
        shape,
        start=4,
        stop=22,
        box_keyframes=kfs,
        reference_frame=0,
    )
    assert labels_np.shape == shape and labels_np.dtype == np.uint8
    assert (labels_np[0, :, :32] == 2).all()
    assert (labels_np[10, :, 32:64] == 1).all()
    assert (labels_np[14] == 1).sum() == 0  # occluded frame not editable
    assert (labels_np[21, :, 96:128] == 1).all()

    mouth_kfs = [
        {"frame": 0, "box": [0.02, 0.55, 0.22, 0.95]},
        {"frame": 10, "box": [0.27, 0.55, 0.47, 0.95]},
        {"frame": 21, "box": [0.77, 0.55, 0.97, 0.95]},
    ]
    guide = build_person_guide_from_spec(
        {
            "reference_frame": 0,
            "layers": [8, 12],
            "identity": 0.5,
            "mouth": 0.35,
            "mouth_keyframes": mouth_kfs,
        },
        labels=torch.from_numpy(labels_np),
        start=4,
        stop=22,
        video_shape=shape,
        layer_count=20,
    )
    assert (guide.regions == 2).any()
    assert (guide.regions == 1).any()

    assert parse_audio_window(None, unlock_audio=False, start=4, stop=20, frames=22) is None
    assert parse_audio_window(None, unlock_audio=True, start=4, stop=20, frames=22) == (4, 20)
    assert parse_audio_window([6, 18], unlock_audio=False, start=4, stop=20, frames=22) == (6, 18)
    with pytest.raises(ValueError):
        parse_audio_window([18, 6], unlock_audio=False, start=4, stop=20, frames=22)

    ref_pcm = np.zeros((2, 32000), dtype=np.float32)
    edit_pcm = np.ones((2, 32000), dtype=np.float32)
    spliced = _splice_pcm_window(ref_pcm, edit_pcm, frames=22, audio_window=(6, 16), sample_rate=32000, fade_ms=20.0)
    # Outside window is bit-exact reference (0.0), interior is edited (1.0)
    assert float(np.max(np.abs(spliced[:, :4000]))) == 0.0
    assert float(np.max(np.abs(spliced[:, 28000:]))) == 0.0
    assert float(np.min(spliced[:, 12000:20000])) == 1.0


def test_run_lsp_repair_joint_audio_video_dialogue_window():
    Scheduler = pytest.importorskip(
        "diffusers.schedulers.scheduling_minimax_h3"
    ).MiniMaxH3Scheduler
    Model = pytest.importorskip(
        "diffusers.models.transformers.transformer_minimax_h3"
    ).MiniMaxH3Transformer3DModel
    from fast_dit import FastH3Transformer

    # 2 channels x 4 audio latents = 8 generated audio rows (+ 1 condition audio row = 9)
    # Video: 4 generated rows (+ 1 condition row = 5), text: 2 rows -> total 16 tokens
    with torch.random.fork_rng(devices=[]):
        torch.random.default_generator.manual_seed(2027)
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
        tr = FastH3Transformer(base, None, use_fp8=False, compile_blocks=False).eval()
        sched = Scheduler(shift=3)
        aud_sched = Scheduler(shift=2)
        sched.set_timesteps(4)
        aud_sched.set_timesteps(4)
        pos = torch.zeros(16, 3)
        pos[12:, 0] = torch.tensor([0, 0, 1, 1])
        pos[12:, 2] = torch.tensor([0, 1, 0, 1])
        layout = {
            "position_ids": pos,
            "token_tags": torch.tensor([0, 0, 1, 2, 2, 2, 2, 2, 2, 2, 2, 2, 1, 1, 1, 1]),
            "text_indices": torch.arange(2),
            "video_indices": torch.tensor([2, 12, 13, 14, 15]),
            "audio_indices": torch.arange(3, 12),
        }
        plan = []
        for vt, at in zip(sched.timesteps, aud_sched.timesteps, strict=True):
            levels = torch.full((16,), vt)
            levels[2:4] = 1
            levels[4:12] = at
            plan.append(torch.unique(levels, return_inverse=True))
        video = torch.randn(5, 96)
        audio = torch.randn(9, 32)
        prompt = torch.randn(1, 2, 16)
        edit = -prompt

    with torch.no_grad():
        times, rows = plan[0]
        dv, da = tr(
            hidden_states=video[None],
            audio_hidden_states=audio[None],
            encoder_hidden_states=prompt,
            timestep=times,
            timestep_indices=rows,
            return_dict=False,
            **layout,
        )
        video[1:] = sched.step(dv[0, 1:].float(), sched.timesteps[0], video[1:]).prev_sample
        audio[1:] = aud_sched.step(da[0, 1:].float(), aud_sched.timesteps[0], audio[1:]).prev_sample

    ckpt = LspCheckpoint(
        key="tiny-av",
        step_index=1,
        total_steps=len(sched.timesteps),
        video_shape=(5, 32, 64),
        fps=24,
        nlf=2,
        lh=2,
        lw=4,
        num_audio_latents=4,
        nv=1,
        na=1,
        base_prompt="orig",
        model_name="MiniMax-H3",
        partition="transformer",
        task_mode="t2va",
        latents=video.clone(),
        audio_latents=audio.clone(),
        prompt_embeds=prompt.clone(),
        denoiser_input_fields=layout,
        row_timestep_plan=tuple(plan),
        scheduler_timesteps=sched.timesteps.clone(),
        scheduler_sigmas=sched.sigmas.clone(),
        scheduler_step_index=sched.step_index,
        audio_scheduler_timesteps=aud_sched.timesteps.clone(),
        audio_scheduler_sigmas=aud_sched.sigmas.clone(),
        audio_scheduler_step_index=aud_sched.step_index,
    )

    class FakeVAE:
        dtype = torch.float32
        config = SimpleNamespace(latents_mean=[0.0] * 24, latents_std=[1.0] * 24)

        def decode(self, lat, return_dict=False):
            return (torch.zeros(1, 3, 5, 32, 64),)

    class FakeAudioVAE:
        dtype = torch.float32
        config = SimpleNamespace(latents_mean=[0.0] * 32, latents_std=[1.0] * 32, sampling_rate=32000)

        def decode(self, lat, return_dict=False):
            # Vary decoded waveform deterministically with latent mean
            val = lat.mean().item()
            return (torch.full((2, 1, 6400), val),)

    fake_pipe = SimpleNamespace(
        patch_size=(1, 2, 2),
        vae_latent_channels=24,
        audio_channels=2,
        pixel_mean=[0.0, 0.0, 0.0],
        pixel_std=[1.0, 1.0, 1.0],
        scheduler=sched,
        audio_scheduler=aud_sched,
    )
    labels = torch.zeros(5, 32, 64, dtype=torch.uint8)
    labels[:, :, :32] = 1
    labels[:, :, 32:] = 2

    # Unlock ONLY frames [2, 4) -> audio latents [1..3) unlocked, 0 and 3 strictly frozen!
    rgb, aud, audit = run_lsp_repair(
        ckpt,
        transformer=tr,
        vae=FakeVAE(),
        audio_vae=FakeAudioVAE(),
        pipe=fake_pipe,
        edit_prompt_embeds=edit,
        labels=labels,
        start=0,
        stop=5,
        prompt_scale=2.0,
        optimize_spec={"enabled": True, "steps": 2, "max_delta": 0.02, "protection": 1.0},
        audio_window=(2, 4),
        device=torch.device("cpu"),
    )
    assert rgb.shape == (5, 32, 64, 3)
    assert aud is not None and aud.shape == (2, 6400)
    assert audit["audio_unlocked"] is True
    assert audit["audio_window"] == [2, 4]
    assert 0 < audit["editable_audio_tokens"] < 8
    assert audit["outside_latent_max_abs"] == 0.0
    assert audit["inside_latent_max_abs"] > 0.0
    assert audit["outside_audio_latent_max_abs"] == 0.0
    assert audit["inside_audio_latent_max_abs"] > 0.0
    assert audit["optimize_enabled"] is True
