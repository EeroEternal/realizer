from __future__ import annotations

import asyncio
import datetime
import io
import json
import os
import subprocess
import tempfile
import time
from collections import OrderedDict
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import numpy as np
import soundfile as sf
import torch
import torch.distributed as dist
import uvicorn
from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3ModularPipeline, MiniMaxH3Transformer3DModel
from fastapi import FastAPI, File, Form, HTTPException, UploadFile
from fastapi.responses import Response
from PIL import Image
from safetensors import safe_open
from transformers import Qwen3VLForConditionalGeneration

from h3_profiles import profile
from h3_lsp_service import (
    LspCheckpointStore,
    build_labels_from_boxes,
    build_labels_from_track,
    build_person_guide_from_spec,
    capture_pre_step_hook,
    parse_audio_window,
    parse_lsp_checkpoint_request,
    run_lsp_repair,
)
from fast_dit import (
    CONTROL_PROTOCOL_VERSION,
    DenoiseCheckpointManager,
    DiffusionControlState,
    FastH3Transformer,
    compute_h3_x0_pred,
    compute_plan_digest,
    fuse_minimax_h3_lora,
    gather_vae_tiles,
    parse_attention_biases,
    parse_layer_controls,
    parse_prompt_schedule,
    parse_spatial_region_rules,
    parse_video_timeline_rules,
    verify_worker_plan_digest,
)

MODEL_ROOT = os.environ.get("H3_MODEL_ROOT", "/models/MiniMax-H3")
PROFILE = profile(os.environ)
LORA_PATH = PROFILE.lora
ADAPTER = os.environ.get("H3_HEAD_ADAPTER")
CAMERA_PATH = os.environ.get("H3_CAMERA_ADAPTER")
LAYER_PATHS = [p for p in os.environ.get("H3_LAYER_LORA", "").split(os.pathsep) if p]
RAY_PATH = os.environ.get("H3_LAYER_CAMERA")
PROFILE.validate_adapters(LAYER_PATHS, CAMERA_PATH, RAY_PATH)
REFINER_PATH = os.environ.get("H3_REFINER")
if REFINER_PATH and PROFILE.reference:
    raise ValueError("H3_REFINER requires H3_PARTITION=fl2va")
ACTOR_PATH = os.environ.get("H3_ACTOR_MEMORY")
if ACTOR_PATH and PROFILE.reference:
    raise ValueError("H3_ACTOR_MEMORY requires H3_PARTITION=fl2va")
PORT = int(os.environ.get("H3_PORT", "8003"))
USE_FP8 = os.environ.get("H3_USE_FP8", "1") == "1"
COMPILE_BLOCKS = os.environ.get("H3_COMPILE", "1") == "1"
ENGINE_VERSION = "fast_h3_profiles_v1"

# The optional CPU group handles only commands. Latents, model activations
# and VAE tiles continue to use the default NCCL process group.
_command_group = None


def _command(objects):
    dist.broadcast_object_list(objects, src=0, group=_command_group)


class _MidPreviewAbort(Exception):
    """Internal control-flow signal when Phase 7 mid-preview aborts an unhealthy generation early."""

    def __init__(self, preview_info: dict[str, Any]) -> None:
        super().__init__("aborted by mid-denoising preview")
        self.preview_info = preview_info


def parallel_vae_decode(local_vae: AutoencoderKLMiniMaxH3, latents: torch.Tensor, rank: int, world_size: int) -> torch.Tensor | None:
    """Decode (1, C, T, H, W) latents in parallel across 8 GPUs using a 2x4 spatial grid with overlap."""
    if world_size != 8:
        if rank != 0:
            return None
        return local_vae.decode(latents, return_dict=False)[0]

    _, _, _, H, W = latents.shape
    cols = 4
    r_idx, c_idx = rank // cols, rank % cols
    ov = 4

    h_splits = [0, H // 2, H]
    w_splits = [0, W // 4, W // 2, (3 * W) // 4, W]

    h0, h1 = h_splits[r_idx], h_splits[r_idx + 1]
    w0, w1 = w_splits[c_idx], w_splits[c_idx + 1]

    ih0, ih1 = max(0, h0 - ov), min(H, h1 + ov)
    iw0, iw1 = max(0, w0 - ov), min(W, w1 + ov)

    tile_in = latents[:, :, :, ih0:ih1, iw0:iw1].contiguous()
    with torch.no_grad():
        tile_out = local_vae.decode(tile_in, return_dict=False)[0]

    sh = tile_out.shape[-2] // tile_in.shape[-2]
    sw = tile_out.shape[-1] // tile_in.shape[-1]
    ch0, ch1 = (h0 - ih0) * sh, (h1 - ih0) * sh
    cw0, cw1 = (w0 - iw0) * sw, (w1 - iw0) * sw
    crop = tile_out[:, :, :, ch0:ch1, cw0:cw1].contiguous()

    heights = [(b - a) * sh for a, b in zip(h_splits, h_splits[1:])]
    widths = [(b - a) * sw for a, b in zip(w_splits, w_splits[1:])]
    return gather_vae_tiles(crop, rank, heights, widths)


class DistributedVAEProxy(torch.nn.Module):
    def __init__(self, local_vae: AutoencoderKLMiniMaxH3, rank: int, world_size: int) -> None:
        super().__init__()
        self.local_vae = local_vae
        self.config = local_vae.config
        self.dtype = local_vae.dtype
        self.device = local_vae.device
        self.rank = rank
        self.world_size = world_size
        self.decode_time_s = 0.0

    def __getattr__(self, name: str):
        try:
            return super().__getattr__(name)
        except AttributeError:
            return getattr(self.local_vae, name)

    def decode(self, latents: torch.Tensor, return_dict: bool = False):
        if self.world_size > 1:
            meta = (list(latents.shape), str(latents.dtype).replace("torch.", ""))
            _command([("VAE", meta, False)])
            dist.broadcast(latents.contiguous(), src=0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = parallel_vae_decode(self.local_vae, latents, self.rank, self.world_size)
        torch.cuda.synchronize()
        self.decode_time_s += time.perf_counter() - t0
        return (out,)


class _PreviewSchedulerProxy:
    """Opt-in Phase 7 scheduler wrapper that captures checkpoints and evaluates x0_pred previews.

    Only installed during a request when `mid_preview_config.enabled` is True;
    the baseline pipeline scheduler is completely untouched otherwise.
    """

    def __init__(
        self,
        base_scheduler: Any,
        *,
        proxy: DistributedDiTProxy,
        vae: AutoencoderKLMiniMaxH3,
        config: dict[str, Any],
        device: torch.device,
        world_size: int,
        num_layers: int,
    ) -> None:
        self._base = base_scheduler
        self._proxy = proxy
        self._vae = vae
        self._cfg = dict(config)
        self._device = device
        self._world_size = world_size
        self._num_layers = num_layers
        self.ckpt_mgr = DenoiseCheckpointManager(max_checkpoints=4)
        self.events: list[dict[str, Any]] = []
        self.preview_overhead_s = 0.0
        self._step_counter = 0

    def __getattr__(self, name: str):
        return getattr(self._base, name)

    def _assess_x0_preview(self, x0_packed: torch.Tensor, step_idx: int) -> dict[str, Any]:
        """Compute low-cost latent/x0 statistics (and optional 1-frame VAE preview) on rank 0."""
        t0 = time.perf_counter()
        x0_f = x0_packed.detach().float()
        lat_mean = float(x0_f.mean().item())
        lat_std = float(x0_f.std().item())
        lat_abs_max = float(x0_f.abs().max().item())
        finite = bool(torch.isfinite(x0_f).all().item())
        # Measure spatial/row energy variation as composition structure proxy
        diff_energy = float((x0_f[1:] - x0_f[:-1]).abs().mean().item()) if x0_f.shape[0] > 1 else 0.0
        comp_score = round(min(100.0, max(0.0, (lat_std * 45.0) + (diff_energy * 35.0))), 2) if finite else 0.0
        elapsed = time.perf_counter() - t0
        self.preview_overhead_s += elapsed
        return {
            "step_index": step_idx,
            "latent_mean": round(lat_mean, 4),
            "latent_std": round(lat_std, 4),
            "latent_abs_max": round(lat_abs_max, 4),
            "finite": finite,
            "composition_score": comp_score,
            "preview_overhead_s": round(elapsed, 4),
        }

    def step(self, model_output: torch.Tensor, timestep: float | torch.Tensor, sample: torch.Tensor, return_dict: bool = True):
        step_idx = self._step_counter
        self._step_counter += 1
        ckpt_steps = set(int(s) for s in (self._cfg.get("checkpoint_steps") or [1]))

        if step_idx in ckpt_steps:
            t_val = float(timestep.item()) if isinstance(timestep, torch.Tensor) else float(timestep)
            x0_pred = compute_h3_x0_pred(sample, model_output, t_val)
            assessment = self._assess_x0_preview(x0_pred, step_idx)

            ckpt_id = f"step-{step_idx}"
            raw_ts = getattr(self._base, "timesteps", None)
            raw_sig = getattr(self._base, "sigmas", None)
            ckpt = self.ckpt_mgr.capture(
                checkpoint_id=ckpt_id,
                step_index=step_idx,
                latents=sample,
                scheduler_step_index=getattr(self._base, "_step_index", None),
                timesteps=[float(x) for x in raw_ts.tolist()] if raw_ts is not None else [],
                sigmas=[float(x) for x in raw_sig.tolist()] if raw_sig is not None else [],
                control_state=self._proxy.control,
                world_size=self._world_size,
            )

            forced_action = self._cfg.get("force_action")
            min_score = float(self._cfg.get("min_composition_score", 25.0))
            if forced_action in ("continue", "modify_plan", "rollback", "abort"):
                action = str(forced_action)
            elif not assessment["finite"] or assessment["composition_score"] < 10.0:
                action = "abort"
            elif assessment["composition_score"] < min_score:
                action = "modify_plan"
            else:
                action = "continue"

            ev_rec: dict[str, Any] = {
                "step_index": step_idx,
                "checkpoint_id": ckpt_id,
                "sync_digest": ckpt.sync_digest,
                "assessment": assessment,
                "action": action,
            }

            if action == "abort":
                self.events.append(ev_rec)
                raise _MidPreviewAbort(
                    {
                        "aborted_at_step": step_idx,
                        "events": self.events,
                        "preview_overhead_s": round(self.preview_overhead_s, 4),
                    }
                )
            if action == "modify_plan":
                patch = self._cfg.get("modify_patch") or {"text_embed_scale": 1.06, "prompt_blend_curve": "cosine"}
                if "text_embed_scale" in patch:
                    self._proxy.control.text_embed_scale = max(0.1, min(3.0, float(patch["text_embed_scale"])))
                if "prompt_blend_curve" in patch and patch["prompt_blend_curve"] in ("constant", "linear", "cosine"):
                    self._proxy.control.blend_curve = str(patch["prompt_blend_curve"])
                if "layer_controls" in patch:
                    self._proxy.control.layer_controls = parse_layer_controls(
                        patch["layer_controls"], num_layers=self._num_layers, strict=True
                    )
                ev_rec["applied_patch"] = patch
            elif action == "rollback":
                # Verify checkpoint restore round-trip on live GPU state (mutate -> restore -> continue)
                self._proxy.control.text_embed_scale = 1.99
                restored = self.ckpt_mgr.restore(ckpt_id, device=self._device, control_state=self._proxy.control)
                sample = restored.latents.to(device=sample.device, dtype=sample.dtype)
                ev_rec["restored_sync_digest"] = restored.sync_digest

            self.events.append(ev_rec)

        return self._base.step(model_output, timestep, sample, return_dict=return_dict)


class DistributedDiTProxy(torch.nn.Module):
    """Rank-0 proxy that broadcasts transformer inputs + identical step control plan to all ranks."""

    def __init__(self, local_model: FastH3Transformer, rank: int, world_size: int) -> None:
        super().__init__()
        self.local_model = local_model
        self.rank = rank
        self.world_size = world_size
        self.config = local_model.config
        self.dtype = local_model.dtype
        self.device = local_model.device
        self.diffuse_time_s = 0.0
        self.control = DiffusionControlState()
        self.refiner_skip = 0
        self.refiner_kind = self.refiner_head = None
        self.refiner_spec = self.refiner_field = None
        self.actor_region = self.actor_weights = None
        self.camera_spec = self.camera_head = self.camera_tokens = None
        self.active_kv_spec: dict[str, Any] | None = None
        self.last_captured_kv: dict[int, dict[str, torch.Tensor]] = {}

    def _build_spatiotemporal_payload(self) -> tuple[list[dict[str, Any]], list[dict[str, Any]], list[torch.Tensor]]:
        tl_meta: list[dict[str, Any]] = []
        rg_meta: list[dict[str, Any]] = []
        extra_tensors: list[torch.Tensor] = []

        if self.control.enable_video_timeline and self.control.video_timeline:
            for r in self.control.video_timeline:
                emb_idx = None
                if r.embed is not None:
                    emb_idx = len(extra_tensors)
                    extra_tensors.append(r.embed.contiguous())
                tl_meta.append(
                    {
                        "start_s": r.start_s,
                        "end_s": r.end_s,
                        "duration_s": r.duration_s,
                        "weight": r.weight,
                        "ramp_s": r.ramp_s,
                        "embed_idx": emb_idx,
                    }
                )
        if self.control.enable_spatial_regions and self.control.spatial_regions:
            for r in self.control.spatial_regions:
                emb_idx = None
                if r.embed is not None:
                    emb_idx = len(extra_tensors)
                    extra_tensors.append(r.embed.contiguous())
                rg_meta.append(
                    {
                        "mask_id": r.mask_id,
                        "box": list(r.box),
                        "exclude_boxes": [list(b) for b in r.exclude_boxes],
                        "keyframes": r.keyframes,
                        "feather": r.feather,
                        "strength": r.strength,
                        "start_frac": r.start_frac,
                        "end_frac": r.end_frac,
                        "duration_s": r.duration_s,
                        "embed_idx": emb_idx,
                    }
                )
        return tl_meta, rg_meta, extra_tensors

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ):
        call_idx_before = self.control.step_index
        if call_idx_before == 0:
            # Release the sharded text encoder temporary buffers on every GPU
            # before the worker processes allocate their first attention workspaces.
            torch.cuda.empty_cache()
        progress = 0.0 if self.control.total_steps <= 1 else min(1.0, call_idx_before / (self.control.total_steps - 1))
        actual_ts = float(timestep.detach().float().max().item()) if timestep.numel() > 0 else None
        branch = str((attention_kwargs or {}).get("condition_branch", "cond"))

        encoder_hidden_states, text_scale = self.control.resolve_encoder_hidden_states(
            encoder_hidden_states,
            actual_timestep=actual_ts,
            condition_branch=branch,
        )
        layer_plan = self.control.active_layer_plan(progress)
        canon_plan = self.control.canonical_step_plan(call_idx_before, progress, layer_plan)
        sp_digest = compute_plan_digest(canon_plan)
        tl_meta, rg_meta, extra_tensors = self._build_spatiotemporal_payload()

        eff_attn_kwargs = dict(attention_kwargs or {})
        # All ranks gather the hidden states. Only rank zero consumes the output.
        if self.refiner_spec is not None and call_idx_before >= self.refiner_skip:
            if self.refiner_field is None:
                from h3_refiner import prepare_condition
                target = video_indices[video_indices > audio_indices.max()]
                self.refiner_field = prepare_condition(
                    self.refiner_kind, self.refiner_spec, position_ids[target]
                )
            eff_attn_kwargs["refiner"] = (self.refiner_head, *self.refiner_field)
        actor_index = None
        if self.actor_region is not None:
            if self.actor_weights is None:
                from h3_layers import actor_mask
                target = video_indices[video_indices > audio_indices.max()]
                self.actor_weights = actor_mask(position_ids[target], self.actor_region)
                if not self.actor_weights.any():
                    raise ValueError("actor region missed the target video grid")
            actor_index = len(extra_tensors)
            extra_tensors.append(self.actor_weights)
            eff_attn_kwargs["actor_weights"] = self.actor_weights
            eff_attn_kwargs["actor_adaptive"] = self.actor_region.get("adaptive", False)
        ray_index = None
        if self.camera_spec is not None:
            # The layout packs anchor video tokens before audio, then target video.
            # Block injection runs on each shard. The original head runs on rank zero.
            if self.camera_tokens is None:
                from h3_camera import token_rays
                target = video_indices[video_indices > audio_indices.max()]
                self.camera_tokens = token_rays(
                    self.camera_spec, position_ids[target],
                    relative=bool(RAY_PATH and self.local_model.camera_layers.relative_rays),
                )
            if RAY_PATH:
                ray_index = len(extra_tensors)
                extra_tensors.append(self.camera_tokens)
                eff_attn_kwargs["layer_rays"] = self.camera_tokens
            else:
                eff_attn_kwargs["camera_residual"] = (self.camera_head, self.camera_tokens)
        if abs(text_scale - 1.0) > 1e-4:
            eff_attn_kwargs["text_embed_scale"] = text_scale
        if layer_plan["layer_mods"]:
            eff_attn_kwargs["layer_mods"] = layer_plan["layer_mods"]
        if layer_plan["attn_biases"]:
            eff_attn_kwargs["attn_biases"] = layer_plan["attn_biases"]
        if tl_meta:
            eff_attn_kwargs["timeline_rules"] = [
                {**m, "embed": extra_tensors[m["embed_idx"]] if m["embed_idx"] is not None else None}
                for m in tl_meta
            ]
        if rg_meta:
            eff_attn_kwargs["region_rules"] = [
                {**m, "embed": extra_tensors[m["embed_idx"]] if m["embed_idx"] is not None else None}
                for m in rg_meta
            ]

        kv_meta: dict[str, Any] | None = None
        if self.active_kv_spec:
            eff_attn_kwargs["kv_cache_spec"] = self.active_kv_spec
            reuse_meta: dict[str, dict[str, int]] = {}
            for lid, bank in (self.active_kv_spec.get("reuse_banks") or {}).items():
                k_idx = len(extra_tensors)
                extra_tensors.append(bank["k_mean"].to(device=self.device).contiguous())
                v_idx = len(extra_tensors)
                extra_tensors.append(bank["v_mean"].to(device=self.device).contiguous())
                reuse_meta[str(lid)] = {"k_idx": k_idx, "v_idx": v_idx}
            kv_meta = {
                "capture_layers": list(self.active_kv_spec.get("capture_layers") or []),
                "reuse_strength": float(self.active_kv_spec.get("reuse_strength", 0.0)),
                "reuse_meta": reuse_meta,
            }

        ranks_verified = 1
        if self.world_size > 1:
            tensors = [
                hidden_states,
                audio_hidden_states,
                encoder_hidden_states,
                timestep,
                timestep_indices,
                token_tags,
                position_ids,
                video_indices,
                audio_indices,
                text_indices,
            ]
            meta = [(list(t.shape), str(t.dtype).replace("torch.", "")) for t in tensors]
            extra_meta = [(list(t.shape), str(t.dtype).replace("torch.", "")) for t in extra_tensors]
            step_ctrl = {
                "text_scale": text_scale,
                "layer_mods": layer_plan["layer_mods"],
                "attn_biases": layer_plan["attn_biases"],
                "tl_meta": tl_meta,
                "rg_meta": rg_meta,
                "kv_meta": kv_meta,
                "extra_meta": extra_meta,
                "ray_index": ray_index,
                "actor_index": actor_index,
                "actor_adaptive": eff_attn_kwargs.get("actor_adaptive", False),
                "canonical_plan": canon_plan,
                "sp_plan_digest": sp_digest,
            }
            _command([("STEP", meta, return_dict, step_ctrl)])
            for t in tensors:
                dist.broadcast(t.contiguous(), src=0)
            for et in extra_tensors:
                dist.broadcast(et.contiguous(), src=0)

            # Verify every worker rank computed the exact same SP plan digest
            gathered_digests: list[str | None] = [None] * self.world_size
            dist.all_gather_object(gathered_digests, sp_digest)
            if any(d != sp_digest for d in gathered_digests):
                raise RuntimeError(f"SP plan digest divergence across ranks: {gathered_digests}")
            ranks_verified = len(gathered_digests)

        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = self.local_model(
            hidden_states=hidden_states,
            audio_hidden_states=audio_hidden_states,
            encoder_hidden_states=encoder_hidden_states,
            timestep=timestep,
            timestep_indices=timestep_indices,
            token_tags=token_tags,
            position_ids=position_ids,
            video_indices=video_indices,
            audio_indices=audio_indices,
            text_indices=text_indices,
            attention_kwargs=eff_attn_kwargs or None,
            return_dict=return_dict,
        )
        torch.cuda.synchronize()
        self.diffuse_time_s += time.perf_counter() - t0
        if self.local_model.last_captured_kv:
            self.last_captured_kv = dict(self.local_model.last_captured_kv)
        if self.control.step_trace:
            self.control.step_trace[-1]["sp_ranks_verified"] = ranks_verified
            if self.local_model.last_spatiotemporal_stats:
                self.control.step_trace[-1]["spatiotemporal"] = dict(self.local_model.last_spatiotemporal_stats)
        if torch.cuda.is_available():
            peak_gb = torch.cuda.max_memory_allocated(self.device) / (1024**3)
            self.control.peak_vram_gb = max(self.control.peak_vram_gb, peak_gb)
        return out


def _mux_video_audio(video_frames: np.ndarray, audio: np.ndarray | None, fps: int = 24) -> bytes:
    """Fast NVENC hardware-encoded MP4 muxing from raw RGB frames + audio."""
    T, H, W, _ = video_frames.shape
    with tempfile.TemporaryDirectory() as tmp:
        tmp_dir = Path(tmp)
        out_mp4 = tmp_dir / "out.mp4"
        cmd = [
            "ffmpeg", "-y",
            "-f", "rawvideo", "-vcodec", "rawvideo", "-pix_fmt", "rgb24",
            "-s", f"{W}x{H}", "-r", str(fps), "-i", "-",
        ]
        if audio is not None and audio.size > 0:
            aud_wav = tmp_dir / "aud.wav"
            aud = np.asarray(audio, dtype=np.float32)
            if aud.ndim == 2 and aud.shape[0] <= 8 and aud.shape[1] > aud.shape[0]:
                aud = aud.T
            sf.write(str(aud_wav), aud, 32000)
            cmd += ["-i", str(aud_wav), "-c:a", "aac", "-ar", "32000", "-ac", "2", "-shortest"]
        cmd += ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "20", "-g", "24", "-pix_fmt", "yuv420p", "-movflags", "+faststart", str(out_mp4)]
        subprocess.run(
            cmd,
            input=np.ascontiguousarray(video_frames).tobytes(),
            check=True,
            stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL,
        )
        return out_mp4.read_bytes()


def run_worker_loop(local_model: FastH3Transformer, local_vae: AutoencoderKLMiniMaxH3, rank: int, world_size: int, device: torch.device) -> None:
    while True:
        obj = [None]
        _command(obj)
        msg = obj[0]
        if msg == "STOP":
            break
        if msg == "PING":
            continue
        cmd = msg[0]
        if cmd == "VAE":
            shape, dtype_str = msg[1]
            dt = getattr(torch, dtype_str)
            lat = torch.empty(shape, dtype=dt, device=device)
            dist.broadcast(lat, src=0)
            parallel_vae_decode(local_vae, lat, rank, world_size)
            del lat
            torch.cuda.empty_cache()
            continue
        _, meta, return_dict, step_ctrl = msg
        tensors = []
        for shape, dtype_str in meta:
            dt = getattr(torch, dtype_str)
            t = torch.empty(shape, dtype=dt, device=device)
            dist.broadcast(t, src=0)
            tensors.append(t)

        attn_kw: dict[str, Any] = {}
        if isinstance(step_ctrl, dict):
            text_scale = float(step_ctrl.get("text_scale", 1.0))
            if abs(text_scale - 1.0) > 1e-4:
                attn_kw["text_embed_scale"] = text_scale
            if step_ctrl.get("layer_mods"):
                attn_kw["layer_mods"] = {int(k): v for k, v in step_ctrl["layer_mods"].items()}
            if step_ctrl.get("attn_biases"):
                attn_kw["attn_biases"] = {int(k): v for k, v in step_ctrl["attn_biases"].items()}
            extra_tensors = []
            for shape, dtype_str in step_ctrl.get("extra_meta") or []:
                dt = getattr(torch, dtype_str)
                et = torch.empty(shape, dtype=dt, device=device)
                dist.broadcast(et, src=0)
                extra_tensors.append(et)
            if step_ctrl.get("actor_index") is not None:
                attn_kw["actor_weights"] = extra_tensors[step_ctrl["actor_index"]]
                attn_kw["actor_adaptive"] = step_ctrl.get("actor_adaptive", False)
            if step_ctrl.get("ray_index") is not None:
                attn_kw["layer_rays"] = extra_tensors[step_ctrl["ray_index"]]
            if step_ctrl.get("tl_meta"):
                attn_kw["timeline_rules"] = [
                    {**m, "embed": extra_tensors[m["embed_idx"]] if m["embed_idx"] is not None else None}
                    for m in step_ctrl["tl_meta"]
                ]
            if step_ctrl.get("rg_meta"):
                attn_kw["region_rules"] = [
                    {**m, "embed": extra_tensors[m["embed_idx"]] if m["embed_idx"] is not None else None}
                    for m in step_ctrl["rg_meta"]
                ]
            if step_ctrl.get("kv_meta"):
                km = step_ctrl["kv_meta"]
                reuse_banks = {
                    int(lid): {"k_mean": extra_tensors[idxs["k_idx"]], "v_mean": extra_tensors[idxs["v_idx"]]}
                    for lid, idxs in (km.get("reuse_meta") or {}).items()
                }
                attn_kw["kv_cache_spec"] = {
                    "capture_layers": km.get("capture_layers") or [],
                    "reuse_strength": float(km.get("reuse_strength", 0.0)),
                    "reuse_banks": reuse_banks,
                }
            # Recompute and verify SP plan digest matches rank 0
            canon_plan = step_ctrl.get("canonical_plan") or {}
            local_digest = verify_worker_plan_digest(step_ctrl.get("sp_plan_digest"), canon_plan)
            gathered_digests: list[str | None] = [None] * world_size
            dist.all_gather_object(gathered_digests, local_digest)
        else:
            if abs(float(step_ctrl) - 1.0) > 1e-4:
                attn_kw["text_embed_scale"] = float(step_ctrl)

        with torch.no_grad():
            local_model(*tensors, attention_kwargs=attn_kw or None, return_dict=return_dict)


def main() -> None:
    global _command_group
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(days=14))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)
    if world_size > 1 and os.environ.get("H3_CPU_COMMANDS") == "1":
        _command_group = dist.new_group(backend="gloo", timeout=datetime.timedelta(days=14))
        if rank == 0:
            print("[FastH3] Gloo command group ready", flush=True)

    if rank == 0:
        print(f"[FastH3] Loading transformer on {world_size} GPUs (FP8={USE_FP8}, compile={COMPILE_BLOCKS})...", flush=True)

    base_tr = MiniMaxH3Transformer3DModel.from_pretrained(
        MODEL_ROOT, subfolder=PROFILE.partition, torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    if LORA_PATH:
        fused = fuse_minimax_h3_lora(base_tr, LORA_PATH)
        if not fused:
            raise RuntimeError("no compatible Turbo layers found")
        if rank == 0:
            print(f"[FastH3] Fused {fused} LoRA layers on GPU from {LORA_PATH}", flush=True)
    adapter_kind = "none"
    if ADAPTER:
        with safe_open(ADAPTER, framework="pt", device="cpu") as f:
            meta = f.metadata() or {}
            adapter_kind = meta.get("kind")
            expected = {f"proj_out.lora_{k}.default.weight" for k in "AB"}
            if (meta.get("format_version") != "realizer-head-1" or meta.get("partition") != PROFILE.partition
                    or adapter_kind not in ("actor", "cinema") or set(f.keys()) != expected):
                raise RuntimeError("incompatible projection adapter")
        if fuse_minimax_h3_lora(base_tr, ADAPTER) != 1:
            raise RuntimeError("projection adapter was not applied")
    layer_kinds = []
    for path in LAYER_PATHS:
        from h3_layers import validate_lora
        kind, count = validate_lora(path, base_tr)
        if kind in layer_kinds or kind == adapter_kind:
            raise ValueError(f"duplicate {kind} adapter")
        if fuse_minimax_h3_lora(base_tr, path) != count:
            raise RuntimeError("incomplete multi-layer LoRA fusion")
        layer_kinds.append(kind)
    sp_group = dist.group.WORLD
    fast_tr = FastH3Transformer(base_tr, sp_group=sp_group, use_fp8=USE_FP8, compile_blocks=COMPILE_BLOCKS).to(device).eval()
    adaptive_available = False
    if ACTOR_PATH:
        from h3_layers import ReferenceMemory, load_actor
        fast_tr.actor_layers = load_actor(ACTOR_PATH, fast_tr)
        adaptive_available = bool(fast_tr.actor_layers) and all(
            isinstance(head, ReferenceMemory) for head in fast_tr.actor_layers.values()
        )
    if RAY_PATH:
        from h3_layers import load_camera
        fast_tr.camera_layers = load_camera(RAY_PATH, fast_tr)
    num_layers = len(fast_tr.transformer_blocks)
    del base_tr
    torch.cuda.empty_cache()

    local_vae = AutoencoderKLMiniMaxH3.from_pretrained(
        MODEL_ROOT, subfolder="vae", torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    local_vae.enable_tiling()

    if rank != 0:
        if rank == 1:
            print("[FastH3] Workers ready (DiT + VAE).", flush=True)
        run_worker_loop(fast_tr, local_vae, rank, world_size, device)
        dist.destroy_process_group()
        return

    print("[FastH3] Rank 0 loading ModularPipeline + TextEncoder + VAEs...", flush=True)
    pipe = MiniMaxH3ModularPipeline.from_pretrained(MODEL_ROOT, local_files_only=True)
    te_max_mem = (
        {0: "5GiB", **{i: "75GiB" for i in range(1, torch.cuda.device_count())}}
        if (world_size == 1 and torch.cuda.device_count() > 1)
        else None
    )
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ROOT,
        subfolder="text_encoder",
        torch_dtype=torch.bfloat16,
        device_map="balanced",
        max_memory=te_max_mem,
        local_files_only=True,
    )
    pipe.load_components(
        names=["tokenizer", "processor", "audio_vae", "scheduler", "audio_scheduler", "image_processor", "video_processor"],
        dtype=torch.bfloat16,
    )
    pipe.audio_vae.to(device)
    proxy = DistributedDiTProxy(fast_tr, rank=0, world_size=world_size)
    vae_proxy = DistributedVAEProxy(local_vae, rank=0, world_size=world_size)
    geometry_artifact = None
    sequence = None
    if sequence_path := os.environ.get("H3_GEOMETRY_SEQUENCE"):
        if PROFILE.reference or os.environ.get("H3_GEOMETRY_GUIDE"):
            raise ValueError("sequence requires FL2VA without a single guide")
        from h3_sequence import SequenceGuides
        sequence = SequenceGuides(
            sequence_path,
            bridges=os.environ.get("H3_GEOMETRY_BRIDGES") == "1",
            allow_styled_anchors=os.environ.get("H3_SEQUENCE_ALLOW_STYLED") == "1",
        )
    if guide_path := os.environ.get("H3_GEOMETRY_GUIDE"):
        if PROFILE.reference:
            raise ValueError("geometry guidance requires FL2VA")
        from h3_geometry_guide import load_guide
        geometry_artifact = load_guide(guide_path)
    if CAMERA_PATH:
        if PROFILE.reference:
            raise ValueError("camera adapter requires the FL2VA partition")
        from h3_camera import load_head
        proxy.camera_head = load_head(CAMERA_PATH, fast_tr.proj_out)
    if REFINER_PATH:
        from h3_refiner import load_refiner
        proxy.refiner_kind, proxy.refiner_head = load_refiner(REFINER_PATH, fast_tr.proj_out)
    default_shift = PROFILE.shift
    pipe.update_components(
        text_encoder=text_encoder,
        **{PROFILE.partition: proxy},
        vae=vae_proxy,
        scheduler=pipe.scheduler.__class__.from_config(pipe.scheduler.config, shift=default_shift),
    )

    # ModularPipeline dispatches only inputs declared by its blocks. Undeclared
    # kwargs produce a warning and are ignored, even when the call succeeds.
    pipe_inputs = set(pipe.blocks.input_names)
    model_name = Path(MODEL_ROOT).name
    lora_name = Path(LORA_PATH).name if LORA_PATH else "none"
    max_supported_steps = PROFILE.max_steps
    # Phase 6: bounded server-side KV cache keyed strictly by (model, lora, cache_key)
    server_kv_cache: OrderedDict[tuple[str, str, str], dict[int, dict[str, torch.Tensor]]] = OrderedDict()
    kv_cache_max_entries = 16
    # Opt-in LSP checkpoint store (single-rank only, default OFF per request)
    lsp_store = LspCheckpointStore(max_entries=4)

    infer_lock = asyncio.Lock()

    async def _nccl_heartbeat() -> None:
        while True:
            await asyncio.sleep(300)
            if world_size <= 1 or infer_lock.locked():
                continue
            async with infer_lock:
                await asyncio.to_thread(_command, ["PING"])

    @asynccontextmanager
    async def _lifespan(_app: FastAPI):
        hb = None
        if world_size > 1 and _command_group is None:
            hb = asyncio.create_task(_nccl_heartbeat())
        try:
            yield
        finally:
            if hb is not None:
                hb.cancel()
                try:
                    await hb
                except asyncio.CancelledError:
                    pass

            if _command_group is not None:
                # Graceful shutdown is initiated on rank zero after requests drain.
                async with infer_lock:
                    await asyncio.to_thread(_command, ["STOP"])
                dist.destroy_process_group()

    app = FastAPI(title="FastH3 Standalone Engine", lifespan=_lifespan)

    @app.get("/health")
    async def health():
        mem_alloc_gb = round(torch.cuda.memory_allocated(device) / (1024**3), 2) if torch.cuda.is_available() else 0.0
        mem_res_gb = round(torch.cuda.memory_reserved(device) / (1024**3), 2) if torch.cuda.is_available() else 0.0
        return {
            "status": "healthy",
            "engine": "fast_h3_standalone",
            "engine_version": ENGINE_VERSION,
            "protocol_version": CONTROL_PROTOCOL_VERSION,
            "model": model_name,
            "lora": lora_name,
            "head_adapter": adapter_kind,
            "camera_adapter": bool(CAMERA_PATH or RAY_PATH),
            "layer_adapters": layer_kinds,
            "layer_camera": bool(RAY_PATH),
            "geometry_grid": sequence.size if sequence else (geometry_artifact[0] if geometry_artifact else None),
            "geometry_segments": len(sequence.segments) if sequence else None,
            "geometry_bridges": len(sequence.bridges) if sequence else None,
            "actor_memory": bool(ACTOR_PATH),
            "actor_adaptive": adaptive_available,
            "refiner": proxy.refiner_kind,
            "world_size": world_size,
            "num_transformer_layers": num_layers,
            "kv_cache_entries": len(server_kv_cache),
            "lsp_checkpoints": len(lsp_store),
            "fp8": USE_FP8,
            "modes": PROFILE.modes,
            "partition": PROFILE.partition,
            "quality": PROFILE.quality,
            "default_steps": PROFILE.steps,
            "default_shift": PROFILE.shift,
            "blend_curves": ["constant", "linear", "cosine"],
            "max_reference_images": 9 if PROFILE.reference else 0,
            "capabilities": {
                "protocol_version": CONTROL_PROTOCOL_VERSION,
                "modes": ["r2v"] if PROFILE.reference else ["t2v", "i2v"],
                "max_reference_images": 9 if PROFILE.reference else 0,
                "max_reference_videos": 0,
                "max_reference_audios": 0,
                "supports_last_frame": not PROFILE.reference and "last_image" in pipe_inputs,
                "supports_guidance_scale": "guidance_scale" in pipe_inputs,
                "supports_negative_prompt": "negative_prompt" in pipe_inputs,
                "supports_prompt_schedule": True,
                "supports_text_embed_scale": True,
                "supports_blend_curves": ["constant", "linear", "cosine"],
                "supports_layer_control": True,
                "supports_attention_bias": True,
                "supports_video_timeline": True,
                "supports_spatial_regions": True,
                "supports_kv_cache": True,
                "supports_mid_preview": True,
                "supports_lsp_repair": world_size == 1,
                "num_transformer_layers": num_layers,
                "param_ranges": {
                    "duration": [5, 14],
                    "num_inference_steps": [1, max_supported_steps],
                    **({"guidance_scale": [1.0, 15.0]} if "guidance_scale" in pipe_inputs else {}),
                    "flow_shift": [1.0, 16.0],
                    "text_embed_scale": [0.1, 3.0],
                    "prompt_base_weight": [0.0, 2.0],
                    "attention_bias": [-6.0, 6.0],
                    "layer_index": [0, max(0, num_layers - 1)],
                },
            },
            "rank0_cuda_allocated_gb": mem_alloc_gb,
            "rank0_cuda_reserved_gb": mem_res_gb,
        }

    @app.post("/v1/videos/sync")
    async def videos_sync(
        prompt: str = Form(...),
        width: int = Form(1344),
        height: int = Form(768),
        aspect_ratio: str = Form("16:9"),
        fps: int = Form(24),
        num_inference_steps: int = Form(PROFILE.steps),
        flow_shift: float = Form(PROFILE.shift),
        seed: int = Form(1101),
        guidance_scale: float | None = Form(None),
        negative_prompt: str | None = Form(None),
        extra_params: str = Form("{}"),
        input_reference: UploadFile | None = File(None),
        last_reference: UploadFile | None = File(None),
        reference_images: list[UploadFile] | None = File(None),
    ):
        try:
            extra = json.loads(extra_params) if extra_params else {}
        except json.JSONDecodeError:
            extra = {}
        try:
            ref_uploads = [f for f in (reference_images or []) if f is not None and f.filename]
            PROFILE.validate(bool(ref_uploads), num_inference_steps)
        except ValueError as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        duration = float(extra.get("duration", 5.0))
        num_frames = int(round(duration * fps))
        eff_cfg = guidance_scale if guidance_scale is not None else extra.get("guidance_scale")
        eff_neg = negative_prompt if negative_prompt else extra.get("negative_prompt")
        text_embed_scale = float(extra.get("text_embed_scale", 1.0))
        blend_mode = str(extra.get("prompt_blend_mode", "blend"))
        base_weight = float(extra.get("prompt_base_weight", 0.5))
        blend_curve = str(extra.get("prompt_blend_curve", "constant"))
        schedule = parse_prompt_schedule(extra.get("prompt_schedule"))

        try:
            layer_controls = parse_layer_controls(extra.get("layer_controls"), num_layers=num_layers, strict=True)
            attention_biases = parse_attention_biases(extra.get("attention_biases"), num_layers=num_layers, strict=True)
            # Validate composed overlapping layer scales BEFORE acquiring GPU lock or starting inference
            _probe_ctrl = DiffusionControlState()
            _probe_ctrl.reset(
                total_steps=max(1, int(num_inference_steps) + 1),
                num_layers=num_layers,
                layer_controls=layer_controls,
                attention_biases=attention_biases,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

        enable_video_timeline = bool(extra.get("enable_video_timeline", False))
        video_timeline = parse_video_timeline_rules(extra.get("video_timeline"), duration) if enable_video_timeline else []
        enable_spatial_regions = bool(extra.get("enable_spatial_regions", False))
        spatial_regions = parse_spatial_region_rules(extra.get("spatial_regions"), duration) if enable_spatial_regions else []
        kv_req = extra.get("consistency_cache_config") if isinstance(extra.get("consistency_cache_config"), dict) else None
        mid_preview_req = extra.get("mid_preview_config") if isinstance(extra.get("mid_preview_config"), dict) else None
        try:
            lsp_capture_enabled, lsp_step_index, lsp_key = parse_lsp_checkpoint_request(
                extra.get("lsp_checkpoint"),
                num_steps=max(1, int(num_inference_steps)),
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        if lsp_capture_enabled:
            if world_size != 1:
                raise HTTPException(status_code=400, detail="lsp_checkpoint requires single-rank (world_size=1) FastH3")
            if mid_preview_req and mid_preview_req.get("enabled"):
                raise HTTPException(status_code=400, detail="lsp_checkpoint cannot be combined with mid_preview_config")
            if geometry_artifact is not None or sequence is not None:
                raise HTTPException(status_code=400, detail="lsp_checkpoint cannot be combined with geometry guidance")

        if (input_reference is not None or last_reference is not None) and ref_uploads:
            raise HTTPException(
                status_code=400,
                detail="first/last frame roles cannot be combined with reference_images (Ref2VA)",
            )
        if len(ref_uploads) > 9:
            raise HTTPException(status_code=400, detail="at most 9 reference_images are supported")

        image = None
        if input_reference is not None:
            raw_bytes = await input_reference.read()
            image = Image.open(io.BytesIO(raw_bytes)).convert("RGB")
        last_image = None
        if last_reference is not None:
            raw_last = await last_reference.read()
            last_image = Image.open(io.BytesIO(raw_last)).convert("RGB")
        ref_pil_images: list[Image.Image] = []
        for rf in ref_uploads:
            ref_pil_images.append(Image.open(io.BytesIO(await rf.read())).convert("RGB"))

        task_mode = "ref2va" if ref_pil_images else ("fl2va" if (image is not None or last_image is not None) else "t2va")

        def _encode_prompt_tensor(text: str) -> torch.Tensor | None:
            try:
                from diffusers.modular_pipelines.minimax_h3.encoders import get_qwen3vl_prompt_embeds

                token_ids = pipe.tokenizer(text, add_special_tokens=False)["input_ids"]
                if not token_ids:
                    return None
                hs = get_qwen3vl_prompt_embeds(
                    pipe.text_encoder,
                    pipe.processor,
                    token_ids,
                    {},
                    text_encoder_layer=getattr(pipe, "text_encoder_layer", 50),
                    device=device,
                    dtype=pipe.text_encoder.dtype,
                )
                return hs.to(device=device, dtype=torch.bfloat16)
            except Exception as exc:
                print(f"[FastH3] prompt encode fallback: {exc}", flush=True)
                return None

        refiner_skip = extra.get("refiner_skip", 0)
        if type(refiner_skip) is not int or refiner_skip < 0:
            raise HTTPException(status_code=422, detail="refiner_skip must be a nonnegative integer")
        refiner = extra.get("refiner")
        if refiner is not None:
            if proxy.refiner_head is None:
                raise HTTPException(status_code=422, detail="refiner unavailable")
            from h3_refiner import parse_condition
            try:
                refiner = parse_condition(proxy.refiner_kind, refiner)
            except (TypeError, ValueError, RuntimeError, OverflowError) as exc:
                raise HTTPException(status_code=422, detail="invalid refiner condition") from exc
        actor = extra.get("actor_region")
        if actor is not None:
            from h3_layers import actor_spec
            try:
                _, _, strength = actor_spec(actor)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            if strength == 0:
                actor = None
            elif not ACTOR_PATH:
                raise HTTPException(status_code=422, detail="actor memory unavailable")
            elif actor.get("adaptive") and not adaptive_available:
                raise HTTPException(status_code=422, detail="adaptive injection requires reference memory")
        geometry = None
        if extra.get("geometry_guide") is not None:
            from h3_geometry_guide import configure_guide
            if fps != 24 or (mid_preview_req and mid_preview_req.get("enabled")):
                raise HTTPException(status_code=422, detail="geometry requires 24 fps without checkpoint preview")
            try:
                if sequence is not None:
                    if task_mode != "fl2va":
                        raise ValueError("sequence requires FL2VA")
                    geometry, image, segment = sequence.prepare(
                        extra["geometry_guide"], image, last_image,
                        frames=num_frames, height=height, width=width,
                    )
                else:
                    geometry = configure_guide(
                        geometry_artifact, extra["geometry_guide"],
                        frames=num_frames, height=height, width=width,
                    )
            except (ValueError, TypeError) as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
        camera = extra.get("camera_rays")
        if camera is not None:
            if not RAY_PATH and proxy.camera_head is None:
                raise HTTPException(status_code=422, detail="camera adapter unavailable")
            from h3_camera import rays
            try:
                rays(camera["poses"], camera["lens_mm"], 512, 1, 1)
            except (TypeError, KeyError, ValueError, OverflowError) as exc:
                raise HTTPException(status_code=422, detail="invalid camera trajectory") from exc
        async with infer_lock:
            proxy.refiner_skip = refiner_skip
            proxy.refiner_spec = refiner
            proxy.refiner_field = None
            proxy.actor_region = actor
            proxy.actor_weights = None
            proxy.camera_spec = camera
            proxy.camera_tokens = None
            t_start = time.perf_counter()
            proxy.diffuse_time_s = 0.0
            vae_proxy.decode_time_s = 0.0
            proxy.active_kv_spec = None
            proxy.last_captured_kv = {}
            if torch.cuda.is_available():
                torch.cuda.reset_peak_memory_stats(device)
            if abs(float(pipe.scheduler.config.shift) - float(flow_shift)) > 1e-4:
                pipe.update_components(
                    scheduler=pipe.scheduler.__class__.from_config(pipe.scheduler.config, shift=float(flow_shift))
                )
            audio_shift = extra.get("audio_flow_shift")
            if audio_shift is not None and hasattr(pipe, "audio_scheduler") and pipe.audio_scheduler is not None:
                if abs(float(pipe.audio_scheduler.config.shift) - float(audio_shift)) > 1e-4:
                    pipe.update_components(
                        audio_scheduler=pipe.audio_scheduler.__class__.from_config(
                            pipe.audio_scheduler.config, shift=float(audio_shift)
                        )
                    )
            if schedule:
                for seg in schedule:
                    enc = _encode_prompt_tensor(seg.prompt)
                    if enc is None:
                        seg.encode_failed = True
                    else:
                        seg.embed = enc
            if video_timeline:
                for ev in video_timeline:
                    ev_text = f"{ev.subject}: {ev.action}" if ev.subject else ev.action
                    enc = _encode_prompt_tensor(ev_text)
                    if enc is None:
                        ev.encode_failed = True
                    else:
                        ev.embed = enc
            if spatial_regions:
                for reg in spatial_regions:
                    enc = _encode_prompt_tensor(reg.condition)
                    if enc is None:
                        reg.encode_failed = True
                    else:
                        reg.embed = enc

            # Phase 6: resolve selective KV cache capture / reuse
            kv_status = "disabled"
            kv_capture_key: str | None = None
            if kv_req:
                cap_layers = [
                    int(x) for x in (kv_req.get("capture_layers") or []) if 0 <= int(x) < num_layers
                ]
                kv_capture_key = str(kv_req["capture_key"]) if kv_req.get("capture_key") else None
                reuse_key = str(kv_req["reuse_key"]) if kv_req.get("reuse_key") else None
                reuse_strength = max(0.0, min(0.5, float(kv_req.get("reuse_strength", 0.2))))
                reuse_banks: dict[int, dict[str, torch.Tensor]] = {}
                if reuse_key:
                    full_k = (model_name, lora_name, reuse_key)
                    if full_k in server_kv_cache:
                        server_kv_cache.move_to_end(full_k)
                        reuse_banks = server_kv_cache[full_k]
                        kv_status = "hit"
                    else:
                        kv_status = "miss_fallback"
                if cap_layers or reuse_banks:
                    proxy.active_kv_spec = {
                        "capture_layers": cap_layers,
                        "reuse_strength": reuse_strength if reuse_banks else 0.0,
                        "reuse_banks": reuse_banks,
                    }
                    if kv_status == "disabled" and cap_layers:
                        kv_status = "capturing"

            total_steps = int(num_inference_steps) + 1
            proxy.control.reset(
                total_steps=total_steps,
                text_embed_scale=text_embed_scale,
                schedule=schedule,
                requested_steps=int(num_inference_steps),
                num_layers=num_layers,
                blend_mode=blend_mode,
                base_weight=base_weight,
                blend_curve=blend_curve,
                layer_controls=layer_controls,
                attention_biases=attention_biases,
                enable_video_timeline=enable_video_timeline,
                video_timeline=video_timeline,
                enable_spatial_regions=enable_spatial_regions,
                spatial_regions=spatial_regions,
                consistency_cache_config=kv_req,
            )
            generator = torch.Generator(device="cpu").manual_seed(int(seed))

            kwargs: dict[str, Any] = {
                "prompt": prompt,
                "height": int(height),
                "width": int(width),
                "num_frames": num_frames,
                "num_inference_steps": total_steps,
                "generator": generator,
                "output_type": "np",
            }
            applied_cfg = None
            applied_neg = False
            if image is not None:
                kwargs["image"] = image
            if last_image is not None and "last_image" in pipe_inputs:
                kwargs["last_image"] = last_image
            if ref_pil_images:
                from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference

                kwargs["references"] = [MiniMaxH3ImageReference(image=im) for im in ref_pil_images]
            if eff_cfg is not None and "guidance_scale" in pipe_inputs:
                kwargs["guidance_scale"] = float(eff_cfg)
                applied_cfg = float(eff_cfg)
            if eff_neg and "negative_prompt" in pipe_inputs:
                kwargs["negative_prompt"] = str(eff_neg)
                applied_neg = True

            # Phase 7: opt-in mid-denoising preview & checkpoint scheduler wrapper (OFF by default)
            orig_scheduler = pipe.scheduler
            preview_proxy: _PreviewSchedulerProxy | None = None
            if mid_preview_req and mid_preview_req.get("enabled"):
                preview_proxy = _PreviewSchedulerProxy(
                    orig_scheduler,
                    proxy=proxy,
                    vae=local_vae,
                    config=mid_preview_req,
                    device=device,
                    world_size=world_size,
                    num_layers=num_layers,
                )
                pipe.update_components(scheduler=preview_proxy)

            aborted_info: dict[str, Any] | None = None
            lsp_captured: dict[str, Any] = {}

            def _run():
                try:
                    with torch.no_grad():
                        if lsp_capture_enabled:
                            meta = {
                                "video_shape": (num_frames, int(height), int(width)),
                                "fps": int(fps),
                                "base_prompt": prompt,
                                "model_name": model_name,
                                "partition": PROFILE.partition,
                                "task_mode": task_mode,
                                "keyframe_image": image.copy() if image is not None else None,
                            }
                            with capture_pre_step_hook(
                                pipe,
                                step_index=lsp_step_index,
                                store=lsp_store,
                                key=lsp_key,
                                meta=meta,
                            ) as cap_map:
                                res = pipe(**kwargs)
                                lsp_captured.update(cap_map)
                                return res
                        if geometry is not None:
                            with geometry.attach(orig_scheduler):
                                return pipe(**kwargs)
                        return pipe(**kwargs)
                finally:
                    if preview_proxy is not None:
                        pipe.update_components(scheduler=orig_scheduler)
                    torch.cuda.empty_cache()

            try:
                out = await asyncio.to_thread(_run)
            except _MidPreviewAbort as exc:
                aborted_info = exc.preview_info
                out = None

            t_pipe = time.perf_counter() - t_start

            # Phase 6: store captured KV bank on successful completion
            if aborted_info is None and kv_capture_key and proxy.last_captured_kv:
                full_k = (model_name, lora_name, kv_capture_key)
                server_kv_cache[full_k] = proxy.last_captured_kv
                server_kv_cache.move_to_end(full_k)
                while len(server_kv_cache) > kv_cache_max_entries:
                    server_kv_cache.popitem(last=False)
                kv_status = "captured" if kv_status != "hit" else "hit_and_captured"

            raw_ts = getattr(orig_scheduler, "timesteps", None)
            sched_ts = [round(float(t), 2) for t in raw_ts.tolist()] if raw_ts is not None else []
            mid_preview_summary = (
                {
                    "enabled": True,
                    "aborted": aborted_info is not None,
                    "events": preview_proxy.events if preview_proxy is not None else [],
                    "preview_overhead_s": round(preview_proxy.preview_overhead_s, 4) if preview_proxy is not None else 0.0,
                }
                if preview_proxy is not None
                else None
            )
            trace_payload = {
                **proxy.control.trace_summary(),
                "engine_version": ENGINE_VERSION,
                "scheduler_timesteps": sched_ts,
                "guidance_scale_requested": eff_cfg,
                "guidance_scale_effective": applied_cfg,
                "negative_prompt_applied": applied_neg,
                "kv_cache_status": kv_status,
                "mid_preview": mid_preview_summary,
                "lsp_checkpoint": lsp_captured[lsp_key].summary() if lsp_key in lsp_captured else None,
            }

            if aborted_info is not None:
                t_e2e = time.perf_counter() - t_start
                headers = {
                    "X-Engine": "fast_h3_standalone",
                    "X-Engine-Version": ENGINE_VERSION,
                    "X-Protocol-Version": CONTROL_PROTOCOL_VERSION,
                    "X-Model": model_name,
                    "X-LoRA": lora_name,
                    "X-Task-Mode": task_mode,
                    "X-Mid-Preview-Action": "abort",
                    "X-E2E-Seconds": f"{t_e2e:.3f}",
                    "X-Diffuse-Seconds": f"{proxy.diffuse_time_s:.3f}",
                    "X-Peak-VRAM-GB": f"{proxy.control.peak_vram_gb:.3f}",
                    "X-Denoise-Trace": json.dumps(trace_payload, separators=(",", ":")),
                }
                return Response(
                    content=json.dumps(trace_payload, ensure_ascii=False).encode("utf-8"),
                    media_type="application/json",
                    headers=headers,
                )

            videos = out.videos[0] if hasattr(out, "videos") else out[0]
            if videos.dtype != np.uint8:
                videos = np.clip(videos * 255.0, 0, 255).astype(np.uint8)
            raw_aud = getattr(out, "audio", None)
            if isinstance(raw_aud, torch.Tensor):
                audio = raw_aud[0].detach().float().cpu().numpy()
            elif raw_aud is not None:
                audio = np.asarray(raw_aud[0], dtype=np.float32)
            else:
                audio = None
            mp4_bytes = await asyncio.to_thread(_mux_video_audio, videos, audio, fps)
            continuation = None
            if sequence is not None and geometry is not None and geometry.capture_tail:
                continuation = sequence.store(segment, geometry, Image.fromarray(videos[-1]))
            t_e2e = time.perf_counter() - t_start

        headers = {
            "X-Engine": "fast_h3_standalone",
            "X-Engine-Version": ENGINE_VERSION,
            "X-Protocol-Version": CONTROL_PROTOCOL_VERSION,
            "X-Model": model_name,
            "X-LoRA": lora_name,
            "X-Task-Mode": task_mode,
            "X-H3-Partition": PROFILE.partition,
            "X-H3-Quality": PROFILE.quality,
            "X-H3-Head-Adapter": adapter_kind,
            "X-H3-Layer-Adapters": ",".join(layer_kinds) or "none",
            "X-H3-Actor-Memory": "on" if actor is not None else "off",
            "X-H3-Geometry-Guide": "on" if geometry is not None and geometry.strength else "off",
            "X-H3-Layer-Camera": "on" if RAY_PATH and camera is not None else "off",
            "X-H3-Camera": "rays" if camera is not None else "none",
            "X-Reference-Count": str(len(ref_pil_images)),
            "X-KV-Cache-Status": kv_status,
            "X-E2E-Seconds": f"{t_e2e:.3f}",
            "X-Diffuse-Seconds": f"{proxy.diffuse_time_s:.3f}",
            "X-VAE-Seconds": f"{vae_proxy.decode_time_s:.3f}",
            "X-Other-Seconds": f"{t_pipe - proxy.diffuse_time_s:.3f}",
            "X-Peak-VRAM-GB": f"{proxy.control.peak_vram_gb:.3f}",
            "X-Fast-Attn-Fallback": "1" if proxy.control.fast_attn_fallback_count > 0 else "0",
            "X-Text-Embed-Scale": f"{text_embed_scale:.3f}",
            "X-Blend-Curve": blend_curve,
            "X-Prompt-Schedule-Segments": str(len(schedule)),
            "X-Denoise-Trace": json.dumps(trace_payload, separators=(",", ":")),
        }
        if continuation:
            headers["X-H3-Continuation"] = continuation
        if preview_proxy is not None:
            headers["X-Mid-Preview-Action"] = (
                preview_proxy.events[-1]["action"] if preview_proxy.events else "continue"
            )
        if lsp_key in lsp_captured:
            headers["X-LSP-Checkpoint-Key"] = lsp_key
        return Response(content=mp4_bytes, media_type="video/mp4", headers=headers)

    @app.get("/v1/lsp/checkpoints")
    async def list_lsp_checkpoints():
        return {
            "supported": world_size == 1,
            "checkpoints": lsp_store.list_meta(),
        }

    @app.delete("/v1/lsp/checkpoints/{key}")
    async def delete_lsp_checkpoint(key: str):
        if not lsp_store.delete(key):
            raise HTTPException(status_code=404, detail=f"unknown checkpoint: {key}")
        return {"deleted": key}

    @app.post("/v1/videos/lsp-repair")
    async def videos_lsp_repair(
        checkpoint_key: str = Form(...),
        start_frame: int = Form(...),
        stop_frame: int = Form(...),
        box: str | None = Form(None),
        box_keyframes: str | None = Form(None),
        protected_boxes: str | None = Form(None),
        occluded_boxes: str | None = Form(None),
        edit_prompt: str | None = Form(None),
        prompt_scale: float = Form(1.0),
        person_guide: str | None = Form(None),
        optimize: str | None = Form(None),
        unlock_audio: bool = Form(False),
        audio_window: str | None = Form(None),
        include_retake: bool = Form(False),
        labels_npy: UploadFile | None = File(None),
    ):
        if world_size != 1:
            raise HTTPException(status_code=400, detail="LSP repair requires single-rank (world_size=1) FastH3")
        ckpt = lsp_store.get(checkpoint_key)
        if ckpt is None:
            raise HTTPException(status_code=404, detail=f"LSP checkpoint not found: {checkpoint_key}")

        def _parse_json_opt(raw_val: str | None, name: str) -> Any:
            if not raw_val:
                return None
            try:
                return json.loads(raw_val)
            except json.JSONDecodeError as exc:
                raise HTTPException(status_code=400, detail=f"invalid JSON in {name}") from exc

        box_val = _parse_json_opt(box, "box")
        kf_val = _parse_json_opt(box_keyframes, "box_keyframes")
        prot_val = _parse_json_opt(protected_boxes, "protected_boxes") or []
        occ_val = _parse_json_opt(occluded_boxes, "occluded_boxes") or []
        pg_val = _parse_json_opt(person_guide, "person_guide")
        opt_val = _parse_json_opt(optimize, "optimize")
        aud_win_val = _parse_json_opt(audio_window, "audio_window")

        try:
            resolved_aud_win = parse_audio_window(
                aud_win_val,
                unlock_audio=bool(unlock_audio),
                start=int(start_frame),
                stop=int(stop_frame),
                frames=ckpt.video_shape[0],
            )
            if labels_npy is not None and labels_npy.filename:
                raw_bytes = await labels_npy.read()
                labels_np = np.load(io.BytesIO(raw_bytes), allow_pickle=False)
                if labels_np.dtype != np.uint8 or tuple(labels_np.shape) != ckpt.video_shape:
                    raise ValueError(f"labels_npy must be uint8 with shape {ckpt.video_shape}")
            elif kf_val is not None:
                labels_np = build_labels_from_track(
                    ckpt.video_shape,
                    int(start_frame),
                    int(stop_frame),
                    box_keyframes=kf_val,
                    protected_boxes=prot_val,
                    occluded_boxes=occ_val,
                    reference_frame=pg_val.get("reference_frame") if isinstance(pg_val, dict) else None,
                    reference_box=pg_val.get("reference_box") if isinstance(pg_val, dict) else None,
                )
            else:
                if box_val is None:
                    raise ValueError("one of box, box_keyframes, or labels_npy is required")
                labels_np = build_labels_from_boxes(
                    ckpt.video_shape,
                    int(start_frame),
                    int(stop_frame),
                    box=box_val,
                    protected_boxes=prot_val,
                    occluded_boxes=occ_val,
                    reference_frame=pg_val.get("reference_frame") if isinstance(pg_val, dict) else None,
                    reference_box=pg_val.get("reference_box") if isinstance(pg_val, dict) else None,
                )
            labels_t = torch.from_numpy(labels_np)
            pg_obj = (
                build_person_guide_from_spec(
                    pg_val,
                    labels=labels_t,
                    start=int(start_frame),
                    stop=int(stop_frame),
                    video_shape=ckpt.video_shape,
                    layer_count=num_layers,
                )
                if pg_val
                else None
            )
        except (ValueError, TypeError, OSError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        async with infer_lock:
            def _do_repair():
                if edit_prompt and edit_prompt.strip() and edit_prompt.strip() != ckpt.base_prompt:
                    from diffusers.modular_pipelines.modular_pipeline import PipelineState

                    st = PipelineState()
                    kw_in: dict[str, Any] = {
                        "prompt": edit_prompt.strip(),
                        "height": ckpt.video_shape[1],
                        "width": ckpt.video_shape[2],
                        "num_frames": ckpt.video_shape[0],
                    }
                    if ckpt.keyframe_image is not None:
                        kw_in["image"] = ckpt.keyframe_image
                    for param in pipe._blocks.inputs:
                        if param.name in kw_in:
                            st.set(param.name, kw_in[param.name], param.kwargs_type)
                        elif param.name is not None and param.name not in st.values:
                            st.set(param.name, param.default, param.kwargs_type)
                    with torch.no_grad():
                        _, st = pipe.blocks.sub_blocks["before_encode"](pipe, st)
                        _, st = pipe.blocks.sub_blocks["text_encoder"](pipe, st)
                    edit_embeds = st.get("prompt_embeds").to(device=device, dtype=ckpt.prompt_embeds.dtype)
                    if edit_embeds.shape != ckpt.prompt_embeds.shape:
                        raise ValueError(
                            f"edit_prompt token layout mismatch: expected {tuple(ckpt.prompt_embeds.shape)}, "
                            f"got {tuple(edit_embeds.shape)} (keep same token count as base prompt)"
                        )
                else:
                    edit_embeds = ckpt.prompt_embeds.to(device=device)

                return run_lsp_repair(
                    ckpt,
                    transformer=fast_tr,
                    vae=local_vae,
                    audio_vae=pipe.audio_vae,
                    pipe=pipe,
                    edit_prompt_embeds=edit_embeds,
                    labels=labels_t,
                    start=int(start_frame),
                    stop=int(stop_frame),
                    prompt_scale=float(prompt_scale),
                    person_guide=pg_obj,
                    optimize_spec=opt_val,
                    include_retake=bool(include_retake),
                    audio_window=resolved_aud_win,
                    device=device,
                )

            try:
                rgb, audio, audit = await asyncio.to_thread(_do_repair)
            except ValueError as exc:
                raise HTTPException(status_code=422, detail=str(exc)) from exc
            finally:
                torch.cuda.empty_cache()

            mp4_bytes = await asyncio.to_thread(_mux_video_audio, rgb, audio, ckpt.fps)

        return Response(
            content=mp4_bytes,
            media_type="video/mp4",
            headers={
                "X-Engine": "fast_h3_standalone",
                "X-Engine-Version": ENGINE_VERSION,
                "X-LSP-Checkpoint-Key": ckpt.key,
                "X-LSP-Audit": json.dumps(audit, separators=(",", ":")),
            },
        )

    print(f"[FastH3] Listening on 0.0.0.0:{PORT}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")


if __name__ == "__main__":
    main()
