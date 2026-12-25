from __future__ import annotations

import asyncio
import io
import json
import os
import subprocess
import tempfile
import datetime
import time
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
from transformers import Qwen3VLForConditionalGeneration

from fast_dit import (
    DiffusionControlState,
    FastH3Transformer,
    fuse_minimax_h3_lora,
    parse_prompt_schedule,
)

MODEL_ROOT = os.environ.get("H3_MODEL_ROOT", "/models/MiniMax-H3")
LORA_PATH = os.environ.get(
    "H3_LORA_PATH", "/workspace/lora/minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors"
)
PORT = int(os.environ.get("H3_PORT", "8003"))
USE_FP8 = os.environ.get("H3_USE_FP8", "1") == "1"
COMPILE_BLOCKS = os.environ.get("H3_COMPILE", "1") == "1"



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

    gathered = [torch.empty_like(crop) for _ in range(world_size)] if rank == 0 else None
    dist.gather(crop, gathered, dst=0)
    if rank != 0:
        return None
    row0 = torch.cat(gathered[0:4], dim=-1)
    row1 = torch.cat(gathered[4:8], dim=-1)
    return torch.cat([row0, row1], dim=-2)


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
            dist.broadcast_object_list([("VAE", meta, False)], src=0)
            dist.broadcast(latents.contiguous(), src=0)
        torch.cuda.synchronize()
        t0 = time.perf_counter()
        out = parallel_vae_decode(self.local_vae, latents, self.rank, self.world_size)
        torch.cuda.synchronize()
        self.decode_time_s += time.perf_counter() - t0
        return (out,)


class DistributedDiTProxy(torch.nn.Module):
    """Rank-0 proxy that broadcasts transformer inputs to all ranks and runs FastH3Transformer."""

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
        encoder_hidden_states, text_scale = self.control.resolve_encoder_hidden_states(encoder_hidden_states)
        eff_attn_kwargs = dict(attention_kwargs or {})
        if abs(text_scale - 1.0) > 1e-4:
            eff_attn_kwargs["text_embed_scale"] = text_scale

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
            dist.broadcast_object_list([("STEP", meta, return_dict, text_scale)], src=0)
            for t in tensors:
                dist.broadcast(t.contiguous(), src=0)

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
        cmd += ["-c:v", "h264_nvenc", "-preset", "p1", "-cq", "20", "-pix_fmt", "yuv420p", str(out_mp4)]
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
        dist.broadcast_object_list(obj, src=0)
        msg = obj[0]
        if msg == "STOP":
            break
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
        _, meta, return_dict, text_scale = msg
        tensors = []
        for shape, dtype_str in meta:
            dt = getattr(torch, dtype_str)
            t = torch.empty(shape, dtype=dt, device=device)
            dist.broadcast(t, src=0)
            tensors.append(t)
        attn_kw = {"text_embed_scale": text_scale} if abs(float(text_scale) - 1.0) > 1e-4 else None
        with torch.no_grad():
            local_model(*tensors, attention_kwargs=attn_kw, return_dict=return_dict)


def main() -> None:
    dist.init_process_group(backend="nccl", timeout=datetime.timedelta(minutes=30))
    rank = dist.get_rank()
    world_size = dist.get_world_size()
    device = torch.device(f"cuda:{rank}")
    torch.cuda.set_device(device)

    if rank == 0:
        print(f"[FastH3] Loading transformer on {world_size} GPUs (FP8={USE_FP8}, compile={COMPILE_BLOCKS})...", flush=True)

    # Load transformer on CPU first, fuse Turbo LoRA, quantize to FP8, move to rank GPU
    base_tr = MiniMaxH3Transformer3DModel.from_pretrained(
        MODEL_ROOT, subfolder="transformer", torch_dtype=torch.bfloat16, local_files_only=True
    ).to(device)
    if LORA_PATH and os.path.exists(LORA_PATH):
        fused = fuse_minimax_h3_lora(base_tr, LORA_PATH)
        if rank == 0:
            print(f"[FastH3] Fused {fused} LoRA layers on GPU from {LORA_PATH}", flush=True)
    sp_group = dist.group.WORLD
    fast_tr = FastH3Transformer(base_tr, sp_group=sp_group, use_fp8=USE_FP8, compile_blocks=COMPILE_BLOCKS).to(device)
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

    # Rank 0: load text encoder (balanced across GPUs), VAEs, and pipeline
    print("[FastH3] Rank 0 loading ModularPipeline + TextEncoder + VAEs...", flush=True)
    pipe = MiniMaxH3ModularPipeline.from_pretrained(MODEL_ROOT, local_files_only=True)
    text_encoder = Qwen3VLForConditionalGeneration.from_pretrained(
        MODEL_ROOT, subfolder="text_encoder", torch_dtype=torch.bfloat16, device_map="balanced", local_files_only=True
    )
    pipe.load_components(
        names=["tokenizer", "processor", "audio_vae", "scheduler", "audio_scheduler", "image_processor", "video_processor"],
        dtype=torch.bfloat16,
    )
    pipe.audio_vae.to(device)
    proxy = DistributedDiTProxy(fast_tr, rank=0, world_size=world_size)
    vae_proxy = DistributedVAEProxy(local_vae, rank=0, world_size=world_size)
    default_shift = 6.0 if ("_768p" in LORA_PATH and "8step_v1.2" not in LORA_PATH) else 12.0
    pipe.update_components(
        text_encoder=text_encoder,
        transformer=proxy,
        transformer_ref=proxy,
        vae=vae_proxy,
        scheduler=pipe.scheduler.__class__.from_config(pipe.scheduler.config, shift=default_shift),
    )

    app = FastAPI(title="FastH3 Standalone Engine")
    infer_lock = asyncio.Lock()

    @app.get("/health")
    async def health():
        mem_alloc_gb = round(torch.cuda.memory_allocated(device) / (1024**3), 2) if torch.cuda.is_available() else 0.0
        mem_res_gb = round(torch.cuda.memory_reserved(device) / (1024**3), 2) if torch.cuda.is_available() else 0.0
        return {
            "status": "healthy",
            "engine": "fast_h3_standalone",
            "model": Path(MODEL_ROOT).name,
            "lora": Path(LORA_PATH).name if LORA_PATH else "none",
            "world_size": world_size,
            "fp8": USE_FP8,
            "modes": ["t2va", "fl2va", "ref2va"],
            "blend_curves": ["constant", "linear", "cosine"],
            "max_reference_images": 9,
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
        num_inference_steps: int = Form(4),
        flow_shift: float = Form(6.0),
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
        duration = float(extra.get("duration", 5.0))
        num_frames = int(round(duration * fps))
        eff_cfg = guidance_scale if guidance_scale is not None else extra.get("guidance_scale")
        eff_neg = negative_prompt if negative_prompt else extra.get("negative_prompt")
        text_embed_scale = float(extra.get("text_embed_scale", 1.0))
        blend_mode = str(extra.get("prompt_blend_mode", "blend"))
        base_weight = float(extra.get("prompt_base_weight", 0.5))
        blend_curve = str(extra.get("prompt_blend_curve", "constant"))
        schedule = parse_prompt_schedule(extra.get("prompt_schedule"))

        ref_uploads = [f for f in (reference_images or []) if f is not None and f.filename]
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
                print(f"[FastH3] prompt_schedule encode fallback: {exc}", flush=True)
                return None

        async with infer_lock:
            t_start = time.perf_counter()
            proxy.diffuse_time_s = 0.0
            vae_proxy.decode_time_s = 0.0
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
                    seg.embed = _encode_prompt_tensor(seg.prompt)
            total_steps = int(num_inference_steps) + 1
            proxy.control.reset(
                total_steps=total_steps,
                text_embed_scale=text_embed_scale,
                schedule=schedule,
                requested_steps=int(num_inference_steps),
                blend_mode=blend_mode,
                base_weight=base_weight,
                blend_curve=blend_curve,
            )
            generator = torch.Generator(device="cpu").manual_seed(int(seed))

            pipe_inputs = set(getattr(pipe, "input_names", []) or [])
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
            if last_image is not None and (not pipe_inputs or "last_image" in pipe_inputs):
                kwargs["last_image"] = last_image
            if ref_pil_images:
                from diffusers.modular_pipelines.minimax_h3 import MiniMaxH3ImageReference

                kwargs["references"] = [MiniMaxH3ImageReference(image=im) for im in ref_pil_images]
            if eff_cfg is not None and (not pipe_inputs or "guidance_scale" in pipe_inputs):
                kwargs["guidance_scale"] = float(eff_cfg)
                applied_cfg = float(eff_cfg)
            if eff_neg and (not pipe_inputs or "negative_prompt" in pipe_inputs):
                kwargs["negative_prompt"] = str(eff_neg)
                applied_neg = True

            def _run():
                try:
                    with torch.no_grad():
                        return pipe(**kwargs)
                finally:
                    torch.cuda.empty_cache()

            out = await asyncio.to_thread(_run)
            t_pipe = time.perf_counter() - t_start

            raw_ts = getattr(pipe.scheduler, "timesteps", None)
            sched_ts = [round(float(t), 2) for t in raw_ts.tolist()] if raw_ts is not None else []
            trace_payload = {
                **proxy.control.trace_summary(),
                "scheduler_timesteps": sched_ts,
                "guidance_scale_requested": eff_cfg,
                "guidance_scale_effective": applied_cfg,
                "negative_prompt_applied": applied_neg,
            }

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
            t_e2e = time.perf_counter() - t_start

        headers = {
            "X-Engine": "fast_h3_standalone",
            "X-Model": Path(MODEL_ROOT).name,
            "X-LoRA": Path(LORA_PATH).name if LORA_PATH else "none",
            "X-Task-Mode": task_mode,
            "X-Reference-Count": str(len(ref_pil_images)),
            "X-E2E-Seconds": f"{t_e2e:.3f}",
            "X-Diffuse-Seconds": f"{proxy.diffuse_time_s:.3f}",
            "X-VAE-Seconds": f"{vae_proxy.decode_time_s:.3f}",
            "X-Other-Seconds": f"{t_pipe - proxy.diffuse_time_s:.3f}",
            "X-Text-Embed-Scale": f"{text_embed_scale:.3f}",
            "X-Blend-Curve": blend_curve,
            "X-Prompt-Schedule-Segments": str(len(schedule)),
            "X-Denoise-Trace": json.dumps(trace_payload, separators=(",", ":")),
        }
        return Response(content=mp4_bytes, media_type="video/mp4", headers=headers)

    print(f"[FastH3] Listening on 0.0.0.0:{PORT}", flush=True)
    uvicorn.run(app, host="0.0.0.0", port=PORT, log_level="info")


if __name__ == "__main__":
    main()
