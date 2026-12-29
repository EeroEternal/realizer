#!/usr/bin/env python3
"""Sand AI Ark-compatible local HTTP server for open-weight MAGI-2.

Exposes the exact endpoints consumed by ``realizer.h3.SandArkClient``:
- ``POST /api/v3/contents/generations/tasks`` (also ``/contents/generations/tasks``)
- ``GET  /api/v3/contents/generations/tasks/{task_id}``
- ``GET  /files/{filename}``
- ``GET  /health``

Designed to keep a persistent ``WeightSession`` (host RAM + GPU VRAM cache)
warm across requests via a serialized single-GPU worker thread, so only the
first clip pays cold shard loading.
"""

from __future__ import annotations

import argparse
import base64
import dataclasses
import logging
import os
import queue
import shutil
import subprocess
import sys
import tempfile
import threading
import time
import urllib.request
import uuid
from pathlib import Path
from typing import Any, Protocol

from fastapi import FastAPI, HTTPException, Request
from fastapi.responses import FileResponse, JSONResponse
from pydantic import BaseModel, Field

log = logging.getLogger("magi2_server")

# Output (width, height) per resolution tier and aspect ratio. Every dimension
# is a multiple of 16 as required by MAGI-2's Wan2.2 / TurboVAED latents.
MAGI2_SIZES: dict[str, dict[str, tuple[int, int]]] = {
    "480p": {
        "16:9": (848, 480),
        "9:16": (480, 848),
        "4:3": (640, 480),
        "3:4": (480, 640),
        "1:1": (576, 576),
        "21:9": (1008, 432),
    },
    "540p": {
        "16:9": (896, 512),
        "9:16": (512, 896),
        "4:3": (832, 624),
        "3:4": (624, 832),
        "1:1": (720, 720),
        "21:9": (1120, 480),
    },
    "720p": {
        "16:9": (1280, 720),
        "9:16": (720, 1280),
        "4:3": (1120, 832),
        "3:4": (832, 1120),
        "1:1": (960, 960),
        "21:9": (1472, 640),
    },
}

DEFAULT_RATIO = "16:9"
DEFAULT_FPS = 12.5
DEFAULT_STEPS = 16


def resolve_dimensions(
    resolution: str | None,
    ratio: str | None,
    *,
    default_resolution: str = "480p",
) -> tuple[int, int, str, str]:
    """Map an Ark resolution + ratio onto supported MAGI-2 dimensions.

    Cloud Sand defaults to ``1080p``; when a client sends ``1080p`` (or an
    unsupported tier), fall back cleanly to ``default_resolution`` so existing
    ``sand_model="magi-2"`` configs work without modification.
    """
    norm_res = (resolution or "").strip().lower()
    if norm_res not in MAGI2_SIZES:
        norm_res = default_resolution if default_resolution in MAGI2_SIZES else "480p"
    table = MAGI2_SIZES[norm_res]
    norm_ratio = (ratio or "").strip()
    if norm_ratio not in table:
        norm_ratio = DEFAULT_RATIO
    width, height = table[norm_ratio]
    return width, height, norm_res, norm_ratio


def _extract_media_url(item: dict[str, Any], key: str) -> str:
    val = item.get(key)
    if isinstance(val, dict):
        return str(val.get("url") or "").strip()
    if isinstance(val, str):
        return val.strip()
    return ""


def parse_ark_content(content: list[dict[str, Any]]) -> dict[str, Any]:
    """Extract prompt, optional first frame, and optional R2V references."""
    texts: list[str] = []
    first_frame: str | None = None
    last_frame: str | None = None
    ref_images: list[str] = []
    ref_videos: list[str] = []
    ref_audios: list[str] = []

    for item in content:
        if not isinstance(item, dict):
            continue
        kind = str(item.get("type") or "").strip().lower()
        role = str(item.get("role") or "").strip().lower()
        if kind == "text":
            text = str(item.get("text") or "").strip()
            if text:
                texts.append(text)
        elif kind == "image_url":
            url = _extract_media_url(item, "image_url")
            if not url:
                continue
            if role in ("", "first_frame"):
                if first_frame is None:
                    first_frame = url
                else:
                    ref_images.append(url)
            elif role == "last_frame":
                last_frame = url
            else:
                ref_images.append(url)
        elif kind == "video_url":
            url = _extract_media_url(item, "video_url")
            if url:
                ref_videos.append(url)
        elif kind == "audio_url":
            url = _extract_media_url(item, "audio_url")
            if url:
                ref_audios.append(url)

    prompt = "\n".join(texts).strip()
    if not prompt:
        raise ValueError("content must include a non-empty text prompt")
    if first_frame and (ref_images or ref_videos or ref_audios):
        raise ValueError("first_frame cannot be combined with reference media")
    if last_frame:
        raise ValueError("MAGI-2 local server does not support last_frame conditioning")

    return {
        "prompt": prompt,
        "first_frame": first_frame,
        "reference_images": ref_images,
        "reference_videos": ref_videos,
        "reference_audios": ref_audios,
    }


def materialize_media(url_or_path: str, dest_dir: Path, stem: str) -> Path:
    """Turn a data URI, local path, or HTTP(S) URL into a local file under ``dest_dir``."""
    dest_dir.mkdir(parents=True, exist_ok=True)
    if url_or_path.startswith("data:"):
        header, _, b64_data = url_or_path.partition(",")
        if not b64_data:
            raise ValueError(f"invalid data URI for {stem}")
        mime = header[5:].split(";")[0].strip().lower()
        ext_map = {
            "image/png": ".png",
            "image/jpeg": ".jpg",
            "image/jpg": ".jpg",
            "image/webp": ".webp",
            "audio/wav": ".wav",
            "audio/mpeg": ".mp3",
            "audio/mp4": ".m4a",
            "video/mp4": ".mp4",
        }
        ext = ext_map.get(mime, ".bin")
        out = dest_dir / f"{stem}{ext}"
        out.write_bytes(base64.b64decode(b64_data))
        return out

    if url_or_path.startswith(("http://", "https://")):
        suffix = Path(url_or_path.split("?", 1)[0]).suffix or ".bin"
        out = dest_dir / f"{stem}{suffix}"
        req = urllib.request.Request(url_or_path, headers={"User-Agent": "realizer-magi2/1.0"})
        with urllib.request.urlopen(req, timeout=30) as resp:
            out.write_bytes(resp.read())
        return out

    src = Path(url_or_path[7:] if url_or_path.startswith("file://") else url_or_path)
    if not src.is_file():
        raise FileNotFoundError(f"media file not found: {src}")
    return src


@dataclasses.dataclass
class GenerationJob:
    task_id: str
    model: str
    prompt: str
    first_frame: str | None
    reference_images: list[str]
    reference_videos: list[str]
    reference_audios: list[str]
    width: int
    height: int
    resolution: str
    ratio: str
    duration: float
    fps: float
    steps: int
    seed: int
    output_path: Path


@dataclasses.dataclass
class GenerationResult:
    output_path: Path
    frames: int
    fps: float
    actual_duration_s: float
    encode_s: float
    sampling_s: float
    decode_s: float
    cache_state: str
    peak_vram_gib: float = 0.0
    retained_ram_gib: float = 0.0
    retained_vram_gib: float = 0.0


class Magi2Backend(Protocol):
    def cache_info(self) -> dict[str, Any]: ...
    def generate(self, job: GenerationJob) -> GenerationResult: ...


def _save_mp4(
    path: Path,
    frames_f32: Any,
    fps: float,
    waveform: Any | None,
    sample_rate: int = 44100,
) -> None:
    import numpy as np
    import soundfile as sf
    import torch

    frames_u8 = (
        frames_f32.detach().cpu().float().clamp(0, 1).mul(255).round().to(torch.uint8).numpy()
    )
    _t, h, w, _ = frames_u8.shape
    path.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory() as tmp:
        cmd = [
            "ffmpeg",
            "-y",
            "-loglevel",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "rgb24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "pipe:",
        ]
        if waveform is not None:
            wav_np = waveform[0].detach().cpu().float().transpose(0, 1).numpy()
            wav_path = os.path.join(tmp, "audio.wav")
            sf.write(wav_path, wav_np, sample_rate)
            cmd += ["-i", wav_path]
        cmd += [
            "-c:v",
            "libx264",
            "-crf",
            "17",
            "-preset",
            "medium",
            "-pix_fmt",
            "yuv420p",
            "-bf",
            "0",
        ]
        if waveform is not None:
            cmd += ["-c:a", "aac", "-b:a", "192k", "-shortest"]
        staged = os.path.join(tmp, "out.mp4")
        subprocess.run(cmd + [staged], input=np.ascontiguousarray(frames_u8).tobytes(), check=True)
        shutil.move(staged, str(path))


class ComfyWrapperBackend:
    """Headless MAGI-2 backend powered by ComfyUI-MAGI2Wrapper with persistent WeightSession."""

    def __init__(
        self,
        *,
        wrapper_dir: Path,
        models_dir: Path,
        model_name: str = "MAGI-2-NVFP4",
        text_encoder: str = "Qwen3.5-27B-Q4_K_M.gguf",
        device: str = "cuda:0",
        ram_cache_gb: int = 260,
        vram_cache_gb: int = -1,
        tile_size: int = 512,
    ) -> None:
        self.wrapper_dir = Path(wrapper_dir)
        self.models_dir = Path(models_dir)
        self.model_name = model_name
        self.text_encoder = text_encoder
        self.device_str = device
        self.ram_cache_gb = ram_cache_gb
        self.vram_cache_gb = vram_cache_gb
        self.tile_size = tile_size
        self._session: Any = None
        self._files: Any = None
        self._initialized = False

    def _ensure_init(self) -> None:
        if self._initialized:
            return
        wrapper_str = str(self.wrapper_dir)
        if wrapper_str not in sys.path:
            sys.path.insert(0, wrapper_str)
        from backend.session import WeightSession
        from backend.weights import inspect_checkpoint

        root = self.models_dir / self.model_name
        self._files = inspect_checkpoint(root)
        self._session = WeightSession()
        self._initialized = True
        log.info("Initialized MAGI-2 checkpoint %s (%d shards)", root, len(self._files))

    def cache_info(self) -> dict[str, Any]:
        if not self._initialized or self._session is None:
            return {"initialized": False, "ram_gib": 0.0, "vram_gib": 0.0}
        import torch

        ram_gib, vram_gib = self._session.retained_gib(torch.device(self.device_str))
        return {
            "initialized": True,
            "ram_gib": round(float(ram_gib), 2),
            "vram_gib": round(float(vram_gib), 2),
        }

    def generate(self, job: GenerationJob) -> GenerationResult:
        if job.reference_images or job.reference_videos or job.reference_audios:
            raise ValueError(
                "R2V references require Qwen3.5 vision shard (not yet enabled in this server)"
            )
        self._ensure_init()

        import numpy as np
        import torch
        from PIL import Image

        from backend.media import decode_audio, decode_video, encode_frame
        from backend.memory import plan_clip, requested_limits
        from backend.sampler import lengths, sample
        from backend.text import encode_text

        device = torch.device(self.device_str)
        torch.cuda.set_device(device)
        torch.cuda.reset_peak_memory_stats(device)

        root = self.models_dir / self.model_name
        text_path = self.models_dir / self.text_encoder
        turbo_path = self.models_dir / "turbo_vae"
        ear_path = self.models_dir / "ear_vae.pyt"
        wan_path = self.models_dir / "Wan2.2_VAE.pth"
        stats_path = root / "audio_latent_stats.safetensors"

        before_ram, before_vram = self._session.retained_gib(device)
        cache_state = "warm" if (before_ram + before_vram) > 1.0 else "cold"

        t_enc = time.time()
        text_feat = encode_text(text_path, job.prompt, device, roots=[self.models_dir])
        first_frame = None
        if job.first_frame:
            with tempfile.TemporaryDirectory() as tmp:
                img_path = materialize_media(job.first_frame, Path(tmp), "first_frame")
                arr = np.asarray(Image.open(img_path).convert("RGB"), dtype=np.float32) / 255.0
                img_tensor = torch.from_numpy(arr)[None]
                first_frame = encode_frame(wan_path, img_tensor, job.width, job.height, device)
        encode_s = time.time() - t_enc
        torch.cuda.empty_cache()

        t_lat, a_lat = lengths(job.duration, job.fps)
        tokens = t_lat * (job.height // 16) * (job.width // 16) + a_lat + len(text_feat)
        swap = requested_limits(
            experts=0,
            chunk=0,
            prefetch=True,
            grouped=True,
            ram=self.ram_cache_gb,
            vram=self.vram_cache_gb,
        )
        swap = plan_clip(swap, tokens, device, self._session)

        t_samp = time.time()
        video, audio = sample(
            root,
            swap,
            text_feat,
            job.width,
            job.height,
            job.duration,
            job.fps,
            job.steps,
            job.seed,
            device,
            first_frame=first_frame,
            files=self._files,
            session=self._session,
        )
        sampling_s = time.time() - t_samp
        peak_vram = torch.cuda.max_memory_allocated(device) / 1024**3
        ram_gib, vram_gib = self._session.retained_gib(device)

        t_dec = time.time()
        frames = decode_video(turbo_path, video, job.fps, device, tile_size=self.tile_size)
        sound = decode_audio(ear_path, stats_path, audio, device)
        length = round(len(frames) * sound["sample_rate"] / job.fps)
        waveform = sound["waveform"][..., :length].contiguous()
        _save_mp4(job.output_path, frames, job.fps, waveform, sound["sample_rate"])
        decode_s = time.time() - t_dec

        return GenerationResult(
            output_path=job.output_path,
            frames=int(len(frames)),
            fps=float(job.fps),
            actual_duration_s=round(len(frames) / float(job.fps), 3),
            encode_s=round(encode_s, 2),
            sampling_s=round(sampling_s, 2),
            decode_s=round(decode_s, 2),
            cache_state=cache_state,
            peak_vram_gib=round(peak_vram, 2),
            retained_ram_gib=round(float(ram_gib), 2),
            retained_vram_gib=round(float(vram_gib), 2),
        )


class ArkCreateRequest(BaseModel):
    model: str = "magi-2-local"
    content: list[dict[str, Any]] = Field(default_factory=list)
    resolution: str | None = None
    duration: float = 5.0
    ratio: str | None = None
    seed: int | None = None
    fps: float | None = None
    steps: int | None = None
    enhance_prompt: bool | None = None


class TaskManager:
    """Thread-safe serialized task queue for local MAGI-2 generation."""

    def __init__(
        self,
        backend: Magi2Backend,
        output_dir: Path,
        *,
        default_resolution: str = "480p",
        default_fps: float = DEFAULT_FPS,
        default_steps: int = DEFAULT_STEPS,
    ) -> None:
        self.backend = backend
        self.output_dir = Path(output_dir)
        self.output_dir.mkdir(parents=True, exist_ok=True)
        self.default_resolution = default_resolution
        self.default_fps = default_fps
        self.default_steps = default_steps

        self._lock = threading.Lock()
        self._tasks: dict[str, dict[str, Any]] = {}
        self._queue: queue.Queue[GenerationJob | None] = queue.Queue()
        self._active_id: str | None = None
        self._worker = threading.Thread(target=self._run_loop, name="magi2-worker", daemon=True)
        self._worker.start()

    def submit(self, req: ArkCreateRequest, *, base_url: str) -> str:
        parsed = parse_ark_content(req.content)
        width, height, res_name, ratio = resolve_dimensions(
            req.resolution, req.ratio, default_resolution=self.default_resolution
        )
        duration = max(1.0, min(30.0, float(req.duration or 5.0)))
        fps = float(req.fps) if req.fps in (12.5, 25.0) else self.default_fps
        steps = max(1, min(100, int(req.steps or self.default_steps)))
        seed = int(req.seed) if req.seed is not None else 42

        task_id = f"magi2-{uuid.uuid4().hex[:12]}"
        out_name = f"{task_id}.mp4"
        out_path = self.output_dir / out_name
        video_url = f"{base_url.rstrip('/')}/files/{out_name}"

        job = GenerationJob(
            task_id=task_id,
            model=req.model,
            prompt=parsed["prompt"],
            first_frame=parsed["first_frame"],
            reference_images=parsed["reference_images"],
            reference_videos=parsed["reference_videos"],
            reference_audios=parsed["reference_audios"],
            width=width,
            height=height,
            resolution=res_name,
            ratio=ratio,
            duration=duration,
            fps=fps,
            steps=steps,
            seed=seed,
            output_path=out_path,
        )
        with self._lock:
            self._tasks[task_id] = {
                "id": task_id,
                "model": req.model,
                "status": "queued",
                "resolution": res_name,
                "duration": int(round(duration)),
                "ratio": ratio,
                "video_url": video_url,
                "content": {},
                "error": None,
                "created_at": time.time(),
                "meta": {
                    "width": width,
                    "height": height,
                    "fps": fps,
                    "steps": steps,
                    "seed": seed,
                },
            }
        self._queue.put(job)
        return task_id

    def get(self, task_id: str) -> dict[str, Any] | None:
        with self._lock:
            rec = self._tasks.get(task_id)
            if rec is None:
                return None
            out = {
                "id": rec["id"],
                "model": rec["model"],
                "status": rec["status"],
                "resolution": rec["resolution"],
                "duration": rec["duration"],
                "content": dict(rec["content"]),
                "meta": dict(rec["meta"]),
            }
            if rec["error"]:
                out["error"] = rec["error"]
            return out

    def stats(self) -> dict[str, Any]:
        with self._lock:
            return {
                "active_task": self._active_id,
                "queue_depth": self._queue.qsize(),
                "total_tasks": len(self._tasks),
            }

    def close(self) -> None:
        self._queue.put(None)
        self._worker.join(timeout=2.0)

    def _run_loop(self) -> None:
        while True:
            job = self._queue.get()
            if job is None:
                return
            with self._lock:
                self._active_id = job.task_id
                if job.task_id in self._tasks:
                    self._tasks[job.task_id]["status"] = "running"
            try:
                result = self.backend.generate(job)
                with self._lock:
                    rec = self._tasks[job.task_id]
                    rec["status"] = "succeeded"
                    rec["content"] = {"video_url": rec["video_url"]}
                    rec["meta"].update(
                        {
                            "frames": result.frames,
                            "actual_duration_s": result.actual_duration_s,
                            "encode_s": result.encode_s,
                            "sampling_s": result.sampling_s,
                            "decode_s": result.decode_s,
                            "cache_state": result.cache_state,
                            "peak_vram_gib": result.peak_vram_gib,
                            "retained_ram_gib": result.retained_ram_gib,
                            "retained_vram_gib": result.retained_vram_gib,
                        }
                    )
            except Exception as exc:
                log.exception("Task %s failed", job.task_id)
                with self._lock:
                    rec = self._tasks[job.task_id]
                    rec["status"] = "failed"
                    rec["error"] = {"code": type(exc).__name__, "message": str(exc)}
            finally:
                with self._lock:
                    self._active_id = None
                self._queue.task_done()


def create_app(
    backend: Magi2Backend,
    *,
    output_dir: Path,
    default_resolution: str = "480p",
    default_fps: float = DEFAULT_FPS,
    default_steps: int = DEFAULT_STEPS,
    api_key: str = "",
    model_label: str = "MAGI-2-NVFP4",
    device_label: str = "cuda:0",
) -> FastAPI:
    app = FastAPI(title="Realizer Local MAGI-2 Ark Server", version="0.1.0")
    manager = TaskManager(
        backend,
        output_dir,
        default_resolution=default_resolution,
        default_fps=default_fps,
        default_steps=default_steps,
    )
    app.state.manager = manager

    def _check_auth(request: Request) -> None:
        if not api_key:
            return
        auth = request.headers.get("authorization", "")
        if auth != f"Bearer {api_key}":
            raise HTTPException(status_code=401, detail="Invalid or missing Bearer token")

    @app.get("/health")
    def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model": model_label,
            "device": device_label,
            "default_resolution": default_resolution,
            "default_fps": default_fps,
            "default_steps": default_steps,
            "cache": backend.cache_info(),
            **manager.stats(),
        }

    def _create_task(req: ArkCreateRequest, request: Request) -> JSONResponse:
        _check_auth(request)
        try:
            task_id = manager.submit(req, base_url=str(request.base_url))
        except ValueError as exc:
            return JSONResponse(
                status_code=400,
                content={"error": {"code": "InvalidRequest", "message": str(exc)}},
            )
        return JSONResponse(status_code=200, content={"id": task_id})

    def _get_task(task_id: str, request: Request) -> JSONResponse:
        _check_auth(request)
        rec = manager.get(task_id)
        if rec is None:
            return JSONResponse(
                status_code=404,
                content={"error": {"code": "NotFound", "message": f"unknown task {task_id}"}},
            )
        return JSONResponse(status_code=200, content=rec)

    @app.post("/api/v3/contents/generations/tasks")
    def create_task_v3(req: ArkCreateRequest, request: Request) -> JSONResponse:
        return _create_task(req, request)

    @app.post("/contents/generations/tasks")
    def create_task_root(req: ArkCreateRequest, request: Request) -> JSONResponse:
        return _create_task(req, request)

    @app.get("/api/v3/contents/generations/tasks/{task_id}")
    def get_task_v3(task_id: str, request: Request) -> JSONResponse:
        return _get_task(task_id, request)

    @app.get("/contents/generations/tasks/{task_id}")
    def get_task_root(task_id: str, request: Request) -> JSONResponse:
        return _get_task(task_id, request)

    @app.get("/files/{filename}")
    def download_file(filename: str) -> FileResponse:
        safe_name = Path(filename).name
        if safe_name != filename or not safe_name.endswith(".mp4"):
            raise HTTPException(status_code=400, detail="invalid filename")
        path = Path(output_dir) / safe_name
        if not path.is_file():
            raise HTTPException(status_code=404, detail="file not found")
        return FileResponse(path, media_type="video/mp4", filename=safe_name)

    return app


def main() -> None:
    parser = argparse.ArgumentParser(description="Run local Sand Ark-compatible MAGI-2 server")
    parser.add_argument("--host", default="127.0.0.1")
    parser.add_argument("--port", type=int, default=8015)
    parser.add_argument("--wrapper-dir", type=Path, default=Path("/data/magi2/ComfyUI-MAGI2Wrapper"))
    parser.add_argument("--models-dir", type=Path, default=Path("/data/magi2/models"))
    parser.add_argument("--model-name", default="MAGI-2-NVFP4")
    parser.add_argument("--text-encoder", default="Qwen3.5-27B-Q4_K_M.gguf")
    parser.add_argument("--output-dir", type=Path, default=Path("/data/magi2/output/ark_server"))
    parser.add_argument("--device", default="cuda:0")
    parser.add_argument("--ram-cache-gb", type=int, default=260)
    parser.add_argument("--vram-cache-gb", type=int, default=-1)
    parser.add_argument("--tile-size", type=int, default=512)
    parser.add_argument("--default-resolution", choices=list(MAGI2_SIZES), default="480p")
    parser.add_argument("--default-fps", type=float, choices=[12.5, 25.0], default=12.5)
    parser.add_argument("--default-steps", type=int, default=16)
    parser.add_argument("--api-key", default=os.environ.get("MAGI2_API_KEY", ""))
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="[%(asctime)s] %(levelname)s %(name)s: %(message)s",
    )
    backend = ComfyWrapperBackend(
        wrapper_dir=args.wrapper_dir,
        models_dir=args.models_dir,
        model_name=args.model_name,
        text_encoder=args.text_encoder,
        device=args.device,
        ram_cache_gb=args.ram_cache_gb,
        vram_cache_gb=args.vram_cache_gb,
        tile_size=args.tile_size,
    )
    app = create_app(
        backend,
        output_dir=args.output_dir,
        default_resolution=args.default_resolution,
        default_fps=args.default_fps,
        default_steps=args.default_steps,
        api_key=args.api_key,
        model_label=args.model_name,
        device_label=args.device,
    )
    import uvicorn

    uvicorn.run(app, host=args.host, port=args.port, log_level="info")


if __name__ == "__main__":
    main()
