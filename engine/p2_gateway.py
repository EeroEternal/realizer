"""Async MiniMax-H3-compatible gateway in front of local FastH3 (engine/server.py).

Accepts the same /v2/video_generation and /v2/query/video_generation/{id} shapes
that cloud/worker.mjs sends, enqueues work onto local FastH3 (/v1/videos/sync),
and serves completed MP4 clips via /media/{id}.mp4 with Range support.
"""

from __future__ import annotations

import asyncio
import base64
import hmac
import io
import json
import os
import random
import re
import secrets
import time
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any

import httpx
import uvicorn
from fastapi import FastAPI, Header, HTTPException, Request
from fastapi.responses import FileResponse
from PIL import Image

GATEWAY_PORT = int(os.environ.get("P2_GATEWAY_PORT", "8010"))
GATEWAY_HOST = os.environ.get("P2_GATEWAY_HOST", "127.0.0.1")
FASTH3_URL = os.environ.get("P2_FASTH3_URL", "http://127.0.0.1:8003").rstrip("/")
ORIGIN_SECRET = os.environ.get("P2_ORIGIN_SECRET", "")
MEDIA_DIR = Path(os.environ.get("P2_MEDIA_DIR", "/workspace/p2_gateway_media"))
MAX_QUEUE = int(os.environ.get("P2_MAX_QUEUE", "16"))
MAX_MEDIA_FILES = int(os.environ.get("P2_MEDIA_MAX_FILES", "200"))
DEFAULT_STEPS = int(os.environ.get("P2_DEFAULT_STEPS", "4"))
DEFAULT_FLOW_SHIFT = float(os.environ.get("P2_DEFAULT_FLOW_SHIFT", "6.0"))

TASK_ID_RE = re.compile(r"^p2_[0-9a-f]{32}$")
DATA_IMAGE_RE = re.compile(r"^data:image/(png|jpeg);base64,([A-Za-z0-9+/]+=*)$")

FIXED_DIMS: dict[tuple[str, str], tuple[int, int]] = {
    ("768P", "16:9"): (1344, 768),
    ("768P", "9:16"): (768, 1344),
    ("768P", "1:1"): (1024, 1024),
    ("480P", "16:9"): (832, 480),
    ("480P", "9:16"): (480, 832),
    ("480P", "1:1"): (640, 640),
}


def _snap32(value: float, low: int, high: int) -> int:
    snapped = int(round(value / 32.0)) * 32
    return max(low, min(high, snapped))


def resolve_dimensions(
    resolution: str,
    ratio: str,
    first_frame_bytes: bytes | None,
) -> tuple[int, int, str]:
    res = "480P" if str(resolution).upper() == "480P" else "768P"
    if (res, ratio) in FIXED_DIMS:
        w, h = FIXED_DIMS[(res, ratio)]
        return w, h, ratio

    if first_frame_bytes:
        try:
            with Image.open(io.BytesIO(first_frame_bytes)) as img:
                iw, ih = img.size
            if iw > 0 and ih > 0:
                short = 480 if res == "480P" else 768
                long_cap = 832 if res == "480P" else 1344
                if iw >= ih:
                    h = short
                    w = _snap32(short * (iw / ih), short, long_cap)
                    return w, h, "16:9"
                w = short
                h = _snap32(short * (ih / iw), short, long_cap)
                return w, h, "9:16"
        except Exception:
            pass

    w, h = FIXED_DIMS[(res, "16:9")]
    return w, h, "16:9"


def decode_data_image(url: str) -> tuple[bytes, str]:
    m = DATA_IMAGE_RE.match(url or "")
    if not m:
        raise HTTPException(status_code=400, detail="Invalid inline image data URL")
    subtype = m.group(1)
    try:
        raw = base64.b64decode(m.group(2), validate=True)
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid base64 image payload") from exc
    if not raw or len(raw) > 12 * 1024 * 1024:
        raise HTTPException(status_code=400, detail="Image size out of range")
    return raw, f"image/{subtype}"


def engine_target(references: bool, quality: str) -> tuple[str, str]:
    """Only the operator may configure worker addresses. Never cross partitions on retry."""
    if quality not in ("turbo4", "turbo8", "base"):
        raise HTTPException(status_code=400, detail="Unknown H3 quality")
    partition = "transformer_ref" if references else "transformer"
    family = "REF2VA" if references else "FL2VA"
    default = FASTH3_URL if quality == "turbo4" and not references else ""
    endpoint = os.environ.get(f"P2_{family}_{quality.upper()}_URL", default).rstrip("/")
    if not endpoint:
        raise HTTPException(status_code=503, detail=f"{family} {quality} worker is not configured")
    return endpoint, partition


def parse_h3_payload(body: dict[str, Any]) -> dict[str, Any]:
    content = body.get("content")
    if not isinstance(content, list) or not content:
        raise HTTPException(status_code=400, detail="content list is required")

    texts: list[str] = []
    first_frame: tuple[bytes, str] | None = None
    last_frame: tuple[bytes, str] | None = None
    references: list[tuple[bytes, str]] = []

    for item in content:
        if not isinstance(item, dict):
            continue
        kind = item.get("type")
        if kind == "text":
            txt = str(item.get("text") or "").strip()
            if txt:
                texts.append(txt)
        elif kind == "image_url":
            role = str(item.get("role") or "first_frame")
            img_obj = item.get("image_url")
            url = img_obj.get("url") if isinstance(img_obj, dict) else ""
            decoded = decode_data_image(str(url))
            if role == "first_frame":
                first_frame = decoded
            elif role == "last_frame":
                last_frame = decoded
            elif role == "reference_image":
                references.append(decoded)

    prompt = "\n".join(texts).strip()
    if not prompt or len(prompt) > 7500:
        raise HTTPException(status_code=400, detail="Prompt is required")
    if (first_frame or last_frame) and references:
        raise HTTPException(status_code=400, detail="Cannot mix first/last frame with reference_image")
    if len(references) > 9:
        raise HTTPException(status_code=400, detail="At most 9 reference images are supported")

    raw_dur = body.get("duration", 5)
    try:
        duration = max(5, min(14, int(raw_dur)))
    except (TypeError, ValueError):
        duration = 5

    resolution = str(body.get("resolution") or "768P").upper()
    ratio = str(body.get("ratio") or "16:9")
    width, height, aspect_ratio = resolve_dimensions(
        resolution, ratio, first_frame[0] if first_frame else None
    )

    seed = body.get("seed")
    if not isinstance(seed, int) or seed < 0:
        seed = random.randint(1, 2_147_483_647)

    quality = body.get("quality", "turbo4")
    if not isinstance(quality, str):
        raise HTTPException(status_code=400, detail="Invalid quality")
    endpoint, partition = engine_target(bool(references), quality)
    return {
        "endpoint": endpoint,
        "quality": quality,
        "partition": partition,
        "prompt": prompt,
        "duration": duration,
        "width": width,
        "height": height,
        "aspect_ratio": aspect_ratio,
        "seed": seed,
        "first_frame": first_frame,
        "last_frame": last_frame,
        "references": references,
    }


class JobStore:
    def __init__(self, media_dir: Path) -> None:
        self.media_dir = media_dir
        self.media_dir.mkdir(parents=True, exist_ok=True)
        self.jobs: dict[str, dict[str, Any]] = {}
        self.queue: asyncio.Queue[tuple[str, dict[str, Any]]] = asyncio.Queue(maxsize=MAX_QUEUE)
        self.running_task_id: str | None = None
        self._load_existing()

    def _meta_path(self, task_id: str) -> Path:
        return self.media_dir / f"{task_id}.json"

    def media_path(self, task_id: str) -> Path:
        return self.media_dir / f"{task_id}.mp4"

    def _load_existing(self) -> None:
        for meta_file in self.media_dir.glob("p2_*.json"):
            try:
                data = json.loads(meta_file.read_text(encoding="utf-8"))
                tid = str(data.get("id") or meta_file.stem)
                if not TASK_ID_RE.match(tid):
                    continue
                if data.get("status") in ("queued", "running"):
                    data["status"] = "failed"
                    data["error"] = "Gateway restarted before task completed"
                    meta_file.write_text(json.dumps(data), encoding="utf-8")
                self.jobs[tid] = data
            except Exception:
                continue

    def _save_meta(self, task_id: str) -> None:
        rec = self.jobs.get(task_id)
        if not rec:
            return
        tmp = self._meta_path(task_id).with_suffix(".json.tmp")
        tmp.write_text(json.dumps(rec, ensure_ascii=False), encoding="utf-8")
        tmp.replace(self._meta_path(task_id))

    def prune_old(self) -> None:
        mp4s = sorted(self.media_dir.glob("p2_*.mp4"), key=lambda p: p.stat().st_mtime, reverse=True)
        for stale in mp4s[MAX_MEDIA_FILES:]:
            tid = stale.stem
            stale.unlink(missing_ok=True)
            self._meta_path(tid).unlink(missing_ok=True)
            self.jobs.pop(tid, None)

    def create(self, spec: dict[str, Any]) -> str:
        task_id = f"p2_{secrets.token_hex(16)}"
        now = time.time()
        self.jobs[task_id] = {
            "id": task_id,
            "status": "queued",
            "created_at": now,
            "updated_at": now,
            "duration": spec["duration"],
            "quality": spec["quality"],
            "partition": spec["partition"],
            "seed": spec["seed"],
            "width": spec["width"],
            "height": spec["height"],
            "error": None,
        }
        self._save_meta(task_id)
        try:
            self.queue.put_nowait((task_id, spec))
        except asyncio.QueueFull as exc:
            self.jobs.pop(task_id, None)
            self._meta_path(task_id).unlink(missing_ok=True)
            raise HTTPException(status_code=429, detail="GPU generation queue is full, please retry shortly") from exc
        return task_id

    def get(self, task_id: str) -> dict[str, Any] | None:
        if task_id in self.jobs:
            return self.jobs[task_id]
        meta = self._meta_path(task_id)
        if meta.is_file():
            try:
                data = json.loads(meta.read_text(encoding="utf-8"))
                self.jobs[task_id] = data
                return data
            except Exception:
                return None
        if self.media_path(task_id).is_file():
            return {"id": task_id, "status": "succeeded"}
        return None

    async def worker_loop(self) -> None:
        async with httpx.AsyncClient(timeout=httpx.Timeout(1800.0, connect=10.0)) as client:
            while True:
                task_id, spec = await self.queue.get()
                self.running_task_id = task_id
                rec = self.jobs[task_id]
                rec["status"] = "running"
                rec["updated_at"] = time.time()
                self._save_meta(task_id)
                try:
                    data = {
                        "prompt": spec["prompt"],
                        "width": str(spec["width"]),
                        "height": str(spec["height"]),
                        "aspect_ratio": spec["aspect_ratio"],
                        "fps": "24",
                        "seed": str(spec["seed"]),
                        "extra_params": json.dumps({"duration": float(spec["duration"])}),
                    }
                    endpoint = spec["endpoint"]
                    check = await client.get(f"{endpoint}/health", timeout=8.0)
                    check.raise_for_status()
                    info = check.json()
                    if (info.get("status") != "healthy" or info.get("partition") != spec["partition"]
                            or info.get("quality") != spec["quality"]):
                        raise RuntimeError("H3 worker profile mismatch")
                    if spec["quality"] == "turbo4":
                        data.update(num_inference_steps=str(DEFAULT_STEPS), flow_shift=str(DEFAULT_FLOW_SHIFT))
                    files: list[tuple[str, tuple[str, bytes, str]]] = []
                    if spec["first_frame"] is not None:
                        raw, mime = spec["first_frame"]
                        ext = "png" if mime == "image/png" else "jpg"
                        files.append(("input_reference", (f"first.{ext}", raw, mime)))
                    if spec["last_frame"] is not None:
                        raw, mime = spec["last_frame"]
                        ext = "png" if mime == "image/png" else "jpg"
                        files.append(("last_reference", (f"last.{ext}", raw, mime)))
                    for idx, (raw, mime) in enumerate(spec["references"]):
                        ext = "png" if mime == "image/png" else "jpg"
                        files.append(("reference_images", (f"ref_{idx}.{ext}", raw, mime)))

                    resp = None
                    last_conn_err: Exception | None = None
                    for attempt in range(30):
                        try:
                            resp = await client.post(
                                f"{endpoint}/v1/videos/sync", data=data, files=files or None
                            )
                            last_conn_err = None
                            break
                        except httpx.ConnectError as exc:
                            last_conn_err = exc
                            if attempt < 29:
                                await asyncio.sleep(3.0)
                    if resp is None:
                        raise RuntimeError(f"FastH3 unreachable: {last_conn_err}")
                    if resp.status_code != 200 or not resp.headers.get("content-type", "").startswith("video/mp4"):
                        detail = resp.text[:300]
                        raise RuntimeError(f"FastH3 HTTP {resp.status_code}: {detail}")

                    if (resp.headers.get("x-h3-partition") != spec["partition"]
                            or resp.headers.get("x-h3-quality") != spec["quality"]):
                        raise RuntimeError("Unexpected H3 inference profile")
                    out_path = self.media_path(task_id)
                    tmp_path = out_path.with_suffix(".mp4.tmp")
                    tmp_path.write_bytes(resp.content)
                    tmp_path.replace(out_path)

                    rec["status"] = "succeeded"
                    rec["updated_at"] = time.time()
                    rec["e2e_s"] = resp.headers.get("x-e2e-seconds")
                    rec["size_bytes"] = len(resp.content)
                    self._save_meta(task_id)
                    self.prune_old()
                except Exception as exc:
                    rec["status"] = "failed"
                    rec["updated_at"] = time.time()
                    rec["error"] = str(exc).replace(spec["endpoint"], "H3 worker")[:300]
                    self._save_meta(task_id)
                finally:
                    self.running_task_id = None
                    self.queue.task_done()


store = JobStore(MEDIA_DIR)


def verify_origin_token(x_origin_token: str | None) -> None:
    if not ORIGIN_SECRET:
        raise HTTPException(status_code=503, detail="P2_ORIGIN_SECRET is not configured")
    if not x_origin_token or not hmac.compare_digest(x_origin_token, ORIGIN_SECRET):
        raise HTTPException(status_code=401, detail="Unauthorized origin request")


@asynccontextmanager
async def lifespan(_app: FastAPI):
    worker = asyncio.create_task(store.worker_loop())
    try:
        yield
    finally:
        worker.cancel()
        try:
            await worker
        except asyncio.CancelledError:
            pass


app = FastAPI(title="Realizer P2 FastH3 Gateway", lifespan=lifespan)


@app.get("/health")
async def health():
    fast_h3: dict[str, Any] = {"status": "unreachable"}
    try:
        async with httpx.AsyncClient(timeout=3.0) as client:
            r = await client.get(f"{FASTH3_URL}/health")
            if r.status_code == 200:
                fast_h3 = r.json()
    except Exception:
        pass
    return {
        "status": "ok" if fast_h3.get("status") == "healthy" else "degraded",
        "fast_h3_healthy": fast_h3.get("status") == "healthy",
        "world_size": fast_h3.get("world_size"),
        "model": fast_h3.get("model"),
        "lora": fast_h3.get("lora"),
        "queue_depth": store.queue.qsize(),
        "running_task": store.running_task_id is not None,
    }


@app.post("/v2/video_generation")
async def create_video_generation(
    request: Request,
    x_origin_token: str | None = Header(default=None, alias="X-Origin-Token"),
):
    verify_origin_token(x_origin_token)
    try:
        body = await request.json()
    except Exception as exc:
        raise HTTPException(status_code=400, detail="Invalid JSON body") from exc
    if not isinstance(body, dict):
        raise HTTPException(status_code=400, detail="JSON object required")
    spec = parse_h3_payload(body)
    task_id = store.create(spec)
    return {"task_id": task_id, "status": "queued"}


@app.get("/v2/query/video_generation/{task_id}")
async def query_video_generation(
    task_id: str,
    x_origin_token: str | None = Header(default=None, alias="X-Origin-Token"),
):
    verify_origin_token(x_origin_token)
    if not TASK_ID_RE.match(task_id):
        raise HTTPException(status_code=400, detail="Invalid task_id")
    rec = store.get(task_id)
    if not rec:
        return {"status": "expired"}
    status = rec["status"]
    if status == "succeeded" and store.media_path(task_id).is_file():
        return {
            "status": "succeeded",
            "content": {"url": f"/api/p2/media/{task_id}.mp4"},
            "quality": rec.get("quality"),
            "partition": rec.get("partition"),
            "seed": rec.get("seed"),
        }
    if status == "succeeded":
        return {"status": "expired"}
    out: dict[str, Any] = {"status": status}
    if rec.get("error"):
        out["error"] = rec["error"]
    return out


@app.api_route("/media/{task_id}.mp4", methods=["GET", "HEAD"])
async def get_media(
    task_id: str,
    x_origin_token: str | None = Header(default=None, alias="X-Origin-Token"),
):
    verify_origin_token(x_origin_token)
    if not TASK_ID_RE.match(task_id):
        raise HTTPException(status_code=404, detail="Not found")
    path = store.media_path(task_id)
    if not path.is_file():
        raise HTTPException(status_code=404, detail="Video expired or not found")
    return FileResponse(
        path,
        media_type="video/mp4",
        headers={"Cache-Control": "private, max-age=3600"},
    )


if __name__ == "__main__":
    uvicorn.run(app, host=GATEWAY_HOST, port=GATEWAY_PORT, log_level="info")
