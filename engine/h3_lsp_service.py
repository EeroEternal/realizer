"""Opt-in FastH3 LSP checkpoint store and synchronous local-repair service."""

from __future__ import annotations

import contextlib
import math
import threading
import time
import uuid
from collections import OrderedDict
from dataclasses import dataclass, field
from types import SimpleNamespace
from typing import Any, Callable

import numpy as np
import torch

from fast_dit import FastH3Transformer
from h3_latent_losses import LatentGoals
from h3_latent_opt import optimize_local
from h3_local_repair import editable_audio_tokens, project_labels
from h3_packed_replay import PersonGuide, replay_packed_prompt


@dataclass(frozen=True)
class LspCheckpoint:
    """Immutable CPU snapshot captured right before a denoising step."""

    key: str
    step_index: int
    total_steps: int
    video_shape: tuple[int, int, int]  # (frames, height, width)
    fps: int
    nlf: int
    lh: int
    lw: int
    num_audio_latents: int
    nv: int
    na: int
    base_prompt: str
    model_name: str
    partition: str
    task_mode: str
    latents: torch.Tensor
    audio_latents: torch.Tensor
    prompt_embeds: torch.Tensor
    denoiser_input_fields: dict[str, torch.Tensor]
    row_timestep_plan: tuple[tuple[torch.Tensor, torch.Tensor], ...]
    scheduler_timesteps: torch.Tensor
    scheduler_sigmas: torch.Tensor
    scheduler_step_index: int | None
    audio_scheduler_timesteps: torch.Tensor
    audio_scheduler_sigmas: torch.Tensor
    audio_scheduler_step_index: int | None
    attention_kwargs: dict[str, Any] | None = None
    keyframe_image: Any = None
    created_at: float = field(default_factory=time.time)

    def summary(self) -> dict[str, Any]:
        frames, height, width = self.video_shape
        return {
            "key": self.key,
            "step_index": self.step_index,
            "total_steps": self.total_steps,
            "frames": frames,
            "height": height,
            "width": width,
            "fps": self.fps,
            "base_prompt": self.base_prompt,
            "model_name": self.model_name,
            "partition": self.partition,
            "task_mode": self.task_mode,
            "created_at": round(self.created_at, 3),
        }


class LspCheckpointStore:
    """Bounded thread-safe LRU store for CPU LSP checkpoints."""

    def __init__(self, max_entries: int = 4) -> None:
        if type(max_entries) is not int or max_entries < 1:
            raise ValueError("max_entries must be a positive int")
        self._max_entries = max_entries
        self._lock = threading.Lock()
        self._items: OrderedDict[str, LspCheckpoint] = OrderedDict()

    def put(self, ckpt: LspCheckpoint) -> None:
        with self._lock:
            self._items[ckpt.key] = ckpt
            self._items.move_to_end(ckpt.key)
            while len(self._items) > self._max_entries:
                self._items.popitem(last=False)

    def get(self, key: str) -> LspCheckpoint | None:
        with self._lock:
            ckpt = self._items.get(key)
            if ckpt is not None:
                self._items.move_to_end(key)
            return ckpt

    def delete(self, key: str) -> bool:
        with self._lock:
            return self._items.pop(key, None) is not None

    def list_meta(self) -> list[dict[str, Any]]:
        with self._lock:
            return [c.summary() for c in reversed(self._items.values())]

    def __len__(self) -> int:
        with self._lock:
            return len(self._items)


def parse_lsp_checkpoint_request(
    raw: Any,
    *,
    num_steps: int,
) -> tuple[bool, int, str]:
    """Parse opt-in `lsp_checkpoint` config from `/v1/videos/sync` extra_params."""
    if not raw:
        return False, 0, ""
    if not isinstance(raw, dict):
        raise ValueError("lsp_checkpoint must be an object")
    if not raw.get("enabled"):
        return False, 0, ""
    step_index = raw.get("step_index")
    if step_index is None:
        # Default to ~1/3 through the denoising trajectory for strong local leverage
        step_index = max(0, min(num_steps - 1, num_steps // 3))
    if type(step_index) is not int or not 0 <= step_index < num_steps:
        raise ValueError(f"lsp_checkpoint.step_index must be an int in [0, {num_steps - 1}]")
    key = raw.get("key")
    if key is None or key == "":
        key = f"lsp-{uuid.uuid4().hex[:10]}"
    if not isinstance(key, str) or not (1 <= len(key) <= 64) or "/" in key or ".." in key:
        raise ValueError("invalid lsp_checkpoint.key")
    return True, step_index, key


def _box_to_pixels(box: Any, width: int, height: int) -> tuple[int, int, int, int]:
    if not isinstance(box, (list, tuple)) or len(box) != 4:
        raise ValueError("box must be [x0, y0, x1, y1]")
    vals = []
    for v in box:
        if type(v) not in (int, float) or not math.isfinite(v):
            raise ValueError("box coordinates must be finite numbers")
        vals.append(float(v))
    x0, y0, x1, y1 = vals
    # Normalized [0, 1] coordinates when all values <= 1.0
    if 0.0 <= x0 < x1 <= 1.0 and 0.0 <= y0 < y1 <= 1.0:
        px0 = int(round(x0 * width))
        py0 = int(round(y0 * height))
        px1 = int(round(x1 * width))
        py1 = int(round(y1 * height))
    else:
        px0, py0, px1, py1 = int(round(x0)), int(round(y0)), int(round(x1)), int(round(y1))
    px0 = max(0, min(width, px0))
    px1 = max(0, min(width, px1))
    py0 = max(0, min(height, py0))
    py1 = max(0, min(height, py1))
    if not (px0 < px1 and py0 < py1):
        raise ValueError("box must have positive area inside frame bounds")
    return px0, py0, px1, py1


def interpolate_box_keyframes(
    keyframes: Any,
    *,
    frames: int,
    width: int,
    height: int,
) -> dict[int, tuple[int, int, int, int] | None]:
    """Interpolate sorted `[{frame, box, occluded?}, ...]` keyframes across [0, frames).

    Returns a mapping `frame -> (x0, y0, x1, y1)` in pixel coordinates, or `None`
    when a frame is explicitly marked occluded.
    """
    if not isinstance(keyframes, (list, tuple)) or not keyframes:
        raise ValueError("box_keyframes must be a non-empty list of {frame, box} objects")
    parsed: list[tuple[int, tuple[int, int, int, int] | None, bool]] = []
    seen_frames: set[int] = set()
    for entry in keyframes:
        if not isinstance(entry, dict):
            raise ValueError("each keyframe must be an object with 'frame' and 'box'")
        f = entry.get("frame")
        if type(f) is not int or not (0 <= f < frames):
            raise ValueError(f"keyframe frame must be an int in [0, {frames - 1}]")
        if f in seen_frames:
            raise ValueError(f"duplicate keyframe at frame {f}")
        seen_frames.add(f)
        occ = bool(entry.get("occluded", False))
        raw_box = entry.get("box")
        if occ and raw_box is None:
            parsed.append((f, None, True))
        else:
            parsed.append((f, _box_to_pixels(raw_box, width, height), occ))
    parsed.sort(key=lambda item: item[0])

    # Build per-frame lookup by piecewise-linear interpolation between keyframes
    track: dict[int, tuple[int, int, int, int] | None] = {}
    if len(parsed) == 1:
        _, b0, occ0 = parsed[0]
        val = None if occ0 else b0
        for f in range(frames):
            track[f] = val
        return track

    for idx in range(len(parsed)):
        f_cur, b_cur, occ_cur = parsed[idx]
        if idx == 0:
            fill = None if occ_cur else b_cur
            for f in range(0, f_cur + 1):
                track[f] = fill
        if idx + 1 < len(parsed):
            f_nxt, b_nxt, occ_nxt = parsed[idx + 1]
            span = f_nxt - f_cur
            for f in range(f_cur, f_nxt + 1):
                if occ_cur or occ_nxt or b_cur is None or b_nxt is None:
                    # Preserve visible endpoints; mark interior of an occluded span None
                    if f == f_cur and not occ_cur:
                        track[f] = b_cur
                    elif f == f_nxt and not occ_nxt:
                        track[f] = b_nxt
                    else:
                        track[f] = None
                else:
                    alpha = (f - f_cur) / span
                    x0 = int(round(b_cur[0] + alpha * (b_nxt[0] - b_cur[0])))
                    y0 = int(round(b_cur[1] + alpha * (b_nxt[1] - b_cur[1])))
                    x1 = int(round(b_cur[2] + alpha * (b_nxt[2] - b_cur[2])))
                    y1 = int(round(b_cur[3] + alpha * (b_nxt[3] - b_cur[3])))
                    x0, x1 = max(0, min(width - 1, x0)), max(1, min(width, x1))
                    y0, y1 = max(0, min(height - 1, y0)), max(1, min(height, y1))
                    if x1 <= x0:
                        x1 = min(width, x0 + 1)
                    if y1 <= y0:
                        y1 = min(height, y0 + 1)
                    track[f] = (x0, y0, x1, y1)
        else:
            fill = None if occ_cur else b_cur
            for f in range(f_cur, frames):
                track[f] = fill
    return track


def build_labels_from_track(
    video_shape: tuple[int, int, int],
    start: int,
    stop: int,
    *,
    box_keyframes: list[dict[str, Any]] | tuple[dict[str, Any], ...],
    protected_boxes: list[list[float]] | tuple[list[float], ...] = (),
    occluded_boxes: list[list[float]] | tuple[list[float], ...] = (),
    reference_frame: int | None = None,
    reference_box: list[float] | tuple[float, ...] | None = None,
) -> np.ndarray:
    """Construct uint8 [T, H, W] labels from dynamic keyframed bounding boxes."""
    frames, height, width = video_shape
    if type(start) is not int or type(stop) is not int or not (0 <= start < stop <= frames):
        raise ValueError(f"invalid edit window [{start}, {stop}) for {frames} frames")

    track = interpolate_box_keyframes(box_keyframes, frames=frames, width=width, height=height)
    labels = np.zeros((frames, height, width), dtype=np.uint8)
    for f in range(start, stop):
        b = track.get(f)
        if b is not None:
            x0, y0, x1, y1 = b
            labels[f, y0:y1, x0:x1] = 1

    for pbox in protected_boxes:
        px0, py0, px1, py1 = _box_to_pixels(pbox, width, height)
        labels[start:stop, py0:py1, px0:px1] = 2

    if reference_frame is not None:
        if type(reference_frame) is not int or not (0 <= reference_frame < frames):
            raise ValueError("invalid person_guide.reference_frame")
        _, bins = project_labels(torch.from_numpy(labels), start=start, stop=stop)
        ref_bin = int(bins[reference_frame])
        if reference_box is not None:
            rx0, ry0, rx1, ry1 = _box_to_pixels(reference_box, width, height)
        else:
            rb = track.get(reference_frame)
            if rb is None:
                raise ValueError("reference_frame is occluded in box_keyframes; provide reference_box")
            rx0, ry0, rx1, ry1 = rb
        gx0 = (rx0 // 32) * 32
        gy0 = (ry0 // 32) * 32
        gx1 = min(width, ((rx1 + 31) // 32) * 32)
        gy1 = min(height, ((ry1 + 31) // 32) * 32)
        for f in range(frames):
            if int(bins[f]) == ref_bin:
                labels[f, gy0:gy1, gx0:gx1] = 2

    for obox in occluded_boxes:
        ox0, oy0, ox1, oy1 = _box_to_pixels(obox, width, height)
        labels[start:stop, oy0:oy1, ox0:ox1] = 3

    return labels


def parse_audio_window(
    raw_audio_window: Any,
    *,
    unlock_audio: bool,
    start: int,
    stop: int,
    frames: int,
) -> tuple[int, int] | None:
    """Resolve optional audio edit window [a_start, a_stop) for joint A/V dialogue LSP."""
    if raw_audio_window is not None:
        if (
            not isinstance(raw_audio_window, (list, tuple))
            or len(raw_audio_window) != 2
            or any(type(x) is not int for x in raw_audio_window)
        ):
            raise ValueError("audio_window must be [start_frame, stop_frame] of ints")
        a0, a1 = int(raw_audio_window[0]), int(raw_audio_window[1])
        if not (0 <= a0 < a1 <= frames):
            raise ValueError(f"audio_window [{a0}, {a1}) out of range for {frames} frames")
        return (a0, a1)
    if unlock_audio:
        return (int(start), int(stop))
    return None


def _splice_pcm_window(
    ref_wav: np.ndarray,
    edit_wav: np.ndarray,
    *,
    frames: int,
    audio_window: tuple[int, int],
    sample_rate: int = 32000,
    fade_ms: float = 20.0,
) -> np.ndarray:
    """Keep exact reference PCM outside audio_window with a raised-cosine boundary crossfade."""
    if ref_wav.shape != edit_wav.shape:
        return edit_wav
    total_samples = ref_wav.shape[-1]
    a_start, a_stop = audio_window
    s0 = max(0, min(total_samples, int(round(a_start * total_samples / frames))))
    s1 = max(s0, min(total_samples, int(round(a_stop * total_samples / frames))))
    out = ref_wav.copy()
    if s1 <= s0:
        return out
    out[..., s0:s1] = edit_wav[..., s0:s1]
    fade_n = min(int(round(sample_rate * max(0.0, fade_ms) / 1000.0)), (s1 - s0) // 2)
    if fade_n > 1:
        t = np.linspace(0.0, np.pi, fade_n, dtype=np.float32)
        ramp_in = 0.5 * (1.0 - np.cos(t))
        ramp_out = 1.0 - ramp_in
        if s0 > 0:
            out[..., s0 : s0 + fade_n] = (
                ref_wav[..., s0 : s0 + fade_n] * ramp_out
                + edit_wav[..., s0 : s0 + fade_n] * ramp_in
            )
        if s1 < total_samples:
            out[..., s1 - fade_n : s1] = (
                edit_wav[..., s1 - fade_n : s1] * ramp_out
                + ref_wav[..., s1 - fade_n : s1] * ramp_in
            )
    return out


def build_labels_from_boxes(
    video_shape: tuple[int, int, int],
    start: int,
    stop: int,
    *,
    box: list[float] | tuple[float, ...],
    protected_boxes: list[list[float]] | tuple[list[float], ...] = (),
    occluded_boxes: list[list[float]] | tuple[list[float], ...] = (),
    reference_frame: int | None = None,
    reference_box: list[float] | tuple[float, ...] | None = None,
) -> np.ndarray:
    """Construct uint8 [T, H, W] labels from normalized or pixel bounding boxes."""
    frames, height, width = video_shape
    if type(start) is not int or type(stop) is not int or not (0 <= start < stop <= frames):
        raise ValueError(f"invalid edit window [{start}, {stop}) for {frames} frames")

    labels = np.zeros((frames, height, width), dtype=np.uint8)
    x0, y0, x1, y1 = _box_to_pixels(box, width, height)
    labels[start:stop, y0:y1, x0:x1] = 1

    for pbox in protected_boxes:
        px0, py0, px1, py1 = _box_to_pixels(pbox, width, height)
        labels[start:stop, py0:py1, px0:px1] = 2

    if reference_frame is not None:
        if type(reference_frame) is not int or not (0 <= reference_frame < frames):
            raise ValueError("invalid person_guide.reference_frame")
        _, bins = project_labels(torch.from_numpy(labels), start=start, stop=stop)
        ref_bin = int(bins[reference_frame])
        rx0, ry0, rx1, ry1 = _box_to_pixels(reference_box if reference_box is not None else box, width, height)
        # Align outward to 32px cell grid so the reference bin cells project cleanly to label 2
        gx0 = (rx0 // 32) * 32
        gy0 = (ry0 // 32) * 32
        gx1 = min(width, ((rx1 + 31) // 32) * 32)
        gy1 = min(height, ((ry1 + 31) // 32) * 32)
        ref_frames = [f for f in range(frames) if int(bins[f]) == ref_bin]
        for f in ref_frames:
            labels[f, gy0:gy1, gx0:gx1] = 2

    for obox in occluded_boxes:
        ox0, oy0, ox1, oy1 = _box_to_pixels(obox, width, height)
        labels[start:stop, oy0:oy1, ox0:ox1] = 3

    return labels


def build_person_guide_from_spec(
    spec: dict[str, Any],
    *,
    labels: torch.Tensor,
    start: int,
    stop: int,
    video_shape: tuple[int, int, int],
    layer_count: int,
) -> PersonGuide:
    """Build a validated multi-layer PersonGuide from a JSON request dict."""
    if not isinstance(spec, dict):
        raise ValueError("person_guide must be an object")
    frames, height, width = video_shape
    ref_frame = spec.get("reference_frame", 0)
    if type(ref_frame) is not int or not 0 <= ref_frame < frames:
        raise ValueError("invalid person_guide.reference_frame")

    grid, bins = project_labels(labels, start=start, stop=stop)
    full_grid, _ = project_labels(labels, start=0, stop=frames)
    ref_bin = int(bins[ref_frame])

    raw_layers = spec.get("layers", spec.get("layer", 16))
    layers: int | tuple[int, ...]
    if type(raw_layers) is int:
        layers = raw_layers
    elif isinstance(raw_layers, (list, tuple)) and raw_layers and all(type(x) is int for x in raw_layers):
        layers = tuple(raw_layers)
    else:
        raise ValueError("person_guide.layers must be an int or non-empty list of ints")

    identity = spec.get("identity", 0.45)
    mouth = spec.get("mouth", 0.0)
    if type(identity) not in (int, float) or type(mouth) not in (int, float):
        raise ValueError("person_guide identity/mouth must be numbers")

    regions = torch.zeros(grid.shape, dtype=torch.uint8)
    # Default: all protected cells in ref_bin & editable cells in edit window belong to code 1 (identity)
    regions[ref_bin][full_grid[ref_bin] == 2] = 1
    regions[grid == 1] = 1

    # Optional mouth sub-box (static `mouth_box` or dynamic `mouth_keyframes`, code 2)
    mouth_keyframes = spec.get("mouth_keyframes")
    mouth_box = spec.get("mouth_box")
    if mouth_keyframes is not None and float(mouth) > 0:
        mtrack = interpolate_box_keyframes(mouth_keyframes, frames=frames, width=width, height=height)
        for f in range(frames):
            mb = mtrack.get(f)
            if mb is None:
                continue
            mx0, my0, mx1, my1 = mb
            cx0, cy0 = mx0 // 32, my0 // 32
            cx1, cy1 = min(grid.shape[2], (mx1 + 31) // 32), min(grid.shape[1], (my1 + 31) // 32)
            if cy1 <= cy0 or cx1 <= cx0:
                continue
            tb = int(bins[f])
            mouth_slice = torch.zeros((grid.shape[1], grid.shape[2]), dtype=torch.bool)
            mouth_slice[cy0:cy1, cx0:cx1] = True
            if tb == ref_bin:
                regions[ref_bin][mouth_slice & (full_grid[ref_bin] == 2)] = 2
            if start <= f < stop:
                regions[tb][mouth_slice & (grid[tb] == 1)] = 2
    elif mouth_box is not None and float(mouth) > 0:
        mx0, my0, mx1, my1 = _box_to_pixels(mouth_box, width, height)
        cx0, cy0 = mx0 // 32, my0 // 32
        cx1, cy1 = min(grid.shape[2], (mx1 + 31) // 32), min(grid.shape[1], (my1 + 31) // 32)
        if cy1 > cy0 and cx1 > cx0:
            mouth_slice = torch.zeros((grid.shape[1], grid.shape[2]), dtype=torch.bool)
            mouth_slice[cy0:cy1, cx0:cx1] = True
            regions[ref_bin][mouth_slice & (full_grid[ref_bin] == 2)] = 2
            for tb in range(grid.shape[0]):
                regions[tb][mouth_slice & (grid[tb] == 1)] = 2

    guide = PersonGuide(
        regions=regions,
        reference_bin=ref_bin,
        layer=layers,
        identity=float(identity),
        mouth=float(mouth),
    )
    # Pre-validate against layer_count immediately
    guide.prepare(
        labels,
        start,
        stop,
        torch.arange(int(grid.numel()), dtype=torch.int64),
        layer_count,
    )
    return guide


def parse_optimize_spec(
    raw: Any,
    *,
    grid: torch.Tensor,
) -> tuple[bool, int, float, LatentGoals | None]:
    """Parse optional P2 `optimize` config for `optimize_local`."""
    if not raw:
        return False, 0, 0.0, None
    if not isinstance(raw, dict):
        raise ValueError("optimize must be an object")
    if not raw.get("enabled"):
        return False, 0, 0.0, None
    steps = raw.get("steps", 3)
    max_delta = raw.get("max_delta", 0.05)
    if type(steps) is not int or not (1 <= steps <= 5):
        raise ValueError("optimize.steps must be an int in [1, 5]")
    if type(max_delta) not in (int, float) or not (0.0 < float(max_delta) <= 1.0):
        raise ValueError("optimize.max_delta must be in (0, 1]")

    id_w = float(raw.get("identity", 0.0))
    mot_w = float(raw.get("motion", 0.0))
    prot_w = float(raw.get("protection", 0.0))
    if any(not math.isfinite(w) or not (0.0 <= w <= 1.0) for w in (id_w, mot_w, prot_w)):
        raise ValueError("optimize weights must be in [0, 1]")

    goals: LatentGoals | None = None
    if id_w > 0 or mot_w > 0 or prot_w > 0:
        face_mask = (grid == 1) if id_w > 0 else None
        # Only enable protection term if at least one protected cell borders an editable cell
        eff_prot = prot_w
        if eff_prot > 0 and not (grid == 2).any():
            eff_prot = 0.0
        if id_w > 0 or mot_w > 0 or eff_prot > 0:
            goals = LatentGoals(
                identity=id_w,
                face=face_mask,
                motion=mot_w,
                protection=eff_prot,
            )
    return True, steps, float(max_delta), goals


@contextlib.contextmanager
def capture_pre_step_hook(
    pipe: Any,
    *,
    step_index: int,
    store: LspCheckpointStore,
    key: str,
    meta: dict[str, Any],
):
    """Attach a zero-overhead pre-step snapshot hook to the MiniMaxH3 denoise block."""
    captured: dict[str, LspCheckpoint] = {}
    denoise_root = pipe.blocks.sub_blocks["denoise"]
    patched: list[tuple[Any, Any]] = []

    def _make_wrapper(orig_call):
        def _wrapped(self_blk, components, block_state, i, t):
            if i == step_index and key not in captured:
                _, height, width = meta["video_shape"]
                nv = int(getattr(block_state, "num_condition_video_rows", 0))
                na = int(getattr(block_state, "num_condition_audio_rows", 0))
                h_cells, w_cells = height // 32, width // 32
                gen_video_rows = int(block_state.latents.shape[0]) - nv
                grid_t = gen_video_rows // (h_cells * w_cells)
                aligned_frames = ((grid_t - 2) // 5) * 17 + 5
                patch_t, patch_h, patch_w = components.patch_size
                nlf = grid_t * patch_t
                lh = h_cells * patch_h
                lw = w_cells * patch_w
                audio_rows_gen = int(block_state.audio_latents.shape[0]) - na
                num_audio_latents = audio_rows_gen // int(components.audio_channels)
                ckpt = LspCheckpoint(
                    key=key,
                    step_index=int(i),
                    total_steps=len(components.scheduler.timesteps),
                    video_shape=(aligned_frames, height, width),
                    fps=int(meta["fps"]),
                    nlf=nlf,
                    lh=lh,
                    lw=lw,
                    num_audio_latents=num_audio_latents,
                    nv=nv,
                    na=na,
                    base_prompt=str(meta["base_prompt"]),
                    model_name=str(meta["model_name"]),
                    partition=str(meta["partition"]),
                    task_mode=str(meta["task_mode"]),
                    latents=block_state.latents.detach().cpu().clone(),
                    audio_latents=block_state.audio_latents.detach().cpu().clone(),
                    prompt_embeds=block_state.prompt_embeds.detach().cpu().clone(),
                    denoiser_input_fields={
                        k: v.detach().cpu().clone() for k, v in block_state.denoiser_input_fields.items()
                    },
                    row_timestep_plan=tuple(
                        (a.detach().cpu().clone(), b.detach().cpu().clone())
                        for a, b in block_state.row_timestep_plan
                    ),
                    scheduler_timesteps=components.scheduler.timesteps.detach().cpu().clone(),
                    scheduler_sigmas=components.scheduler.sigmas.detach().cpu().clone(),
                    scheduler_step_index=components.scheduler.step_index,
                    audio_scheduler_timesteps=components.audio_scheduler.timesteps.detach().cpu().clone(),
                    audio_scheduler_sigmas=components.audio_scheduler.sigmas.detach().cpu().clone(),
                    audio_scheduler_step_index=components.audio_scheduler.step_index,
                    attention_kwargs=None,
                    keyframe_image=meta.get("keyframe_image"),
                )
                store.put(ckpt)
                captured[key] = ckpt
            return orig_call(self_blk, components, block_state, i, t)

        return _wrapped

    # Patch the denoiser leaf inside t2va / fl2va / ref2va sub-blocks
    for sub in denoise_root.sub_blocks.values():
        loop_blk = sub.sub_blocks.get("denoise")
        if loop_blk is None:
            continue
        denoiser = loop_blk.sub_blocks.get("denoiser")
        if denoiser is None:
            continue
        cls = denoiser.__class__
        if any(c is cls for c, _ in patched):
            continue
        orig = cls.__call__
        cls.__call__ = _make_wrapper(orig)
        patched.append((cls, orig))

    try:
        yield captured
    finally:
        for cls, orig in patched:
            cls.__call__ = orig


def _unpack_video(pipe: Any, video_rows: torch.Tensor, nlf: int, lh: int, lw: int) -> torch.Tensor:
    patch_t, patch_h, patch_w = pipe.patch_size
    channels = pipe.vae_latent_channels
    rows = video_rows.reshape(
        1,
        nlf // patch_t,
        lh // patch_h,
        lw // patch_w,
        channels,
        patch_t,
        patch_h,
        patch_w,
    )
    rows = rows.permute(0, 4, 1, 5, 2, 6, 3, 7)
    return rows.reshape(1, channels, nlf, lh, lw).contiguous()


def _unpack_audio(pipe: Any, audio_rows: torch.Tensor, num_audio_latents: int) -> torch.Tensor:
    rows = audio_rows.reshape(pipe.audio_channels, num_audio_latents, audio_rows.shape[-1])
    return rows.permute(0, 2, 1).contiguous()


@torch.no_grad()
def run_lsp_repair(
    ckpt: LspCheckpoint,
    *,
    transformer: FastH3Transformer,
    vae: Any,
    audio_vae: Any,
    pipe: Any,
    edit_prompt_embeds: torch.Tensor,
    labels: torch.Tensor,
    start: int,
    stop: int,
    prompt_scale: float = 1.0,
    person_guide: PersonGuide | None = None,
    optimize_spec: dict[str, Any] | None = None,
    include_retake: bool = False,
    audio_window: tuple[int, int] | None = None,
    unlock_audio: bool = False,
    audio_crossfade_ms: float = 20.0,
    device: torch.device,
) -> tuple[np.ndarray, np.ndarray | None, dict[str, Any]]:
    """Run synchronous LSP local repair from a cached CPU checkpoint and decode RGB + audio."""
    t0 = time.perf_counter()
    if torch.cuda.is_available() and device.type == "cuda":
        torch.cuda.reset_peak_memory_stats(device)

    block_state = SimpleNamespace(
        latents=ckpt.latents.to(device=device),
        audio_latents=ckpt.audio_latents.to(device=device),
        num_condition_video_rows=ckpt.nv,
        num_condition_audio_rows=ckpt.na,
        prompt_embeds=ckpt.prompt_embeds.to(device=device),
        denoiser_input_fields={k: v.to(device=device) for k, v in ckpt.denoiser_input_fields.items()},
        row_timestep_plan=[(a.to(device=device), b.to(device=device)) for a, b in ckpt.row_timestep_plan],
        attention_kwargs=ckpt.attention_kwargs,
    )

    sched = pipe.scheduler.__class__.from_config(pipe.scheduler.config)
    sched.timesteps = ckpt.scheduler_timesteps.to(device=device)
    sched.sigmas = ckpt.scheduler_sigmas.to(device=device)
    sched._step_index = ckpt.scheduler_step_index

    aud_sched = pipe.audio_scheduler.__class__.from_config(pipe.audio_scheduler.config)
    aud_sched.timesteps = ckpt.audio_scheduler_timesteps.to(device=device)
    aud_sched.sigmas = ckpt.audio_scheduler_sigmas.to(device=device)
    aud_sched._step_index = ckpt.audio_scheduler_step_index

    grid, _ = project_labels(labels, start=start, stop=stop)
    editable_mask = (grid == 1).reshape(-1)
    if not editable_mask.any():
        raise ValueError("repair mask projected to zero editable latent cells")

    opt_enabled, opt_steps, opt_max_delta, opt_goals = parse_optimize_spec(optimize_spec, grid=grid)
    resolved_audio_window = parse_audio_window(
        audio_window,
        unlock_audio=unlock_audio,
        start=start,
        stop=stop,
        frames=ckpt.video_shape[0],
    )
    audio_channels = int(getattr(pipe, "audio_channels", 2))
    audio_mask_cpu: torch.Tensor | None = None
    if resolved_audio_window is not None:
        gen_audio_rows = int(ckpt.audio_latents.shape[0]) - ckpt.na
        audio_mask_cpu = editable_audio_tokens(
            gen_audio_rows,
            frames=ckpt.video_shape[0],
            start=resolved_audio_window[0],
            stop=resolved_audio_window[1],
            audio_channels=audio_channels,
        )

    t_rep = time.perf_counter()
    out = replay_packed_prompt(
        transformer,
        block_state,
        index=ckpt.step_index,
        scheduler=sched,
        audio_scheduler=aud_sched,
        edit_prompt_embeds=edit_prompt_embeds.to(device=device, dtype=ckpt.prompt_embeds.dtype),
        labels=labels,
        video_shape=ckpt.video_shape,
        start=start,
        stop=stop,
        include_retake=include_retake,
        person_guide=person_guide,
        prompt_scale=prompt_scale,
        audio_window=resolved_audio_window,
        audio_channels=audio_channels,
    )
    replay_s = time.perf_counter() - t_rep

    if include_retake:
        ref_pair, local_pair, _retake_pair = out
    else:
        ref_pair, local_pair = out

    chosen_pair = local_pair
    opt_report: dict[str, Any] | None = None
    if opt_enabled:
        chosen_pair, opt_report = optimize_local(
            ref_pair,
            local_pair,
            labels=labels,
            video_shape=ckpt.video_shape,
            start=start,
            stop=stop,
            steps=opt_steps,
            max_delta=opt_max_delta,
            goals=opt_goals if opt_goals is not None else LatentGoals(),
            audio_mask=audio_mask_cpu,
            device=device,
        )

    def _max_abs(a: torch.Tensor, b: torch.Tensor) -> float:
        return float((a.float() - b.float()).abs().max().item()) if a.numel() else 0.0

    # Decode video + audio via real FastH3 VAEs
    t_dec = time.perf_counter()
    with torch.no_grad():
        vid_lat = _unpack_video(pipe, chosen_pair[0].to(device=device, dtype=vae.dtype), ckpt.nlf, ckpt.lh, ckpt.lw)
        lat_mean = torch.tensor(vae.config.latents_mean, device=device, dtype=vid_lat.dtype).view(1, -1, 1, 1, 1)
        lat_std = torch.tensor(vae.config.latents_std, device=device, dtype=vid_lat.dtype).view(1, -1, 1, 1, 1)
        vid = vae.decode(vid_lat * lat_std + lat_mean, return_dict=False)[0]
        p_mean = torch.tensor(pipe.pixel_mean, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        p_std = torch.tensor(pipe.pixel_std, device=device, dtype=torch.float32).view(1, -1, 1, 1, 1)
        rgb = np.clip(
            ((vid.float() * p_std + p_mean).clamp(0, 1))[0].permute(1, 2, 3, 0).cpu().numpy() * 255.0,
            0,
            255,
        ).astype(np.uint8)

        audio: np.ndarray | None = None
        if audio_vae is not None and chosen_pair[1] is not None and chosen_pair[1].numel() > 0:
            a_mean = torch.tensor(audio_vae.config.latents_mean, device=device, dtype=audio_vae.dtype).view(1, -1, 1)
            a_std = torch.tensor(audio_vae.config.latents_std, device=device, dtype=audio_vae.dtype).view(1, -1, 1)

            def _dec_audio(rows_t: torch.Tensor) -> np.ndarray:
                al = _unpack_audio(pipe, rows_t.to(device=device, dtype=audio_vae.dtype), ckpt.num_audio_latents)
                w = audio_vae.decode(al * a_std + a_mean, return_dict=False)[0].float().cpu().numpy()
                if w.ndim == 3:
                    w = w[:, 0, :]
                return w

            edit_wav = _dec_audio(chosen_pair[1])
            if resolved_audio_window is not None and audio_crossfade_ms > 0:
                ref_wav = _dec_audio(ref_pair[1])
                sr = int(getattr(audio_vae.config, "sampling_rate", 32000))
                audio = _splice_pcm_window(
                    ref_wav,
                    edit_wav,
                    frames=ckpt.video_shape[0],
                    audio_window=resolved_audio_window,
                    sample_rate=sr,
                    fade_ms=audio_crossfade_ms,
                )
            else:
                audio = edit_wav
    decode_s = time.perf_counter() - t_dec

    peak_vram_gb = (
        round(torch.cuda.max_memory_allocated(device) / (1024**3), 3)
        if torch.cuda.is_available() and device.type == "cuda"
        else 0.0
    )

    if audio_mask_cpu is not None and chosen_pair[1] is not None:
        am_flat = audio_mask_cpu.squeeze(1)
        inside_aud_diff = _max_abs(chosen_pair[1][am_flat], ref_pair[1][am_flat])
        outside_aud_diff = _max_abs(chosen_pair[1][~am_flat], ref_pair[1][~am_flat])
        editable_audio_tokens_count = int(am_flat.sum().item())
    else:
        inside_aud_diff = 0.0
        outside_aud_diff = (
            _max_abs(chosen_pair[1], ref_pair[1])
            if chosen_pair[1] is not None and ref_pair[1] is not None
            else 0.0
        )
        editable_audio_tokens_count = 0

    audit: dict[str, Any] = {
        "checkpoint_key": ckpt.key,
        "step_index": ckpt.step_index,
        "total_steps": ckpt.total_steps,
        "window": [start, stop],
        "editable_tokens": int(editable_mask.sum().item()),
        "total_tokens": int(editable_mask.numel()),
        "prompt_scale": float(prompt_scale),
        "person_guide_enabled": person_guide is not None,
        "optimize_enabled": opt_enabled,
        "outside_latent_max_abs": round(_max_abs(chosen_pair[0][~editable_mask], ref_pair[0][~editable_mask]), 6),
        "inside_latent_max_abs": round(_max_abs(chosen_pair[0][editable_mask], ref_pair[0][editable_mask]), 6),
        "audio_unlocked": resolved_audio_window is not None,
        "audio_window": list(resolved_audio_window) if resolved_audio_window is not None else None,
        "editable_audio_tokens": editable_audio_tokens_count,
        "inside_audio_latent_max_abs": round(inside_aud_diff, 6),
        "outside_audio_latent_max_abs": round(outside_aud_diff, 6),
        "audio_latent_max_abs": round(
            _max_abs(chosen_pair[1], ref_pair[1])
            if chosen_pair[1] is not None and ref_pair[1] is not None
            else 0.0,
            6,
        ),
        "replay_seconds": round(replay_s, 3),
        "decode_seconds": round(decode_s, 3),
        "e2e_seconds": round(time.perf_counter() - t0, 3),
        "peak_vram_gb": peak_vram_gb,
        "opt_report": opt_report,
    }
    return rgb, audio, audit
