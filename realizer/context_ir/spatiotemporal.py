"""Phase 5 Spatiotemporal Control: Video Timeline Mapping & Dynamic Spatial Region Masks.

Separates video playback time (seconds -> frames -> H3 VAE latents -> RoPE time tokens)
from denoising progress (step 0..N), and provides sparse/token-level spatial masks with
dynamic tracking, occlusion recovery, feathered transitions, and exclusion anti-crosstalk.
"""

from __future__ import annotations

import math
from typing import Any, Literal

import numpy as np
from pydantic import Field, model_validator

from ..film_project import Spec

# Exact MiniMax-H3 VAE chunk & rotary-time constants (verified against diffusers 0.42.1)
H3_FRAMES_PER_CHUNK = 17
H3_LATENTS_PER_CHUNK = 5
H3_ROPE_FRAME_RESCALE = 5.0 / 3.0
H3_ROPE_FRAMES_PER_LATENT = (1, 4, 4, 4, 4)
H3_ROPE_SPATIAL_SCALE = 32.0


def align_h3_frames(
    num_frames: int,
    *,
    frames_per_chunk: int = H3_FRAMES_PER_CHUNK,
    latents_per_chunk: int = H3_LATENTS_PER_CHUNK,
) -> int:
    """Snap a requested frame count up to `frames_per_chunk * n + latents_per_chunk` (17*n + 5)."""
    if num_frames < 1:
        raise ValueError(f"num_frames must be positive, got {num_frames}")
    aligned = int(num_frames)
    while aligned % frames_per_chunk != latents_per_chunk:
        aligned += 1
    return aligned


def h3_video_latent_frames(
    aligned_frames: int,
    *,
    frames_per_chunk: int = H3_FRAMES_PER_CHUNK,
    latents_per_chunk: int = H3_LATENTS_PER_CHUNK,
) -> int:
    """Return MiniMax-H3 VAE latent frame count `5*n + 2` for an aligned `17*n + 5` clip."""
    if aligned_frames % frames_per_chunk != latents_per_chunk:
        raise ValueError(
            f"aligned_frames must match {frames_per_chunk}*n + {latents_per_chunk}, got {aligned_frames}"
        )
    return (aligned_frames - latents_per_chunk) // frames_per_chunk * latents_per_chunk + 2


def h3_rope_time_grid(num_latent_frames: int, origin: float = 0.0) -> list[float]:
    """Compute exact MiniMax-H3 rotary time coordinates per latent frame (`5/3 * (1,4,4,4,4)`)."""
    if num_latent_frames < 1:
        return []
    coords = [float(origin)]
    acc = float(origin)
    for idx in range(num_latent_frames - 1):
        span = H3_ROPE_FRAME_RESCALE * H3_ROPE_FRAMES_PER_LATENT[idx % len(H3_ROPE_FRAMES_PER_LATENT)]
        acc += span
        coords.append(round(acc, 6))
    return coords


def h3_latent_frame_times_s(
    duration_s: float,
    *,
    fps: int = 24,
    frames_per_chunk: int = H3_FRAMES_PER_CHUNK,
    latents_per_chunk: int = H3_LATENTS_PER_CHUNK,
) -> dict[str, Any]:
    """Map playback seconds onto exact H3 aligned pixel frames, latent frames, and RoPE time."""
    req_frames = max(1, int(round(duration_s * fps)))
    aligned_frames = align_h3_frames(
        req_frames, frames_per_chunk=frames_per_chunk, latents_per_chunk=latents_per_chunk
    )
    num_latents = h3_video_latent_frames(
        aligned_frames, frames_per_chunk=frames_per_chunk, latents_per_chunk=latents_per_chunk
    )
    rope_t = h3_rope_time_grid(num_latents, origin=0.0)

    # Pixel-frame start of each latent index follows the (1, 4, 4, 4, 4) VAE compression pattern.
    pixel_starts: list[int] = [0]
    cur = 0
    for idx in range(num_latents - 1):
        cur += H3_ROPE_FRAMES_PER_LATENT[idx % len(H3_ROPE_FRAMES_PER_LATENT)]
        pixel_starts.append(min(aligned_frames - 1, cur))
    latent_times_s = [round(pf / float(fps), 4) for pf in pixel_starts]
    return {
        "requested_frames": req_frames,
        "aligned_frames": aligned_frames,
        "num_latent_frames": num_latents,
        "fps": fps,
        "duration_s": duration_s,
        "pixel_frame_starts": pixel_starts,
        "latent_times_s": latent_times_s,
        "rope_time_grid": rope_t,
    }


def _smooth_window_weight(
    t_s: float,
    start_s: float,
    end_s: float,
    ramp_s: float,
    curve: Literal["linear", "cosine"] = "cosine",
) -> float:
    """Compute smooth temporal activation weight in [0, 1] for a timestamp t_s."""
    if end_s <= start_s:
        return 0.0
    if ramp_s <= 0.0:
        return 1.0 if start_s <= t_s <= end_s else 0.0
    half_len = (end_s - start_s) / 2.0
    eff_ramp = min(ramp_s, half_len)
    if t_s < start_s or t_s > end_s:
        return 0.0
    if t_s < start_s + eff_ramp:
        u = (t_s - start_s) / max(eff_ramp, 1e-6)
        return u if curve == "linear" else 0.5 * (1.0 - math.cos(math.pi * u))
    if t_s > end_s - eff_ramp:
        u = (end_s - t_s) / max(eff_ramp, 1e-6)
        return u if curve == "linear" else 0.5 * (1.0 - math.cos(math.pi * u))
    return 1.0


def seconds_to_latent_window(
    start_s: float,
    end_s: float,
    *,
    duration_s: float,
    fps: int = 24,
    ramp_s: float = 0.25,
    ramp_curve: Literal["linear", "cosine"] = "cosine",
) -> dict[str, Any]:
    """Map [start_s, end_s] in video playback time to H3 latent indices, weights & RoPE bounds."""
    if start_s < 0.0 or end_s <= start_s:
        raise ValueError(f"invalid video time window: [{start_s}, {end_s}]")
    grid = h3_latent_frame_times_s(duration_s, fps=fps)
    latent_times = grid["latent_times_s"]
    rope_grid = grid["rope_time_grid"]
    num_lat = grid["num_latent_frames"]

    weights = [
        round(_smooth_window_weight(t_s, start_s, end_s, ramp_s, curve=ramp_curve), 4)
        for t_s in latent_times
    ]
    active_indices = [i for i, w in enumerate(weights) if w > 0.0]
    if not active_indices and num_lat > 0:
        # Snap shortest valid event to nearest latent frame so it is never silently lost.
        mid_s = 0.5 * (start_s + end_s)
        nearest = min(range(num_lat), key=lambda i: abs(latent_times[i] - mid_s))
        active_indices = [nearest]
        weights[nearest] = 1.0

    start_frame = min(grid["aligned_frames"] - 1, int(round(start_s * fps)))
    end_frame = min(grid["aligned_frames"] - 1, max(start_frame, int(round(end_s * fps)) - 1))
    return {
        "seconds": [round(start_s, 4), round(end_s, 4)],
        "pixel_frames": [start_frame, end_frame],
        "aligned_frames": grid["aligned_frames"],
        "num_latent_frames": num_lat,
        "latent_indices": active_indices,
        "latent_weights": weights,
        "rope_t_range": [rope_grid[active_indices[0]], rope_grid[active_indices[-1]]],
        "rope_time_grid": rope_grid,
    }


def compile_video_timeline(
    events: list[dict[str, Any]],
    *,
    duration_s: float,
    fps: int = 24,
) -> list[dict[str, Any]]:
    """Compile high-level video_timeline events into latent-indexed temporal control entries."""
    compiled: list[dict[str, Any]] = []
    for idx, ev in enumerate(events):
        sec = ev.get("seconds") or ev.get("time")
        if not sec or len(sec) != 2:
            continue
        start_s, end_s = float(sec[0]), float(sec[1])
        if end_s <= start_s:
            continue
        ramp_s = float(ev.get("ramp_s", 0.25))
        weight = float(ev.get("weight", 1.0))
        mapping = seconds_to_latent_window(
            start_s,
            end_s,
            duration_s=duration_s,
            fps=fps,
            ramp_s=ramp_s,
        )
        compiled.append(
            {
                "event_index": idx,
                "subject": ev.get("subject"),
                "action": str(ev.get("action") or "").strip(),
                "lighting_cue": ev.get("lighting_cue"),
                "weight": max(0.0, min(2.0, weight)),
                "seconds": mapping["seconds"],
                "pixel_frames": mapping["pixel_frames"],
                "latent_indices": mapping["latent_indices"],
                "latent_weights": mapping["latent_weights"],
                "rope_t_range": mapping["rope_t_range"],
            }
        )
    return compiled


class RegionKeyframe(Spec):
    time_s: float = Field(ge=0.0)
    box: tuple[float, float, float, float]  # normalized (x1, y1, x2, y2)
    occluded: bool = False
    confidence: float = Field(default=1.0, ge=0.0, le=1.0)

    @model_validator(mode="after")
    def _check_box(self) -> RegionKeyframe:
        x1, y1, x2, y2 = self.box
        if not (0.0 <= x1 < x2 <= 1.0 and 0.0 <= y1 < y2 <= 1.0):
            raise ValueError(f"invalid keyframe box: {self.box}")
        return self


class RegionMaskTracker:
    """Dynamic spatial mask tracker with keyframe interpolation, occlusion recovery & feathering."""

    def __init__(
        self,
        keyframes: list[RegionKeyframe],
        *,
        occlusion_decay: float = 0.85,
        recovery_blend_frames: int = 3,
    ) -> None:
        if not keyframes:
            raise ValueError("RegionMaskTracker requires at least one keyframe")
        self.keyframes = sorted(keyframes, key=lambda k: k.time_s)
        self.occlusion_decay = occlusion_decay
        self.recovery_blend_frames = max(1, recovery_blend_frames)

    def track_sequence(self, timestamps_s: list[float]) -> list[dict[str, Any]]:
        """Evaluate tracked box, visibility, velocity-extrapolated occlusion hold & confidence."""
        out: list[dict[str, Any]] = []
        last_visible_box = self.keyframes[0].box
        last_visible_t = self.keyframes[0].time_s
        velocity = (0.0, 0.0)  # (vx, vy) center velocity per second
        occluded_streak = 0
        recovery_remaining = 0
        pre_recovery_box = last_visible_box

        for t in timestamps_s:
            # Find surrounding keyframes
            prev_kf = self.keyframes[0]
            next_kf = self.keyframes[-1]
            for kf in self.keyframes:
                if kf.time_s <= t:
                    prev_kf = kf
                if kf.time_s >= t:
                    next_kf = kf
                    break

            is_occluded = prev_kf.occluded and (next_kf.occluded or t < next_kf.time_s)
            if is_occluded:
                occluded_streak += 1
                dt = max(0.0, t - last_visible_t)
                cx = 0.5 * (last_visible_box[0] + last_visible_box[2]) + velocity[0] * dt
                cy = 0.5 * (last_visible_box[1] + last_visible_box[3]) + velocity[1] * dt
                bw = last_visible_box[2] - last_visible_box[0]
                bh = last_visible_box[3] - last_visible_box[1]
                x1 = max(0.0, min(1.0 - bw, cx - 0.5 * bw))
                y1 = max(0.0, min(1.0 - bh, cy - 0.5 * bh))
                est_box = (round(x1, 4), round(y1, 4), round(x1 + bw, 4), round(y1 + bh, 4))
                conf = round(max(0.15, prev_kf.confidence * (self.occlusion_decay**occluded_streak)), 4)
                pre_recovery_box = est_box
                out.append(
                    {
                        "time_s": round(t, 4),
                        "box": est_box,
                        "occluded": True,
                        "recovering": False,
                        "confidence": conf,
                    }
                )
                continue

            # Visible: interpolate between prev_kf and next_kf
            if next_kf.time_s > prev_kf.time_s and not prev_kf.occluded and not next_kf.occluded:
                alpha = (t - prev_kf.time_s) / (next_kf.time_s - prev_kf.time_s)
                interp = tuple(
                    round(prev_kf.box[i] * (1.0 - alpha) + next_kf.box[i] * alpha, 4)
                    for i in range(4)
                )
                conf = round(prev_kf.confidence * (1.0 - alpha) + next_kf.confidence * alpha, 4)
            else:
                src = next_kf if prev_kf.occluded else prev_kf
                interp = tuple(round(v, 4) for v in src.box)
                conf = round(src.confidence, 4)

            # Smooth recovery after occlusion to prevent snapping artifacts
            recovering = False
            if occluded_streak > 0:
                recovery_remaining = self.recovery_blend_frames
                occluded_streak = 0
            if recovery_remaining > 0:
                recovering = True
                blend = 1.0 - (recovery_remaining / (self.recovery_blend_frames + 1.0))
                interp = tuple(
                    round(pre_recovery_box[i] * (1.0 - blend) + interp[i] * blend, 4)
                    for i in range(4)
                )
                recovery_remaining -= 1

            # Update center velocity
            dt_vis = t - last_visible_t
            if dt_vis > 1e-4:
                old_cx = 0.5 * (last_visible_box[0] + last_visible_box[2])
                old_cy = 0.5 * (last_visible_box[1] + last_visible_box[3])
                new_cx = 0.5 * (interp[0] + interp[2])
                new_cy = 0.5 * (interp[1] + interp[3])
                velocity = ((new_cx - old_cx) / dt_vis, (new_cy - old_cy) / dt_vis)
            last_visible_box = interp
            last_visible_t = t
            out.append(
                {
                    "time_s": round(t, 4),
                    "box": interp,
                    "occluded": False,
                    "recovering": recovering,
                    "confidence": conf,
                }
            )
        return out


def render_feathered_box_mask(
    height: int,
    width: int,
    box: tuple[float, float, float, float],
    *,
    feather: float = 0.08,
) -> np.ndarray:
    """Render a smooth [0, 1] feathered spatial mask of shape (height, width)."""
    ys = np.linspace(0.0, 1.0, height, dtype=np.float32)[:, None]
    xs = np.linspace(0.0, 1.0, width, dtype=np.float32)[None, :]
    x1, y1, x2, y2 = box
    if feather <= 1e-6:
        mask = ((xs >= x1) & (xs <= x2) & (ys >= y1) & (ys <= y2)).astype(np.float32)
        return mask

    # Signed distance outside the box in normalized coordinates
    dx = np.maximum(np.maximum(x1 - xs, 0.0), np.maximum(xs - x2, 0.0))
    dy = np.maximum(np.maximum(y1 - ys, 0.0), np.maximum(ys - y2, 0.0))
    dist = np.sqrt(dx * dx + dy * dy)
    u = np.clip(1.0 - dist / float(feather), 0.0, 1.0)
    # Cosine feathering for C1 smooth transition at region edge
    return (0.5 * (1.0 - np.cos(np.pi * u))).astype(np.float32)


def compose_region_mask(
    height: int,
    width: int,
    target_box: tuple[float, float, float, float],
    *,
    exclude_boxes: list[tuple[float, float, float, float]] | None = None,
    feather: float = 0.08,
    strength: float = 1.0,
) -> np.ndarray:
    """Compose target region mask minus excluded actor/subject masks (prevents crosstalk)."""
    mask = render_feathered_box_mask(height, width, target_box, feather=feather)
    for ex_box in exclude_boxes or []:
        ex_mask = render_feathered_box_mask(height, width, ex_box, feather=max(0.02, feather * 0.5))
        mask = mask * (1.0 - ex_mask)
    return np.clip(mask * float(strength), 0.0, 2.0).astype(np.float32)


def estimate_attention_memory_bytes(
    num_video_tokens: int,
    num_text_tokens: int,
    *,
    num_heads: int = 24,
    dtype_bytes: int = 2,
    mode: Literal["dense_full", "sparse_text_span", "token_modulation"] = "sparse_text_span",
    query_chunk_size: int = 1024,
    hidden_dim: int = 3072,
) -> dict[str, Any]:
    """Compare memory footprint of naive full attention mask vs sparse/chunked implementations."""
    total_seq = num_video_tokens + num_text_tokens
    dense_bytes = num_heads * total_seq * total_seq * dtype_bytes
    if mode == "dense_full":
        used = dense_bytes
    elif mode == "sparse_text_span":
        # Chunked query x text-span bias: O(query_chunk_size * num_text_tokens) + tiny per-token mask
        used = (
            num_heads * min(query_chunk_size, num_video_tokens) * max(1, num_text_tokens) * dtype_bytes
            + num_video_tokens * 4
        )
    else:
        # Per-token spatiotemporal modulation: O(num_video_tokens * hidden_dim)
        used = num_video_tokens * hidden_dim * dtype_bytes
    return {
        "mode": mode,
        "num_video_tokens": num_video_tokens,
        "num_text_tokens": num_text_tokens,
        "estimated_bytes": int(used),
        "estimated_mb": round(used / (1024.0 * 1024.0), 3),
        "dense_full_mb": round(dense_bytes / (1024.0 * 1024.0), 3),
        "reduction_factor": round(dense_bytes / max(1, used), 2),
    }


def measure_action_onset_error(
    frame_motion_energies: list[float],
    *,
    expected_onset_s: float,
    fps: float = 24.0,
    threshold_ratio: float = 0.35,
) -> dict[str, Any]:
    """Estimate action onset error (seconds & frames) from per-frame motion energy curve."""
    if not frame_motion_energies:
        return {"detected_onset_s": None, "onset_error_s": None, "onset_error_frames": None}
    arr = np.asarray(frame_motion_energies, dtype=np.float32)
    base = float(np.percentile(arr, 15))
    peak = float(np.max(arr))
    thresh = base + threshold_ratio * max(0.0, peak - base)
    above = np.where(arr >= thresh)[0]
    if len(above) == 0:
        return {"detected_onset_s": None, "onset_error_s": None, "onset_error_frames": None}
    det_frame = int(above[0])
    det_s = det_frame / float(fps)
    err_s = abs(det_s - expected_onset_s)
    return {
        "detected_onset_frame": det_frame,
        "detected_onset_s": round(det_s, 3),
        "expected_onset_s": round(expected_onset_s, 3),
        "onset_error_s": round(err_s, 3),
        "onset_error_frames": round(err_s * fps, 2),
    }


def measure_region_adherence_and_crosstalk(
    baseline_frame: np.ndarray,
    controlled_frame: np.ndarray,
    region_mask: np.ndarray,
    *,
    exclude_mask: np.ndarray | None = None,
) -> dict[str, float]:
    """Quantify inside-region change (adherence) vs outside-region / excluded-actor crosstalk."""
    diff = np.abs(controlled_frame.astype(np.float32) - baseline_frame.astype(np.float32))
    if diff.ndim == 3:
        diff = diff.mean(axis=-1)
    mask = np.clip(region_mask.astype(np.float32), 0.0, 1.0)
    in_denom = float(mask.sum()) + 1e-6
    inside_delta = float((diff * mask).sum() / in_denom)

    out_mask = 1.0 - mask
    out_denom = float(out_mask.sum()) + 1e-6
    outside_delta = float((diff * out_mask).sum() / out_denom)

    exclude_delta = 0.0
    if exclude_mask is not None:
        ex = np.clip(exclude_mask.astype(np.float32), 0.0, 1.0)
        exclude_delta = float((diff * ex).sum() / (float(ex.sum()) + 1e-6))

    leakage_ratio = outside_delta / max(inside_delta, 1e-3)
    return {
        "inside_region_delta": round(inside_delta, 3),
        "outside_region_delta": round(outside_delta, 3),
        "excluded_subject_delta": round(exclude_delta, 3),
        "crosstalk_ratio": round(leakage_ratio, 4),
    }
