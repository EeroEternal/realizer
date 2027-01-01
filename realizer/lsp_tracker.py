"""Dynamic spatio-temporal mask tracking for FastH3 LSP v2.

Provides two lightweight, zero-extra-weight trackers that turn a seed box or
video clip into per-frame tracked boxes, compact JSON ``box_keyframes`` (for
``POST /v1/videos/lsp-repair``), and ``uint8 [T, H, W]`` label volumes:

* ``mode="face"`` / ``mode="mouth"`` — MediaPipe FaceLandmarker multi-face
  tracking locked onto the seed region, outputting both face and lip/mouth
  trajectories with occlusion detection and EMA smoothing.
* ``mode="object"`` — Bidirectional multi-scale normalized cross-correlation
  (``cv2.TM_CCOEFF_NORMED``) tracker for arbitrary non-face targets (hands,
  signs, props, vehicles) with confidence-based occlusion gating.
"""

from __future__ import annotations

import math
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Sequence

import cv2
import numpy as np

# MediaPipe 468-landmark outer lip ring indices
_MOUTH_LANDMARKS: tuple[int, ...] = (
    61, 146, 91, 181, 84, 17, 314, 405, 321, 375,
    291, 409, 270, 269, 267, 0, 37, 39, 40, 185,
)


def _clamp_norm_box(box: Sequence[float]) -> list[float]:
    if len(box) != 4:
        raise ValueError("box must have 4 coordinates [x0, y0, x1, y1]")
    x0, y0, x1, y1 = (float(v) for v in box)
    if not all(math.isfinite(v) for v in (x0, y0, x1, y1)):
        raise ValueError("box coordinates must be finite")
    x0 = max(0.0, min(0.999, x0))
    y0 = max(0.0, min(0.999, y0))
    x1 = max(x0 + 1e-3, min(1.0, x1))
    y1 = max(y0 + 1e-3, min(1.0, y1))
    return [round(x0, 5), round(y0, 5), round(x1, 5), round(y1, 5)]


def _to_norm_box(box: Sequence[float], width: int, height: int) -> list[float]:
    vals = [float(v) for v in box]
    if all(0.0 <= v <= 1.0 for v in vals) and vals[0] < vals[2] and vals[1] < vals[3]:
        return _clamp_norm_box(vals)
    return _clamp_norm_box([vals[0] / width, vals[1] / height, vals[2] / width, vals[3] / height])


def _box_iou(a: Sequence[float], b: Sequence[float]) -> float:
    ix0, iy0 = max(a[0], b[0]), max(a[1], b[1])
    ix1, iy1 = min(a[2], b[2]), min(a[3], b[3])
    inter = max(0.0, ix1 - ix0) * max(0.0, iy1 - iy0)
    if inter <= 0.0:
        return 0.0
    area_a = max(1e-9, (a[2] - a[0]) * (a[3] - a[1]))
    area_b = max(1e-9, (b[2] - b[0]) * (b[3] - b[1]))
    return inter / (area_a + area_b - inter)


def _box_center_dist(a: Sequence[float], b: Sequence[float]) -> float:
    ax, ay = 0.5 * (a[0] + a[2]), 0.5 * (a[1] + a[3])
    bx, by = 0.5 * (b[0] + b[2]), 0.5 * (b[1] + b[3])
    return math.hypot(ax - bx, ay - by)


def _ema_box(prev: Sequence[float], curr: Sequence[float], alpha: float) -> list[float]:
    return _clamp_norm_box([
        alpha * curr[i] + (1.0 - alpha) * prev[i] for i in range(4)
    ])


def simplify_box_track(
    boxes: dict[int, list[float] | None],
    *,
    start: int,
    stop: int,
    tol: float = 0.012,
) -> list[dict[str, Any]]:
    """Compress a per-frame box dict into compact piecewise-linear keyframes.

    Uses 4D Ramer-Douglas-Peucker simplification on each contiguous visible run
    while preserving explicit ``{"frame": f, "occluded": True}`` gap markers.
    """
    if start >= stop:
        raise ValueError("start must be less than stop")
    keyframes: list[dict[str, Any]] = []

    def _rdp(pts: list[tuple[int, list[float]]]) -> list[tuple[int, list[float]]]:
        if len(pts) <= 2:
            return pts
        f0, b0 = pts[0]
        f1, b1 = pts[-1]
        span = max(1, f1 - f0)
        best_idx = -1
        best_err = -1.0
        for i in range(1, len(pts) - 1):
            fi, bi = pts[i]
            alpha = (fi - f0) / span
            err = max(abs(bi[k] - (b0[k] + alpha * (b1[k] - b0[k]))) for k in range(4))
            if err > best_err:
                best_err = err
                best_idx = i
        if best_err > tol and best_idx > 0:
            left = _rdp(pts[: best_idx + 1])
            right = _rdp(pts[best_idx:])
            return left[:-1] + right
        return [pts[0], pts[-1]]

    f = start
    while f < stop:
        if boxes.get(f) is None:
            occ_start = f
            while f < stop and boxes.get(f) is None:
                f += 1
            occ_end = f - 1
            keyframes.append({"frame": occ_start, "occluded": True})
            if occ_end > occ_start:
                keyframes.append({"frame": occ_end, "occluded": True})
        else:
            run: list[tuple[int, list[float]]] = []
            while f < stop and boxes.get(f) is not None:
                run.append((f, list(boxes[f])))  # type: ignore[arg-type]
                f += 1
            for kf_frame, kf_box in _rdp(run):
                keyframes.append({"frame": kf_frame, "box": [round(v, 5) for v in kf_box]})

    return keyframes


@dataclass(frozen=True)
class TrackedMaskResult:
    """Output of dynamic face/mouth/object tracking across a clip window."""

    video_shape: tuple[int, int, int]
    start: int
    stop: int
    mode: str
    boxes: dict[int, list[float] | None]
    mouth_boxes: dict[int, list[float] | None]
    box_keyframes: list[dict[str, Any]]
    mouth_keyframes: list[dict[str, Any]]
    coverage: float
    occluded_frames: tuple[int, ...]

    def to_labels(
        self,
        *,
        reference_frame: int | None = None,
        protected_boxes: Sequence[Sequence[float]] = (),
        occluded_boxes: Sequence[Sequence[float]] = (),
    ) -> np.ndarray:
        """Rasterize tracked boxes directly to a uint8 [T, H, W] label volume."""
        frames, height, width = self.video_shape
        labels = np.zeros((frames, height, width), dtype=np.uint8)

        def _paint(frame_idx: int, nbox: Sequence[float], code: int) -> None:
            x0 = max(0, min(width - 1, int(round(nbox[0] * width))))
            y0 = max(0, min(height - 1, int(round(nbox[1] * height))))
            x1 = max(x0 + 1, min(width, int(round(nbox[2] * width))))
            y1 = max(y0 + 1, min(height, int(round(nbox[3] * height))))
            labels[frame_idx, y0:y1, x0:x1] = code

        for f in range(self.start, self.stop):
            b = self.boxes.get(f)
            if b is not None:
                _paint(f, b, 1)

        for pbox in protected_boxes:
            nb = _to_norm_box(pbox, width, height)
            for f in range(self.start, self.stop):
                _paint(f, nb, 2)

        if reference_frame is not None:
            if not (0 <= reference_frame < frames):
                raise ValueError("reference_frame out of bounds")
            rb = self.boxes.get(reference_frame)
            if rb is None:
                # Fall back to nearest visible frame
                visible = [k for k, v in self.boxes.items() if v is not None]
                if not visible:
                    raise ValueError("no visible tracked frames for reference_frame")
                nearest = min(visible, key=lambda k: abs(k - reference_frame))
                rb = self.boxes[nearest]
            assert rb is not None
            bins = (frames - 5) // 17 * 5 + 2
            indices = (np.arange(frames) * (bins - 1) + (frames - 1) // 2) // (frames - 1)
            ref_bin = int(indices[reference_frame])
            rx0 = (int(round(rb[0] * width)) // 32) * 32
            ry0 = (int(round(rb[1] * height)) // 32) * 32
            rx1 = min(width, ((int(round(rb[2] * width)) + 31) // 32) * 32)
            ry1 = min(height, ((int(round(rb[3] * height)) + 31) // 32) * 32)
            for f in range(frames):
                if int(indices[f]) == ref_bin:
                    labels[f, ry0:ry1, rx0:rx1] = 2

        for obox in occluded_boxes:
            nb = _to_norm_box(obox, width, height)
            for f in range(self.start, self.stop):
                _paint(f, nb, 3)

        return labels


def _landmark_box(pts_norm: np.ndarray, pad: float) -> list[float]:
    x0, y0 = float(pts_norm[:, 0].min()), float(pts_norm[:, 1].min())
    x1, y1 = float(pts_norm[:, 0].max()), float(pts_norm[:, 1].max())
    bw, bh = max(1e-4, x1 - x0), max(1e-4, y1 - y0)
    return _clamp_norm_box([x0 - pad * bw, y0 - pad * bh, x1 + pad * bw, y1 + pad * bh])


def track_face_and_mouth(
    frames_rgb: Sequence[np.ndarray] | np.ndarray,
    *,
    start: int,
    stop: int,
    mode: str = "face",
    seed_box: Sequence[float] | None = None,
    seed_frame: int | None = None,
    reference_frame: int | None = None,
    pad_face: float = 0.22,
    pad_mouth: float = 0.45,
    smooth_alpha: float = 0.65,
    simplify_tol: float = 0.012,
    max_faces: int = 4,
) -> TrackedMaskResult:
    """Track a person's face and mouth across frames using MediaPipe FaceLandmarker."""
    if mode not in ("face", "mouth"):
        raise ValueError("mode must be 'face' or 'mouth'")
    total_frames = len(frames_rgb)
    if total_frames < 1:
        raise ValueError("frames_rgb is empty")
    h, w = int(frames_rgb[0].shape[0]), int(frames_rgb[0].shape[1])
    if not (0 <= start < stop <= total_frames):
        raise ValueError(f"invalid tracking window [{start}, {stop}) for {total_frames} frames")

    import mediapipe as mp
    from .film_sound import models

    opts = mp.tasks.vision.FaceLandmarkerOptions(
        base_options=mp.tasks.BaseOptions(model_asset_path=str(models() / "face.task")),
        num_faces=max_faces,
        min_face_detection_confidence=0.45,
    )
    anchor_norm = _to_norm_box(seed_box, w, h) if seed_box is not None else None
    frame_indices = sorted(
        set(range(start, stop))
        | ({reference_frame} if reference_frame is not None and 0 <= reference_frame < total_frames else set())
        | ({seed_frame} if seed_frame is not None and 0 <= seed_frame < total_frames else set())
    )

    raw_dets: dict[int, list[tuple[list[float], list[float]]]] = {}
    with mp.tasks.vision.FaceLandmarker.create_from_options(opts) as lm:
        for f in frame_indices:
            rgb = np.ascontiguousarray(frames_rgb[f], dtype=np.uint8)
            res = lm.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            dets: list[tuple[list[float], list[float]]] = []
            for face_lms in res.face_landmarks:
                pts = np.asarray([(p.x, p.y) for p in face_lms], dtype=np.float32)
                fbox = _landmark_box(pts, pad_face)
                mbox = _landmark_box(pts[list(_MOUTH_LANDMARKS)], pad_mouth)
                dets.append((fbox, mbox))
            raw_dets[f] = dets

    # Pick target face per frame using IoU + center proximity to running anchor
    face_boxes: dict[int, list[float] | None] = {}
    mouth_boxes: dict[int, list[float] | None] = {}

    def _pick(dets: list[tuple[list[float], list[float]]], ref: list[float] | None):
        if not dets:
            return None
        if ref is None:
            # Largest face by area when no seed_box is given
            return max(dets, key=lambda d: (d[0][2] - d[0][0]) * (d[0][3] - d[0][1]))
        scored = []
        for fb, mb in dets:
            iou = _box_iou(fb, ref)
            dist = _box_center_dist(fb, ref)
            scored.append((iou - 0.5 * dist, dist, fb, mb))
        best = max(scored, key=lambda x: x[0])
        # Reject implausible teleport across frame (>45% frame diagonal jump with zero IoU)
        if _box_iou(best[2], ref) == 0.0 and best[1] > 0.45:
            return None
        return (best[2], best[3])

    pivot = seed_frame if seed_frame is not None and seed_frame in raw_dets else start
    seed_choice = _pick(raw_dets.get(pivot, []), anchor_norm)
    running_face = seed_choice[0] if seed_choice is not None else anchor_norm
    running_mouth = seed_choice[1] if seed_choice is not None else None

    def _step(order: list[int], init_face: list[float] | None, init_mouth: list[float] | None):
        cur_f, cur_m = init_face, init_mouth
        for f in order:
            picked = _pick(raw_dets.get(f, []), cur_f)
            if picked is None:
                face_boxes[f] = None
                mouth_boxes[f] = None
            else:
                fb, mb = picked
                if cur_f is not None:
                    fb = _ema_box(cur_f, fb, smooth_alpha)
                if cur_m is not None:
                    mb = _ema_box(cur_m, mb, smooth_alpha)
                face_boxes[f] = fb
                mouth_boxes[f] = mb
                cur_f, cur_m = fb, mb

    fwd = [f for f in frame_indices if f >= pivot]
    bwd = [f for f in reversed(frame_indices) if f < pivot]
    _step(fwd, running_face, running_mouth)
    _step(bwd, face_boxes.get(pivot) or running_face, mouth_boxes.get(pivot) or running_mouth)

    primary = mouth_boxes if mode == "mouth" else face_boxes
    visible_n = sum(1 for f in range(start, stop) if primary.get(f) is not None)
    occluded = tuple(f for f in range(start, stop) if primary.get(f) is None)
    kf_primary = simplify_box_track(primary, start=start, stop=stop, tol=simplify_tol)
    kf_mouth = simplify_box_track(mouth_boxes, start=start, stop=stop, tol=simplify_tol)

    return TrackedMaskResult(
        video_shape=(total_frames, h, w),
        start=start,
        stop=stop,
        mode=mode,
        boxes=primary,
        mouth_boxes=mouth_boxes,
        box_keyframes=kf_primary,
        mouth_keyframes=kf_mouth,
        coverage=round(visible_n / max(1, stop - start), 4),
        occluded_frames=occluded,
    )


def track_object_box(
    frames_rgb: Sequence[np.ndarray] | np.ndarray,
    *,
    start: int,
    stop: int,
    seed_box: Sequence[float],
    seed_frame: int | None = None,
    reference_frame: int | None = None,
    search_margin: float = 0.65,
    min_score: float = 0.42,
    smooth_alpha: float = 0.7,
    simplify_tol: float = 0.012,
) -> TrackedMaskResult:
    """Track an arbitrary object box bidirectionally via multi-scale NCC matching."""
    total_frames = len(frames_rgb)
    if total_frames < 1:
        raise ValueError("frames_rgb is empty")
    h, w = int(frames_rgb[0].shape[0]), int(frames_rgb[0].shape[1])
    if not (0 <= start < stop <= total_frames):
        raise ValueError(f"invalid tracking window [{start}, {stop}) for {total_frames} frames")

    pivot = start if seed_frame is None else int(seed_frame)
    if not (0 <= pivot < total_frames):
        raise ValueError("seed_frame out of bounds")
    seed_norm = _to_norm_box(seed_box, w, h)

    def _to_gray(idx: int) -> np.ndarray:
        fr = frames_rgb[idx]
        if fr.ndim == 2:
            return fr.astype(np.uint8)
        return cv2.cvtColor(np.ascontiguousarray(fr, dtype=np.uint8), cv2.COLOR_RGB2GRAY)

    def _norm_to_px(nb: Sequence[float]) -> tuple[int, int, int, int]:
        x0 = max(0, min(w - 2, int(round(nb[0] * w))))
        y0 = max(0, min(h - 2, int(round(nb[1] * h))))
        x1 = max(x0 + 2, min(w, int(round(nb[2] * w))))
        y1 = max(y0 + 2, min(h, int(round(nb[3] * h))))
        return x0, y0, x1, y1

    min_f = min(start, pivot, reference_frame if reference_frame is not None else start)
    max_f = max(stop - 1, pivot, reference_frame if reference_frame is not None else stop - 1)

    pivot_gray = _to_gray(pivot)
    px0, py0, px1, py1 = _norm_to_px(seed_norm)
    init_tmpl = pivot_gray[py0:py1, px0:px1].astype(np.float32)

    boxes: dict[int, list[float] | None] = {pivot: list(seed_norm)}

    def _run_dir(indices: list[int]) -> None:
        cur_box = list(seed_norm)
        tmpl = init_tmpl.copy()
        for f in indices:
            gray = _to_gray(f)
            cx0, cy0, cx1, cy1 = _norm_to_px(cur_box)
            bw, bh = max(4, cx1 - cx0), max(4, cy1 - cy0)
            mx = max(12, int(round(bw * search_margin)))
            my = max(12, int(round(bh * search_margin)))
            sx0, sy0 = max(0, cx0 - mx), max(0, cy0 - my)
            sx1, sy1 = min(w, cx1 + mx), min(h, cy1 + my)
            patch = gray[sy0:sy1, sx0:sx1]

            best_score = -1.0
            best_rect: tuple[int, int, int, int] | None = None
            for scale in (0.96, 1.0, 1.04):
                tw = max(4, int(round(bw * scale)))
                th = max(4, int(round(bh * scale)))
                if th >= patch.shape[0] or tw >= patch.shape[1]:
                    continue
                scaled_t = cv2.resize(tmpl, (tw, th), interpolation=cv2.INTER_AREA).astype(np.uint8)
                res = cv2.matchTemplate(patch, scaled_t, cv2.TM_CCOEFF_NORMED)
                _, max_val, _, max_loc = cv2.minMaxLoc(res)
                if float(max_val) > best_score:
                    best_score = float(max_val)
                    rx0 = sx0 + max_loc[0]
                    ry0 = sy0 + max_loc[1]
                    best_rect = (rx0, ry0, rx0 + tw, ry0 + th)

            if best_rect is None or best_score < min_score:
                boxes[f] = None
            else:
                rx0, ry0, rx1, ry1 = best_rect
                raw_nb = _clamp_norm_box([rx0 / w, ry0 / h, rx1 / w, ry1 / h])
                cur_box = _ema_box(cur_box, raw_nb, smooth_alpha)
                boxes[f] = cur_box
                if best_score >= 0.78:
                    obs = cv2.resize(
                        gray[ry0:ry1, rx0:rx1], (tmpl.shape[1], tmpl.shape[0]), interpolation=cv2.INTER_AREA
                    ).astype(np.float32)
                    tmpl = 0.88 * tmpl + 0.12 * obs

    _run_dir(list(range(pivot + 1, max_f + 1)))
    _run_dir(list(range(pivot - 1, min_f - 1, -1)))

    visible_n = sum(1 for f in range(start, stop) if boxes.get(f) is not None)
    occluded = tuple(f for f in range(start, stop) if boxes.get(f) is None)
    kf = simplify_box_track(boxes, start=start, stop=stop, tol=simplify_tol)

    return TrackedMaskResult(
        video_shape=(total_frames, h, w),
        start=start,
        stop=stop,
        mode="object",
        boxes=boxes,
        mouth_boxes={},
        box_keyframes=kf,
        mouth_keyframes=[],
        coverage=round(visible_n / max(1, stop - start), 4),
        occluded_frames=occluded,
    )


def track_video(
    video_path: str | Path,
    *,
    start: int,
    stop: int,
    mode: str = "face",
    seed_box: Sequence[float] | None = None,
    seed_frame: int | None = None,
    reference_frame: int | None = None,
    align_shape: tuple[int, int, int] | None = None,
) -> TrackedMaskResult:
    """Load frames from a video file and run dynamic face, mouth, or object tracking."""
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise ValueError(f"cannot open video: {video_path}")
    frames_rgb: list[np.ndarray] = []
    try:
        while True:
            ok, bgr = cap.read()
            if not ok:
                break
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            if align_shape is not None and (rgb.shape[0] != align_shape[1] or rgb.shape[1] != align_shape[2]):
                rgb = cv2.resize(rgb, (align_shape[2], align_shape[1]), interpolation=cv2.INTER_AREA)
            frames_rgb.append(rgb)
            if align_shape is not None and len(frames_rgb) >= align_shape[0]:
                break
    finally:
        cap.release()
    if not frames_rgb:
        raise ValueError(f"no frames read from {video_path}")

    if mode in ("face", "mouth"):
        return track_face_and_mouth(
            frames_rgb,
            start=start,
            stop=stop,
            mode=mode,
            seed_box=seed_box,
            seed_frame=seed_frame,
            reference_frame=reference_frame,
        )
    if mode == "object":
        if seed_box is None:
            raise ValueError("seed_box is required for object tracking mode")
        return track_object_box(
            frames_rgb,
            start=start,
            stop=stop,
            seed_box=seed_box,
            seed_frame=seed_frame,
            reference_frame=reference_frame,
        )
    raise ValueError(f"unsupported tracking mode: {mode}")
