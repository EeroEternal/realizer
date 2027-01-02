"""Shared, bounded reframing for the Bob crossing example."""

import json

import cv2
import numpy as np

from examples.eval_bob_crossing import COLORS, mesh_ids


def centroid(mask):
    y, x = np.nonzero(mask)
    if len(x) < 100:
        return None
    return np.array([np.median(x), np.median(y)])


def fit_crop(target, observed, size, limit=0.15):
    """Find a single smooth camera adjustment shared by both moving props."""
    center = (np.array(size) - 1) / 2
    if target.shape != observed.shape or target.ndim != 3 or target.shape[1:] != (2, 2):
        raise ValueError("expected paired XY coordinates for two props")
    if not 0 < limit <= 0.15 or np.any(center <= 0):
        raise ValueError("invalid crop bounds")
    if len(target) < 8 or not np.isfinite([target, observed]).all():
        return None
    # A zoom moves both props away from the image center. Compensate for that
    # displacement before clipping the pan to the available source pixels.
    zoom = 0.0
    for _ in range(5):
        delta = np.median(target - observed - zoom * (observed - center), axis=0).mean(
            axis=0
        )
        zoom = min(limit, float(np.max(np.abs(delta) / center)))
    pan = np.clip(delta, -zoom * center, zoom * center)
    return {"zoom": zoom, "pan": pan.tolist()}


def crop_options(folder, source, indices):
    """Measure visible positions using the same 55–70 window as the evaluator."""
    meta = json.loads((folder / "geometry.json").read_text())
    ids = mesh_ids(meta, list(COLORS))
    target, observed = [], []
    cap = cv2.VideoCapture(str(source))
    try:
        current = -1
        for i in range(54, 70):
            while current < indices[i]:
                ok, frame = cap.read()
                if not ok:
                    raise ValueError("incomplete video")
                current += 1
            with np.load(folder / "layers" / f"frame{i + 1:03}.npz") as layer:
                labels = layer["object_id"]
            hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
            ref = [centroid(labels == mesh) for mesh in ids]
            found = [centroid(cv2.inRange(hsv, *bounds)) for bounds in COLORS.values()]
            if all(v is not None for v in ref + found):
                target.append(ref)
                observed.append(found)
    finally:
        cap.release()
    options = [None]
    if len(target) >= 8:
        for limit in (0.08, 0.15):
            adjustment = fit_crop(
                np.asarray(target),
                np.asarray(observed),
                (meta["width"], meta["height"]),
                limit,
            )
            if adjustment and adjustment["zoom"] > 0 and adjustment not in options:
                options.append(adjustment)
    return options


def reframe(frame, index, length, crop):
    """Ease towards one crop, hold during the pass, then return to full frame."""
    if index == 0 or index == length - 1:
        return frame
    t = min(1.0, index / 54, (length - 1 - index) / max(1, length - 70))
    if t <= 0:
        return frame
    blend = t * t * (3 - 2 * t)
    h, w = frame.shape[:2]
    scale = 1 + blend * crop["zoom"]
    shift = blend * np.asarray(crop["pan"]) - (scale - 1) * np.array([w - 1, h - 1]) / 2
    matrix = np.column_stack((np.eye(2) * scale, shift))
    return cv2.warpAffine(
        frame, matrix, (w, h), flags=cv2.INTER_CUBIC, borderMode=cv2.BORDER_REPLICATE
    )
