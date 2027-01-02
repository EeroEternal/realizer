"""Measure joined Stanley takes against the shared timeline and static point IDs."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from examples.eval_capture_boat import ROOFS, projected_leaks, score
from examples.eval_capture_edit import appearance_offset, frames
from realizer.film_capture_camera import FPS, FRAMES, HEIGHT, WIDTH
from realizer.film_capture_lock import surface_file


def static_colors(points, owners, image):
    """Collect local colors by world point ID, excluding moving and edited objects."""
    valid = points >= 0
    if valid.any() and points[valid].max() >= len(owners):
        raise ValueError("point outside provenance")
    valid &= owners[points.clip(min=0)] == 0
    ids, indices = np.unique(points[valid], return_index=True)
    return ids, cv2.blur(image, (5, 5))[valid][indices]


def color_drift(samples):
    """Keep exactly the same visible surface points in every midpoint comparison."""
    shared = samples[0][0]
    for ids, _ in samples[1:]:
        shared = np.intersect1d(shared, ids, assume_unique=True)
    if not len(shared):
        return {"shared_points": 0, "mae_from_first": None}
    colors = [values[np.searchsorted(ids, shared)].astype(np.float32) for ids, values in samples]
    return {
        "shared_points": len(shared),
        "mae_from_first": [float(np.abs(row - colors[0]).mean()) for row in colors],
    }


def lock_masks(folder, start, n=0):
    with np.load(folder / surface_file(n)) as archive:
        offsets, pixels = archive["offsets"], archive["pixels"]
    for i in range(start, FRAMES):
        target = np.zeros((HEIGHT, WIDTH), np.uint8)
        target.ravel()[pixels[offsets[i] : offsets[i + 1]]] = 1
        yield i, target


def tower_metrics(images, guide, masks):
    distances, correlations = [], []
    for i, target in masks:
        x, y, w, h = cv2.boundingRect(target)
        if w and h:
            match = appearance_offset(images[i], target, guide[i][y : y + h, x : x + w])
            if match is not None:
                distances.append(match[0])
                correlations.append(match[1])
    return {
        "samples": len(distances),
        "median_px": float(np.median(distances)) if distances else None,
        "max_px": max(distances, default=None),
        "median_correlation": float(np.median(correlations)) if correlations else None,
    }


def boat_template_hits(images, guide, masks):
    """Measure local appearance agreement even for roofs below the color area threshold."""
    hits, samples = set(), set()
    for i in range(1, FRAMES - 1):
        mask = masks[i]
        if np.count_nonzero(mask) < 12:
            continue
        x, y, w, h = cv2.boundingRect(mask)
        template = guide[i][y : y + h, x : x + w]
        match = appearance_offset(images[i], mask, template, radius=12)
        if match is None:
            continue
        samples.add(i)
        distance, correlation = match
        if distance <= 3 and correlation >= 0.6:
            hits.add(i)
    return samples, hits


def boat_color_hits(images, masks, color):
    """Check color inside the projected silhouette, without a nearby search."""
    expected, opposite = set(), set()
    other = "pink" if color == "cyan" else "cyan"
    for i in range(1, len(masks) - 1):
        mask = masks[i]
        if np.count_nonzero(mask) < 12:
            continue
        x, y, w, h = cv2.boundingRect(mask)
        pixels = images[i][y : y + h, x : x + w][mask[y : y + h, x : x + w] != 0]
        hsv = cv2.cvtColor(pixels[:, None, :], cv2.COLOR_BGR2HSV)
        own = cv2.countNonZero(cv2.inRange(hsv, *ROOFS[color]))
        rival = cv2.countNonZero(cv2.inRange(hsv, *ROOFS[other]))
        if own >= 6 and own > rival:
            expected.add(i)
        if rival >= 6 and rival > own:
            opposite.add(i)
    return expected, opposite


def segment_metrics(folder, images):
    row = json.loads((folder / "manifest.json").read_text())[0]
    anchors = {row["object_anchor"]["name"]: "object-anchor.npz"}
    for anchor in row.get("additional_anchors", []):
        anchors[anchor["name"]] = f"object-anchor-{int(anchor['object_id'])}.npz"
    both = np.ones(FRAMES, dtype=bool)
    hits = set(range(1, FRAMES - 1))
    control = hits.copy()
    eligible, local_hits = hits.copy(), hits.copy()
    correct, swapped = hits.copy(), hits.copy()
    guide = list(frames(folder / "guide.mp4", range(FRAMES)))
    result = {}
    for name, color in (("Launch", "cyan"), ("Ferry", "pink")):
        with np.load(folder / anchors[name]) as archive:
            masks = archive["visible"]
        both &= masks.any(axis=(1, 2))
        control.intersection_update(score(guide, masks, color, include_matches=True)["matches"])
        metrics = score(images, masks, color, include_matches=True)
        metrics["projected_leaks"] = projected_leaks(row, images, name, color, metrics["hidden"])
        hits.intersection_update(metrics.pop("matches"))
        samples, matched = boat_template_hits(images, guide, masks)
        own, rival = boat_color_hits(images, masks, color)
        correct.intersection_update(own)
        swapped.intersection_update(rival)
        metrics["color_in_mask"] = len(own)
        metrics["opposite_in_mask"] = len(rival)
        eligible.intersection_update(samples)
        local_hits.intersection_update(matched)
        metrics["template_samples"] = len(samples)
        metrics["template_hits"] = len(matched)
        result[name] = metrics
    result["both_colors_in_mask"] = len(correct & eligible)
    result["both_colors_swapped"] = len(swapped & eligible)
    result["both_colors_and_templates"] = len(correct & local_hits)
    result["both_template_samples"] = len(eligible)
    result["both_template_hits"] = len(local_hits)
    result["both_visible"] = int(both[1:-1].sum())
    result["both_within_8px"] = len(hits)
    result["guide_hits"] = len(control)
    result["retained_guide_hits"] = len(hits & control)

    with np.load(folder / "provenance.npz") as archive:
        owners = archive["object_id"]
    tower = next(int(k) for k, v in row["object_ids"].items() if v == "Pier_tower")

    def samples():
        for i in row["sample_indices"][1:-1]:
            with np.load(folder / f"sample-{i:03}.npz") as archive:
                ids = archive["point_id"]
            yield i, ((ids >= 0) & (owners[ids.clip(min=0)] == tower)).astype(np.uint8)

    result["tower"] = tower_metrics(images, guide, samples())
    names = [row.get("lock_object"), *row.get("extra_locks", [])]
    if "Pier_tower" in names:
        # The first frame of each subsequent part was counted in the previous part.
        start = int(row["sequence"]["start"] != 0)
        masks = lock_masks(folder, start, names.index("Pier_tower"))
        result["tower_full"] = tower_metrics(images, guide, masks)
    mid = FRAMES // 2
    with np.load(folder / f"sample-{mid:03}.npz") as archive:
        return result, static_colors(archive["point_id"], owners, images[mid])


def street_detail(image):
    """Spatial detail proxies in a fixed Stanley street crop, independent of frame rate."""
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=0.125)
    dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=0.125)
    lap = np.abs(cv2.Laplacian(gray, cv2.CV_32F)).mean()
    return float(lap), float(cv2.magnitude(dx, dy).mean())


def evaluate(sequence, video):
    info = json.loads(sequence.read_text())
    parts = info["segments"]
    if not parts or info["frames"] != len(parts) * (FRAMES - 1) + 1 or info["fps"] != FPS:
        raise ValueError("invalid sequence timing")
    cap = cv2.VideoCapture(str(video))
    segments, samples, diffs = [], [], []
    street = np.s_[130:240, 70:510]
    detail, changes = [], []
    last = None
    try:
        if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), FPS):
            raise ValueError("invalid joined video or fps")
        for n, part in enumerate(parts):
            folder = sequence.parent / f"segment-{n + 1:03}"
            if (
                part["start"] != n * (FRAMES - 1)
                or part["end"] != (n + 1) * (FRAMES - 1)
                or part["manifest"] != folder.name + "/manifest.json"
            ):
                raise ValueError("invalid segment order")
            images = [] if last is None else [last]
            while len(images) < FRAMES:
                ok, img = cap.read()
                if not ok or img.shape != (HEIGHT, WIDTH, 3):
                    raise ValueError("invalid joined video frame")
                detail.append(street_detail(img[street]))
                if last is not None:
                    changes.append(float(cv2.absdiff(last[street], img[street]).mean()))
                    diffs.append(float(cv2.absdiff(last, img).mean()))
                images.append(img)
                last = img
            metrics, sample = segment_metrics(folder, images)
            segments.append(metrics)
            samples.append(sample)
        if cap.grab():
            raise ValueError("too many joined frames")
    finally:
        cap.release()
    seams = []
    for part in parts[1:]:
        i = part["start"]
        neighbors = diffs[i - 12 : i] + diffs[i + 1 : i + 13]
        seams.append(
            {
                "after_frame": i + 1,
                "mae": diffs[i],
                "nearby_median": float(np.median(neighbors)),
                "peak": max(diffs[i - 12 : i + 13]),
            }
        )
    lap, gradient = np.mean(detail, axis=0)
    return {
        "segments": segments,
        "seams": seams,
        "static": color_drift(samples),
        "street": {
            "frame_mae": float(np.mean(changes)),
            "mean_absolute_laplacian": float(lap),
            "mean_gradient": float(gradient),
        },
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps({str(v): evaluate(args.sequence, v) for v in args.videos}, indent=2))
