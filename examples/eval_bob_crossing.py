"""Compare both visible prop silhouettes for the orbiting crossing example."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from examples.eval_bob_courier import case_components
from realizer.film_bob_objects import mesh_ids

COLORS = {
    "case": ((19, 120, 130), (36, 255, 255)),
    "cart": ((80, 110, 80), (99, 255, 255)),
}


def center_x(mask):
    """Median screen x of visible pixels, ignoring tiny color fragments."""
    if np.count_nonzero(mask) < 100:
        return np.nan
    return float(np.median(np.nonzero(mask)[1]))


def crossing_frame(offsets):
    """First sustained left-to-right crossing, using one-based frame numbers."""
    values = np.asarray(offsets, dtype=float)
    for i in range(3, len(values) - 2):
        if np.all(values[i - 3 : i] < 0) and np.all(values[i : i + 3] >= 0):
            return i + 1
    return None


def cart_extent(reference, mesh):
    """Estimate a fully visible cart without shrinking limits during occlusion."""
    sizes = []
    for labels in reference:
        mask = (labels == mesh).astype(np.uint8)
        if mask.any():
            sizes.append((*cv2.boundingRect(mask)[2:], cv2.countNonZero(mask)))
    if not sizes:
        raise ValueError("cart invisible throughout reference")
    return np.percentile(sizes, 95, axis=0)


def cart_spill(color, brightness, extent):
    """Flag an oversized body or bright fragments beyond one cart's footprint."""
    _, _, stats, _ = cv2.connectedComponentsWithStats(color)
    width, height, area = extent
    pieces = stats[1:][stats[1:, 4] >= 0.05 * area]
    if not len(pieces):
        return False
    if np.any(pieces[:, 2:] > 1.4 * extent):
        return True
    if len(pieces) == 1:
        return False
    # Dark cyan reflections on the pier frequently pass the broad IoU threshold.
    bright = color.copy()
    bright[brightness < 130] = 0
    _, _, stats, _ = cv2.connectedComponentsWithStats(bright)
    parts = stats[1:][stats[1:, 4] >= 0.05 * area]
    if len(parts) < 2:
        return False
    span = (parts[:, :2] + parts[:, 2:4]).max(axis=0) - parts[:, :2].min(axis=0)
    return bool(np.any(span > 1.4 * np.array([width, height])))


def rank_takes(results):
    """Prefer the best worst overlap across props and windows, then the mean."""
    rows = []
    for path, props in results.items():
        metrics = {
            f"{name}.{key}": props[name][key]
            for name in COLORS
            for key in ("iou", "crossing_iou")
        }
        if not all(0 <= value <= 1 for value in metrics.values()):
            raise ValueError("expected finite overlaps between 0 and 1")
        streak = props["case"].get("multiple_candidate_streak", 0)
        spill = props["cart"].get("spill_streak", 0)
        rows.append(
            {
                "review_duplicates": streak >= 3,
                "review_cart": spill >= 3,
                "video": path,
                "weakest": min(metrics, key=metrics.get),
                "floor": min(metrics.values()),
                "mean": float(np.mean(list(metrics.values()))),
            }
        )
    return sorted(
        rows,
        key=lambda r: (
            r["review_duplicates"] or r["review_cart"],
            -r["floor"],
            -r["mean"],
            r["video"],
        ),
    )


def scores(folder, videos, *, check_duplicates=False):
    meta = json.loads((folder / "geometry.json").read_text())
    if meta["frames"] < 70:
        raise ValueError("crossing evaluation requires frames 55 through 70")
    ids = mesh_ids(meta, list(COLORS))
    reference = []
    for i in range(1, meta["frames"] + 1):
        with np.load(folder / "layers" / f"frame{i:03}.npz") as layer:
            reference.append(layer["object_id"])
    if check_duplicates:
        extent = cart_extent(reference, ids[1])
        target = crossing_frame(
            [
                center_x(labels == ids[0]) - center_x(labels == ids[1])
                for labels in reference
            ]
        )
    results = {}
    for path in videos:
        capture = cv2.VideoCapture(str(path))
        streak = longest = 0
        spill = peak = 0
        flagged = []
        offsets = []
        values = {key: [] for key in COLORS}
        try:
            for labels in reference:
                ok, frame = capture.read()
                if not ok or frame.shape[:2] != labels.shape:
                    raise ValueError("expected full-length video matching target")
                hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
                centers = {}
                for (name, bounds), mesh in zip(COLORS.items(), ids, strict=True):
                    truth = labels == mesh
                    color = cv2.inRange(hsv, *bounds)
                    if check_duplicates and name == "case":
                        count = case_components(color)[1]
                        streak = streak + 1 if count > 1 else 0
                        longest = max(longest, streak)
                    if check_duplicates and name == "cart":
                        if cart_spill(color, hsv[..., 2], extent):
                            flagged.append(len(offsets) + 1)
                            spill += 1
                            peak = max(peak, spill)
                        else:
                            spill = 0
                    mask = color > 0
                    if check_duplicates:
                        centers[name] = center_x(mask)
                    union = (truth | mask).sum()
                    values[name].append(
                        float((truth & mask).sum() / union) if union else 1.0
                    )
                if check_duplicates:
                    offsets.append(centers["case"] - centers["cart"])
            if capture.read()[0]:
                raise ValueError("extra video frames")
        finally:
            capture.release()
        results[str(path)] = {
            name: {"iou": float(np.mean(v)), "crossing_iou": float(np.mean(v[54:70]))}
            for name, v in values.items()
        }
        if check_duplicates:
            results[str(path)]["case"]["multiple_candidate_streak"] = longest
            results[str(path)]["cart"].update(spill_streak=peak, spill_frames=flagged)
            measured = crossing_frame(offsets)
            results[str(path)]["timing"] = {
                "target_frame": target,
                "observed_frame": measured,
                "error_frames": measured - target
                if None not in (target, measured)
                else None,
            }
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("target", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument(
        "--rank",
        action="store_true",
        help="flag sustained duplicate cases or cart spill, then rank by worst prop/window IoU",
    )
    args = parser.parse_args()
    results = scores(args.target, args.videos, check_duplicates=args.rank)
    report = (
        {"ranking": rank_takes(results), "scores": results} if args.rank else results
    )
    print(json.dumps(report, indent=2))
