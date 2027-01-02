"""Measure the boat example's cyan roof within its projected sailing area."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from examples.eval_capture_edit import frames
from realizer.film_capture_camera import FRAMES


def score(images, masks):
    # One fixed search region for the entire clip. Do not steer detection by frame.
    y, x = np.nonzero(masks.any(axis=0))
    if not len(x):
        raise ValueError("no visible anchor")
    left, top = max(0, x.min() - 15), max(0, y.min() - 15)
    distances, hidden, leaks, matched, visible = [], [], [], [], []
    for i, (image, mask) in enumerate(zip(images, masks, strict=True)):
        if i in (0, len(masks) - 1):
            continue
        crop = image[top : y.max() + 16, left : x.max() + 16]
        cyan = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), (80, 100, 180), (98, 255, 255))
        _, _, stats, centers = cv2.connectedComponentsWithStats(cyan)
        candidates = np.flatnonzero(stats[1:, 4] >= 6) + 1
        if not mask.any():
            hidden.append(i)
            if len(candidates):
                leaks.append(i)
            continue
        visible.append(i)
        if len(candidates):
            best = candidates[np.argmax(stats[candidates, 4])]
            target = np.array(np.nonzero(mask)).mean(axis=1)[::-1]
            error = np.linalg.norm(centers[best] + [left, top] - target)
            distances.append(float(error))
            if error <= 8:
                matched.append(i)
    return {
        "visible": len(visible),
        "detected_visible": len(distances),
        "within_8px": len(matched),
        "median_px": float(np.median(distances)) if distances else None,
        "hidden": hidden,
        "leaks": leaks,
        "first_match_after_occlusion": next(
            (i for i in matched if hidden and i > hidden[-1]), None
        ),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guide", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    args = parser.parse_args()
    with np.load(args.guide / "object-anchor.npz") as archive:
        masks = archive["visible"]
    print(
        json.dumps({str(p): score(frames(p, range(FRAMES)), masks) for p in args.videos}, indent=2)
    )
