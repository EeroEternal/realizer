"""Estimate signed image motion for single continuous shots with a static background."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def motion(frames):
    """Accumulate robust similarity transforms. Camera-right should shift scenery left."""
    total = np.eye(3)
    fractions = []
    horizontal = [0.0]
    previous = None
    for image in frames:
        h, w = image.shape
        if previous is not None:
            if image.shape != previous.shape:
                raise ValueError("frame dimensions changed")
            p = cv2.goodFeaturesToTrack(previous, 500, 0.01, 10)
            if p is None or len(p) < 8:
                raise ValueError("insufficient features")
            q, valid, _ = cv2.calcOpticalFlowPyrLK(previous, image, p, None)
            mask = valid.ravel() == 1
            if mask.sum() < 8:
                raise ValueError("too few tracked points")
            transform, inliers = cv2.estimateAffinePartial2D(
                p[mask], q[mask], ransacReprojThreshold=1.5
            )
            if transform is None or inliers.sum() < 6:
                raise ValueError("no reliable transform")
            total = np.vstack([transform, [0, 0, 1]]) @ total
            fractions.append(float(inliers.mean()))
            center = np.array([w / 2, h / 2, 1])
            horizontal.append(100 * ((total @ center)[0] - center[0]) / w)
        previous = image
    if not fractions:
        raise ValueError("need at least two sampled frames")
    dx, dy, _ = total @ center - center
    # Image-plane diagnostics for a level, constant-speed lateral shot only.
    # Reverse travel is measured relative to the observed net direction.
    linear = np.linspace(0, horizontal[-1], len(horizontal))
    backtrack = (np.abs(np.diff(horizontal)).sum() - abs(horizontal[-1])) / 2
    return {
        "x_pct": round(float(100 * dx / w), 2),
        "y_pct": round(float(100 * dy / h), 2),
        "zoom_pct": round(float(100 * (np.linalg.norm(total[:2, 0]) - 1)), 2),
        "inlier_pct": round(float(100 * np.mean(fractions)), 1),
        "intervals": len(fractions),
        "x_backtrack_pct": round(float(max(0, backtrack)), 2),
        "x_linear_max_error_pct": round(float(np.max(np.abs(horizontal - linear))), 2),
    }


def measure(path, stride=3):
    if stride < 1:
        raise ValueError("stride must be positive")
    cap = cv2.VideoCapture(str(path))

    def sampled():
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            if i % stride == 0:
                h, w = frame.shape[:2]
                small = cv2.resize(
                    frame, (672, round(672 * h / w)), interpolation=cv2.INTER_AREA
                )
                yield cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            i += 1

    try:
        return motion(sampled())
    finally:
        cap.release()


def track_status(result, travel_m):
    """Screen motion heuristic for static scenes with a level lateral move."""
    if result["inlier_pct"] < 40:
        return "inconclusive"
    lateral = result["x_pct"] * (-1 if travel_m > 0 else 1)
    if lateral < 1:
        return "wrong_direction" if lateral <= -1 else "little_motion"
    if max(abs(result["y_pct"]), abs(result["zoom_pct"])) > lateral:
        return "off_axis"
    return "matched"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument("--stride", type=int, default=3)
    args = parser.parse_args()
    print(json.dumps({str(p): measure(p, args.stride) for p in args.videos}, indent=2))


if __name__ == "__main__":
    main()
