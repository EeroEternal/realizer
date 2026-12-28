"""Estimate signed image motion for single continuous shots with a static background."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def estimate_step(previous, image, mask=None):
    p = cv2.goodFeaturesToTrack(previous, 500, 0.01, 10, mask=mask)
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
    return transform, float(inliers.mean())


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
            transform, fraction = estimate_step(previous, image)
            total = np.vstack([transform, [0, 0, 1]]) @ total
            fractions.append(fraction)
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


def anchor_motion(first, last, box):
    """Compare the same rigid landmark at the endpoints, independently of foreground flow."""
    if first.shape != last.shape:
        raise ValueError("frame dimensions changed")
    h, w = first.shape
    x, y, width, height = box
    if min(x, y) < 0 or min(width, height) < 16 or x + width > w or y + height > h:
        raise ValueError("anchor must be inside the first frame and at least 16x16")
    mask = np.zeros_like(first)
    mask[y : y + height, x : x + width] = 255
    sift = cv2.SIFT_create(contrastThreshold=0.02)
    a, da = sift.detectAndCompute(first, mask)
    b, db = sift.detectAndCompute(last, None)
    result = {"status": "inconclusive", "box": list(box)}
    if da is None or db is None or len(db) < 2:
        return result
    pairs = [
        m
        for m, n in cv2.BFMatcher().knnMatch(da, db, k=2)
        if m.distance < 0.75 * n.distance
    ]
    # Repeated roof tiles can map multiple points to the same destination.
    unique = {m.trainIdx: m for m in sorted(pairs, key=lambda m: -m.distance)}
    if len(unique) < 8:
        return result
    src = np.float32([a[m.queryIdx].pt for m in unique.values()])
    dst = np.float32([b[m.trainIdx].pt for m in unique.values()])
    transform, valid = cv2.estimateAffinePartial2D(src, dst, ransacReprojThreshold=3)
    if transform is None:
        return result
    points = src[valid.ravel() == 1]
    result.update(matches=len(src), inliers=len(points))
    if (
        len(points) < 8
        or len(points) < 0.2 * len(src)
        or np.any(np.ptp(points, axis=0) < np.array([width, height]) * 0.3)
    ):
        return result
    center = np.array([x + width / 2, y + height / 2, 1])
    dx, dy = transform @ center - center[:2]
    return dict(
        result,
        status="measured",
        x_pct=round(float(100 * dx / w), 2),
        y_pct=round(float(100 * dy / h), 2),
        zoom_pct=round(float(100 * (np.linalg.norm(transform[:, 0]) - 1)), 2),
    )


def measure(path, stride=3, *, anchor=None):
    if stride < 1:
        raise ValueError("stride must be positive")
    cap = cv2.VideoCapture(str(path))

    endpoints = []

    def sampled():
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                return
            if anchor is not None:
                if i == 0:
                    endpoints.append(frame)
                    endpoints.append(frame)
                else:
                    endpoints[-1] = frame
            if i % stride == 0:
                h, w = frame.shape[:2]
                small = cv2.resize(
                    frame, (672, round(672 * h / w)), interpolation=cv2.INTER_AREA
                )
                yield cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)
            i += 1

    try:
        result = motion(sampled())
        if anchor is not None:
            first, last = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in endpoints)
            result["anchor"] = anchor_motion(first, last, anchor)
        return result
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
    parser.add_argument(
        "--anchor",
        nargs=4,
        type=int,
        metavar=("X", "Y", "W", "H"),
        help="rigid landmark rectangle in first-frame pixels",
    )
    args = parser.parse_args()
    print(
        json.dumps(
            {str(p): measure(p, args.stride, anchor=args.anchor) for p in args.videos},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
