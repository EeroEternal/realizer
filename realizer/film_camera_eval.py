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


def motion(frames, *, trace=False):
    """Accumulate robust similarity transforms. Camera-right should shift scenery left."""
    return _indexed_motion(enumerate(frames), trace=trace)


def _indexed_motion(frames, *, trace):
    indices = []
    total = np.eye(3)
    fractions = []
    horizontal = [0.0]
    previous = None
    for index, image in frames:
        indices.append(index)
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
    times = np.asarray(indices) / indices[-1]
    linear = times * horizontal[-1]
    backtrack = (np.abs(np.diff(horizontal)).sum() - abs(horizontal[-1])) / 2
    return {
        **(
            {
                "x_trace_pct": [float(x) for x in horizontal],
                "trace_times": times.tolist(),
            }
            if trace
            else {}
        ),
        "x_pct": round(float(100 * dx / w), 2),
        "y_pct": round(float(100 * dy / h), 2),
        "zoom_pct": round(float(100 * (np.linalg.norm(total[:2, 0]) - 1)), 2),
        "inlier_pct": round(float(100 * np.mean(fractions)), 1),
        "intervals": len(fractions),
        "x_peak_step_pct": round(float(np.max(np.abs(np.diff(horizontal)))), 3),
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


def measure(path, stride=3, *, anchor=None, trace=False):
    if stride < 1:
        raise ValueError("stride must be positive")
    cap = cv2.VideoCapture(str(path))

    endpoints = []

    def gray(frame):
        h, w = frame.shape[:2]
        small = cv2.resize(
            frame, (672, round(672 * h / w)), interpolation=cv2.INTER_AREA
        )
        return cv2.cvtColor(small, cv2.COLOR_BGR2GRAY)

    def sampled():
        i = 0
        last = None
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            if i == 0 and anchor is not None:
                endpoints.append(frame)
            last = frame
            if i % stride == 0:
                yield i, gray(frame)
            i += 1
        if last is not None:
            if anchor is not None:
                endpoints.append(last)
            if (i - 1) % stride:
                yield i - 1, gray(last)

    try:
        result = _indexed_motion(sampled(), trace=trace)
        if anchor is not None:
            first, last = (cv2.cvtColor(f, cv2.COLOR_BGR2GRAY) for f in endpoints)
            result["anchor"] = anchor_motion(first, last, anchor)
        return result
    finally:
        cap.release()


def compare_track(reference, candidate):
    """Compare center displacement at equal fractions of two lateral moves."""
    if min(reference["inlier_pct"], candidate["inlier_pct"]) < 40:
        return {"status": "inconclusive"}
    x = np.linspace(0, 1, 101)

    def curve(row):
        values = row["x_trace_pct"]
        times = row.get("trace_times")
        if times is None:
            times = np.linspace(0, 1, len(values))
        return np.interp(x, times, values)

    error = curve(candidate) - curve(reference)
    return {
        "status": "measured",
        "x_rmse_pct": round(float(np.sqrt(np.mean(error**2))), 4),
        "x_end_error_pct": round(float(error[-1]), 4),
        "peak_error_at": float(x[np.argmax(abs(error))]),
    }


def projection_error(video, tracks, *, temporal=False):
    """Measure Blender reprojection error on clips conditioned on the same first frame."""
    rows = [row for row, _ in projection_samples(video, tracks, temporal=temporal)]
    medians = [r["median_px"] for r in rows]
    return {
        "samples": rows,
        "mean_median_px": None if None in medians else float(np.mean(medians)),
    }


def projection_samples(video, tracks, *, temporal=False, frames=None, size=None, offset=0):
    """Yield diagnostics and pixel errors indexed by Blender point, NaN for lost tracks."""
    cap = cv2.VideoCapture(str(video))
    samples = []
    try:
        if offset < 0 or not all(cap.grab() for _ in range(offset)):
            raise ValueError("invalid projection start offset")
        count = frames if frames is not None else int(cap.get(cv2.CAP_PROP_FRAME_COUNT)) - offset
        if not tracks or count <= len(tracks):
            raise ValueError("need a video longer than the projection sample count")
        times = np.rint(np.linspace(0, count - 1, len(tracks) + 1)).astype(int)
        for i in range(count):
            ok, frame = cap.read()
            if not ok:
                raise ValueError("incomplete projection video")
            if size is not None and frame.shape[1::-1] != size:
                raise ValueError("unexpected projection video dimensions")
            if i in times:
                samples.append(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY))
    finally:
        cap.release()
    first = samples[0]
    height, width = first.shape
    if width * 3 != height * 5:
        raise ValueError("projection tracks require a matching 5:3 render")
    scale = np.float32([width, height])
    shift = None
    for image, pairs, idx in zip(samples[1:], tracks, times[1:], strict=True):
        if isinstance(pairs, list) and not pairs:
            shift = None
            yield {
                "frame": int(idx), "motion_ratio": None, "matched": 0,
                "visible": 0, "median_px": None,
            }, np.empty(0)
            continue
        points = np.asarray(pairs, np.float32)
        if (
            points.ndim != 2
            or points.shape[1] != 5
            or not np.isfinite(points).all()
            or (points[:, 4] <= 0).any()
            or not ((points[:, :4] >= 0) & (points[:, :4] <= 1)).all()
        ):
            raise ValueError("invalid projected points")
        start = points[:, :2] * scale - 0.5
        expected = points[:, 2:4] * scale - 0.5
        # Initialize both directions with observed translation only. Never
        # seed the tracker with the reference trajectory being scored.
        if shift is None:
            end, valid, _ = cv2.calcOpticalFlowPyrLK(first, image, start, None)
            back, returned, _ = cv2.calcOpticalFlowPyrLK(image, first, end, None)
        else:
            opts = {"flags": cv2.OPTFLOW_USE_INITIAL_FLOW, "maxLevel": 2}
            end, valid, _ = cv2.calcOpticalFlowPyrLK(
                first, image, start, start + shift, **opts
            )
            back, returned, _ = cv2.calcOpticalFlowPyrLK(
                image, first, end, end - shift, **opts
            )
        keep = (
            (valid.ravel() == 1)
            & (returned.ravel() == 1)
            & (np.linalg.norm(back - start, axis=1) < 1.0)
            & ((end >= 0) & (end < scale)).all(axis=1)
        )
        good = int(keep.sum())
        error = np.linalg.norm(end[keep] - expected[keep], axis=1)
        # Compare motion on the very same surfaces. Global similarity fits
        # can confuse parallax with a zoom when foreground depths vary.
        supported = good >= max(12, len(points) * 0.1)
        actual = end[keep] - start[keep]
        if temporal:
            shift = np.median(actual, axis=0) if supported else None
        target = expected[keep] - start[keep]
        moving = np.linalg.norm(target, axis=1) >= 2.0
        ratios = (actual[moving] * target[moving]).sum(axis=1) / np.square(
            target[moving]
        ).sum(axis=1)
        errors = np.full(len(points), np.nan)
        errors[keep] = error
        yield {
            "frame": int(idx),
            "motion_ratio": float(np.median(ratios))
            if supported and len(ratios) >= 12
            else None,
            "matched": good,
            "visible": len(points),
            "median_px": float(np.median(error)) if supported else None,
        }, errors


def track_status(result, travel_m):
    """Screen motion heuristic for static scenes with a level lateral move."""
    if result["inlier_pct"] < 40:
        return "inconclusive"
    lateral = result["x_pct"] * (-1 if travel_m > 0 else 1)
    if lateral < 1:
        return "wrong_direction" if lateral <= -1 else "little_motion"
    if max(abs(result["y_pct"]), abs(result["zoom_pct"])) > lateral:
        return "off_axis"
    # For continuous tracking, a cut or a sudden snap to the last frame
    # must not count as a successful dolly. Evaluate only dense traces.
    if result.get("intervals", 0) >= 12:
        if result["x_peak_step_pct"] > max(1.0, 0.35 * lateral):
            return "jump"
        if result["x_backtrack_pct"] > max(0.5, 0.25 * lateral):
            return "reversal"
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
    parser.add_argument(
        "--track-reference",
        type=Path,
        help="compare lateral motion to a reference render at stride 1",
    )
    parser.add_argument(
        "--projection-manifest",
        type=Path,
        help="Blender geometry manifest for same-opening clips",
    )
    parser.add_argument(
        "--row", type=int, default=-1, help="zero-based geometry row, default last"
    )
    parser.add_argument(
        "--temporal",
        action="store_true",
        help="initialize projection tracking from the previous measured translation",
    )
    args = parser.parse_args()
    if args.temporal and not args.projection_manifest:
        parser.error("--temporal requires --projection-manifest")
    if args.projection_manifest:
        if args.track_reference or args.anchor:
            parser.error("use projection scoring separately from global motion")
        tracks = json.loads(args.projection_manifest.read_text())[args.row][
            "trajectory_tracks"
        ]
        print(
            json.dumps(
                {
                    str(p): projection_error(p, tracks, temporal=args.temporal)
                    for p in args.videos
                },
                indent=2,
            )
        )
        return
    if args.track_reference:
        reference = measure(args.track_reference, 1, trace=True)
        result = {}
        for path in args.videos:
            candidate = measure(path, 1, anchor=args.anchor, trace=True)
            candidate["comparison"] = compare_track(reference, candidate)
            candidate.pop("x_trace_pct")
            result[str(path)] = candidate
        print(json.dumps(result, indent=2))
        return
    print(
        json.dumps(
            {str(p): measure(p, args.stride, anchor=args.anchor) for p in args.videos},
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
