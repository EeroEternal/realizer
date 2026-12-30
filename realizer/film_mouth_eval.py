"""Compare visible mouth motion against a frame-aligned performance, without audio."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .film_identity import detector, solo_landmarks
from .film_sequence import lip_gap


def summarize(reference, candidates):
    """Use one common frame set and decline to rank sparse or static evidence."""
    if (
        len(reference) == 0
        or len(candidates) == 0
        or any(len(x) != len(reference) for x in candidates)
    ):
        raise ValueError("need nonempty equal-length aperture traces")
    traces = np.asarray([reference, *candidates], dtype=float)
    valid = np.isfinite(traces)
    matched = valid.all(axis=0)
    report = {
        "frames": len(reference),
        "valid": valid.sum(axis=1).tolist(),
        "matched": int(matched.sum()),
        "takes": [],
    }
    if matched.sum() < max(3, 0.7 * len(reference)):
        return {**report, "status": "insufficient_coverage"}
    target, *takes = traces[:, matched]
    if np.ptp(target) < 0.025:
        return {**report, "status": "static_reference"}
    for take in takes:
        report["takes"].append(
            {
                "gap_mae": float(np.abs(take - target).mean()),
                "gap_correlation": (
                    float(np.corrcoef(target, take)[0, 1])
                    if np.ptp(take) >= 0.025
                    else None
                ),
                "gap_range": float(np.ptp(take)),
            }
        )
    return {**report, "status": "measured", "reference_range": float(np.ptp(target))}


def compare(reference, videos, frames, *, min_width=32):
    if frames < 3 or min_width < 1:
        raise ValueError("expected at least three frames and a positive mouth width")
    videos = list(videos)
    if not videos:
        raise ValueError("provide a candidate video")
    fps = None
    traces = []
    with detector() as reader:
        for path in [reference, *videos]:
            cap = cv2.VideoCapture(str(path))
            try:
                rate = cap.get(cv2.CAP_PROP_FPS)
                if (
                    not math.isfinite(rate)
                    or rate <= 0
                    or (fps is not None and not math.isclose(fps, rate, abs_tol=0.001))
                ):
                    raise ValueError(f"unreadable or mismatched frame rate: {path}")
                if fps is None:
                    fps = rate
                trace = []
                for i in range(frames):
                    ok, bgr = cap.read()
                    if not ok:
                        raise ValueError(f"missing frame {i} in {path}")
                    points = solo_landmarks(
                        cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB), reader
                    )
                    trace.append(
                        None if points is None else lip_gap(points, min_width=min_width)
                    )
                traces.append(trace)
            finally:
                cap.release()
    return {
        "reference": str(reference),
        "videos": list(map(str, videos)),
        "fps": fps,
        "min_width": min_width,
        **summarize(traces[0], traces[1:]),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument(
        "--frames",
        type=int,
        required=True,
        help="compare this many frames from the beginning",
    )
    parser.add_argument(
        "--min-width", type=int, default=32, help="minimum mouth width in source pixels"
    )
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.reference, args.videos, args.frames, min_width=args.min_width),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
