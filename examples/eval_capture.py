"""Compare a matched set of 124-frame capture renders on common visible landmarks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from realizer.film_camera_eval import projection_samples
from realizer.film_capture_camera import FRAMES, HEIGHT, WIDTH


def samples(path, indices):
    cap = cv2.VideoCapture(str(path))
    try:
        for index in range(FRAMES):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (HEIGHT, WIDTH):
                raise ValueError(f"expected {FRAMES} frames at {WIDTH}x{HEIGHT}: {path}")
            if index in indices:
                yield frame
        if cap.grab():
            raise ValueError(f"too many frames: {path}")
    finally:
        cap.release()


def evaluate(manifest, reference, videos):
    row = json.loads(manifest.read_text())[0]
    indices = row["sample_indices"][1:-1]
    real = list(samples(reference, indices))
    masks = []
    for i in indices:
        with np.load(manifest.parent / f"sample-{i:03}.npz") as data:
            masks.append(data["depth"] > 0)
    report, errors = {}, []
    for video in videos:
        rows, residuals = zip(
            *projection_samples(
                video, row["trajectory_tracks"], temporal=False, frames=FRAMES, size=(WIDTH, HEIGHT)
            )
        )
        errors.append(residuals[:-1])
        measured, holes = [], []
        for frame, target, mask in zip(samples(video, indices), real, masks, strict=True):
            delta = cv2.absdiff(frame, target)
            if mask.any():
                measured.append(delta[mask].mean())
            if not mask.all():
                holes.append(delta[~mask].mean())
        report[str(video)] = {
            "supported": sum(r["median_px"] is not None for r in rows),
            "matched_fraction": np.mean([r["matched"] / r["visible"] for r in rows[:-1]]),
            "measured_mae": np.mean(measured) if measured else None,
            "missing_mae": np.mean(holes) if holes else None,
        }
    common = []
    for group in zip(*errors, strict=True):
        matrix = np.array(group)
        valid = np.isfinite(matrix).all(axis=0)
        if valid.sum() >= max(12, matrix.shape[1] * 0.1):
            common.append(np.median(matrix[:, valid], axis=1))
    for i, result in enumerate(report.values()):
        result["common_samples"] = len(common)
        result["common_px"] = float(np.mean(common, axis=0)[i]) if common else None
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.manifest, args.reference, args.videos), indent=2))
