"""Measure screen-space wrist alignment relative to the donor during the carry."""

import argparse
import json
from pathlib import Path

import numpy as np

from examples.eval_bob_courier import yellow_regions
from realizer.film_gait import analyze


def positions(video, model):
    rows = []

    def observe(frame, poses):
        case, count, _ = yellow_regions(frame)
        if len(poses) != 1 or count != 1:
            rows.append([np.nan, np.nan])
            return
        wrist = poses[0][16]
        if min(wrist.visibility, wrist.presence) < 0.55:
            rows.append([np.nan, np.nan])
            return
        h, w = case.shape
        rows.append([wrist.x * w, wrist.y * h] - np.argwhere(case).mean(axis=0)[::-1])

    analyze(video, model, observe=observe)
    return np.asarray(rows)


def compare(reference, measured):
    if measured.shape != reference.shape:
        raise ValueError("expected matching frame counts")
    times = np.linspace(0, 1, len(reference))
    errors = np.linalg.norm(reference - measured, axis=1)[
        (times >= 0.12) & (times <= 0.78)
    ]
    valid = errors[np.isfinite(errors)]
    return {
        "grip_frames": len(errors),
        "measured": len(valid),
        "mean_px": float(valid.mean()) if len(valid) else None,
        "p90_px": float(np.percentile(valid, 90)) if len(valid) else None,
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("donor", type=Path)
    cli.add_argument("videos", nargs="+", type=Path)
    cli.add_argument("--model", type=Path, required=True)
    args = cli.parse_args()
    baseline = positions(args.donor, args.model)
    tracks = {str(v): positions(v, args.model) for v in args.videos}
    results = {key: compare(baseline, points) for key, points in tracks.items()}
    shared = np.isfinite(np.stack([baseline, *tracks.values()])).all(axis=(0, 2))
    for key, points in tracks.items():
        results[key]["shared"] = compare(
            baseline, np.where(shared[:, None], points, np.nan)
        )
    print(json.dumps(results, indent=2))
