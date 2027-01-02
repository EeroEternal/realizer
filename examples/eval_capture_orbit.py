"""Cross-score two renders against two paths anchored to the same first image."""

import argparse
import json
from pathlib import Path

import numpy as np

from examples.eval_capture_edit import shared_errors, static_tracks
from realizer.film_camera_eval import projection_samples


def align_tracks(left, right):
    """A first-frame pixel and its depth identify a visible static surface."""
    aligned = ([], [])
    for a, b in zip(left, right, strict=True):
        tables = [{(p[0], p[1], p[4]): p for p in frame} for frame in (a, b)]
        keys = sorted(tables[0].keys() & tables[1].keys())
        for target, table in zip(aligned, tables, strict=True):
            target.append([table[key] for key in keys])
    return aligned


def motion_stats(row):
    """World-space finite differences, in scene units per second and second squared."""
    centers = np.asarray(row["camera"]["poses"])[:, 1:4]
    velocity = np.diff(centers, axis=0) * row["fps"]
    acceleration = np.diff(velocity, axis=0) * row["fps"]
    return {
        "peak_speed": float(np.max(np.linalg.norm(velocity, axis=1))),
        "peak_acceleration": float(np.max(np.linalg.norm(acceleration, axis=1))),
    }


def compare(original, refined, first_video, second_video):
    for frame in ("frame001.png", "frame124.png"):
        if (original / frame).read_bytes() != (refined / frame).read_bytes():
            raise ValueError(f"expected identical boundary images: {frame}")
    folders = (original, refined)
    rows = [json.loads((folder / "manifest.json").read_text())[0] for folder in folders]
    if rows[0]["fps"] != rows[1]["fps"] or rows[0]["sample_indices"] != rows[1]["sample_indices"]:
        raise ValueError("sample times differ")
    tracks = align_tracks(*(static_tracks(p, r) for p, r in zip(folders, rows, strict=True)))
    errors = []
    for video in (first_video, second_video):
        for points in tracks:
            errors.append([err for _, err in projection_samples(video, points)][:-1])
    count, values = shared_errors(errors)
    return {
        "original_motion": motion_stats(rows[0]),
        "refined_motion": motion_stats(rows[1]),
        "shared_samples": count,
        "original_video_px": values[:2],
        "refined_video_px": values[2:],
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("original_guide", "refined_guide", "original_video", "refined_video"):
        parser.add_argument(name, type=Path)
    args = parser.parse_args()
    print(
        json.dumps(
            compare(
                args.original_guide, args.refined_guide, args.original_video, args.refined_video
            ),
            indent=2,
        )
    )
