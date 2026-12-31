"""Offline paired evaluation of FastH3 Blender guidance and feature transport."""

import argparse
import json
from pathlib import Path

import numpy as np
from pydantic import Field

from .film_camera_eval import projection_samples
from .film_lsp_baseline import StrictModel
from .film_lsp_eval import _local_file, _sha256
from .film_lsp_media import probe_video

SIZE = (320, 192)
ARMS = ("unguided", "geometry", "transport")
ARTIFACTS = ("bent_lines", "occlusion_ghosts", "repeated_texture")


class Span(StrictModel):
    start: int = Field(ge=0)
    stop: int = Field(gt=0)
    evidence: str = Field(pattern=r"\S")


class Review(StrictModel):
    reviewer: str = Field(pattern=r"\S")
    playback_rate: float = Field(ge=1, le=1)
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    bent_lines: list[Span] | None
    occlusion_ghosts: list[Span] | None
    repeated_texture: list[Span] | None


class Clip(StrictModel):
    video: str = Field(pattern=r"\S")
    review: Review | None = None


class Run(StrictModel):
    seed: int = Field(ge=0)
    unguided: Clip
    geometry: Clip
    transport: Clip


class Plan(StrictModel):
    manifest: str = Field(pattern=r"\S")
    row: int = Field(default=-1, ge=-1)
    model_revision: str = Field(pattern=r"\S")
    generation_input: str = Field(pattern=r"\S")
    prompt: str = Field(pattern=r"\S")
    scheduler: str = Field(pattern=r"\S")
    precision: str = Field(pattern=r"\S")
    steps: int = Field(gt=0)
    runs: list[Run] = Field(min_length=1)


def _review(review, digest, frames):
    if review is None:
        return None
    if review.sha256 != digest:
        raise ValueError("review does not match video SHA-256")
    counts = {}
    for key in ARTIFACTS:
        spans = getattr(review, key)
        if spans is None:
            counts[key] = None
            continue
        affected = set()
        for span in spans:
            if not span.start < span.stop <= frames:
                raise ValueError(f"invalid {key} frame range")
            affected.update(range(span.start, span.stop))
        counts[key] = len(affected)
    return counts


def _paired(streams):
    samples = []
    for group in zip(*streams, strict=True):
        rows, errors = zip(*group)
        common = np.isfinite(errors).all(axis=0)
        matched = int(common.sum())
        supported = matched >= max(12, len(common) * 0.1)
        samples.append({
            "frame": rows[0]["frame"],
            "visible": len(common),
            "matched": {k: r["matched"] for k, r in zip(ARMS, rows, strict=True)},
            "common": matched,
            "common_median_px": {
                k: float(np.median(e[common])) if supported else None
                for k, e in zip(ARMS, errors, strict=True)
            },
        })
    means = {}
    for arm in ARMS:
        values = [s["common_median_px"][arm] for s in samples]
        means[arm] = None if None in values else float(np.mean(values))
    measured = means["transport"] is not None
    return {
        "status": "measured" if measured else "inconclusive",
        "samples": samples,
        "mean_median_px": means,
        "transport_minus_px": {
            k: means["transport"] - means[k] if measured else None for k in ARMS[:-1]
        },
    }


def compare(plan_path):
    plan = Plan.model_validate_json(plan_path.read_bytes())
    if len({run.seed for run in plan.runs}) != len(plan.runs):
        raise ValueError("duplicate seed")
    manifest = _local_file(plan_path.parent / plan.manifest, "manifest")
    rows = json.loads(manifest.read_text())
    if not isinstance(rows, list) or not rows or plan.row >= len(rows):
        raise ValueError("invalid Blender manifest row")
    row = rows[plan.row]
    frames = len(row["camera"]["poses"])
    tracks = row["trajectory_tracks"]
    if (frames not in (22, 124) or not isinstance(tracks, list)
            or len(tracks) != (frames - 5) // 17 * 5 + 1):
        raise ValueError("expected matching Blender trajectory and pose counts")

    results = []
    seen = set()
    for run in plan.runs:
        clips = {}
        streams = []
        for arm in ARMS:
            clip = getattr(run, arm)
            path = _local_file(plan_path.parent / clip.video, arm)
            stat = path.stat()
            identity = (stat.st_dev, stat.st_ino)
            if identity in seen:
                raise ValueError("reused video file")
            seen.add(identity)
            digest = _sha256(path)
            clips[arm] = {
                "sha256": digest,
                "affected_frames": _review(clip.review, digest, frames),
            }
            probe_video(path, frames, 24, size=SIZE)
            streams.append(projection_samples(
                path, tracks, temporal=True, frames=frames, size=SIZE
            ))
        results.append({"seed": run.seed, "clips": clips, **_paired(streams)})
    return {
        "plan": plan.model_dump(),
        "manifest_sha256": _sha256(manifest),
        "frames": frames,
        "fps": 24,
        "runs": results,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.plan), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
