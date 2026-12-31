"""Offline four-way evaluation of FastH3 single-performer attention guidance."""

import argparse
import json
from importlib.metadata import version
from pathlib import Path

import cv2
import numpy as np
from pydantic import Field, model_validator

from .film_identity import detector, extract_landmarks, sface_encoder
from .film_lsp_baseline import StrictModel
from .film_lsp_candidate import verify_candidate_media
from .film_lsp_eval import _local_file, _sha256
from .film_lsp_media import probe_video
from .film_lsp_spans import Screening, Span, affected_frames
from .film_performance import signals
from .film_sound import models

ARMS = ("off", "identity", "mouth", "both")
CHANNELS = ("blink", "jaw", "brow", "smile")
ARTIFACTS = ("unnatural_expression", "frozen_face", "lip_mismatch", "abnormal_blink")


class Review(Screening):
    unnatural_expression: list[Span] | None
    frozen_face: list[Span] | None
    lip_mismatch: list[Span] | None
    abnormal_blink: list[Span] | None


class Run(StrictModel):
    seed: int = Field(ge=0)
    checkpoint_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    regions_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reference_frame: int = Field(ge=0)
    off: Review | None = None
    identity: Review | None = None
    mouth: Review | None = None
    both: Review | None = None


class Plan(StrictModel):
    model_revision: str = Field(pattern=r"\S")
    generation_input: str = Field(pattern=r"\S")
    prompt: str = Field(pattern=r"\S")
    scheduler: str = Field(pattern=r"\S")
    precision: str = Field(pattern=r"\S")
    steps: int = Field(gt=0)
    layer: int = Field(ge=0)
    identity: float = Field(gt=0, le=1)
    mouth: float = Field(gt=0, le=1)
    frames: int = Field(ge=5)
    width: int = Field(gt=0, multiple_of=32)
    height: int = Field(gt=0, multiple_of=32)
    fps: float = Field(gt=0)
    start: int = Field(ge=0)
    stop: int
    runs: list[Run] = Field(min_length=1)

    @model_validator(mode="after")
    def validate_runs(self):
        if (self.frames - 5) % 17 or not self.start < self.stop <= self.frames:
            raise ValueError("invalid FastH3 frame count or edit window")
        if len({run.seed for run in self.runs}) != len(self.runs):
            raise ValueError("duplicate seed")
        if any(run.reference_frame >= self.frames for run in self.runs):
            raise ValueError("reference outside clip")
        return self


def _samples(path, plan, reader, encoder):
    import mediapipe as mp

    cap = cv2.VideoCapture(str(path))
    rows = []
    try:
        for i in range(plan.frames):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (plan.height, plan.width):
                raise ValueError(f"{path}: cannot decode frame {i}")
            rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
            result = reader.detect(mp.Image(image_format=mp.ImageFormat.SRGB, data=rgb))
            row = None
            if len(result.face_landmarks) == len(result.face_blendshapes) == 1:
                points = np.float32([(p.x * plan.width, p.y * plan.height)
                                     for p in result.face_landmarks[0]])
                face = extract_landmarks(rgb, points, encoder)
                if face is not None:
                    row = dict(signals(result.face_blendshapes[0]), vector=face[0])
            rows.append(row)
        if cap.grab():
            raise ValueError(f"{path}: unexpected extra frame")
    finally:
        cap.release()
    return rows


def _blinks(rows, indices):
    # Require open -> closed -> open without crossing a detection gap.
    events = []
    opened = False
    start = previous = None
    for i in indices:
        if previous != i - 1:
            opened, start = False, None
        previous = i
        value = rows[i]["blink"]
        if value <= 0.3:
            if start is not None:
                events.append([start, i])
            opened, start = True, None
        elif opened and value >= 0.6 and start is None:
            start = i
    return events


def _paired(samples, start, stop, reference_frame):
    anchor = samples["off"][reference_frame]
    window = range(start, stop)
    missing = {arm: [i for i in window if rows[i] is None] for arm, rows in samples.items()}
    common = [i for i in window if all(rows[i] is not None for rows in samples.values())]
    edges = [i for i, j in zip(common, common[1:]) if j == i + 1]
    can_blink = any(k == i + 2 for i, k in zip(common, common[2:]))
    complete = anchor is not None and len(common) == len(window) and can_blink
    metrics = {}
    for arm, rows in samples.items():
        scores = {} if anchor is None else {
            i: float(np.clip(rows[i]["vector"] @ anchor["vector"], -1, 1)) for i in common
        }
        metrics[arm] = {
            "identity_median": float(np.median(list(scores.values()))) if scores else None,
            "worst_frame": min(scores, key=scores.get) if scores else None,
            "blink_spans": _blinks(rows, common) if can_blink else None,
            "mean_absolute_step": {
                key: float(np.mean([abs(rows[i + 1][key] - rows[i][key]) for i in edges]))
                if edges else None for key in CHANNELS
            },
        }
    return {
        "status": "measured" if complete else "inconclusive",
        "reference_detected": anchor is not None,
        "missing_frames": missing, "common_frames": common, "adjacent_pairs": len(edges),
        "metrics": metrics,
    }


def compare(plan_path):
    plan = Plan.model_validate_json(plan_path.read_bytes())
    size = plan.width, plan.height
    assets = {name: _sha256(models() / name) for name in ("face.task", "sface.onnx")}
    encoder = sface_encoder()
    seen = set()
    runs = []
    with detector(blendshapes=True) as reader:
        for run in plan.runs:
            folder = plan_path.parent / str(run.seed)
            reference = _local_file(folder / "off.mkv", "off")
            info = probe_video(reference, plan.frames, plan.fps, size=size)
            clips, samples = {}, {}
            for arm in ARMS:
                path = _local_file(folder / f"{arm}.mkv", arm)
                stat = path.stat()
                key = stat.st_dev, stat.st_ino
                if key in seen:
                    raise ValueError(f"reused video file: {path}")
                seen.add(key)
                digest = _sha256(path)
                if arm != "off":
                    verify_candidate_media(reference, path, info, size=size)
                counts = affected_frames(getattr(run, arm), digest, plan.frames, ARTIFACTS)
                clips[arm] = {"sha256": digest, "affected_frames": counts}
                samples[arm] = _samples(path, plan, reader, encoder)
            for arm in ARMS:
                if _sha256(folder / f"{arm}.mkv") != clips[arm]["sha256"]:
                    raise ValueError(f"{arm} changed during evaluation")
            runs.append({
                "seed": run.seed, "clips": clips, "audio_tracks": info.tracks,
                **_paired(samples, plan.start, plan.stop, run.reference_frame),
            })
    return {
        "plan": plan.model_dump(), "runs": runs, "model_sha256": assets,
        "opencv": cv2.__version__, "mediapipe": version("mediapipe"),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    print(json.dumps(compare(args.plan), ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
