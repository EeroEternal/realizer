"""Offline same-frame SFace drift diagnostics for single-performer FastH3 shots."""

import hashlib
import json
from importlib.metadata import version

import cv2
import numpy as np

from .film_identity import detector, extract, sface_encoder
from .film_lsp_baseline import Shot
from .film_lsp_eval import _local_file, _sha256
from .film_lsp_media import probe_video
from .film_sound import models


def _vectors(path, digest, clip, fps, timestamps, reader, encoder):
    path = _local_file(path, "video")
    if _sha256(path) != digest:
        raise ValueError("video differs from comparison")
    size = clip["width"], clip["height"]
    info = probe_video(path, clip["frames"], fps, size=size)
    if timestamps is not None and timestamps != info.timestamps:
        raise ValueError("frame timestamps differ from reference")

    cap = cv2.VideoCapture(str(path))
    vectors = []
    try:
        for index in range(clip["frames"]):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != size[::-1]:
                raise ValueError(f"cannot decode expected frame {index}")
            face = extract(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), reader, encoder)
            vectors.append(None if face is None else face[0])
        if cap.grab():
            raise ValueError("unexpected extra frame")
    finally:
        cap.release()
    return vectors, info.timestamps


def _summary(scores):
    if not scores:
        return {"matched": 0, "median": None, "p10": None, "worst_frame": None}
    values = list(scores.values())
    return {
        "matched": len(scores),
        "median": float(np.median(values)),
        "p10": float(np.percentile(values, 10)),
        "worst_frame": min(scores, key=scores.get),
    }


def _region(vectors, indices):
    # A detection failure in one candidate must not hide drift in another.
    missing = {mode: [i for i in indices if row[i] is None] for mode, row in vectors.items()}
    ref = vectors["reference"]
    scores = {
        mode: {i: float(np.clip(ref[i] @ row[i], -1, 1)) for i in indices
               if ref[i] is not None and row[i] is not None}
        for mode, row in vectors.items() if mode != "reference"
    }
    replay = scores["replay"]
    paired = {}
    for mode in ("local", "retake"):
        delta = {i: value - replay[i] for i, value in scores[mode].items() if i in replay}
        paired[mode] = _summary(delta)
    return {
        "frames": len(indices),
        "missing_frames": missing,
        "similarity": {mode: _summary(row) for mode, row in scores.items()},
        "delta_from_replay": paired,
    }


def summarize_identity(comparison, root):
    raw = comparison.read_bytes()
    report = json.loads(raw)
    shot = Shot.model_validate(report["shot"])
    assets = {name: _sha256(models() / name) for name in ("face.task", "sface.onnx")}
    encoder = sface_encoder()
    seeds = {}
    with detector() as reader:
        for seed in map(str, shot.seeds):
            runs = report["results"][seed]
            clip = runs["local"]
            if shot.stop > clip["frames"]:
                raise ValueError(f"{seed}: edit window outside clip")
            vectors = {}
            timestamps = None
            for mode in ("reference", "replay", "vae", "local", "retake"):
                key = f"{seed}/{mode}.mkv"
                digest = (runs[mode]["candidate_sha256"] if mode in ("local", "retake")
                          else report["sha256"][key])
                try:
                    vectors[mode], timestamps = _vectors(
                        root / key, digest, clip, shot.fps, timestamps, reader, encoder,
                    )
                except (ValueError, OSError, cv2.error) as exc:
                    raise ValueError(f"{key}: {exc}") from exc
            inside = range(shot.start, shot.stop)
            outside = [i for i in range(clip["frames"]) if i not in inside]
            seeds[seed] = {
                "inside": _region(vectors, inside),
                "outside": _region(vectors, outside),
                "drift": {mode: runs[mode]["drift"] for mode in ("local", "retake")},
            }
    return {
        "comparison_sha256": hashlib.sha256(raw).hexdigest(),
        "registration_sha256": report["registration_sha256"],
        "shot": shot.model_dump(), "encoder": "sface-2021dec", "model_sha256": assets,
        "opencv": cv2.__version__, "mediapipe": version("mediapipe"), "seeds": seeds,
    }
