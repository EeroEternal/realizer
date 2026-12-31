"""Offline paired SyncNet diagnostics for single-speaker FastH3 comparisons."""

import hashlib
import json
import math
import subprocess
from importlib.metadata import version

import cv2
import numpy as np

from . import film_syncnet as sync
from .film_acting_qa import load_syncnet
from .film_lsp_baseline import Shot, _verify_media
from .film_lsp_eval import _sha256
from .film_sound import models

MODES = ("reference", "local", "retake")
RADIUS = 12


def _check_audio_clock(path):
    # Raw PCM decoding discards timestamps. Reject gaps and offsets before scoring.
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-select_streams", "a:0", "-show_frames",
        "-show_entries", "stream=sample_rate:frame=best_effort_timestamp_time,nb_samples",
        "-of", "json", str(path.absolute()),
    ]))
    try:
        rate = int(data["streams"][0]["sample_rate"])
        samples = 0
        for frame in data["frames"]:
            if rate <= 0 or not math.isclose(
                float(frame["best_effort_timestamp_time"]), samples / rate, abs_tol=0.001001
            ):
                raise ValueError("expected zero-based continuous audio")
            samples += frame["nb_samples"]
    except (KeyError, IndexError) as exc:
        raise ValueError(f"missing audio clock metadata in {path}") from exc


def _region(visual, audio, valid, start, end):
    results = {}
    stable = {}
    for mode, features in visual.items():
        scores = {
            key: sync.measure(features, track, valid, start, end, radius=RADIUS)
            for key, track in audio.items()
        }
        check = sync.control_check(scores["0"], scores["-120"], scores["120"])
        results[mode] = {"shift_check": check, "scores": scores}
        if check == "consistent":
            stable[mode] = scores["0"]["candidate_ms"]
    return {
        "start_s": start, "end_s": end, "runs": results,
        "delta_from_reference_ms": {
            mode: stable[mode] - stable["reference"]
            if mode in stable and "reference" in stable else None
            for mode in ("local", "retake")
        },
        "manual_review": [mode for mode in MODES if mode not in stable],
    }


def _diagnose(folder, shot, clip, model):
    frames = clip["frames"]
    if shot.stop > frames or not math.isclose(clip["fps"], shot.fps, abs_tol=1e-6):
        raise ValueError("edit window or fps differs from clip")
    reference = folder / "reference.mkv"
    _check_audio_clock(reference)
    try:
        pcm = sync.decode_audio(reference)
    except sync.MissingDialogue:
        return {"status": "missing_or_short_audio"}
    if not pcm.any():
        return {"status": "silent"}
    if frames / shot.fps < 1.6:
        return {"status": "short_clip"}

    visual, masks = {}, {}
    for mode in MODES:
        path = folder / f"{mode}.mkv"
        report = sync.analyze(path, models() / "face.task", face_boxes=True, expected_frames=frames)
        if report["frames"] != frames or not math.isclose(report["fps"], shot.fps, abs_tol=1e-6):
            raise ValueError(f"{mode}: face analysis clock differs from clip")
        crops, masks[mode] = sync.crops(path, report)
        visual[mode] = sync.visual_features(model, crops)
    valid = np.logical_and.reduce(list(masks.values()))
    audio = {"0": sync.audio_features(model, pcm), **dict(sync.shifted_audio(model, pcm))}
    return {
        "status": "measured",
        "visible_windows": {mode: int(mask.sum()) for mode, mask in masks.items()},
        "shared_windows": int(valid.sum()),
        "full": _region(visual, audio, valid, 0, frames / shot.fps),
        "inside": _region(visual, audio, valid, shot.start / shot.fps, shot.stop / shot.fps),
    }


def summarize_syncnet(comparison, root):
    raw = comparison.read_bytes()
    report = json.loads(raw)
    shot = Shot.model_validate(report["shot"])
    assets = {name: _sha256(models() / name) for name in ("face.task", "syncnet_v2.model")}
    model = load_syncnet()
    seeds = {}
    for seed in map(str, shot.seeds):
        runs = report["results"][seed]
        folder = (root / seed).absolute()
        try:
            media = _verify_media(folder, runs, report["sha256"][f"{seed}/reference.mkv"])
            if media["audio_tracks"] != 1:
                raise ValueError("expected exactly one dialogue track")
            timing = _diagnose(folder, shot, runs["local"], model)
        except (ValueError, OSError, RuntimeError, cv2.error, subprocess.CalledProcessError) as exc:
            raise ValueError(f"{seed}: {exc}") from exc
        seeds[seed] = {
            "media": media, "timing": timing,
            "drift": {mode: runs[mode]["drift"] for mode in ("local", "retake")},
        }
    return {
        "comparison_sha256": hashlib.sha256(raw).hexdigest(),
        "registration_sha256": report["registration_sha256"],
        "shot": shot.model_dump(), "model_sha256": assets, "opencv": cv2.__version__,
        "versions": {name: version(name) for name in ("torch", "mediapipe", "python_speech_features")},
        "seeds": seeds,
    }
