"""Offline native-frame SyncNet comparisons for a continuous solo speaker."""

import hashlib
import json
import math
import subprocess

import numpy as np

from .film_lsp_baseline import Shot, _verify_media
from .film_lsp_eval import _local_file, _sha256
from .film_lsp_media import probe_video
from .film_performance import analyze
from .film_sound import models
from .film_syncnet import audio_features, control_check, crops, lip_features, load_syncnet, measure, shift_pcm


def _dialogue(path, track):
    # Preserve a delayed stream's initial silence on the zero-based video clock.
    raw = subprocess.check_output([
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-copyts", "-i", str(path.absolute()),
        "-map", f"0:a:{track}", "-ac", "1", "-af", "aresample=16000:async=1:first_pts=0",
        "-f", "s16le", "-",
    ])
    return np.frombuffer(raw, dtype="<i2")


def _audio(model, pcm):
    result = {0: audio_features(model, pcm, hop=1)}
    for ms in (-120, 120):
        result[ms] = audio_features(model, shift_pcm(pcm, ms), hop=1)
    return result


def _compare(visuals, audio, fps, start, stop):
    # Every lag and every branch must see exactly the same face windows.
    common = np.logical_and.reduce([mask for _, mask in visuals.values()])
    scores = {}
    for mode, (visual, _) in visuals.items():
        original, earlier, later = [
            measure(visual, audio[ms], common, start, stop, native_fps=fps)
            for ms in (0, -120, 120)
        ]
        original["shift_check"] = control_check(original, earlier, later)
        original["controls"] = {
            str(ms): {"status": item["status"], "candidate_ms": item.get("candidate_ms")}
            for ms, item in ((-120, earlier), (120, later))
        }
        scores[mode] = original
    review = [mode for mode, item in scores.items() if item["shift_check"] != "consistent"]
    return {
        "scores": scores, "manual_review": review,
        "delta_from_replay_ms": {
            mode: None if mode in review or "replay" in review
            else scores[mode]["candidate_ms"] - scores["replay"]["candidate_ms"]
            for mode in ("reference", "local", "retake")
        },
    }


def _seed(folder, shot, runs, digests, model, track):
    clip = runs["local"]
    frames = clip["frames"]
    if shot.stop > frames or not math.isclose(clip["fps"], shot.fps, abs_tol=1e-6):
        raise ValueError("edit window or fps differs from clip")
    reference = _local_file(folder / "reference.mkv", "reference")
    replay = _local_file(folder / "replay.mkv", "replay")
    media = _verify_media(folder, runs, digests[f"{folder.name}/reference.mkv"])
    if _sha256(replay) != digests[f"{folder.name}/replay.mkv"]:
        raise ValueError("replay differs from comparison")
    size = clip["width"], clip["height"]
    if (probe_video(replay, frames, shot.fps, size=size).timestamps
            != probe_video(reference, frames, shot.fps, size=size).timestamps):
        raise ValueError("replay timestamps differ from reference")
    if track >= media["audio_tracks"]:
        return {"status": "missing_track"}
    pcm = _dialogue(reference, track)
    if frames < 5 or len(pcm) < 4000:
        return {"status": "too_short"}
    if not pcm.any():
        return {"status": "silent"}
    audio = _audio(model, pcm)
    visuals = {}
    for mode in ("reference", "replay", "local", "retake"):
        path = folder / f"{mode}.mkv"
        report = analyze(path, models() / "face.task", face_boxes=True, expected_frames=frames)
        if report["frames"] != frames:
            raise ValueError(f"{mode}: incomplete face analysis")
        faces, valid = crops(path, report, native=True)
        visuals[mode] = lip_features(model, faces), valid
    return {
        "status": "measured",
        "missing_window_starts": {
            mode: np.flatnonzero(~valid).tolist() for mode, (_, valid) in visuals.items()
        },
        "full": _compare(visuals, audio, shot.fps, 0, frames / shot.fps),
        "inside": _compare(visuals, audio, shot.fps, shot.start / shot.fps, shot.stop / shot.fps),
    }


def summarize_syncnet(comparison, root, track):
    raw = comparison.read_bytes()
    report = json.loads(raw)
    shot = Shot.model_validate(report["shot"])
    if not 23.97 <= shot.fps <= 25 or track < 0:
        raise ValueError("expected 23.97–25 fps and a nonnegative audio track")
    assets = {name: _sha256(models() / name) for name in ("face.task", "syncnet_v2.model")}
    model = load_syncnet(models() / "syncnet_v2.model")
    seeds = {}
    for seed in map(str, shot.seeds):
        runs = report["results"][seed]
        try:
            item = _seed(root / seed, shot, runs, report["sha256"], model, track)
        except (ValueError, OSError, RuntimeError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"{seed}: {exc}") from exc
        item["drift"] = {mode: runs[mode]["drift"] for mode in ("local", "retake")}
        seeds[seed] = item
    return {
        "comparison_sha256": hashlib.sha256(raw).hexdigest(),
        "registration_sha256": report["registration_sha256"],
        "shot": shot.model_dump(), "model_sha256": assets, "audio_track": track,
        "audio_hop_ms": 10, "lag_step_ms": 40, "seeds": seeds,
    }
