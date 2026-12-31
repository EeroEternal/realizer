"""Optional offline SyncNet diagnostic for a single, continuous talking head."""

import argparse
import json
import subprocess
from pathlib import Path

import numpy as np

from .film_performance import analyze
from .media import ffmpeg_path


class MissingDialogue(ValueError):
    """No usable audio stream for SyncNet."""


def measure(visual, audio, valid, start=0, end=np.inf, radius=8, *, native_fps=None):
    """Use identical visual windows at every lag. Positive means audio is late."""
    indices = np.arange(len(visual))
    centers = (indices + 2.5) / (native_fps or 25)
    # Native five-frame windows use dense 10 ms MFCC hops. Match by
    # window center independently at each frame to avoid cumulative drift.
    step = 1 if native_fps is None else 4
    offsets = indices if native_fps is None else np.rint((centers - 0.1) * 100).astype(int)
    selected = indices[
        (centers >= start)
        & (centers < end)
        & (offsets >= radius * step)
        & (offsets + radius * step < len(audio))
    ]
    use = selected[valid[selected]]
    result = {"windows": len(use), "eligible": len(selected)}
    if len(use) < 10 or len(use) < 0.8 * len(selected):
        return dict(result, status="insufficient")
    lags = np.arange(-radius, radius + 1)
    distances = np.array(
        [np.linalg.norm(visual[use] - audio[offsets[use] + k * step], axis=1).mean() for k in lags]
    )
    if not np.isfinite(distances).all():
        raise ValueError("nonfinite SyncNet distance")
    best = distances.argmin()
    margin = np.median(distances) - distances[best]
    separation = distances[np.abs(lags - lags[best]) >= 3].min() - distances[best]
    # Diagnostic heuristics only. No automatic alignment or acceptance.
    if np.std(visual[use], axis=0).max() < 1e-5 or margin < 0.5 or separation < 0.2:
        status = "ambiguous"
    elif abs(lags[best]) == radius:
        status = "boundary"
    else:
        status = "candidate"
    return dict(
        result,
        status=status,
        candidate_ms=int(lags[best]) * 40 if status == "candidate" else None,
        median_margin=float(margin),
        separation=float(separation),
        distances={str(40 * k): round(float(d), 4) for k, d in zip(lags, distances)},
    )


def crops(video, report, *, native=False):
    import cv2

    boxes = np.array([s.get("face_box", [np.nan] * 4) for s in report["samples"]])
    capture = cv2.VideoCapture(str(video))
    frames, valid = [], []
    try:
        for index, box in enumerate(boxes):
            ok, frame = capture.read()
            if not ok:
                raise ValueError("incomplete second decode")
            present = np.isfinite(box).all()
            valid.append(present)
            if not present:
                frames.append(np.zeros((224, 224, 3), np.uint8))
                continue
            h, w = frame.shape[:2]
            x, y, r, b = np.nanmedian(boxes[max(0, index - 6) : index + 7], axis=0) * [
                w,
                h,
                w,
                h,
            ]
            size = 1.4 * max(r - x, b - y)
            if size <= 0:
                raise ValueError("invalid face box")
            cx, cy = (x + r) / 2, (y + b) / 2 + size / 7
            transform = np.array(
                [[size / 224, 0, cx - size / 2], [0, size / 224, cy - size / 2]]
            )
            frames.append(
                cv2.warpAffine(
                    frame,
                    transform,
                    (224, 224),
                    flags=cv2.INTER_LINEAR | cv2.WARP_INVERSE_MAP,
                    borderValue=(110,) * 3,
                )
            )
    finally:
        capture.release()
    fps = report["fps"]
    if native:
        ids = np.arange(len(frames))
    else:
        ids = ((np.arange(int(len(frames) * 25 / fps)) + 0.5) * fps / 25).astype(int)
    if len(ids) < 5:
        raise ValueError("clip too short")
    mask = np.lib.stride_tricks.sliding_window_view(np.array(valid)[ids], 5).all(axis=1)
    return np.array(frames)[ids], mask


def _encode(fn, data):
    import torch

    with torch.inference_mode():
        return torch.cat([fn(x.contiguous().float()) for x in data.split(8)]).numpy()


def audio_features(model, pcm, *, hop=4):
    import torch
    from python_speech_features import mfcc

    spec = (
        torch.from_numpy(mfcc(pcm, 16000).T)
        .unfold(1, 20, hop)
        .permute(1, 0, 2)
        .unsqueeze(1)
    )
    return _encode(model.forward_aud, spec)


def lip_features(model, frames):
    import torch

    lips = torch.from_numpy(frames).unfold(0, 5, 1).permute(0, 3, 4, 1, 2)
    return _encode(model.forward_lip, lips)


def features(model, frames, pcm):
    aud = audio_features(model, pcm)
    return None if frames is None else lip_features(model, frames), aud


def shift_pcm(pcm, ms):
    """Shift 16 kHz mono samples, padding exposed edges with silence."""
    shift = ms * 16
    shifted = np.roll(pcm, shift)
    if shift > 0:
        shifted[:shift] = 0
    elif shift < 0:
        shifted[shift:] = 0
    return shifted


def control_check(original, earlier, later):
    """Check shift recovery within one feature hop, without claiming absolute sync."""
    if any(r["status"] != "candidate" for r in (original, earlier, later)):
        return "inconclusive"
    lag = original["candidate_ms"]
    if (
        abs(earlier["candidate_ms"] - lag + 120) > 40
        or abs(later["candidate_ms"] - lag - 120) > 40
    ):
        return "unstable"
    return "consistent"


def score(video, report, model, phones=(), controls=False, *, radius=8):
    frames, valid = crops(video, report)
    raw = subprocess.run(
        [
            ffmpeg_path(),
            "-v",
            "error",
            "-nostdin",
            "-i",
            str(video),
            "-ac",
            "1",
            "-ar",
            "16000",
            "-f",
            "s16le",
            "-",
        ],
        check=False,
        capture_output=True,
    )
    if raw.returncode or len(raw.stdout) < 8000:
        raise MissingDialogue("missing or short audio")
    pcm = np.frombuffer(raw.stdout, dtype="<i2")
    if not pcm.any():
        return {"status": "silent"}
    visual, aud = features(model, frames, pcm)
    spans = []
    for p in phones:
        if not spans or p["start"] - spans[-1][1] >= 0.55:
            spans.append([p["start"], p["end"]])
        else:
            spans[-1][1] = p["end"]

    def evaluate(audio):
        return {
            "full": measure(visual, audio, valid, radius=radius),
            "phrases": [
                dict(start=a, end=b, **measure(visual, audio, valid, a, b, radius=radius))
                for a, b in spans
            ],
        }

    result = evaluate(aud)
    if controls:
        result["controls"] = {}
        for ms in (-120, 120):
            shifted = shift_pcm(pcm, ms)
            result["controls"][str(ms)] = evaluate(features(model, None, shifted)[1])
        earlier, later = result["controls"]["-120"], result["controls"]["120"]
        result["full"]["shift_check"] = control_check(
            result["full"], earlier["full"], later["full"]
        )
        for item, left, right in zip(
            result["phrases"], earlier["phrases"], later["phrases"], strict=True
        ):
            item["shift_check"] = control_check(item, left, right)
    return result


def load_syncnet(weights):
    import torch
    from SyncNetModel import S

    model = S().eval()
    model.load_state_dict(torch.load(weights, map_location="cpu", weights_only=True))
    return model


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--model", type=Path, required=True)
    parser.add_argument("--alignment", type=Path)
    parser.add_argument("--controls", action="store_true")
    args = parser.parse_args()
    phones = (
        json.loads(args.alignment.read_text())["aligned"]["phones"]
        if args.alignment
        else []
    )
    model = load_syncnet(args.weights)
    report = analyze(args.video, args.model, face_boxes=True)
    print(
        json.dumps(
            score(args.video, report, model, phones, args.controls),
            indent=2,
            allow_nan=False,
        )
    )


if __name__ == "__main__":
    main()
