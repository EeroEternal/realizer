"""Offline single-shot facial motion and dialogue timing diagnostics."""

from __future__ import annotations

import argparse
import itertools
import json
import subprocess
from pathlib import Path

import numpy as np

from .media import MediaError, ffmpeg_path


def speech_only(audio, model):
    """Gate 16 kHz mono audio without moving the samples on the timeline."""
    import sherpa_onnx as so

    if not model.is_file():
        raise FileNotFoundError(model)
    config = so.VadModelConfig()
    config.silero_vad.model = str(model)
    config.silero_vad.min_silence_duration = 0.15
    config.silero_vad.min_speech_duration = 0.2
    vad = so.VoiceActivityDetector(config, buffer_size_in_seconds=30)
    filtered = np.zeros_like(audio)
    size = config.silero_vad.window_size
    for offset in range(0, len(audio), size):
        window = audio[offset:offset + size]
        vad.accept_waveform(np.pad(window, (0, size - len(window))))
        if offset + size >= len(audio):
            vad.flush()
        while not vad.empty():
            block = vad.front
            start = max(0, block.start)
            stop = min(len(audio), block.start + len(block.samples))
            filtered[start:stop] = audio[start:stop]
            vad.pop()
    return filtered


def lip_timing(mouth: np.ndarray, audio: np.ndarray, fps: float) -> dict:
    """Positive lag means the sound follows the mouth. Audio is 16 kHz mono."""
    edges = np.rint(np.arange(len(mouth) + 1) * 16000 / fps).astype(int)
    audio = np.pad(audio[: edges[-1]], (0, max(0, edges[-1] - len(audio))))
    power = np.cumsum(np.r_[0.0, audio.astype(float) ** 2])
    rms = np.sqrt(np.diff(power[edges]) / np.diff(edges))
    if not len(rms) or rms.max() < 0.002:
        return {"status": "inconclusive", "reason": "silent dialogue"}
    energy = np.log1p(20 * rms / rms.max())
    active = np.flatnonzero(rms > 0.08 * rms.max())
    radius = round(fps * 0.5)
    if len(active) < fps * 0.5 or active[-1] - active[0] < fps:
        return {"status": "inconclusive", "reason": "too little dialogue"}
    start = max(0, active[0] - radius)
    stop = min(len(mouth), active[-1] + radius + 1)
    valid = np.isfinite(mouth[start:stop])
    if valid.mean() < 0.8 or mouth[start:stop][valid].std() < 0.008:
        return {"status": "inconclusive", "reason": "insufficient visible mouth motion"}
    scores = {}
    for lag in range(-radius, radius + 1):
        i = np.arange(max(start, -lag), min(stop, len(mouth) - lag))
        i = i[np.isfinite(mouth[i])]
        if len(i) < max(fps, 0.65 * (stop - start)):
            continue
        x, y = mouth[i], energy[i + lag]
        if x.std() > 0.005 and y.std() > 0.15:
            scores[lag] = float(np.corrcoef(x, y)[0, 1])
    if not scores:
        return {"status": "inconclusive", "reason": "insufficient variation"}
    best = max(scores, key=scores.get)
    alternative = max((s for k, s in scores.items() if abs(k - best) >= fps * 0.15), default=-1)
    result = {"correlation": round(scores[best], 3)}
    if scores[best] < 0.45 or scores[best] - alternative < 0.08 or abs(best) == radius:
        return {**result, "status": "inconclusive", "reason": "weak or ambiguous correlation"}
    return {
        **result,
        "status": "check_offset" if abs(best / fps) > 0.1 else "near_zero",
        "audio_lag_ms": round(1000 * best / fps),
    }


def signals(shapes) -> dict:
    values = {s.category_name: s.score for s in shapes}

    def both(key):
        return (values[key + "Left"] + values[key + "Right"]) / 2

    blink = both("eyeBlink")
    gaze = (
        values["eyeLookOutLeft"]
        + values["eyeLookInRight"]
        - values["eyeLookInLeft"]
        - values["eyeLookOutRight"]
    ) / 2
    return {
        "blink": blink,
        "smile": both("mouthSmile"),
        "brow": values["browInnerUp"],
        "gaze_x": gaze if blink < 0.45 else None,
        "jaw": values["jawOpen"],
    }


def summarize(samples: list[dict], fps: float) -> dict:
    summary = {}
    for key in ("blink", "smile", "gaze_x", "brow", "jaw"):
        points = [(i, s[key]) for i, s in enumerate(samples) if s.get(key) is not None]
        if not points:
            continue
        peak, high = max(points, key=lambda p: p[1])
        low = min(v for _, v in points)
        span = max(1, round(fps * 0.2))
        changes = [
            (i, samples[i + span][key] - value)
            for i, value in points
            if i + span < len(samples)
            and all(s.get(key) is not None for s in samples[i + 1 : i + span + 1])
        ]
        summary[key] = {"min": low, "max": high, "peak_s": round(peak / fps, 3)}
        if changes:
            i, delta = max(changes, key=lambda p: abs(p[1]))
            summary[key]["largest_change"] = {
                "start_s": round(i / fps, 3),
                "end_s": round((i + span) / fps, 3),
                "delta": round(delta, 4),
            }
    return summary


def mean_gaze_x(samples: list[dict]) -> float | None:
    """Median horizontal gaze vector across valid single-face frames (+ = screen right, - = screen left)."""
    values = [float(s["gaze_x"]) for s in samples if s.get("gaze_x") is not None]
    if not values:
        return None
    return round(float(np.median(values)), 4)


def eyeline_match_check(
    prev_gaze_x: float | None,
    curr_gaze_x: float | None,
    *,
    prev_expected: str | None = None,
    curr_expected: str | None = None,
    threshold: float = 0.08,
) -> dict:
    """Verify single-shot gaze target and reciprocal shot-reverse-shot eyeline match."""
    notes: list[str] = []
    status = "match"

    if curr_expected in ("left", "right", "camera"):
        if curr_gaze_x is None:
            return {
                "status": "inconclusive",
                "correction": None,
                "prev_gaze_x": prev_gaze_x,
                "curr_gaze_x": curr_gaze_x,
                "notes": ["no visible face gaze detected in current shot"],
            }
        if curr_expected == "left" and curr_gaze_x > -threshold:
            status = "mismatch"
            notes.append(f"expected gaze left (<= -{threshold}), got gaze_x={curr_gaze_x:+.3f}")
        elif curr_expected == "right" and curr_gaze_x < threshold:
            status = "mismatch"
            notes.append(f"expected gaze right (>= +{threshold}), got gaze_x={curr_gaze_x:+.3f}")
        elif curr_expected == "camera" and abs(curr_gaze_x) > threshold * 2:
            status = "mismatch"
            notes.append(f"expected gaze camera (|gaze_x| <= {threshold * 2}), got {curr_gaze_x:+.3f}")

    # Reciprocal shot-reverse-shot check (left <-> right across adjacent cuts)
    if (
        {prev_expected, curr_expected} == {"left", "right"}
        and prev_gaze_x is not None
        and curr_gaze_x is not None
    ):
        if prev_gaze_x * curr_gaze_x >= 0:
            status = "mismatch"
            notes.append(
                f"reciprocal eyeline broken across cut: prev={prev_gaze_x:+.3f}, curr={curr_gaze_x:+.3f}"
            )
    elif curr_expected is None and prev_expected is None:
        status = "inconclusive"

    return {
        "status": status,
        "correction": "eyeline" if status == "mismatch" else None,
        "prev_gaze_x": prev_gaze_x,
        "curr_gaze_x": curr_gaze_x,
        "notes": notes,
    }


def phrase_timing(samples, audio, fps, phones, width, height):
    """Report both timing signals per phrase without changing the full-clip verdict."""
    from .film_visemes import lip_geometry

    boundaries = [0]
    for i, current in enumerate(phones):
        if i and current["start"] - phones[i-1]["end"] >= 0.55:
            cut = round(fps * (current["start"] + phones[i-1]["end"]) / 2)
            if boundaries[-1] < cut < len(samples):
                boundaries.append(cut)
    boundaries.append(len(samples))
    jaw = np.array([s.get("jaw", np.nan) for s in samples], dtype=float)
    gaps = np.full(len(samples), np.nan)
    for i, sample in enumerate(samples):
        geo = lip_geometry(sample.get("lips"), width, height, for_patch=False)
        if geo is not None:
            gaps[i] = geo[2]
    phrases = []
    for start, end in itertools.pairwise(boundaries):
        segment = audio[round(start * 16000 / fps):round(end * 16000 / fps)]
        phrases.append({
            "start_frame": start,
            "end_exclusive": end,
            "jaw": lip_timing(jaw[start:end], segment, fps),
            "lip_gap": lip_timing(gaps[start:end], segment, fps),
        })
    return phrases


def restore_face_coordinates(face, roi, width, height):
    """Map crop landmarks to the original normalized frame, including relative depth."""
    x, y, w, h = roi
    for point in face:
        point.x = (x + point.x * w) / width
        point.y = (y + point.y * h) / height
        point.z *= w / width


def analyze(
    video: Path, model: Path, dialogue: Path | None = None, *, lips=False,
    face_boxes=False, face_roi=None, vad_model: Path | None = None, phones=None,
    expected_frames: int | None = None,
) -> dict:
    import cv2
    import mediapipe as mp

    capture = cv2.VideoCapture(str(video))
    dimensions = (capture.get(cv2.CAP_PROP_FRAME_WIDTH), capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
    vision = mp.tasks.vision
    samples = []
    try:
        fps = capture.get(cv2.CAP_PROP_FPS)
        if not capture.isOpened() or not 5 <= fps <= 120:
            raise MediaError("expected a fixed-rate video at 5 to 120 fps")
        options = vision.FaceLandmarkerOptions(
            base_options=mp.tasks.BaseOptions(model_asset_path=str(model.resolve())),
            running_mode=vision.RunningMode.VIDEO,
            num_faces=2,
            output_face_blendshapes=True,
        )
        with vision.FaceLandmarker.create_from_options(options) as landmarker:
            while True:
                ok, frame = capture.read()
                if not ok:
                    break
                if face_roi is not None:
                    x, y, w, h = face_roi
                    height, width = frame.shape[:2]
                    if min(x, y) < 0 or min(w, h) <= 0 or x + w > width or y + h > height:
                        raise ValueError("face ROI outside source frame")
                    frame = frame[y:y + h, x:x + w]
                scale = min(1, 768 / max(frame.shape[:2]))
                frame = cv2.resize(frame, None, fx=scale, fy=scale, interpolation=cv2.INTER_AREA)
                image = mp.Image(
                    image_format=mp.ImageFormat.SRGB, data=cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                )
                result = landmarker.detect_for_video(
                    image, round(1000 * len(samples) / fps)
                )
                shapes = result.face_blendshapes
                sample = signals(shapes[0]) if len(shapes) == 1 else {}
                samples.append({k: round(v, 4) if v is not None else None for k, v in sample.items()})
                if (lips or face_boxes) and len(result.face_landmarks) == 1:
                    face = result.face_landmarks[0]
                    if face_roi is not None:
                        restore_face_coordinates(face, face_roi, width, height)
                    if lips:
                        samples[-1]["lips"] = [(face[i].x, face[i].y, face[i].z) for i in (61,291,13,14)]
                    if face_boxes:
                        samples[-1]["face_box"] = [
                            min(p.x for p in face), min(p.y for p in face),
                            max(p.x for p in face), max(p.y for p in face),
                        ]
        # OpenCV may estimate MKV frame counts from the longer audio track.
        if expected_frames is None:
            expected_frames = int(capture.get(cv2.CAP_PROP_FRAME_COUNT))
        if not samples or len(samples) != expected_frames:
            raise MediaError("incomplete video decode")
    finally:
        capture.release()
    diagnostics = {}
    sync = {"status": "no_dialogue"}
    if dialogue:
        decoded = subprocess.run(
            [
                ffmpeg_path(),
                "-v",
                "error",
                "-nostdin",
                "-i",
                str(dialogue),
                "-t",
                str(len(samples) / fps),
                "-ac",
                "1",
                "-ar",
                "16000",
                "-f",
                "f32le",
                "-",
            ],
            check=False,
            capture_output=True,
        )
        if decoded.returncode:
            raise MediaError(decoded.stderr.decode(errors="replace")[-500:])
        audio = np.frombuffer(decoded.stdout, dtype="<f4")
        if vad_model is not None:
            audio = speech_only(audio, vad_model)
        if phones:
            diagnostics["phrases"] = phrase_timing(samples, audio, fps, phones, *dimensions)
        sync = lip_timing(
            np.array([s.get("jaw", np.nan) for s in samples]),
            audio,
            fps,
        )
    return {
        "fps": fps,
        "frames": len(samples),
        "width": int(dimensions[0]),
        "height": int(dimensions[1]),
        "single_face_frames": sum(bool(s) for s in samples),
        "motion": summarize(samples, fps),
        "lip_timing": sync,
        **diagnostics,
        "samples": samples,
    }


def export_aligned(video: Path, dialogue: Path, output: Path, report: dict) -> dict:
    """Mux a separate dialogue stem only when the measured offset is unambiguous."""
    timing = report["lip_timing"]
    if timing["status"] not in ("near_zero", "check_offset"):
        raise ValueError("cannot reliably align this dialogue; no output written")
    lag = timing["audio_lag_ms"] if timing["status"] == "check_offset" else 0
    shift = f"atrim=start={lag / 1000:.6f},asetpts=PTS-STARTPTS" if lag > 0 else (
        f"asetpts=PTS-STARTPTS,adelay={-lag}:all=1"
    )
    length = report["frames"] / report["fps"]
    output.parent.mkdir(parents=True, exist_ok=True)
    cmd = [ffmpeg_path(), "-nostdin", "-v", "error", "-n", "-i", str(video),
           "-i", str(dialogue), "-map", "0:v:0", "-map", "1:a:0",
           "-af", shift + ",apad", "-t", str(length), "-c:v", "copy",
           "-c:a", "pcm_s16le" if output.suffix.lower() == ".mkv" else "aac", str(output)]
    result = subprocess.run(cmd, capture_output=True, check=False)
    if result.returncode:
        raise MediaError(result.stderr.decode(errors="replace")[-500:])
    return {"file": str(output), "dialogue_shift_ms": -lag}


def face_condition(samples, share):
    """Build an H3 condition from one visible face on an uncut rehearsal."""
    if not 0 < share <= 1:
        raise ValueError("expected 0 < face share <= 1 and at least two frames")
    return {"track_boxes": face_track(samples), "temporal_share": share}


def face_track(samples):
    if len(samples) < 2:
        raise ValueError("expected at least two frames")
    boxes = []
    for i, sample in enumerate(samples):
        if not sample.get("face_box"):
            raise ValueError(f"missing unique face on frame {i}")
        box = np.asarray(sample["face_box"], dtype=float)
        if box.shape != (4,) or not np.isfinite(box).all():
            raise ValueError(f"invalid face region on frame {i}")
        box = box.clip(0, 1)
        if min(box[2:] - box[:2]) < 1e-5:
            raise ValueError(f"invalid face region on frame {i}")
        boxes.append(box)
    # Keep the endpoints and uniform timing for long shots.
    timeline = np.linspace(0, len(boxes) - 1, min(len(boxes), 512))
    coords = np.stack([np.interp(timeline, np.arange(len(boxes)), axis)
                       for axis in np.asarray(boxes).T], axis=1)
    return coords.tolist()


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("video", type=Path)
    cli.add_argument("--model", type=Path, required=True)
    cli.add_argument("--dialogue", type=Path, help="isolated dialogue aligned to the shot start")
    cli.add_argument("--vad-model", type=Path, help="optional 16 kHz Silero VAD model")
    cli.add_argument("--out", type=Path, required=True)
    cli.add_argument("--aligned", type=Path, help="new video with only the aligned dialogue track")
    cli.add_argument("--face-roi", type=int, nargs=4, metavar=("X", "Y", "W", "H"),
                     help="detect a single speaker inside a source pixel rectangle")
    cli.add_argument("--actor-strength", type=float, help="export tracked H3 actor memory region, 0 < strength <= 2")
    cli.add_argument("--face-share", type=float, help="export tracked H3 refiner condition, 0 < share <= 1")
    cli.add_argument("--transcript", help="exact English words for local phoneme-guided lip adjustment")
    cli.add_argument(
        "--preserve-audio", action="store_true",
        help="align sentences to the original video and copy its audio unchanged",
    )
    cli.add_argument("--retime-onsets", action="store_true", help="locally delay early phrase-opening vowels")
    args = cli.parse_args()
    if args.actor_strength is not None and not 0 < args.actor_strength <= 2:
        cli.error("--actor-strength must be in (0, 2]")
    if args.retime_onsets and not args.preserve_audio:
        cli.error("--retime-onsets requires --preserve-audio")
    if args.preserve_audio and (
        not args.transcript or args.dialogue is None or args.dialogue.resolve() != args.video.resolve()
    ):
        cli.error("--preserve-audio needs --transcript and --dialogue pointing at the input video")
    if args.vad_model and not args.dialogue:
        cli.error("--vad-model requires --dialogue")
    if args.transcript and not args.aligned:
        cli.error("--transcript requires --aligned")
    if args.aligned and (not args.dialogue or args.aligned.resolve() == args.out.resolve()):
        cli.error("--aligned requires --dialogue and a separate output file")
    if args.out.exists():
        cli.error("output already exists")
    try:
        result = analyze(args.video, args.model, args.dialogue, lips=bool(args.transcript),
                         vad_model=args.vad_model, face_roi=args.face_roi,
                         face_boxes=args.face_share is not None or args.actor_strength is not None)
        if args.face_roi is not None:
            result["face_roi"] = args.face_roi
        if args.face_share is not None:
            result["refiner"] = face_condition(result["samples"], args.face_share)
        if args.actor_strength is not None:
            result["actor_region"] = {
                "track_boxes": face_track(result["samples"]),
                "strength": args.actor_strength,
            }
        if args.transcript:
            from .film_visemes import render_visemes

            result["aligned"] = render_visemes(
                args.video, args.dialogue, args.transcript, args.aligned, result,
                preserve_audio=args.preserve_audio,
                retime_onsets=args.retime_onsets,
            )
            if args.retime_onsets:
                reviewed = analyze(
                    args.aligned, args.model, args.aligned, lips=True,
                    vad_model=args.vad_model, face_roi=args.face_roi, phones=result["aligned"]["phones"],
                )
                result["output_timing"] = {
                    "full": reviewed["lip_timing"], "phrases": reviewed["phrases"]
                }
        elif args.aligned:
            result["aligned"] = export_aligned(args.video, args.dialogue, args.aligned, result)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("x", encoding="utf8") as dest:
            json.dump(result, dest, indent=2, allow_nan=False)
        print(json.dumps({k: v for k, v in result.items() if k != "samples"}, indent=2))
    except (ImportError, RuntimeError, ValueError, OSError) as exc:
        cli.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
