"""Transcript-guided, bounded English lip correction on a single visible speaker."""

from __future__ import annotations

import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .media import MediaError, ffmpeg_path


def align_phones(dialogue: Path, transcript: str, duration: float) -> list[dict]:
    from pocketsphinx import Decoder

    if not re.fullmatch(r"[a-zA-Z' ,.!?\-\n]+", transcript):
        raise ValueError("provide the spoken English words, spelling out digits")
    words = re.findall(r"[a-z]+(?:'[a-z]+)*", transcript.lower())
    if not words:
        raise ValueError("empty dialogue")
    decoder = Decoder(samprate=16000, loglevel="ERROR")
    missing = [word for word in words if decoder.lookup_word(word) is None]
    if missing:
        raise ValueError(
            "words missing from the pronunciation dictionary: " + ", ".join(missing)
        )
    decoded = subprocess.run(
        [
            ffmpeg_path(),
            "-nostdin",
            "-v",
            "error",
            "-i",
            str(dialogue),
            "-vn",
            "-t",
            str(duration),
            "-ar",
            "16000",
            "-ac",
            "1",
            "-f",
            "s16le",
            "-",
        ],
        check=False,
        capture_output=True,
    )
    if decoded.returncode or not decoded.stdout:
        raise MediaError("unable to read dialogue track")
    decoder.set_align_text(" ".join(words))
    for second in (False, True):
        if second:
            decoder.set_alignment()
        decoder.start_utt()
        decoder.process_raw(decoded.stdout, False, True)
        decoder.end_utt()
    alignment = decoder.get_alignment()
    if alignment is None:
        raise MediaError("phoneme alignment failed")
    result = []
    seen = []
    for word in alignment:
        if word.name.startswith(("<", "[")):
            continue
        seen.append(word.name.split("(")[0])
        for phone in word:
            if phone.duration > 0:
                result.append(
                    {
                        "word": word.name,
                        "phone": phone.name,
                        "start": phone.start / 100,
                        "end": (phone.start + phone.duration) / 100,
                    }
                )
    if not result or seen != words:
        raise MediaError("incomplete transcript alignment")
    return result


def controls(phones, fps, count):
    """Relative opening and rounding in units of detected mouth width."""
    times = (np.arange(count) + 0.5) / fps
    targets = np.zeros((count, 2))
    for p in phones:
        name = p["phone"]
        if name in {"P", "B", "M"}:
            offset = (-0.055, 0)
        elif name in {"F", "V", "S", "Z", "T", "D", "N"}:
            offset = (-0.018, 0)
        elif name in {"UW", "OW", "W", "UH", "SH", "CH", "ZH", "JH"}:
            offset = (0, 0.045)
        elif name in {"AA", "AH", "EH", "AE", "AW", "AY"}:
            offset = (0.025, 0)
        elif name in {"IY", "IH", "EY"}:
            offset = (0, -0.016)
        else:
            continue
        mask = (times >= p["start"]) & (times < p["end"])
        targets[mask] = offset
    # Short transitions on both sides of a phone avoid stepping on frame boundaries.
    radius = min((count - 1) // 2, max(1, round(fps * 0.045)))
    kernel = np.arange(1, radius + 2, dtype=float)
    kernel = np.r_[kernel, kernel[-2::-1]]
    return np.stack(
        [np.convolve(v, kernel / kernel.sum(), "same") for v in targets.T], axis=1
    )


def correct(frame, landmarks, control):
    import cv2

    if not landmarks or np.max(np.abs(control)) < 0.002:
        return False
    h, w = frame.shape[:2]
    left, right, upper, lower = np.asarray(landmarks) * [w, h, w]
    axis = right[:2] - left[:2]
    width = np.linalg.norm(axis)
    if width < 42 or axis[0] < 0.80 * width or abs(left[2] - right[2]) > 0.6 * width:
        return False
    axis /= width
    down = np.array([-axis[1], axis[0]])
    gap = (lower[:2] - upper[:2]) @ down / width
    if not 0.002 < gap < 0.65:
        return False
    center = (upper[:2] + lower[:2]) / 2
    x, y = np.floor(center - 0.8 * width).astype(int)
    size = round(1.6 * width)
    if min(x, y) < 0 or x + size > w or y + size > h:
        return False
    patch = frame[y : y + size, x : x + size]
    yy, xx = np.indices(patch.shape[:2], dtype=np.float32)
    dx, dy = (xx + x - center[0]) / width, (yy + y - center[1]) / width
    u, v = dx * axis[0] + dy * axis[1], dx * down[0] + dy * down[1]
    # Preserve existing teeth, tongue and skin. No fabricated interior on closed lips.
    opening = np.clip(control[0], -0.35 * gap, min(0.24 * gap, max(0, 0.3 - gap)))
    taper = np.clip(1 - (u / 0.78) ** 4 - (v / 0.68) ** 4, 0, 1) ** 2
    du = u * control[1] * taper
    dv = -0.5 * opening * np.clip(v / max(0.025, gap / 2), -1, 1) * taper
    if max(np.max(np.abs(du)), np.max(np.abs(dv))) * width < 0.2:
        return False
    patch[:] = cv2.remap(
        patch,
        (xx + width * (du * axis[0] + dv * down[0])).astype("f"),
        (yy + width * (du * axis[1] + dv * down[1])).astype("f"),
        cv2.INTER_LINEAR,
    )
    return True


def render_visemes(
    video: Path, dialogue: Path, transcript: str, output: Path, report: dict
):
    import cv2

    from .film_performance import export_aligned

    if output.exists():
        raise FileExistsError(output)
    fps, count = report["fps"], report["frames"]
    output.parent.mkdir(parents=True, exist_ok=True)
    with TemporaryDirectory(dir=output.parent) as tmp:
        aligned = Path(tmp) / "timed.mkv"
        # For phoneme editing even a two-frame delay can put a closure on
        # the next vowel. Keep the more conservative diagnostic unchanged.
        estimate = report["lip_timing"]
        if (
            estimate["status"] == "near_zero"
            and estimate["correlation"] >= 0.65
            and abs(estimate["audio_lag_ms"]) * fps > 1500
        ):
            estimate = {**estimate, "status": "check_offset"}
        timing = export_aligned(
            video, dialogue, aligned, {**report, "lip_timing": estimate}
        )
        phones = align_phones(dialogue, transcript, count / fps + 0.5)
        shift = timing["dialogue_shift_ms"] / 1000
        for phone in phones:
            phone["start"] += shift
            phone["end"] += shift
        commands = controls(phones, fps, count)
        cap = cv2.VideoCapture(str(video))
        silent = Path(tmp) / "corrected.mkv"
        writer = cv2.VideoWriter(
            str(silent),
            cv2.VideoWriter_fourcc(*"FFV1"),
            fps,
            (int(cap.get(3)), int(cap.get(4))),
        )
        changed = 0
        try:
            if not writer.isOpened():
                raise MediaError("FFV1 writer is unavailable")
            for sample, command in zip(report["samples"], commands, strict=True):
                ok, frame = cap.read()
                if not ok:
                    raise MediaError("incomplete video")
                changed += int(correct(frame, sample.get("lips"), command))
                writer.write(frame)
        finally:
            writer.release()
            cap.release()
        if not changed:
            raise MediaError("no suitable frontal lip detail to correct")
        result = subprocess.run(
            [
                ffmpeg_path(),
                "-nostdin",
                "-v",
                "error",
                "-n",
                "-i",
                str(silent),
                "-i",
                str(aligned),
                "-map",
                "0:v",
                "-map",
                "1:a:0",
                "-c:v",
                "libx264",
                "-crf",
                "15",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "aac",
                "-b:a",
                "192k",
                "-movflags",
                "+faststart",
                str(output),
            ],
            capture_output=True,
            check=False,
        )
        if result.returncode:
            raise MediaError(result.stderr.decode(errors="replace")[-500:])
    return {**timing, "file": str(output), "phones": phones, "adjusted_frames": changed}
