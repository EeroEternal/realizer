"""Transcript-guided, bounded English lip correction on a single visible speaker."""

from __future__ import annotations

import itertools
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .media import MediaError, ffmpeg_path


def align_phones(
    dialogue: Path, transcript: str, duration: float, *, segmented=False
) -> list[dict]:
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
    if segmented:
        return align_sentences(decoded.stdout, transcript)
    return align_pcm(decoded.stdout, transcript)


def align_pcm(pcm, transcript):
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
    decoder.set_align_text(" ".join(words))
    for second in (False, True):
        if second:
            decoder.set_alignment()
        decoder.start_utt()
        decoder.process_raw(pcm, False, True)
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


def sentence_windows(pcm, count):
    """Use the longest interior pauses to separate spoken sentences at 16 kHz."""
    samples = np.frombuffer(pcm, dtype="<i2")
    block = 160
    frames = len(samples) // block
    if not frames or not count:
        raise ValueError("empty speech or transcript")
    rms = np.sqrt(
        np.mean(samples[: frames * block].astype(float).reshape(-1, block) ** 2, axis=1)
    )
    active = np.flatnonzero(rms > max(65, 0.06 * rms.max()))
    if not len(active):
        raise MediaError("no audible speech")
    gaps = np.diff(active)
    boundaries = np.flatnonzero(gaps >= 46)
    if len(boundaries) < count - 1:
        raise MediaError("not enough pauses to separate sentences")
    splits = sorted(boundaries[np.argsort(-gaps[boundaries])[: count - 1]] + 1)
    groups = np.split(active, splits)
    windows = []
    for i, group in enumerate(groups):
        start = max(0, int(group[0]) - 35)
        end = min(frames, int(group[-1]) + 36)
        if i:
            mid = (int(groups[i - 1][-1]) + int(group[0]) + 1) // 2
            start = max(mid, start)
            windows[-1][1] = min(windows[-1][1], mid)
        windows.append([start, end])
    return windows


def align_sentences(pcm, transcript):
    parts = [x.strip() for x in re.split(r"[.!?]+", transcript) if x.strip()]
    windows = sentence_windows(pcm, len(parts))
    result = []
    for (start, end), part in zip(windows, parts, strict=True):
        audio = pcm[start * 320 : end * 320]
        phones = align_pcm(audio, part)
        for phone in phones:
            result.append(
                {
                    **phone,
                    "start": round(start / 100 + phone["start"], 3),
                    "end": round(start / 100 + phone["end"], 3),
                }
            )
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


def lip_geometry(points, width, height, *, for_patch=True, min_width=42):
    if not points:
        return None
    left, right, upper, lower = np.asarray(points) * [width, height, width]
    axis = right[:2] - left[:2]
    size = np.linalg.norm(axis)
    if (
        size < min_width
        or axis[0] < 0.8 * size
        or (for_patch and abs(left[2] - right[2]) > 0.6 * size)
    ):
        return None
    axis /= size
    normal = np.array([-axis[1], axis[0]])
    center = (left[:2] + right[:2]) / 2
    gap = float((lower[:2] - upper[:2]) @ normal / size)
    if gap < -0.03 or gap > 0.65:
        return None
    return center, np.column_stack([axis, normal]) * size, gap


def closure_sources(phones, fps, geometry):
    """Borrow only adjacent natural closures, preserving phoneme order."""
    plan = {}
    closed = set()
    vowels = set()
    for p in phones:
        mid = int((p["start"] + p["end"]) * 0.5 * fps)
        if 0 <= mid < len(geometry):
            if p["phone"] in {"P", "B", "M"}:
                closed.add(mid)
            elif p["phone"] in {"IY", "AY", "EH", "AA", "AH", "AE", "AW", "OW"}:
                vowels.add(mid)

    def suitable(i, j):
        if not 0 <= j < len(geometry) or geometry[j] is None:
            return False
        a, u, _ = geometry[i]
        b, v, _ = geometry[j]
        size = np.linalg.norm(u[:, 0])
        neighbor_size = np.linalg.norm(v[:, 0])
        return (
            np.linalg.norm(b - a) < 0.25 * size
            and abs(neighbor_size / size - 1) < 0.15
            and (u[:, 0] @ v[:, 0]) / (size * neighbor_size) > np.cos(np.deg2rad(6))
        )

    for i in sorted(closed):
        if geometry[i] is None or geometry[i][2] < 0.065:
            continue
        for j in (i - 1, i + 1):
            if suitable(i, j) and geometry[j][2] < 0.035:
                plan[i] = j
                break
    # Avoid losing a short preceding vowel when the closure arrived early.
    for i in sorted(vowels - closed):
        if (
            any(i < j <= i + round(0.14 * fps) for j in closed)
            and geometry[i] is not None
            and geometry[i][2] < 0.035
            and i - 1 not in closed
            and suitable(i, i - 1)
            and geometry[i - 1][2] > 0.09
        ):
            plan[i] = i - 1
    return plan


def transfer_lips(frame, source, target_geom, source_geom):
    """Align corners and feather the surrounding skin without blending the teeth."""
    import cv2

    center, basis, _ = target_geom
    origin, axes, _ = source_geom
    radius = round(0.84 * np.linalg.norm(basis[:, 0]))
    x, y = np.rint(center).astype(int) - radius
    size = 2 * radius
    h, w = frame.shape[:2]
    if min(x, y) < 0 or x + size > w or y + size > h:
        return False
    yy, xx = np.indices((size, size), dtype=np.float32)
    uv = (np.stack([xx + x, yy + y], axis=-1) - center) @ np.linalg.inv(basis).T
    distance = np.linalg.norm(uv / [0.74, 0.48], axis=-1)
    alpha = np.clip((1 - distance) / 0.29, 0, 1)
    alpha = (alpha**2 * (3 - 2 * alpha))[..., None]
    coords = (uv @ axes.T + origin).astype(np.float32)
    active = coords[alpha[..., 0] > 0]
    if np.any(active < 0) or np.any(active >= [w - 1, h - 1]):
        return False
    warped = cv2.remap(source, coords, None, cv2.INTER_LINEAR)
    patch = frame[y : y + size, x : x + size]
    patch[:] = np.rint(patch * (1 - alpha) + warped * alpha).astype(np.uint8)
    return True


def onset_plan(phones, fps, geometry, samples):
    """Delay an early opening before a phrase-initial vowel, then rejoin the timeline."""
    plan = {}
    for previous, phone in itertools.pairwise(phones):
        if phone["start"] - previous["end"] < 0.55 or phone["phone"] not in {
            "AY",
            "AA",
            "AH",
            "AE",
            "AW",
            "EH",
        }:
            continue
        mid = int((phone["start"] + phone["end"]) * fps / 2)
        start = mid - round(0.45 * fps)
        stop = mid + round(0.30 * fps)
        if start < 0 or stop >= len(samples) or start / fps < previous["end"]:
            continue
        if any(g is None for g in geometry[start : stop + 1]):
            continue
        region = range(mid - round(0.18 * fps), mid + 1)
        peak = max(region, key=lambda i: geometry[i][2])
        jaw = max(region, key=lambda i: samples[i].get("jaw") or 0)
        lag = mid - peak
        if not (1 <= lag <= round(0.1 * fps) and abs(jaw - peak) <= 1):
            continue
        if (
            geometry[peak][2] - geometry[mid][2] < 0.10
            or (samples[peak].get("jaw") or 0) - (samples[mid].get("jaw") or 0) < 0.08
        ):
            continue
        # Require continuous tracking of the same subject through the edit.
        if any(
            np.linalg.norm(geometry[i][0] - geometry[i - 1][0])
            > 0.25 * np.linalg.norm(geometry[i][1][:, 0])
            for i in range(start + 1, stop + 1)
        ):
            continue
        for i in range(start + 1, stop):
            t = (i - start) / (mid - start) if i <= mid else (stop - i) / (stop - mid)
            plan[i] = i - lag * t
    return plan


def interpolate(a, b, t):
    """Interpolate between adjacent source frames using both flow directions."""
    import cv2

    if t == 0 or np.array_equal(a, b):
        return a
    h, w = a.shape[:2]
    grey = [cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY) for frame in (a, b)]
    grid = np.indices((h, w), dtype=np.float32)[::-1].transpose(1, 2, 0)

    def warp(i, amount):
        flow = cv2.calcOpticalFlowFarneback(
            grey[i], grey[1 - i], None, 0.5, 4, 21, 3, 7, 1.5, 0
        )
        return cv2.remap(
            (a, b)[i],
            grid - amount * flow,
            None,
            cv2.INTER_LINEAR,
            borderMode=cv2.BORDER_REPLICATE,
        )

    return cv2.addWeighted(warp(0, t), 1 - t, warp(1, 1 - t), t, 0)


def render_visemes(
    video: Path,
    dialogue: Path,
    transcript: str,
    output: Path,
    report: dict,
    *,
    preserve_audio=False,
    retime_onsets=False,
):
    import cv2

    from .film_performance import export_aligned

    if retime_onsets and not preserve_audio:
        raise ValueError("onset retiming needs the original audio")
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
        if preserve_audio:
            if video.resolve() != dialogue.resolve():
                raise ValueError(
                    "preserving audio requires the original video as dialogue"
                )
            aligned = video
            timing = {"dialogue_shift_ms": 0, "audio_copied": True}
        else:
            timing = export_aligned(
                video, dialogue, aligned, {**report, "lip_timing": estimate}
            )
        phones = align_phones(
            dialogue,
            transcript,
            count / fps if preserve_audio else count / fps + 0.5,
            segmented=preserve_audio,
        )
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
        borrowed = []
        geometry = []
        plan = {}
        retimed = {}
        if preserve_audio:
            geometry = [
                lip_geometry(s.get("lips"), cap.get(3), cap.get(4))
                for s in report["samples"]
            ]
            plan = closure_sources(phones, fps, geometry)
            if retime_onsets:
                # Whole-frame motion uses 2D opening only. Oblique lips remain
                # excluded from local skin and teeth transfers.
                tracked = [
                    lip_geometry(s.get("lips"), cap.get(3), cap.get(4), for_patch=False)
                    for s in report["samples"]
                ]
                retimed = onset_plan(phones, fps, tracked, report["samples"])
        history = max(1, round(0.1 * fps))

        try:
            if not writer.isOpened():
                raise MediaError("FFV1 writer is unavailable")
            buffer = {}
            for i, (sample, command) in enumerate(
                zip(report["samples"], commands, strict=True)
            ):
                for j in range(i, min(i + 2, count)):
                    if j not in buffer:
                        ok, raw = cap.read()
                        if not ok:
                            raise MediaError("incomplete video")
                        buffer[j] = raw
                frame = buffer[i].copy() if plan or retimed else buffer[i]
                if i in retimed:
                    source = retimed[i]
                    first = int(source)
                    frame = interpolate(
                        buffer[first], buffer[first + 1], source - first
                    )
                    changed += 1
                elif i in plan and transfer_lips(
                    frame, buffer[plan[i]], geometry[i], geometry[plan[i]]
                ):
                    borrowed.append([i, plan[i]])
                    changed += 1
                else:
                    changed += int(correct(frame, sample.get("lips"), command))
                buffer.pop(i - history, None)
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
                *(
                    ["-c:a", "copy"]
                    if preserve_audio
                    else ["-c:a", "aac", "-b:a", "192k"]
                ),
                "-movflags",
                "+faststart",
                str(output),
            ],
            capture_output=True,
            check=False,
        )
        if result.returncode:
            raise MediaError(result.stderr.decode(errors="replace")[-500:])
    return {
        **timing,
        "file": str(output),
        "phones": phones,
        "adjusted_frames": changed,
        "source_frames": borrowed,
        "onset_frames": retimed,
    }
