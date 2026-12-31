"""Local, full-speed review sheets for registered FastH3 comparisons."""

import json
import math
import subprocess
from contextlib import ExitStack
from fractions import Fraction

import cv2
import numpy as np

from .film_lsp_eval import _regions, _sha256


def _probe(path, frames, fps):
    # Matroska commonly rounds timestamps to milliseconds. Allow one stream tick.
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_frames",
        "-show_entries", "stream=codec_type,avg_frame_rate,time_base:frame=best_effort_timestamp_time,media_type",
        "-of", "json", str(path.absolute()),
    ]))
    streams = data["streams"]
    videos = [s for s in streams if s["codec_type"] == "video"]
    if len(videos) != 1:
        raise ValueError(f"expected one video stream in {path}")
    video = videos[0]
    try:
        rate = Fraction(video["avg_frame_rate"])
        tick = float(Fraction(video["time_base"]))
    except (ZeroDivisionError, ValueError) as exc:
        raise ValueError(f"invalid video clock in {path}") from exc
    pts = [float(f["best_effort_timestamp_time"]) for f in data["frames"]
           if f["media_type"] == "video"]
    if (not math.isclose(float(rate), fps, abs_tol=1e-6) or len(pts) != frames
            or any(abs(t - i / fps) > tick + 1e-6 for i, t in enumerate(pts))
            or any(a >= b for a, b in zip(pts, pts[1:]))):
        raise ValueError(f"expected zero-based constant-rate frames in {path}")
    return str(rate), sum(s["codec_type"] == "audio" for s in streams)


def _panel(frame, title):
    panel = cv2.copyMakeBorder(frame, 24, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(panel, title if frame.shape[1] >= 160 else title[0],
                (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def _sheet(original, retake, local, mask, radius):
    overlay = original.copy()
    if mask is not None:
        regions = _regions(mask, radius)
        for name, color in (("target", (0, 0, 255)), ("boundary", (0, 255, 255)),
                            ("protected", (0, 255, 0)), ("occluded", (255, 0, 0))):
            overlay[regions[name]] = color
        overlay = cv2.addWeighted(original, 0.5, overlay, 0.5, 0)
    return cv2.vconcat([
        cv2.hconcat([_panel(original, "A Reference"), _panel(retake, "B Retake")]),
        cv2.hconcat([_panel(local, "C Local"), _panel(overlay, "D Mask")]),
    ])


def _render(folder, output, shot, runs, hashes):
    paths = [folder / f"{name}.mkv" for name in ("reference", "retake", "local")]
    labels = np.load(folder / "labels.npy", mmap_mode="r", allow_pickle=False)
    frames, height, width = labels.shape
    rate, tracks = _probe(paths[0], frames, shot["fps"])
    for path in paths[1:]:
        _probe(path, frames, shot["fps"])
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-copyts",
        "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size",
        f"{2 * width}x{2 * (height + 24)}", "-framerate", rate, "-i", "pipe:0",
        "-i", str(paths[0].absolute()), "-map", "0:v:0", "-map", "1:a?",
        "-c:v", "ffv1", "-c:a", "copy", "-avoid_negative_ts", "disabled", str(output.absolute()),
    ]
    with ExitStack() as stack:
        readers = [cv2.VideoCapture(str(path.absolute())) for path in paths]
        for reader in readers:
            stack.callback(reader.release)
        with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
            for i, mask in enumerate(labels):
                images = [reader.read()[1] for reader in readers]
                if any(im is None or im.shape != (height, width, 3) for im in images):
                    raise ValueError(f"invalid screening frame {i}")
                active = shot["start"] <= i < shot["stop"]
                sheet = _sheet(*images, mask if active else None, shot["radius"])
                encoder.stdin.write(memoryview(sheet).cast("B"))
        if encoder.returncode:
            raise ValueError(f"ffmpeg failed for {folder}")
    if _probe(output, frames, shot["fps"])[1] != tracks:
        raise ValueError("reference audio track count changed")
    for path in [*paths, folder / "labels.npy"]:
        expected = (runs[path.stem]["candidate_sha256"] if path.stem in ("retake", "local")
                    else hashes[f"{folder.name}/{path.name}"])
        if _sha256(path) != expected:
            raise ValueError(f"screening input changed: {path}")
    return {"file": output.name, "sha256": _sha256(output), "audio_tracks": tracks}


def export_screening(root, destination, report):
    """Create a new directory only. Publish its manifest after all seeds pass."""
    destination.mkdir()
    created = []
    try:
        entries = {}
        for seed, runs in report["results"].items():
            path = destination / f"{seed}.mkv"
            created.append(path)
            entries[seed] = _render(root / seed, path, report["shot"], runs, report["sha256"])
        manifest = destination / "comparison.json"
        created.append(manifest)
        result = {**report, "screening": entries}
        manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                            encoding="utf-8")
        return result
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        destination.rmdir()
        raise
