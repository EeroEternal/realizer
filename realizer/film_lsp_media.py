"""Shared clocks and lossless encoding for FastH3 evaluation clips."""

import json
import math
import subprocess
from contextlib import contextmanager
from dataclasses import dataclass
from fractions import Fraction


@dataclass(frozen=True)
class VideoInfo:
    rate: str
    tracks: int
    timestamps: tuple[float, ...]


def probe_video(path, frames, fps=None, *, size=None):
    # Matroska commonly rounds timestamps to milliseconds. Allow one stream tick.
    data = json.loads(subprocess.check_output([
        "ffprobe", "-v", "error", "-show_streams", "-show_frames",
        "-show_entries", "stream=codec_type,width,height,avg_frame_rate,time_base:frame=best_effort_timestamp_time,media_type",
        "-of", "json", str(path.absolute()),
    ]))
    streams = data["streams"]
    videos = [s for s in streams if s["codec_type"] == "video"]
    if len(videos) != 1:
        raise ValueError(f"expected one video stream in {path}")
    video = videos[0]
    if size is not None and (video["width"], video["height"]) != size:
        raise ValueError(f"unexpected video dimensions in {path}")
    try:
        rate = Fraction(video["avg_frame_rate"])
        tick = float(Fraction(video["time_base"]))
    except (ZeroDivisionError, ValueError) as exc:
        raise ValueError(f"invalid video clock in {path}") from exc
    if rate <= 0 or tick <= 0:
        raise ValueError(f"invalid video clock in {path}")
    if fps is None:
        fps = float(rate)
    try:
        pts = tuple(float(f["best_effort_timestamp_time"]) for f in data["frames"]
                    if f["media_type"] == "video")
    except KeyError as exc:
        raise ValueError(f"missing video timestamps in {path}") from exc
    if (not math.isclose(float(rate), fps, abs_tol=1e-6) or len(pts) != frames
            or any(abs(t - i / fps) > tick + 1e-6 for i, t in enumerate(pts))
            or any(a >= b for a, b in zip(pts, pts[1:]))):
        raise ValueError(f"expected zero-based constant-rate frames in {path}")
    return VideoInfo(str(rate), sum(s["codec_type"] == "audio" for s in streams), pts)


@contextmanager
def encode_video(reference, output, rate, width, height):
    """Accept raw BGR24 frames and retain all reference audio, or pass None for silent review."""
    command = [
        "ffmpeg", "-nostdin", "-v", "error", "-xerror", "-n", "-copyts",
        "-f", "rawvideo", "-pixel_format", "bgr24", "-video_size",
        f"{width}x{height}", "-framerate", rate, "-i", "pipe:0",
    ]
    if reference is None:
        command += ["-map", "0:v:0"]
    else:
        command += ["-i", str(reference.absolute()), "-map", "0:v:0", "-map", "1:a?"]
    command += [
        "-c:v", "ffv1", "-c:a", "copy", "-avoid_negative_ts", "disabled", str(output.absolute()),
    ]
    with subprocess.Popen(command, stdin=subprocess.PIPE) as encoder:
        yield encoder.stdin
    if encoder.returncode:
        raise ValueError(f"ffmpeg failed for {output}")
