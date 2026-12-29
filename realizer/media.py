"""ffmpeg helpers and media URL resolution.

H3 accepts public URLs, `mm_file://{id}` or data URIs. Locally extracted
frames are small JPEGs, so they are inlined as data URIs instead of forcing
the project to run a public file server.
"""

from __future__ import annotations

import base64
import mimetypes
import shutil
import subprocess
from pathlib import Path

_MIME_OVERRIDES = {
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".heic": "image/heic",
    ".heif": "image/heif",
    ".mp4": "video/mp4",
    ".mov": "video/quicktime",
    ".mp3": "audio/mpeg",
    ".wav": "audio/wav",
}


class MediaError(RuntimeError):
    pass


def ffmpeg_path() -> str:
    """System ffmpeg, else the binary bundled with imageio-ffmpeg."""
    found = shutil.which("ffmpeg")
    if found:
        return found
    try:  # optional dependency, only used as a fallback
        import imageio_ffmpeg

        return imageio_ffmpeg.get_ffmpeg_exe()
    except Exception as exc:  # pragma: no cover - depends on environment
        raise MediaError(
            "ffmpeg not found. Install it (brew install ffmpeg) or "
            "`pip install imageio-ffmpeg`."
        ) from exc


def _run(args: list[str]) -> None:
    cmd = [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", *args]
    proc = subprocess.run(cmd, capture_output=True, text=True)
    if proc.returncode != 0:
        raise MediaError(f"ffmpeg failed ({proc.returncode}): {proc.stderr.strip()}")


def extract_last_frame(video: str | Path, out: str | Path) -> Path:
    """Write the final frame of `video` to `out` as JPEG."""
    video = Path(video)
    out = Path(out)
    if not video.exists():
        raise MediaError(f"video not found: {video}")
    out.parent.mkdir(parents=True, exist_ok=True)
    # `-update 1` overwrites the same file for every decoded frame, so what is
    # left on disk is the last frame the decoder produced. Never add
    # `-frames:v 1` here: combined with `-sseof` it stops after the first frame
    # after the seek point, which is a frame about a second before the end.
    # That fed the next clip a stale anchor and made every seam jump back.
    try:
        _run(["-sseof", "-1", "-i", str(video), "-update", "1", "-q:v", "2", str(out)])
    except MediaError:
        # Clips shorter than the seek window: decode from the start instead.
        _run(["-i", str(video), "-update", "1", "-q:v", "2", str(out)])
    if not out.exists() or out.stat().st_size == 0:
        raise MediaError(f"no frame extracted from {video}")
    return out


def extract_frame_at(video: str | Path, out: str | Path, at: float) -> Path:
    """Write a full-resolution frame at ``at`` seconds."""
    video = Path(video)
    out = Path(out)
    if not video.exists():
        raise MediaError(f"video not found: {video}")
    out.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "-ss",
            f"{max(0.0, float(at)):.3f}",
            "-i",
            str(video),
            "-frames:v",
            "1",
            "-q:v",
            "2",
            str(out),
        ]
    )
    if not out.exists() or out.stat().st_size == 0:
        raise MediaError(f"no frame extracted from {video} at {at}")
    return out


def extract_first_frame(video: str | Path, out: str | Path) -> Path:
    """Write the first frame of `video` to `out` as JPEG."""
    video = Path(video)
    out = Path(out)
    if not video.exists():
        raise MediaError(f"video not found: {video}")
    out.parent.mkdir(parents=True, exist_ok=True)
    _run(["-i", str(video), "-frames:v", "1", "-q:v", "2", str(out)])
    if not out.exists() or out.stat().st_size == 0:
        raise MediaError(f"no frame extracted from {video}")
    return out


def frame_similarity(a: str | Path, b: str | Path) -> float | None:
    """PSNR in dB between two images, or None if it cannot be computed.

    Used as a continuity probe: an i2v clip should start almost exactly on the
    frame it was given, while a hard cut or a drifting model shows up as a
    much lower score.
    """
    import re
    import subprocess

    proc = subprocess.run(
        [
            ffmpeg_path(),
            "-hide_banner",
            "-i",
            str(a),
            "-i",
            str(b),
            "-lavfi",
            "psnr",
            "-f",
            "null",
            "-",
        ],
        capture_output=True,
        text=True,
    )
    match = re.search(r"average:([0-9.]+|inf)", proc.stderr)
    if not match:
        return None
    value = match.group(1)
    return 99.0 if value == "inf" else round(float(value), 2)


def render_placeholder(out: str | Path, duration: int = 6, size: str = "1280x720", *, seed: int | None = None) -> Path:
    """Render a synthetic clip with a burned-in clock (mock provider only).

    testsrc2 draws a running frame counter, which makes continuity and
    frame-extraction bugs visible without spending H3 credits.
    """
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    _run(
        [
            "-f",
            "lavfi",
            "-i",
            f"testsrc2=size={size}:rate=24" + (f",hue=h={(seed * 137) % 360}" if seed is not None else ""),
            "-f",
            "lavfi",
            "-i",
            "anullsrc=r=44100:cl=stereo",
            "-t",
            str(duration),
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(out),
        ]
    )
    return out


def guess_mime(path: str | Path) -> str:
    suffix = Path(path).suffix.lower()
    if suffix in _MIME_OVERRIDES:
        return _MIME_OVERRIDES[suffix]
    guessed, _ = mimetypes.guess_type(str(path))
    return guessed or "application/octet-stream"


def to_media_url(value: str) -> str:
    """Normalise a media reference into something the H3 API accepts."""
    if value.startswith(("http://", "https://", "data:", "mm_file://")):
        return value
    path = Path(value)
    if not path.exists():
        raise MediaError(f"media reference not found: {value}")
    mime = guess_mime(path)
    payload = base64.b64encode(path.read_bytes()).decode("ascii")
    return f"data:{mime};base64,{payload}"
