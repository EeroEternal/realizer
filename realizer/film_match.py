"""Bounded per-scene exposure and white balance matching before the creative grade."""

import statistics
import subprocess

from .media import MediaError, ffmpeg_path


def sample_yuv(path, duration):
    # Median of frame averages avoids weighting an opening fade or a single flash.
    cmd = [ffmpeg_path(), "-v", "error", "-nostdin", "-i", str(path),
           "-an", "-vf", f"fps={7 / duration:.8f},scale=32:18,format=yuv444p",
           "-frames:v", "7", "-f", "rawvideo", "-"]
    result = subprocess.run(cmd, capture_output=True, check=False)
    if result.returncode or len(result.stdout) < 1728:
        raise MediaError("cannot sample shot for color matching")
    frames = []
    for i in range(0, len(result.stdout) - 1727, 1728):
        planes = [result.stdout[i+k:i+k+576] for k in (0, 576, 1152)]
        active = [j for j, y in enumerate(planes[0]) if 24 < y < 230]
        if len(active) >= 100:
            frames.append([statistics.mean(p[j] for j in active) for p in planes])
    return [round(statistics.median(channel), 2) for channel in zip(*frames)] or None


def scene_filter(anchors, scene, sample, strength):
    if not sample:
        return "", {"status": "insufficient_midtones"}
    ref = anchors.setdefault(scene, sample)
    delta = [round(strength * max(-limit, min(limit, a-b)))
             for a, b, limit in zip(ref, sample, (16, 8, 8))]
    report = {"reference": ref, "sample": sample, "yuv_shift": delta}
    if not any(delta):
        return "", report
    expressions = [f"{plane}='clip(val{shift:+d},16,{ceiling})'"
                   for plane, shift, ceiling in zip("yuv", delta, (235, 240, 240))]
    return "format=yuv420p,lutyuv=" + ":".join(expressions) + ",", report
