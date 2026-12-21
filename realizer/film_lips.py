"""Optional, conservative lower-lip articulation for visible solo speakers."""

import wave

import numpy as np

from .media import MediaError


def articulation(audio, fps, frames):
    """Estimate mouth opening from voiced energy, suppressing high-frequency fricatives."""
    levels = np.zeros(frames)
    for i in range(frames):
        center = round((i + 0.5) * 16000 / fps)
        segment = audio[max(0, center - 480) : center + 480]
        if len(segment) > 16:
            low = np.convolve(segment, np.ones(5) / 5, "valid")
            levels[i] = np.sqrt(np.mean(low**2))
    levels = np.clip((levels - 0.012) / 0.165, 0, 1)
    return np.convolve(levels, [0.2, 0.6, 0.2], "same")[:frames]


def articulate(frame, points, amount):
    import cv2

    if not points or amount < 0.04:
        return False
    h, w = frame.shape[:2]
    left, right, upper, lower = np.asarray(points) * [w, h, w]
    axis = right[:2] - left[:2]
    width = np.linalg.norm(axis)
    if width < 40 or abs(right[2] - left[2]) > 0.65 * width or axis[0] < 0.8 * width:
        return False
    axis /= width
    down = np.array([-axis[1], axis[0]])
    gap = (lower[:2] - upper[:2]) @ down
    opening = max(0, 0.092 * amount - max(gap, 0) / width)
    if opening < 0.005:
        return False
    center = (upper[:2] + lower[:2]) / 2
    x, y = np.floor(center - width * 0.68).astype(int)
    size = int(width * 1.36)
    if x < 0 or y < 0 or x + size > w or y + size > h:
        return False
    region = frame[y : y + size, x : x + size]
    yy, xx = np.indices(region.shape[:2], dtype=np.float32)
    dx, dy = (xx + x - center[0]) / width, (yy + y - center[1]) / width
    u, v = dx * axis[0] + dy * axis[1], dx * down[0] + dy * down[1]
    taper = np.clip(1 - (u / 0.48) ** 2, 0, 1) ** 2
    delta = opening * taper
    # Keep corners and upper lip fixed. Reveal a shaded inner seam as the jaw lowers.
    shift = (
        np.clip(v, 0, delta)
        * np.clip(1 - (np.maximum(v - delta, 0) / 0.5) ** 2, 0, 1) ** 2
    )
    shifted = cv2.remap(
        region,
        (xx - shift * width * down[0]).astype("f"),
        (yy - shift * width * down[1]).astype("f"),
        cv2.INTER_LINEAR,
    )
    shade = np.clip(np.minimum(v, delta - v) * width / 1.6, 0, 1)
    region[:] = shifted * (1 - 0.68 * shade[:, :, None])
    return True


def render(clip, lines, motion, output):
    import cv2

    fps = motion["fps"]
    frames = motion["frames"]
    audio = np.zeros(round(frames * 16000 / fps), dtype="f")
    for start, path in lines:
        with wave.open(str(path), "rb") as src:
            samples = np.frombuffer(src.readframes(src.getnframes()), "<i2") / 32768
        i = round(start * 16000)
        dest = audio[i : i + len(samples)]
        dest[:] = samples[: len(dest)]
    levels = articulation(audio, fps, frames)
    video = cv2.VideoCapture(str(clip.clip_path))
    writer = cv2.VideoWriter(
        str(output), cv2.VideoWriter_fourcc(*"FFV1"), fps, (clip.width, clip.height)
    )
    changed = 0
    try:
        if not writer.isOpened():
            raise MediaError("未能打开 FFV1 临时视频")
        for sample, level in zip(motion["samples"], levels, strict=True):
            ok, frame = video.read()
            if not ok or frame.shape[:2] != (clip.height, clip.width):
                raise MediaError("口型动画读取视频失败")
            changed += int(articulate(frame, sample.get("lips"), level))
            writer.write(frame)
    finally:
        video.release()
        writer.release()
    return changed
