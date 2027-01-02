"""Fit a silent courier take to Bob's case trajectory by changing only its edit timing."""

import argparse
import itertools
import json
import subprocess
from pathlib import Path

import cv2
import numpy as np

from examples.eval_bob_courier import case_masks, yellow_regions
from realizer.media import ffmpeg_path


def timing(target, observed):
    """Find a monotone edit with pinned endpoints and bounded local playback speed."""
    n = len(target)
    if n < 12 or observed.shape != target.shape or target.shape != (n, 2):
        raise ValueError("expected equal length XY trajectories")
    # Anchor roughly every quarter second. Each segment advances at 0.5x to 1.67x.
    knots = np.rint(np.linspace(0, n - 1, round((n - 1) / 6) + 1)).astype(int)
    cost = np.full(n, np.inf)
    cost[0] = 0
    history = []
    for a, b in itertools.pairwise(knots):
        span = b - a
        best = np.full(n, np.inf)
        back = np.full(n, -1)
        for advance in range((span + 1) // 2, span * 5 // 3 + 1):
            starts = np.arange(n - advance)
            dest = starts + advance
            offsets = np.rint(np.arange(1, span + 1) * advance / span).astype(int)
            points = observed[starts[:, None] + offsets]
            error = np.linalg.norm(points - target[a + 1 : b + 1], axis=-1).sum(axis=1)
            total = cost[starts] + error + span * 12 * (advance / span - 1) ** 2
            better = total < best[dest]
            best[dest[better]] = total[better]
            back[dest[better]] = starts[better]
        history.append(back)
        cost = best
    source = [n - 1]
    for row in reversed(history):
        source.append(row[source[-1]])
    return np.rint(np.interp(np.arange(n), knots, source[::-1])).astype(int)


def render(folder, video, out):
    if out.exists() or out.with_suffix(".json").exists():
        raise FileExistsError(out)
    masks = case_masks(folder)
    cap = cv2.VideoCapture(str(video))
    frames = []
    centers = []
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS) - 24) > 0.01:
            raise ValueError("expected 24 FPS")
        for truth in masks:
            ok, image = cap.read()
            if not ok or image.shape[:2] != truth.shape or not truth.any():
                raise ValueError("expected video matching the Bob guide")
            mask, count, _ = yellow_regions(image)
            if count != 1:
                raise ValueError("need one clear yellow case per frame")
            centers.append(np.argwhere(mask).mean(axis=0))
            frames.append(image)
        if cap.read()[0]:
            raise ValueError("too many video frames")
    finally:
        cap.release()
    target = np.array([np.argwhere(m).mean(axis=0) for m in masks])
    indices = timing(target, np.array(centers))
    h, w = masks[0].shape
    cmd = [
        ffmpeg_path(),
        "-v",
        "error",
        "-n",
        "-f",
        "rawvideo",
        "-pix_fmt",
        "bgr24",
        "-s",
        f"{w}x{h}",
        "-r",
        "24",
        "-i",
        "-",
        "-an",
        "-c:v",
        "libx264",
        "-crf",
        "13",
        "-pix_fmt",
        "yuv420p",
        "-movflags",
        "+faststart",
        str(out),
    ]
    subprocess.run(
        cmd, input=b"".join(frames[i].tobytes() for i in indices), check=True
    )
    out.with_suffix(".json").write_text(
        json.dumps(
            {
                "source": video.name,
                "source_frames": indices.tolist(),
                "repeats": int((np.diff(indices) == 0).sum()),
            }
        )
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("video", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    render(args.folder, args.video, args.out)
