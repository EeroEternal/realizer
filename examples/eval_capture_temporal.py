"""Compare adjacent decoded frames on the same reprojected, measured surfaces."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from realizer.film_capture_camera import FPS, FRAMES, HEIGHT, WIDTH
from realizer.film_capture_lock import DetailHistory, StaticLock, depth_interior


def accumulate(target, source, totals):
    """Warp one neighbor into the target camera on their shared depth support."""
    y, x = np.nonzero(target.depth)
    valid, u, v, _ = StaticLock.project(target.projection, target.depth, source, y, x)
    y, x = y[valid], x[valid]
    coords = np.zeros((*target.depth.shape, 2), np.float32)
    coords[y, x, 0], coords[y, x, 1] = u, v
    for n, band in enumerate(target.residual):
        warped = cv2.remap(source.residual[n], coords, None, cv2.INTER_LINEAR)
        totals[n, 0] += np.abs(band[y, x] - warped[y, x]).sum(dtype=np.float64)
        totals[n, 1] += np.abs(band[y, x]).sum(dtype=np.float64)
    return len(y)


def evaluate(sequence, videos):
    info = json.loads(sequence.read_text())
    count = info["frames"]
    if info["fps"] != FPS or count != 1 + (FRAMES - 1) * len(info["segments"]):
        raise ValueError("invalid sequence timing")
    geometry = StaticLock(sequence.parent, 0, 1)
    # Share the reprojection between all variants, independent of their locked regions.
    previous = None
    totals = np.zeros((len(videos), 2), np.float64)
    reverse = np.zeros_like(totals)
    samples = reverse_samples = 0
    with ExitStack() as stack:
        captures = []
        for video in videos:
            cap = cv2.VideoCapture(str(video))
            stack.callback(cap.release)
            if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), FPS):
                raise ValueError(f"invalid video or frame rate: {video}")
            captures.append(cap)
        for index in range(count):
            _, projection, depth = geometry.locate(index)
            interior = depth_interior(depth)
            bands = []
            for n, cap in enumerate(captures):
                ok, image = cap.read()
                if not ok or image.shape != (HEIGHT, WIDTH, 3):
                    raise ValueError(f"invalid frame {index} in {videos[n]}")
                gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
                band = cv2.Laplacian(gray, cv2.CV_32F)
                bands.append(band)
            current = DetailHistory(
                index, projection, np.where(interior, depth, 0), np.stack(bands)
            )
            if previous is not None:
                samples += accumulate(current, previous, totals)
                reverse_samples += accumulate(previous, current, reverse)
            previous = current
        if any(cap.grab() for cap in captures):
            raise ValueError("too many frames")
    if not samples:
        raise ValueError("no common measured surfaces")
    result = {
        str(video): {
            "samples": samples,
            "aligned_laplacian_mae": error / samples,
            "mean_absolute_laplacian": energy / samples,
            "relative_error": error / energy if energy else None,
        }
        for video, (error, energy) in zip(videos, totals, strict=True)
    }
    for i, video in enumerate(videos):
        error, energy = totals[i] + reverse[i]
        result[str(video)].update(
            reverse_samples=reverse_samples,
            reverse_mae=reverse[i, 0] / reverse_samples if reverse_samples else None,
            symmetric_mae=error / (samples + reverse_samples),
            symmetric_relative_error=error / energy if energy else None,
        )
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    args = parser.parse_args()
    print(json.dumps(evaluate(args.sequence, args.videos), indent=2))
