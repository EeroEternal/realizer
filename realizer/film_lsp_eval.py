"""Offline region drift measurements for paired constant-frame-rate FastH3 clips."""

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

import cv2
import numpy as np


@dataclass
class _Error:
    pixels: int = 0
    total: int = 0
    peak: int = 0

    def add(self, error, mask):
        samples = error[mask]
        if samples.size:
            self.pixels += samples.size // 3
            self.total += int(samples.sum())
            self.peak = max(self.peak, int(samples.max()))

    def report(self):
        return {
            "pixels": self.pixels,
            "mae": self.total / (3 * self.pixels) if self.pixels else None,
            "max_abs": self.peak if self.pixels else None,
        }


def _regions(labels, radius):
    target = labels == 1
    surrounding = cv2.dilate(target.astype(np.uint8), None, iterations=radius)
    return {
        "target": target,
        "boundary": (surrounding != 0) & (labels == 0),
        "background": (surrounding == 0) & (labels == 0),
        "protected": labels == 2,
        "occluded": labels == 3,
    }


def _local_file(path, role):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"{role} must be an existing local file: {path}")
    return path.absolute()


def validate_labels(labels, *, start, stop):
    if (
        not isinstance(labels, np.ndarray)
        or labels.dtype != np.uint8
        or labels.ndim != 3
        or not labels.size
        or labels.max() > 3
    ):
        raise ValueError("expected nonempty uint8 labels [T,H,W] in 0..3")
    if not 0 <= start < stop <= len(labels):
        raise ValueError("invalid edit window")


def evaluate(reference, candidate, labels, *, start, stop, radius=2):
    """Measure decoded 8-bit channel errors for a zero-based [start, stop) edit."""
    validate_labels(labels, start=start, stop=stop)
    frames, height, width = labels.shape
    if not 1 <= radius <= max(height, width):
        raise ValueError("invalid boundary radius")

    names = ("target", "boundary", "background", "protected", "occluded", "outside_window")
    errors = {name: _Error() for name in names}
    flicker = _Error()
    previous_boundary = previous_delta = None
    reference = _local_file(reference, "reference")
    candidate = _local_file(candidate, "candidate")
    ref = cv2.VideoCapture()
    other = cv2.VideoCapture()
    try:
        for cap, path in ((ref, reference), (other, candidate)):
            cap.open(str(path))
            if not cap.isOpened():
                raise ValueError(f"cannot open video: {path}")
        fps = ref.get(cv2.CAP_PROP_FPS)
        if not math.isfinite(fps) or fps <= 0 or not math.isclose(
            fps, other.get(cv2.CAP_PROP_FPS), abs_tol=1e-6
        ):
            raise ValueError("expected matching positive frame rates")

        # Container duration can include trailing audio. Count decoded video frames only.
        for index, mask in enumerate(labels):
            ok_a, a = ref.read()
            ok_b, b = other.read()
            if not ok_a or not ok_b:
                raise ValueError(f"video ended early or decode failed at frame {index}")
            if a.shape != (height, width, 3) or b.shape != a.shape:
                raise ValueError(f"frame {index} dimensions must match labels")
            if not start <= index < stop:
                errors["outside_window"].add(cv2.absdiff(a, b), slice(None))
                continue

            delta = cv2.subtract(b, a, dtype=cv2.CV_16S)
            absolute = np.abs(delta)
            regions = _regions(mask, radius)
            for name, region in regions.items():
                errors[name].add(absolute, region)
            boundary = regions["boundary"]
            if previous_boundary is not None:
                overlap = boundary & previous_boundary
                flicker.add(np.abs(delta - previous_delta), overlap)
            previous_boundary, previous_delta = boundary, delta
        if ref.read()[0] or other.read()[0]:
            raise ValueError("decoded extra frames beyond labels")
    finally:
        ref.release()
        other.release()

    return {
        "frames": frames,
        "fps": fps,
        "width": width,
        "height": height,
        "window": [start, stop],
        "radius": radius,
        "regions": {name: error.report() for name, error in errors.items()},
        "boundary_flicker": flicker.report(),
    }


def _sha256(path):
    digest = hashlib.sha256()
    with path.open("rb") as stream:
        for chunk in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("labels", type=Path, help="uint8 .npy [T,H,W]")
    parser.add_argument("--start", required=True, type=int)
    parser.add_argument("--stop", required=True, type=int)
    parser.add_argument("--radius", type=int, default=2)
    parser.add_argument("--seed", required=True, type=int)
    parser.add_argument("--mode", required=True, choices=("replay", "vae", "retake", "local"))
    args = parser.parse_args()
    try:
        labels_path = _local_file(args.labels, "labels")
        report = evaluate(
            args.reference, args.candidate, np.load(labels_path, mmap_mode="r"),
            start=args.start, stop=args.stop, radius=args.radius,
        )
        report.update(seed=args.seed, mode=args.mode, opencv=cv2.__version__)
        report["sha256"] = {
            key: _sha256(getattr(args, key)) for key in ("reference", "candidate", "labels")
        }
    except (EOFError, OSError, ValueError, cv2.error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
