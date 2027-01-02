"""Measure paired luma changes at projected wake and boat reflection pixels."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from examples.eval_capture_edit import frames
from realizer.film_capture_camera import FRAMES, HEIGHT, WIDTH


def compare(alpha, dry_guide, wet_guide, dry_video, wet_video):
    """Fit output changes against the reference changes with zero intercept."""
    result = {}
    for name, channel in (("reflection", 0), ("foam", 1)):
        selected = (alpha[..., channel] >= 32) & (alpha[..., 1 - channel] < 32)
        x = wet_guide[selected].astype(float) - dry_guide[selected]
        y = wet_video[selected].astype(float) - dry_video[selected]
        energy = float(np.sum(x * x))
        result[name] = {
            "pixels": len(x),
            "guide_delta": float(x.mean()) if len(x) else None,
            "video_delta": float(y.mean()) if len(y) else None,
            "gain": float(np.sum(x * y) / energy) if energy else None,
        }
    return result


def evaluate(dry, wet, pairs):
    before, after = [json.loads((folder / "manifest.json").read_text())[0] for folder in (dry, wet)]
    if "water_effects" in before or "water_effects" not in after:
        raise ValueError("expected a dry guide followed by a water-effects guide")
    if any(before.get(k) != after.get(k) for k in ("camera", "boat_poses_xyz_yaw_rad", "fps")):
        raise ValueError("water comparison requires matching cameras, routes and frame rates")
    with np.load(wet / "water.npz") as data:
        alpha = data["alpha"]
    if alpha.shape != (FRAMES, HEIGHT, WIDTH, 2):
        raise ValueError("invalid water mask dimensions")
    # Exclude the supplied endpoint images. Decode only one video at a time.
    selected = (alpha[1:-1] >= 32).any(axis=-1)

    def values(path):
        return np.concatenate(
            [
                cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)[mask]
                for frame, mask in zip(frames(path, range(1, FRAMES - 1)), selected, strict=True)
            ]
        )

    weights = alpha[1:-1][selected]
    guides = (values(dry / "guide.mp4"), values(wet / "guide.mp4"))
    return [
        {"dry": str(a), "wet": str(b), **compare(weights, *guides, values(a), values(b))}
        for a, b in pairs
    ]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("dry", type=Path, help="guide folder without water effects")
    parser.add_argument("wet", type=Path, help="same guide with water effects")
    parser.add_argument(
        "--pair", nargs=2, type=Path, action="append", required=True, metavar=("DRY", "WET")
    )
    args = parser.parse_args()
    print(json.dumps(evaluate(args.dry, args.wet, args.pair), indent=2))
