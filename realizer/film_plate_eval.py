"""Measure motion agreement inside a Blender movie plate, independently of static tracks."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def plate_motion(reference, video, coverage):
    """Compare optical flow only where the reference moves and both masks are interior."""
    masks = np.asarray(coverage, dtype=np.float32)
    if (
        masks.ndim != 3
        or not masks.size
        or len(masks) < 2
        or not np.isfinite(masks).all()
        or masks.min() < 0
        or masks.max() > 1
    ):
        raise ValueError("invalid movie plate coverage")
    ref = cv2.VideoCapture(str(reference))
    candidate = cv2.VideoCapture(str(video))
    try:
        frames = int(ref.get(cv2.CAP_PROP_FRAME_COUNT))
        if frames < len(masks) or frames != int(
            candidate.get(cv2.CAP_PROP_FRAME_COUNT)
        ):
            raise ValueError("expected matching frame counts")
        if abs(ref.get(cv2.CAP_PROP_FPS) - candidate.get(cv2.CAP_PROP_FPS)) > 0.01:
            raise ValueError("expected matching frame rates")
        bins = np.rint(np.linspace(0, len(masks) - 1, frames)).astype(int)
        errors = []
        previous = prior_mask = None
        for index in bins:
            images = []
            for cap in (ref, candidate):
                ok, image = cap.read()
                if not ok or image.shape[:2] != (
                    masks.shape[1] * 32,
                    masks.shape[2] * 32,
                ):
                    raise ValueError("video and movie plate grid differ")
                images.append(
                    cv2.resize(
                        cv2.cvtColor(image, cv2.COLOR_BGR2GRAY),
                        None,
                        fx=0.5,
                        fy=0.5,
                        interpolation=cv2.INTER_AREA,
                    )
                )
            mask = (
                cv2.resize(
                    masks[index], None, fx=16, fy=16, interpolation=cv2.INTER_LINEAR
                )
                > 0.99
            )
            if previous is not None:
                region = mask & prior_mask
                if region.any():
                    flows = [
                        2
                        * cv2.calcOpticalFlowFarneback(
                            a, b, None, 0.5, 3, 15, 3, 5, 1.2, 0
                        )
                        for a, b in zip(previous, images, strict=True)
                    ]
                    # Select the same moving reference pixels for every candidate.
                    moving = region & (np.linalg.norm(flows[0], axis=-1) > 2)
                    if moving.sum() >= 64:
                        errors.append(
                            np.linalg.norm(flows[0][moving] - flows[1][moving], axis=-1)
                        )
            previous, prior_mask = images, mask
        return {
            "intervals": len(errors),
            "samples": sum(map(len, errors)),
            "mean_flow_error_px": float(np.concatenate(errors).mean())
            if errors
            else None,
        }
    finally:
        ref.release()
        candidate.release()


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("videos", nargs="+", type=Path)
    cli.add_argument("--row", type=int, default=-1)
    args = cli.parse_args()
    row = json.loads(args.manifest.read_text())[args.row]
    print(
        json.dumps(
            {
                str(path): plate_motion(
                    args.manifest.parent / row["video"], path, row["plate_coverage"]
                )
                for path in args.videos
            },
            indent=2,
        )
    )
