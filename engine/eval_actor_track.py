"""Check H3 actor masks on intermediate frames withheld from a rehearsal track."""

import argparse
import json
from pathlib import Path

import torch
from h3_layers import actor_mask


def evaluate(boxes, *, stride=4, height=34, width=60, device="cpu"):
    if stride < 2 or min(height, width) < 1 or len(boxes) <= stride:
        raise ValueError("need a positive grid and at least one complete interval")
    # Only use complete intervals so the sparse track has uniform key times.
    count = 1 + (len(boxes) - 1) // stride * stride
    boxes = boxes[:count]
    pos = torch.cartesian_prod(
        torch.arange(count), torch.arange(height), torch.arange(width)
    ).to(device)
    held = torch.arange(count, device=device) % stride != 0

    def mask(spec):
        return actor_mask(pos, spec).view(count, -1)[held]

    truth = mask({"track_boxes": boxes})
    if not (truth.sum(1) > 0).all():
        raise ValueError("some faces have no token centers on this grid")

    def measure(spec):
        weights = mask(spec)
        overlap = torch.minimum(weights, truth).sum()
        coverage = overlap / truth.sum()
        spill = weights[truth == 0].sum() / weights.sum().clamp_min(1e-8)
        return {"outside_fraction": spill.item(), "coverage": coverage.item()}

    return {
        "held_frames": int(held.sum()),
        "endpoints": measure({"box": boxes[0], "end_box": boxes[-1]}),
        "tracked": measure({"track_boxes": boxes[::stride]}),
    }


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("reports", type=Path, nargs="+")
    cli.add_argument("--device", default="cpu")
    args = cli.parse_args()
    for path in args.reports:
        region = json.loads(path.read_text())["actor_region"]
        print(path.name, evaluate(region["track_boxes"], device=args.device))
