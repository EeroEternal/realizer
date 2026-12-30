"""Paired, fixed-mask residual benchmark on held-out H3 feature caches."""

import argparse
import json
from pathlib import Path

import torch
from h3_refiner import load_refiner, prepare_condition
from safetensors import safe_open
from safetensors.torch import load_file
from train_h3_identity import validate_clips


def follow(box, grid, indices):
    """Translate a fixed-size reference box by the observed aligned crop motion."""
    center = grid.float().mean((1, 2)) / 2
    if not torch.equal(indices.cpu(), torch.arange(22)):
        raise ValueError("need all 22 frames in temporal order")
    size = torch.tensor(box[2:]) - torch.tensor(box[:2])
    origin = torch.tensor(box[:2]) + center - center.mean(0)
    origin = torch.minimum(origin.clamp_min(0), 1 - size)
    return torch.cat([origin, origin + size], dim=1).clamp(0, 1).tolist()


@torch.no_grad()
def evaluate(rows, grids, checkpoint, device, share, split):
    errors = []
    head = None
    with safe_open(grids, framework="pt") as align:
        validate_clips(rows, align.metadata())
        for i, row in enumerate(rows):
            if row["split"] != split:
                continue
            boxes = follow(
                row["condition"]["box"],
                align.get_tensor(f"grid{i}"),
                align.get_tensor(f"indices{i}"),
            )
            data = load_file(row["cache"], device=device)
            x, y = data["x"], data["y"].float()
            if head is None:
                projection = torch.nn.Linear(x.shape[-1], y.shape[-1], device=device)
                kind, head = load_refiner(checkpoint, projection)
                if kind != "face":
                    raise ValueError("expected a face refiner")
            field, frames, _, mapping = prepare_condition(
                "face", {"track_boxes": boxes, "temporal_share": share}, data["pos"]
            )
            if not field.any():
                raise ValueError("empty face mask")

            def mse(delta, y=y, field=field):
                return ((delta - y).square().mean((0, 2)) * field).sum() / field.sum()

            errors.append(
                torch.stack(
                    [
                        mse(head(x, field, frames)),
                        mse(head(x, field, frames, share)),
                        mse(head(x, field, frames, share, mapping)),
                    ]
                )
            )
    if not errors:
        raise ValueError("empty evaluation split")
    loss = torch.stack(errors)
    if not loss.isfinite().all():
        raise ValueError("invalid error")
    return {
        "split": split,
        "count": len(errors),
        "share": share,
        "mse": dict(zip(("no_share", "fixed", "tracked"), loss.mean(0).tolist())),
        "wins_vs_fixed": int((loss[:, 2] < loss[:, 1]).sum()),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path)
    parser.add_argument("grids")
    parser.add_argument("checkpoint")
    parser.add_argument("--device", default="cuda")
    parser.add_argument("--share", type=float, default=0.35)
    parser.add_argument("--split", choices=["validation", "test"], default="validation")
    args = parser.parse_args()
    print(
        json.dumps(
            evaluate(
                json.loads(args.manifest.read_text()),
                args.grids,
                args.checkpoint,
                args.device,
                args.share,
                args.split,
            )
        )
    )
