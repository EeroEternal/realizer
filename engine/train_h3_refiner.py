"""Train one residual head on cached H3 features. Split by scene before fitting."""

import argparse
import json
from pathlib import Path

import torch
from h3_refiner import make_head, parse_condition, prepare_condition
from safetensors.torch import load_file, save_file


def sample(row, kind, device):
    data = load_file(row["cache"], device=device)
    field, frames, *options = prepare_condition(
        kind, parse_condition(kind, row["condition"]), data["pos"]
    )
    x, y = data["x"], data["y"]
    if x.ndim != 3 or y.shape[:2] != x.shape[:2] or len(field) != x.size(1):
        raise ValueError("expected noise samples on the cached target grid")
    weight = field if kind == "face" else field[:, -1]
    if not weight.any():
        raise ValueError("empty training mask")
    return x, y.float(), field, frames, weight / weight.sum(), *options


def face_drift(delta, frames, weight):
    """Penalize coherent shifts and flicker in the face residual, not background."""
    z = delta.reshape(len(delta), frames, -1, delta.size(-1))
    w = weight.reshape(frames, -1)
    mass = w.sum(-1)
    means = (z * w[None, :, :, None]).sum(2) / mass.clamp_min(1e-8)[None, :, None]
    coherent = (means.square().mean((0, 2)) * mass).sum()
    pairs = torch.minimum(mass[1:], mass[:-1])
    jitter = (means.diff(dim=1).square().mean((0, 2)) * pairs).sum()
    return coherent + jitter


def loss(head, batch, drift=0.0):
    x, y, field, frames, weight, *options = batch
    delta = head(x, field, frames, *options)
    mse = ((delta - y).square().mean((0, 2)) * weight).sum()
    if not drift:
        return mse
    return mse + drift * face_drift(delta, frames, weight)


def train(rows, kind, rank, steps, device, path, *, drift=0.0):
    if not 0 <= drift < float("inf") or (drift and kind != "face"):
        raise ValueError(
            "face drift requires a face head and a finite nonnegative weight"
        )
    groups = {}
    for split in ("train", "validation", "test"):
        groups[split] = [sample(r, kind, device) for r in rows if r["split"] == split]
        if not groups[split]:
            raise ValueError(f"missing {split} samples")
    if len({Path(r["cache"]).resolve() for r in rows}) != len(rows):
        raise ValueError("duplicate feature cache")
    x, y = groups["train"][0][:2]
    head = make_head(kind, x.size(-1), y.size(-1), rank).to(device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.0005)

    def score(split):
        return torch.stack(
            [
                loss(head, batch, drift if split != "test" else 0)
                for batch in groups[split]
            ]
        ).mean()

    with torch.no_grad():
        baseline = best = score("validation").item()
        test = score("test").item()
    state, step = None, 0
    for i in range(1, steps + 1):
        opt.zero_grad()
        score("train").backward()
        opt.step()
        with torch.no_grad():
            err = score("validation").item()
            if err < best:
                state = {
                    k: v.detach().cpu().clone() for k, v in head.state_dict().items()
                }
                step, best = i, err
    result = {
        "kind": kind,
        "face_drift": drift,
        "validation_base": baseline,
        "validation": best,
        "step": step,
        "test_base": test,
    }
    if state is not None:
        head.load_state_dict(state)
        with torch.no_grad():
            result["test"] = score("test").item()
        save_file(
            state,
            str(path),
            metadata={
                "format_version": "realizer-refiner-1",
                "partition": "transformer",
                "kind": kind,
                "rank": str(rank),
            },
        )
    return result


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("kind", choices=["face", "motion", "camera"])
    p.add_argument("manifest", type=Path)
    p.add_argument("output", type=Path)
    p.add_argument(
        "--extract-root", help="extract fresh caches from videos with a local H3 model"
    )
    p.add_argument("--face-drift", type=float, default=0.0)
    p.add_argument("--rank", type=int, default=16)
    p.add_argument("--steps", type=int, default=80)
    p.add_argument("--device", default="cuda:0")
    args = p.parse_args()
    torch.manual_seed(1951)
    if args.output.exists():
        p.error("choose a new checkpoint path")
    rows = json.loads(args.manifest.read_text())
    if args.extract_root:
        from train_h3_head import features, load_models

        if any(Path(row["cache"]).exists() for row in rows):
            p.error("extraction requires new cache paths")
        models = load_models(args.extract_root)
        for i, row in enumerate(rows):
            torch.manual_seed(180 + i)
            save_file(features(*models, row, return_grid=True), row["cache"])
        del models
        torch.manual_seed(1951)
    print(
        json.dumps(
            train(
                rows,
                args.kind,
                args.rank,
                args.steps,
                args.device,
                args.output,
                drift=args.face_drift,
            )
        )
    )
