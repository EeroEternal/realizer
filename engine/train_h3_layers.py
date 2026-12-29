"""Multi-layer FastH3 training. Final manifest row is reserved for validation."""

import argparse
import json
from pathlib import Path

import torch
from h3_camera import token_rays
from h3_layers import Branches, actor_mask, face_weights, local_actor
from h3_objectives import (
    contrast_step,
    feature_loss,
    reverse_path,
    track_grid,
    track_loss,
    trajectory_grid,
)
from safetensors.torch import save_file
from train_h3_head import load_models, prepare


def train(
    pipe,
    text,
    vae,
    model,
    rows,
    out,
    kind,
    rank=16,
    layers=(8, 24, 40),
    steps=24,
    lr=0.0002,
    ff=False,
    size=(320, 192),
    face_weight=1.0,
    feature_weight=0.0,
    direction_weight=0.0,
    track_weight=0.0,
    relative_rays=False,
):
    if relative_rays and kind != "camera":
        raise ValueError("relative rays require camera training")
    width, height = size
    if any(n <= 0 or n % 32 for n in size):
        raise ValueError("size must use positive multiples of 32")
    if kind == "camera" and (ff or 3 * width != 5 * height):
        raise ValueError("camera requires 5:3 frames and no --ff")
    if len(rows) < 2 or Path(out).exists() or steps < 1:
        raise ValueError(
            "need training clips, validation clip, positive steps and new output path"
        )
    if any(
        Path(r["video"]).resolve() == Path(rows[-1]["video"]).resolve()
        for r in rows[:-1]
    ):
        raise ValueError("validation clip reused")
    if kind == "camera" and any("camera" not in r for r in rows):
        raise ValueError("camera poses required")
    memory = kind == "actor_memory"
    if memory and (ff or not 1 < face_weight <= 32):
        raise ValueError("actor memory requires --face-weight > 1 and no --ff")
    if face_weight != 1 and (
        kind not in ("actor", "actor_memory")
        or any("face_box" not in row for row in rows)
    ):
        raise ValueError("face weighting requires actor clips with face_box")
    if not 0 <= direction_weight <= 1 or (direction_weight and kind != "camera"):
        raise ValueError("direction weight requires camera and must be in [0,1]")
    if not 0 <= feature_weight <= 1 or (
        feature_weight and (kind == "camera" or (kind == "actor" and face_weight <= 1))
    ):
        raise ValueError(
            "feature weight requires cinema or a face-weighted actor and must be in [0,1]"
        )
    if not 0 <= track_weight <= 1 or (
        track_weight and (kind != "camera" or any("tracks" not in row for row in rows))
    ):
        raise ValueError("track weight requires camera tracks and must be in [0,1]")
    torch.manual_seed(42)
    model.requires_grad_(False)
    branches = Branches(model, layers, rank, kind, ff).to(model.device)
    optimizer = torch.optim.AdamW(branches.parameters(), lr=lr)
    cache = []
    weights = []
    masks = []
    reversed_rays = []
    mappings = []
    for row in rows:
        item = prepare(pipe, text, vae, model, row, size)
        if track_weight:
            positions = item[2][item[4]]
            mappings.append(
                trajectory_grid(positions, row["trajectory_tracks"])
                if "trajectory_tracks" in row
                else track_grid(positions, row["tracks"])
            )
        if memory:
            mask = actor_mask(
                item[2][item[4]],
                {
                    "box": row["face_box"],
                    "end_box": row.get("end_face_box", row["face_box"]),
                },
            )
            if not mask.any() or (mask > 0).all():
                raise ValueError("actor box must cover part of the video grid")
            masks.append(mask.cpu())
            weight = 1 + (face_weight - 1) * mask
            weights.append((weight / weight.mean()).cpu())
        elif face_weight != 1:
            weights.append(
                face_weights(item[2][item[4]], row["face_box"], face_weight).cpu()
            )
        ray = (
            token_rays(row["camera"], item[2][item[4]], relative=relative_rays)
            if kind == "camera"
            else None
        )
        if direction_weight:
            opposite = token_rays(
                reverse_path(row["camera"]), item[2][item[4]], relative=relative_rays
            )
            if torch.allclose(opposite, ray):
                raise ValueError("direction training requires moving camera paths")
            reversed_rays.append(opposite.cpu())
        cache.append(
            tuple(t.cpu() for t in item) + (ray.cpu() if ray is not None else None,)
        )

    def loss(index, t, seed, reverse=False):
        clean, emb, pos, tags, vid, aud, txt, ray = (
            x.to(model.device) if x is not None else None for x in cache[index]
        )
        if memory:
            branches.actor = local_actor(vid, masks[index].to(vid.device), 0, len(tags))
        branches.camera = (
            vid,
            reversed_rays[index].to(model.device) if reverse else ray,
        )
        g = torch.Generator(device=model.device).manual_seed(seed)
        noise = torch.randn(clean.shape, device=model.device, generator=g)
        xt = clean * t + noise * (1 - t)
        indices = torch.ones_like(tags)
        indices[aud] = 0
        pred = model(
            hidden_states=xt[None].to(model.dtype),
            audio_hidden_states=torch.randn(
                1,
                len(aud),
                pipe.audio_latent_channels,
                device=model.device,
                dtype=model.dtype,
                generator=g,
            ),
            encoder_hidden_states=emb,
            timestep=torch.tensor([0.0, t], device=model.device),
            timestep_indices=indices,
            token_tags=tags,
            position_ids=pos,
            video_indices=vid,
            audio_indices=aud,
            text_indices=txt,
            return_dict=False,
        )[0][0]
        error = (pred.float() - (clean - noise)).square()
        weight = weights[index].to(error.device) if weights else None
        base = (
            (error.mean(dim=-1) * weight).mean() if weight is not None else error.mean()
        )
        if feature_weight or track_weight:
            estimate = xt.float() + (1 - t) * pred.float()
        if track_weight:
            base = base + track_weight * track_loss(estimate, clean, mappings[index])
        if feature_weight:
            base = base + feature_weight * feature_loss(
                "actor" if memory else kind, estimate, clean, weight
            )
        return base

    @torch.no_grad()
    def validate(reverse=False):
        return (
            sum(
                loss(-1, t, 9000 + i, reverse).item()
                for i, t in enumerate((0.25, 0.5, 0.75))
            )
            / 3
        )

    before = best = validate()
    selected = 0
    best_gap = 0.0
    state = None
    print("baseline", before, flush=True)
    checkpointed = model.is_gradient_checkpointing
    try:
        model.enable_gradient_checkpointing()
        branches.attach(model)
        for i in range(steps):
            optimizer.zero_grad(set_to_none=True)
            args = (i % (len(rows) - 1), 0.1 + 0.8 * torch.rand(()).item(), 100 + i)
            if direction_weight:
                contrast_step(
                    lambda a=args: loss(*a),
                    lambda a=args: loss(*a, reverse=True),
                    direction_weight,
                )
            else:
                loss(*args).backward()
            torch.nn.utils.clip_grad_norm_(
                branches.parameters(), 1.0, error_if_nonfinite=True
            )
            optimizer.step()
            if (i + 1) % 5 == 0 or i + 1 == steps:
                score = validate()
                gap = validate(reverse=True) - score if direction_weight else 0.0
                print(kind, i + 1, score, "reverse_gap", gap, flush=True)
                if score < best and (not direction_weight or gap > 0):
                    best_gap = gap
                    best = score
                    selected = i + 1
                    state = {
                        k: v.detach().cpu().clone()
                        for k, v in branches.export().items()
                    }
    finally:
        branches.detach()
        if not checkpointed:
            model.disable_gradient_checkpointing()
    if state:
        save_file(
            state,
            str(out),
            metadata={
                "format_version": "realizer-actor-memory-1"
                if memory
                else (
                    "realizer-camera-relative-1"
                    if relative_rays
                    else "realizer-layers-1"
                ),
                "kind": kind,
                "partition": "transformer",
                "alpha": str(rank),
                "layers": ",".join(map(str, layers)),
            },
        )
    return {
        "kind": kind,
        "baseline": before,
        "best": best,
        "selected_step": selected,
        "reverse_gap": best_gap if direction_weight else None,
        "exported": bool(state),
    }


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("--root", default="/models/MiniMax-H3")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument(
        "--kind", required=True, choices=("actor", "actor_memory", "cinema", "camera")
    )
    p.add_argument("--rank", type=int, choices=(8, 16, 32, 64), default=16)
    p.add_argument("--layers", type=int, nargs="+", default=[8, 24, 40])
    p.add_argument("--steps", type=int, default=24)
    p.add_argument("--lr", type=float, default=0.0002)
    p.add_argument("--face-weight", type=float, default=1.0)
    p.add_argument("--feature-weight", type=float, default=0.0)
    p.add_argument("--direction-weight", type=float, default=0.0)
    p.add_argument("--track-weight", type=float, default=0.0)
    p.add_argument("--relative-rays", action="store_true")
    p.add_argument("--ff", action="store_true")
    p.add_argument("--size", type=int, nargs=2, default=[320, 192])
    opts = vars(p.parse_args())
    manifest = opts.pop("manifest")
    rows = json.loads(manifest.read_text())
    for row in rows:
        row["video"] = str(manifest.parent / row["video"])
    print(json.dumps(train(*load_models(opts.pop("root")), rows=rows, **opts)))


if __name__ == "__main__":
    main()
