"""Fine-tune a face residual head through the frozen FL2VA decoder and SFace."""

import argparse
import json
from pathlib import Path

import torch
from h3_refiner import load_refiner
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from torch.nn import functional as F
from train_h3_head import clip_pixels
from train_h3_refiner import face_drift, sample

MEAN = (0.485, 0.456, 0.406)
STD = (0.229, 0.224, 0.225)


def unpack(rows, shape):
    b, c, t, h, w = shape
    return (
        rows.reshape(b, t, h // 2, w // 2, c, 2, 2)
        .permute(0, 4, 1, 2, 5, 3, 6)
        .reshape(shape)
    )


def aligned_crops(pixels, grid, indices):
    frames = pixels[0].transpose(0, 1).index_select(0, indices)
    return F.grid_sample(frames, grid, align_corners=False)


def edge_loss(predicted, target, grid):
    """Match signed luminance gradients without rewarding noise or padded borders."""
    weights = predicted.new_tensor([0.299, 0.587, 0.114])[None, :, None, None]
    error = ((predicted - target) * weights).sum(1)
    valid = (grid.abs() < 1).all(-1)
    total = error.new_zeros(())
    count = error.new_zeros(())
    for axis in (1, 2):
        a, b = valid.unfold(axis, 2, 1).unbind(-1)
        mask = a & b
        total = total + (error.diff(dim=axis).abs() * mask).sum()
        count = count + mask.sum()
    return total / count.clamp_min(1)


def identity_loss(pixels, grid, indices, encoder, reference):
    crops = aligned_crops(pixels, grid, indices)
    return feature_distance(encoder(crops), reference)


def feature_distance(embeddings, reference):
    """Compare each valid crop with a shared portrait or its aligned target."""
    if (
        embeddings.ndim != 2
        or not len(embeddings)
        or reference.shape not in (embeddings.shape[1:], embeddings.shape)
    ):
        raise ValueError("expected one portrait or one embedding per aligned frame")
    distance = 1 - F.cosine_similarity(embeddings, reference.detach(), dim=1)
    return (
        0.75 * distance.mean()
        + 0.25 * distance.topk(max(1, len(distance) // 4)).values.mean()
    )


def channels(values, x):
    return torch.as_tensor(values, device=x.device, dtype=torch.float32).view(
        1, -1, 1, 1, 1
    )


def objective(
    head,
    batch,
    vae,
    encoder,
    ref,
    k,
    identity_weight,
    edge_weight=0.0,
    paired_share=None,
):
    (x, y, mask, frames, w, *options), clean, grid, indices, target, *paired = batch
    delta = head(x[k : k + 1], mask, frames, *options)
    err = delta - y[k : k + 1]
    flow = (err.square().mean((0, 2)) * w).sum()
    # Cached y is true velocity minus base velocity. H3 integrates towards t=1.
    t = (0.25, 0.5, 0.75)[k]
    x0 = clean + (1 - t) * unpack(err, clean.shape)
    z = x0 * channels(vae.config.latents_std, x0) + channels(
        vae.config.latents_mean, x0
    )
    decoded = vae.decode(z.to(vae.dtype), return_dict=False)[0].float()
    rgb = (decoded * channels(STD, z) + channels(MEAN, z)).clamp(0, 1)
    crops = aligned_crops(rgb, grid, indices)
    features = encoder(crops)
    face = feature_distance(features, ref)
    identity = face
    metrics = [face, flow]
    total = flow + 12 * face_drift(delta, frames, w)
    if edge_weight:
        edge = edge_loss(crops, target, grid)
        total = total + edge_weight * edge
        metrics.append(edge)
    if paired_share is not None:
        matched = feature_distance(features, paired[0])
        identity = torch.lerp(face, matched, paired_share)
        metrics.append(matched)
    return (total + identity_weight * identity, *metrics)


def validate_clips(rows, metadata):
    clips = [[r["video"], r.get("offset", 0)] for r in rows]
    if json.loads((metadata or {}).get("clips", "null")) != clips:
        raise ValueError(
            "alignment grid does not match manifest video order and offsets"
        )
    if len({Path(r["cache"]).resolve() for r in rows}) != len(rows):
        raise ValueError("duplicate caches")
    splits = {}
    for r in rows:
        video = Path(r["video"]).resolve()
        if splits.setdefault(video, r["split"]) != r["split"]:
            raise ValueError("same video in multiple splits")
    if set(splits.values()) != {"train", "validation", "test"}:
        raise ValueError("need train, validation and test clips")


def run(a):
    from diffusers import AutoencoderKLMiniMaxH3
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

    rows = json.loads(a.manifest.read_text())
    with safe_open(a.grids, framework="pt") as f:
        validate_clips(rows, f.metadata())
    device = a.device
    vae = (
        AutoencoderKLMiniMaxH3.from_pretrained(
            a.root, subfolder="vae", local_files_only=True, torch_dtype=torch.bfloat16
        )
        .to(device)
        .eval()
        .requires_grad_(False)
    )
    encoder = torch.jit.load(str(a.encoder), map_location=device).eval()
    for param in encoder.parameters():
        param.requires_grad_(False)
    grids = load_file(str(a.grids), device=device)
    groups = {"train": [], "validation": [], "test": []}
    for i, r in enumerate(rows):
        data = sample(r, "face", device)
        pixels = clip_pixels(r, (320, 192)).to(device)
        with torch.no_grad():
            clean = encode_vae_condition(vae, pixels, MEAN, STD).to(device)
        grid, indices = grids[f"grid{i}"], grids[f"indices{i}"]
        target = (
            aligned_crops(pixels.float() / 255, grid, indices)
            if a.edge_weight or a.paired_share is not None
            else None
        )
        paired = ()
        if a.paired_share is not None:
            with torch.no_grad():
                paired = (encoder(target),)
        groups[r["split"]].append(
            (data, clean, grid, indices, target if a.edge_weight else None, *paired)
        )
    x, y = groups["train"][0][0][:2]
    projection = torch.nn.Linear(x.size(-1), y.size(-1), device=device)
    kind, head = load_refiner(a.initial, projection)
    if kind != "face":
        raise ValueError("expected face weights")
    head.requires_grad_(True)
    opt = torch.optim.AdamW(head.parameters(), lr=a.lr)

    def evaluate(batch, k):
        return objective(
            head,
            batch,
            vae,
            encoder,
            grids["reference"],
            k,
            a.identity_weight,
            a.edge_weight,
            a.paired_share,
        )

    @torch.no_grad()
    def score(split):
        return (
            torch.stack(
                [
                    torch.stack(evaluate(batch, k))
                    for batch in groups[split]
                    for k in (1, 2)
                ]
            )
            .mean(0)
            .tolist()
        )

    best = score("validation")
    print("initial validation", best, "initial test", score("test"), flush=True)
    state = None
    generator = torch.Generator().manual_seed(1951)
    count = len(groups["train"])
    for i in range(a.steps):
        opt.zero_grad()
        if i % count == 0:
            order = torch.randperm(count, generator=generator).tolist()
        batch = groups["train"][order[i % count]]
        loss, face, _flow, *detail = evaluate(batch, 1 + (i // count) % 2)
        if i == 0:
            if a.edge_weight:
                edge_grad = torch.autograd.grad(
                    detail[0], head.expand.weight, retain_graph=True
                )[0].norm()
                print("edge gradient", edge_grad.item(), flush=True)
                if not edge_grad.isfinite() or edge_grad <= 0:
                    raise ValueError("no edge gradient")
            grad = torch.autograd.grad(face, head.expand.weight, retain_graph=True)[
                0
            ].norm()
            print("identity gradient", grad.item(), flush=True)
            if not grad.isfinite() or grad <= 0:
                raise ValueError("no identity gradient")
        loss.backward()
        torch.nn.utils.clip_grad_norm_(head.parameters(), 1.0, error_if_nonfinite=True)
        opt.step()
        if (i + 1) % a.validate_every == 0 or i + 1 == a.steps:
            metrics = score("validation")
            print("step", i + 1, "validation", metrics, flush=True)
            if (
                metrics[0] < best[0]
                and metrics[1] < best[1]
                and (not a.edge_weight or metrics[3] <= best[3])
                and (not a.paired_share or metrics[-1] <= best[-1])
            ):
                best = metrics
                state = {
                    key: v.detach().cpu().clone()
                    for key, v in head.state_dict().items()
                }
    if state is not None:
        head.load_state_dict(state)
        print("final test", score("test"), flush=True)
        save_file(
            state,
            str(a.output),
            metadata={
                "kind": "face",
                "partition": "transformer",
                "rank": str(head.reduce.out_features),
                "format_version": "realizer-refiner-1",
                "identity_weight": str(a.identity_weight),
                "edge_weight": str(a.edge_weight),
                "paired_share": str(a.paired_share or 0.0),
            },
        )
    else:
        print("validation did not improve, retaining initial weights")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "encoder", "grids", "initial", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--root", default="/models/MiniMax-H3")
    p.add_argument("--device", default="cuda:0")
    p.add_argument("--identity-weight", type=float, default=0.1)
    p.add_argument("--edge-weight", type=float, default=0.0)
    p.add_argument(
        "--paired-share",
        type=float,
        help="fraction of identity loss from aligned source frames, 0 reports only",
    )
    p.add_argument("--lr", type=float, default=0.00005)
    p.add_argument("--steps", type=int, default=16)
    p.add_argument("--validate-every", type=int, default=4)
    a = p.parse_args()
    if a.paired_share is not None and not 0 <= a.paired_share < 1:
        p.error("paired share must be in [0, 1)")
    if not 0 <= a.edge_weight < float("inf"):
        p.error("edge weight must be finite and nonnegative")
    if a.validate_every < 1:
        p.error("validation interval must be positive")
    if a.output.exists() or a.steps < 1 or not 0 < a.identity_weight < float("inf"):
        p.error("need positive steps, identity weight and new output")
    run(a)
