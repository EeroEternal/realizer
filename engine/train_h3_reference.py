"""Train reference-conditioned memory inside the frozen FL2VA transformer."""

import argparse
import hashlib
import json
from pathlib import Path

import torch
from h3_layers import Branches, actor_mask, local_actor
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from train_h3_head import load_models, prepare
from train_h3_identity import MEAN, STD, channels, identity_loss, unpack, validate_clips


def reference_indices(rows, *, single=False):
    """One representative per expression. Never use validation or test rows."""
    groups = {}
    for i, r in enumerate(rows):
        if r["split"] == "train":
            groups.setdefault(r["emotion"], i)
    if single:
        if "NEU" not in groups:
            raise ValueError("single-reference mode requires a neutral training clip")
        return [groups["NEU"]]
    if len(groups) < 2:
        raise ValueError("need at least two training expressions")
    return list(groups.values())


def face_patches(x, mask, frames):
    """Keep spatial detail by pooling each face quadrant across time."""
    t, h, w = frames
    x = x.reshape(t, h, w, -1).float()
    weights = mask.reshape(t, h, w)
    y, z = torch.meshgrid(
        torch.arange(h, device=x.device),
        torch.arange(w, device=x.device),
        indexing="ij",
    )
    mass = weights.sum((1, 2), keepdim=True).clamp_min(1e-6)
    right = z > (weights * z).sum((1, 2), keepdim=True) / mass
    bottom = y > (weights * y).sum((1, 2), keepdim=True) / mass
    parts = 2 * bottom.long() + right.long()
    pool = torch.stack([weights * (parts == i) for i in range(4)]).flatten(1)
    if not pool.sum(1).all():
        raise ValueError("face too small for four reference patches")
    return (pool / pool.sum(1, keepdim=True)) @ x.flatten(0, 2)


def cache_path(folder, row):
    return folder / (Path(row["video"]).name + ".safetensors")


def cache_metadata(row, root):
    return {
        "model": str(Path(root).resolve()),
        "clip": hashlib.sha256(Path(row["video"]).read_bytes()).hexdigest(),
        "offset": str(row.get("offset", 0)),
        "prompt": row["prompt"],
        "format": "fl2va-320x192-22-v1",
    }


def extract(rows, root, folder):
    folder.mkdir(parents=True, exist_ok=True)
    models = None
    for row in rows:
        path = cache_path(folder, row)
        metadata = cache_metadata(row, root)
        if path.exists():
            with safe_open(path, framework="pt") as f:
                if f.metadata() != metadata:
                    raise ValueError(f"stale cache {path}, choose another directory")
            continue
        if models is None:
            models = load_models(root)
        item = prepare(*models, row)
        save_file(
            {
                k: v.contiguous()
                for k, v in zip(
                    ("clean", "emb", "pos", "tags", "vid", "aud", "txt"),
                    item,
                    strict=True,
                )
            },
            path.with_suffix(".tmp"),
            metadata=metadata,
        )
        path.with_suffix(".tmp").replace(path)


def temporal_error(err, mask, shape):
    """Velocity error differences penalize changes to the target motion, not movement."""
    residual = err.reshape(*shape, -1)
    weight = mask.reshape(*shape)
    pairs = torch.minimum(weight[1:], weight[:-1])
    return (
        residual.diff(dim=0).square().mean(-1) * pairs
    ).sum() / pairs.sum().clamp_min(1e-6)


def run(args):
    from diffusers import AutoencoderKLMiniMaxH3, MiniMaxH3Transformer3DModel

    rows = json.loads(args.manifest.read_text())
    with safe_open(args.grids, framework="pt") as f:
        validate_clips(rows, f.metadata())
    if len({cache_path(args.cache, r) for r in rows}) != len(rows):
        raise ValueError("use unique video names for this cache")
    refs = reference_indices(rows, single=args.single_reference)
    extract(rows, args.root, args.cache)
    device, decoder = "cuda:0", "cuda:1"
    torch.manual_seed(1951)

    def load(cls, folder, where):
        return (
            cls.from_pretrained(
                args.root,
                subfolder=folder,
                local_files_only=True,
                torch_dtype=torch.bfloat16,
            )
            .to(where)
            .eval()
            .requires_grad_(False)
        )

    model = load(MiniMaxH3Transformer3DModel, "transformer", device)
    vae = load(AutoencoderKLMiniMaxH3, "vae", decoder)
    enc = torch.jit.load(str(args.encoder), map_location=decoder).eval()
    for p in enc.parameters():
        p.requires_grad_(False)
    grids = load_file(str(args.grids), device=decoder)
    samples = [load_file(str(cache_path(args.cache, r)), device=device) for r in rows]
    layers = (24, 36, 44)
    branch = Branches(
        model,
        layers,
        32,
        "actor_memory",
        references=4 * len(refs),
        learned_gate=args.learned_gate,
    ).to(device)
    masks = [
        actor_mask(s["pos"][s["vid"]], r["condition"])
        for s, r in zip(samples, rows, strict=True)
    ]

    def forward(i, t):
        s = samples[i]
        g = torch.Generator(device=device).manual_seed(7000 + i)
        clean = s["clean"]
        noise = torch.randn(clean.shape, device=device, generator=g)
        xt = clean * t + noise * (1 - t)
        ids = torch.ones_like(s["tags"])
        ids[s["aud"]] = 0
        if args.learned_gate:
            branch.actor_time = torch.tensor(t, device=device)
        branch.actor = local_actor(s["vid"], masks[i], 0, len(ids))
        v = model(
            hidden_states=xt[None].to(model.dtype),
            audio_hidden_states=torch.randn(
                1, len(s["aud"]), 32, device=device, dtype=model.dtype, generator=g
            ),
            encoder_hidden_states=s["emb"],
            timestep=torch.tensor([0.0, t], device=device),
            timestep_indices=ids,
            token_tags=s["tags"],
            position_ids=s["pos"],
            video_indices=s["vid"],
            audio_indices=s["aud"],
            text_indices=s["txt"],
            return_dict=False,
        )[0][0].float()
        return v - (clean - noise)

    def shape(i):
        s = samples[i]
        return tuple(len(axis.unique()) for axis in s["pos"][s["vid"]].T)

    shapes = [shape(i) for i in range(len(rows))]
    with torch.no_grad():
        for j, i in enumerate(refs):
            handles = []
            for lid in layers:

                def capture(module, inputs, lid=lid, i=i, j=j):
                    patches = face_patches(
                        inputs[0][0][samples[i]["vid"]], masks[i], shapes[i]
                    )
                    branch.branches[str(lid)].references[j * 4 : j * 4 + 4].copy_(
                        patches
                    )

                handles.append(
                    model.transformer_blocks[lid].register_forward_pre_hook(capture)
                )
            try:
                forward(i, 1.0)
            finally:
                for hook in handles:
                    hook.remove()
    print("references", refs, flush=True)
    branch.attach(model)

    def loss(i, t):
        err = forward(i, t)
        w = 1 + 5 * masks[i]
        flow = (err.square().mean(1) * w).sum() / w.sum()
        t0, h, w0 = shapes[i]
        x0 = unpack(samples[i]["clean"] + (1 - t) * err, (1, 24, t0, h * 2, w0 * 2)).to(
            decoder
        )
        z = x0 * channels(vae.config.latents_std, x0) + channels(
            vae.config.latents_mean, x0
        )
        pix = vae.decode(z.to(vae.dtype), return_dict=False)[0].float()
        rgb = (pix * channels(STD, pix) + channels(MEAN, pix)).clamp(0, 1)
        face = identity_loss(
            rgb, grids[f"grid{i}"], grids[f"indices{i}"], enc, grids["reference"]
        ).to(device)
        motion = temporal_error(err, masks[i], shapes[i])
        return torch.stack(
            [
                flow + args.weight * face + args.motion_weight * motion,
                face,
                flow,
                motion,
            ]
        )

    @torch.no_grad()
    def score(split):
        return (
            torch.stack(
                [loss(i, 0.5) for i, r in enumerate(rows) if r["split"] == split]
            )
            .mean(0)
            .tolist()
        )

    opt = torch.optim.AdamW(branch.parameters(), lr=args.lr)
    train = [i for i, r in enumerate(rows) if r["split"] == "train"]
    best = score("validation")
    print("baseline validation", best, flush=True)
    print("baseline test", score("test"), flush=True)
    state = None
    for step, n in enumerate(torch.randperm(len(train)).tolist(), 1):
        opt.zero_grad()
        values = loss(train[n], 0.5 if step % 2 else 0.75)
        values[0].backward()
        norm = torch.nn.utils.clip_grad_norm_(
            branch.parameters(), 1.0, error_if_nonfinite=True
        )
        opt.step()
        if step == 1 or step % 10 == 0:
            print("step", step, values.tolist(), norm.item(), flush=True)
        if step in (len(train) // 2, len(train)):
            metrics = score("validation")
            print("validation", step, metrics, flush=True)
            if metrics[0] < best[0] and metrics[1] < best[1]:
                best = metrics
                state = {
                    k: v.detach().cpu().clone() for k, v in branch.export().items()
                }
    if state is not None:
        branch.branches.load_state_dict(state)
        print("test", score("test"), flush=True)
        save_file(
            state,
            str(args.output),
            metadata={
                "format_version": "realizer-actor-memory-3"
                if args.learned_gate
                else "realizer-actor-memory-2",
                "kind": "actor_memory",
                "partition": "transformer",
                "references": str(4 * len(refs)),
                "layers": ",".join(map(str, layers)),
                "alpha": "32",
            },
        )
    else:
        print("validation did not improve")
    branch.detach()


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    for key in ("manifest", "grids", "encoder", "cache", "output"):
        p.add_argument(key, type=Path)
    p.add_argument("--root", default="/models/MiniMax-H3")
    p.add_argument("--weight", type=float, default=0.25)
    p.add_argument("--learned-gate", action="store_true")
    p.add_argument("--motion-weight", type=float, default=0.0)
    p.add_argument("--lr", type=float, default=0.0003)
    p.add_argument(
        "--single-reference",
        action="store_true",
        help="ablation with one neutral training clip",
    )
    a = p.parse_args()
    if not 0 <= a.motion_weight <= 1:
        p.error("motion weight must be in [0, 1]")
    if a.output.exists():
        p.error("choose a new output")
    run(a)
