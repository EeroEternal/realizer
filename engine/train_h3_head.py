"""Experimental H3 projection LoRA on cached video flow residuals. Requires the engine environment."""

import argparse
import json
from pathlib import Path

import torch
from safetensors.torch import save_file

CLIP_FRAMES = 22


@torch.no_grad()
def clip_pixels(row, size):
    import cv2

    width, height = size
    cap = cv2.VideoCapture(row["video"])
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, row.get("offset", 0))
        frames = []
        for _ in range(CLIP_FRAMES):
            ok, img = cap.read()
            if not ok:
                raise ValueError("need 22 consecutive frames")
            h, w = img.shape[:2]
            if "camera" in row and w * height != h * width:
                raise ValueError("camera footage must match the training aspect ratio")
            s = max(width / w, height / h)
            img = cv2.resize(
                img, (round(w * s), round(h * s)), interpolation=cv2.INTER_AREA
            )
            y, x = (img.shape[0] - height) // 2, (img.shape[1] - width) // 2
            frames.append(
                torch.from_numpy(
                    cv2.cvtColor(img[y : y + height, x : x + width], cv2.COLOR_BGR2RGB)
                )
            )
    finally:
        cap.release()
    return torch.stack(frames).permute(3, 0, 1, 2)[None]


@torch.no_grad()
def encode_clip(vae, row, size, pixel_mean, pixel_std):
    from diffusers.modular_pipelines.minimax_h3.encoders import encode_vae_condition

    pixels = clip_pixels(row, size).to(vae.device)
    return encode_vae_condition(vae, pixels, pixel_mean, pixel_std)


@torch.no_grad()
def prepare(pipe, text, vae, model, row, size=(320, 192)):
    from diffusers.modular_pipelines.minimax_h3.before_denoise import (
        MiniMaxH3PrepareLayoutStep,
        patchify_video_latents,
    )
    from diffusers.modular_pipelines.minimax_h3.encoders import (
        get_qwen3vl_prompt_embeds,
    )

    device = model.device
    ids = pipe.tokenizer(row["prompt"], add_special_tokens=False)["input_ids"]
    emb = get_qwen3vl_prompt_embeds(
        text,
        pipe.processor,
        ids,
        {},
        text_encoder_layer=50,
        device=text.device,
        dtype=text.dtype,
    ).to(device)
    clean = encode_clip(vae, row, size, pipe.pixel_mean, pipe.pixel_std)
    layout = MiniMaxH3PrepareLayoutStep.build_packed_sequence(
        torch.full((len(ids),), pipe.text_tag),
        *clean.shape[-3:],
        round(CLIP_FRAMES * 40 / 24),
        pipe.patch_size,
        pipe.audio_channels,
        pipe.audio_tag,
        pipe.video_tag,
    )
    pos, tags, vid, aud, txt = [v.to(device) for v in layout[:5]]
    clean = patchify_video_latents(clean, pipe.patch_size).to(device)
    return clean, emb, pos, tags, vid, aud, txt


@torch.no_grad()
def features(pipe, text, vae, model, row, *, return_grid=False):
    device = model.device
    clean, emb, pos, tags, vid, aud, txt = prepare(pipe, text, vae, model, row)
    cached = []

    def capture(module, inputs):
        cached.append(inputs[0][0].index_select(0, vid).float())

    hook = model.proj_out.register_forward_pre_hook(capture)
    targets = []
    try:
        for t in (0.25, 0.5, 0.75):
            noise = torch.randn_like(clean)
            xt = clean * t + noise * (1 - t)
            # Audio is an unconditioned noise stream at t=0. Text follows video.
            indices = torch.ones_like(tags)
            indices[aud] = 0
            velocity = model(
                hidden_states=xt[None].to(model.dtype),
                audio_hidden_states=torch.randn(
                    1,
                    len(aud),
                    pipe.audio_latent_channels,
                    device=device,
                    dtype=model.dtype,
                ),
                encoder_hidden_states=emb,
                timestep=torch.tensor([0.0, t], device=device),
                timestep_indices=indices,
                token_tags=tags,
                position_ids=pos,
                video_indices=vid,
                audio_indices=aud,
                text_indices=txt,
                return_dict=False,
            )[0][0]
            targets.append(clean - noise - velocity.float())
    finally:
        hook.remove()
    if return_grid:
        return {
            "x": torch.stack(cached).bfloat16(),
            "y": torch.stack(targets),
            "pos": pos[vid],
        }
    pair = torch.cat(cached), torch.cat(targets)
    if "camera" in row:
        from h3_camera import token_rays

        return (*pair, token_rays(row["camera"], pos[vid]).repeat(len(cached), 1))
    return pair


def fit(samples, rank, kind, out):
    x, y = [torch.cat(t) for t in zip(*samples[:-1])]
    vx, vy = samples[-1]
    a = torch.nn.Linear(x.shape[1], rank, bias=False, device=x.device)
    b = torch.nn.Linear(rank, y.shape[1], bias=False, device=x.device)
    torch.nn.init.zeros_(b.weight)
    optimizer = torch.optim.AdamW([*a.parameters(), *b.parameters()], lr=0.0005)
    baseline = best = vy.square().mean().item()
    state = None
    for _ in range(100):
        optimizer.zero_grad()
        loss = (b(a(x)) - y).square().mean()
        loss.backward()
        optimizer.step()
        with torch.no_grad():
            error = (b(a(vx)) - vy).square().mean().item()
            if error < best:
                best = error
                state = {
                    f"proj_out.lora_{key}.default.weight": m.weight.detach()
                    .cpu()
                    .clone()
                    for key, m in zip("AB", (a, b))
                }
    if state is not None:
        save_file(
            state,
            str(out),
            metadata={
                "alpha": str(rank),
                "kind": kind,
                "partition": "transformer",
                "format_version": "realizer-head-1",
            },
        )
    return {
        "validation_before": baseline,
        "validation_after": best,
        "exported": state is not None,
    }


def train(pipe, text, vae, model, rows, rank, kind, out):
    if len(rows) < 2 or Path(out).exists():
        raise ValueError("need training and validation clips and a new output path")
    if any(
        Path(r["video"]).resolve() == Path(rows[-1]["video"]).resolve()
        for r in rows[:-1]
    ):
        raise ValueError("last clip must be separate for validation")
    torch.manual_seed(42)
    samples = [features(pipe, text, vae, model, r) for r in rows]
    if kind == "camera":
        from h3_camera import fit_camera

        return fit_camera(samples, rank, out)
    return fit(samples, rank, kind, out)


def load_models(root):
    from diffusers import (
        AutoencoderKLMiniMaxH3,
        MiniMaxH3ModularPipeline,
        MiniMaxH3Transformer3DModel,
    )
    from transformers import Qwen3VLForConditionalGeneration

    def load(cls, folder, device):
        return (
            cls.from_pretrained(
                root,
                subfolder=folder,
                local_files_only=True,
                torch_dtype=torch.bfloat16,
            )
            .to(device)
            .eval()
        )

    pipe = MiniMaxH3ModularPipeline.from_pretrained(root, local_files_only=True)
    pipe.load_components(names=["tokenizer", "processor"], dtype=torch.bfloat16)
    text = load(Qwen3VLForConditionalGeneration, "text_encoder", "cuda:1")
    vae = load(AutoencoderKLMiniMaxH3, "vae", "cuda:1")
    model = load(MiniMaxH3Transformer3DModel, "transformer", "cuda:0")
    return pipe, text, vae, model


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("manifest", type=Path)
    cli.add_argument("--root", default="/models/MiniMax-H3")
    cli.add_argument("--rank", type=int, choices=(8, 16), default=8)
    cli.add_argument("--kind", choices=("actor", "cinema", "camera"), required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()

    pipe, text, vae, model = load_models(args.root)
    print(
        json.dumps(
            train(
                pipe,
                text,
                vae,
                model,
                json.loads(args.manifest.read_text()),
                args.rank,
                args.kind,
                args.out,
            )
        )
    )


if __name__ == "__main__":
    main()
