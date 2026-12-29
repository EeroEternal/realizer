"""Replay a saved SoL IC latent without running the text encoder or DiT."""

import argparse
import json
import sys
import tempfile
import time
from pathlib import Path

from realizer.film_sol import export_shot, framing, probe
from realizer.film_sol_worker import chunk_feed_forward


def load_latent(path):
    import torch

    data = torch.load(path, map_location="cpu", weights_only=True)
    z = data["video_latents"]
    resolutions = {(48, 84): "768p", (90, 160): "2k"}
    if (
        not isinstance(z, torch.Tensor)
        or z.ndim != 4
        or z.shape[:2] != (24, 37)
        or tuple(z.shape[2:]) not in resolutions
        or not z.is_floating_point()
        or not torch.isfinite(z).all()
    ):
        raise ValueError(
            "expected finite normalized H3 IC latents [24,37,48,84] or [24,37,90,160]"
        )
    return z, resolutions[tuple(z.shape[2:])]


def decode(z, weights, engine, chunk):
    import torch
    from ref2va_ic import encode

    base = weights / "base_model"
    if engine == "standard":
        vae = encode.load_vae(base)

        def run():
            return encode.vae_decode(vae, z)
    else:
        from ref2va_ic.fast_vae import FastVAE

        config = json.loads((weights / "config.json").read_text())
        vae = FastVAE(weights / config["components"]["vae_fast"], base, engine=engine)
        if chunk:
            chunk_feed_forward(vae.model, chunk)
        elif not vae.fits(z):
            raise MemoryError(
                "reference VAE estimate exceeds free memory; try --ff-chunk 2"
            )

        def run():
            return vae.decode_frames(z).cpu().numpy()

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    with torch.inference_mode():
        frames = run()
    torch.cuda.synchronize()
    return frames, {
        "engine": engine,
        "ff_chunk": chunk,
        "decode_seconds": round(time.perf_counter() - start, 3),
        "peak_allocated_gib": round(torch.cuda.max_memory_allocated() / 2**30, 2),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "source", type=Path, help="original shot for framing, duration and audio"
    )
    for key in ("latent", "out", "root", "weights"):
        cli.add_argument("--" + key, type=Path, required=True)
    cli.add_argument("--engine", choices=["standard", "ref", "fast"], required=True)
    cli.add_argument(
        "--ff-chunk",
        type=int,
        default=0,
        help="latent time slices per MLP batch (ref only)",
    )
    args = cli.parse_args()
    if (
        args.ff_chunk < 0
        or args.ff_chunk >= 37
        or (args.ff_chunk and args.engine != "ref")
    ):
        cli.error("use --ff-chunk 1..36 with --engine ref only")
    if args.out.exists() or args.out.is_symlink() or args.out.suffix.lower() != ".mp4":
        cli.error("choose an unused MP4 path")
    size, count, start, audio = probe(args.source)
    z, resolution = load_latent(args.latent)
    _, _, target, crop, output = framing(size, resolution)
    sys.path.insert(0, str(args.root.resolve(strict=True)))
    from ref2va_ic.media import write_video

    frames, stats = decode(z, args.weights, args.engine, args.ff_chunk)
    if frames.shape != (124, target[1], target[0], 3):
        raise ValueError(f"unexpected decoded shape {frames.shape}")
    args.out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=args.out.parent) as tmp:
        video = Path(tmp) / "ic.mp4"
        write_video(frames[:count], video)
        dest = export_shot(
            video, args.source, target, crop, output, count, start, audio
        )
        args.out.hardlink_to(dest)
    print(json.dumps(dict(stats, size=output, frames=count, audio=audio is not None)))


if __name__ == "__main__":
    main()
