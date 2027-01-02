"""Benchmark a MAGI-2 Case A prefix or render all 16 steps with --output."""

import argparse
import hashlib
import sys
import time
from contextlib import contextmanager
from pathlib import Path


class PrefixComplete(Exception):
    pass


class Probe:
    """Measure full denoiser calls and fingerprint the last prediction."""

    def __init__(self, session, count, devices, reference=None):
        self.reference = reference
        self.session = session
        self.count = count
        self.devices = devices

    @contextmanager
    def open(self, *args, **kwargs):
        import torch

        with self.session.open(*args, **kwargs) as model:

            def predict(*inputs, **options):
                start = time.perf_counter()
                result = model(*inputs, **options)
                for i in range(self.devices):
                    torch.cuda.synchronize(i)
                elapsed = time.perf_counter() - start
                self.count -= 1
                peaks = [
                    round(torch.cuda.max_memory_allocated(i) / 2**30, 2)
                    for i in range(self.devices)
                ]
                print(f"forward_seconds={elapsed:.3f} peak_GiB={peaks}", flush=True)
                if self.count == 0:
                    if not torch.isfinite(result).all().item():
                        raise FloatingPointError("Nonfinite prediction")
                    raw = result.contiguous().view(torch.uint8).cpu().numpy()
                    print(
                        "prediction_sha256", hashlib.sha256(raw).hexdigest(), flush=True
                    )
                    if self.reference is not None:
                        if not self.reference:
                            self.reference.update(inputs=inputs, output=result)
                            compare("single_repeat", result, model(*inputs))
                        else:
                            target = self.reference["output"]
                            compare("four_trajectory", target, result)
                            compare(
                                "four_same_input",
                                target,
                                model(*self.reference["inputs"]),
                            )
                    raise PrefixComplete
                return result

            predict.cache = model.cache
            yield predict


def compare(label, reference, result):
    import torch
    from backend.sampler import lengths

    frames, audio = lengths(5.0, 12.5)
    video = frames * 30 * 53

    for name, rows, width in [
        ("video", slice(0, video), 48),
        ("audio", slice(video, video + audio), 64),
    ]:
        ref = reference[rows, :width].double()
        pred = result[rows, :width].double()
        delta = (pred - ref).abs()
        cosine = torch.nn.functional.cosine_similarity(
            ref.flatten(), pred.flatten(), dim=0
        )
        print(
            label,
            name,
            "mae",
            delta.mean().item(),
            "max",
            delta.max().item(),
            "cos",
            cosine.item(),
            flush=True,
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--wrapper", type=Path, required=True)
    parser.add_argument("--weights", type=Path, required=True)
    parser.add_argument("--image", type=Path, required=True)
    parser.add_argument("--prompt-file", type=Path, required=True)
    length = parser.add_mutually_exclusive_group()
    length.add_argument("--prefix", type=int, choices=range(1, 17), default=3)
    length.add_argument("--output", type=Path)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--four", action="store_true")
    mode.add_argument("--compare", action="store_true")
    args = parser.parse_args()
    if args.output and (args.compare or args.output.exists()):
        parser.error(
            "--output requires a new path and cannot be combined with --compare"
        )
    sys.path.insert(0, str(args.wrapper.resolve()))
    import numpy as np
    import torch
    from backend.media import encode_frame
    from backend.memory import plan_clip, requested_limits
    from backend.sampler import lengths
    from backend.session import WeightSession
    from backend.text import encode_text
    from magi2_four_gpu import FourGpuSession
    from PIL import Image

    devices = 4 if args.four or args.compare else 1
    if torch.cuda.device_count() != devices:
        parser.error(f"Set CUDA_VISIBLE_DEVICES to expose {devices} GPU(s)")
    device = torch.device("cuda:0")
    weights = args.weights.resolve()
    root = weights / "MAGI-2-NVFP4"
    started = time.perf_counter()
    prompt = args.prompt_file.read_text().strip()
    text = encode_text(
        weights / "Qwen3.5-27B-Q4_K_M.gguf", prompt, device, roots=[weights]
    )
    with Image.open(args.image) as image:
        pixels = np.asarray(image.convert("RGB"), dtype=np.float32) / 255
    first = encode_frame(
        weights / "Wan2.2_VAE.pth", torch.from_numpy(pixels)[None], 848, 480, device
    )
    t, a = lengths(5.0, 12.5)
    tokens = t * 30 * 53 + a + len(text)
    swap = plan_clip(requested_limits(ram=260), tokens, device, WeightSession())
    print(tokens, swap, flush=True)
    reference = {} if args.compare else None
    for four in [False, True] if args.compare else [args.four]:
        print("four", four, flush=True)
        latents = run(
            root,
            swap,
            text,
            first,
            FourGpuSession() if four else WeightSession(),
            4 if four else 1,
            0 if args.output else args.prefix,
            reference,
        )
        import gc

        gc.collect()
        torch.cuda.empty_cache()
        if args.output:
            from backend.media import decode_audio, decode_video
            from magi2_server import _save_mp4

            video, audio = latents
            frames = decode_video(
                weights / "turbo_vae", video, 12.5, device, tile_size=512
            )
            sound = decode_audio(
                weights / "ear_vae.pyt",
                root / "audio_latent_stats.safetensors",
                audio,
                device,
            )
            rate = sound["sample_rate"]
            wave = sound["waveform"][
                ..., : round(len(frames) * rate / 12.5)
            ].contiguous()
            _save_mp4(args.output, frames, 12.5, wave, rate)
            print(f"total_seconds={time.perf_counter() - started:.3f}", flush=True)


def run(root, swap, text, first, session, devices, prefix, reference):
    import torch
    from backend.sampler import sample
    from backend.weights import inspect_checkpoint

    device = torch.device("cuda:0")
    for i in range(devices):
        torch.cuda.reset_peak_memory_stats(i)
    try:
        start = time.perf_counter()
        latents = sample(
            root,
            swap,
            text,
            848,
            480,
            5.0,
            12.5,
            16,
            1951,
            device,
            first_frame=first,
            files=inspect_checkpoint(root),
            session=Probe(session, prefix, devices, reference),
        )
    except PrefixComplete:
        return
    if prefix:
        raise RuntimeError("Sampler did not reach the requested prefix")
    print(f"sample_seconds={time.perf_counter() - start:.3f}", flush=True)
    return latents


if __name__ == "__main__":
    main()
