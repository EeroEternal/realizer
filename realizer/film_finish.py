"""Shot-safe temporal detail restoration for constant-frame-rate H3 masters."""

import argparse
import hashlib
import json
import subprocess as sp
import tempfile
from pathlib import Path

import cv2
import numpy as np

GENERAL_X4 = "8dc7edb9ac80ccdc30c3a5dca6616509367f05fbc184ad95b731f05bece96292"


def load_network(weights, device):
    import torch
    from torch import nn

    if hashlib.sha256(weights.read_bytes()).hexdigest() != GENERAL_X4:
        raise ValueError("expected the original realesr-general-x4v3.pth")
    # SRVGGNetCompact, 32 interior convolution layers and RGB subpixel residual.
    layers = []
    for i in range(33):
        layers.extend([nn.Conv2d(3 if i == 0 else 64, 64, 3, padding=1), nn.PReLU(64)])
    layers.append(nn.Conv2d(64, 48, 3, padding=1))
    network = nn.Sequential(*layers)
    state = torch.load(weights, map_location="cpu", weights_only=True)["params"]
    network.load_state_dict({k.removeprefix("body."): v for k, v in state.items()})
    network.eval().to(device)
    if str(device).startswith("cuda"):
        network.half().to(memory_format=torch.channels_last)
    return network


def restore(frame, model, size):
    import torch
    import torch.nn.functional as F

    with torch.inference_mode():
        x = (
            torch.from_numpy(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
            .permute(2, 0, 1)[None]
            .to(next(model.parameters()))
            / 255
        )
        sr = F.pixel_shuffle(model(x), 4) + F.interpolate(
            x, scale_factor=4, mode="nearest"
        )
        sr = F.interpolate(
            sr.float(),
            size=size[::-1],
            mode="bicubic",
            align_corners=False,
            antialias=True,
        )
        return sr[0].permute(1, 2, 0).flip(-1).mul(255).clamp(0, 255).cpu().numpy()


class TemporalDetail:
    """Warp only the neural correction. Discard it on cuts and photometric mismatches."""

    def __init__(self):
        self.previous = None
        self.cuts = 0

    def blend(self, base, detail):
        h, w = base.shape[:2]
        low = cv2.resize(
            base, (max(8, w // 4), max(8, h // 4)), interpolation=cv2.INTER_AREA
        )
        gray = cv2.cvtColor(low.astype(np.uint8), cv2.COLOR_BGR2GRAY)
        if self.previous is not None:
            prev, prior = self.previous
            if cv2.absdiff(gray, prev).mean() > 26:
                self.cuts += 1
            else:
                flow = cv2.calcOpticalFlowFarneback(
                    gray, prev, None, 0.5, 3, 15, 3, 5, 1.2, 0
                )
                y, x = np.indices(gray.shape, dtype=np.float32)
                match = cv2.remap(
                    prev, x + flow[:, :, 0], y + flow[:, :, 1], cv2.INTER_LINEAR
                )
                weight = (
                    np.clip(1 - cv2.absdiff(match, gray).astype(np.float32) / 12, 0, 1)
                    * 0.35
                )
                if not hasattr(self, "grid"):
                    self.grid = np.indices((h, w), dtype=np.float32)
                fy, fx = self.grid
                flow = cv2.resize(flow, (w, h))
                old = cv2.remap(
                    prior,
                    fx + flow[:, :, 0] * (w / gray.shape[1]),
                    fy + flow[:, :, 1] * (h / gray.shape[0]),
                    cv2.INTER_LINEAR,
                )
                detail = detail + cv2.resize(weight, (w, h))[:, :, None] * np.clip(
                    old - detail, -12, 12
                )
        self.previous = (gray, detail)
        return detail


def finish(source, out, weights, height=1080, strength=0.55, device="cuda"):
    if out.exists():
        raise FileExistsError(out)
    if not 0 <= strength <= 1 or height not in (1080, 1440):
        raise ValueError("expected 1080 or 1440 lines and strength 0..1")
    if not source.is_file():
        raise FileNotFoundError(source)
    cv2.setNumThreads(3)
    model = load_network(weights, device)
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or count < 1 or not cap.get(4):
        cap.release()
        raise ValueError("unreadable source")
    width = round(height * cap.get(3) / cap.get(4) / 2) * 2
    size = (width, height)
    temporal = TemporalDetail()
    out.parent.mkdir(exist_ok=True, parents=True)
    try:
        with tempfile.TemporaryDirectory(dir=out.parent) as tmp:
            dest = Path(tmp) / "result.mp4"
            args = [
                "ffmpeg",
                "-v",
                "error",
                "-nostdin",
                "-f",
                "rawvideo",
                "-pix_fmt",
                "bgr24",
                "-s",
                f"{width}x{height}",
                "-r",
                str(fps),
                "-i",
                "pipe:0",
                "-i",
                str(source),
                "-map",
                "0:v",
                "-map",
                "1:a?",
                "-c:v",
                "libx264",
                "-threads",
                "6",
                "-crf",
                "16",
                "-preset",
                "veryfast",
                "-pix_fmt",
                "yuv420p",
                "-c:a",
                "copy",
                "-movflags",
                "+faststart",
                str(dest),
            ]
            with sp.Popen(args, stdin=sp.PIPE) as proc:
                try:
                    for _ in range(count):
                        ok, frame = cap.read()
                        if not ok:
                            raise ValueError("truncated source")
                        base = cv2.resize(
                            frame, size, interpolation=cv2.INTER_LANCZOS4
                        ).astype(np.float32)
                        delta = restore(frame, model, size) - base
                        residual = temporal.blend(base, delta)
                        proc.stdin.write(
                            np.clip(base + strength * residual, 0, 255)
                            .round()
                            .astype(np.uint8)
                            .tobytes()
                        )
                finally:
                    proc.stdin.close()
                if proc.wait():
                    raise RuntimeError("ffmpeg failed")
            check = cv2.VideoCapture(str(dest))
            try:
                if (int(check.get(3)), int(check.get(4)), int(check.get(7))) != (
                    width,
                    height,
                    count,
                ):
                    raise ValueError("output dimensions or frame count changed")
            finally:
                check.release()
            out.hardlink_to(dest)
    finally:
        cap.release()
    return {
        "width": width,
        "height": height,
        "frames": count,
        "fps": fps,
        "cuts": temporal.cuts,
        "strength": strength,
        "model": "realesr-general-x4v3",
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument("--weights", type=Path, required=True)
    cli.add_argument("--height", type=int, choices=[1080, 1440], default=1080)
    cli.add_argument("--strength", type=float, default=0.55)
    cli.add_argument("--device", default="cuda")
    print(json.dumps(finish(**vars(cli.parse_args()))))


if __name__ == "__main__":
    main()
