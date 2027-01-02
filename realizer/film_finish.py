"""Shot-safe temporal detail restoration for constant-frame-rate H3 masters."""

import argparse
import hashlib
import json
import subprocess as sp
import tempfile
from pathlib import Path

import cv2
import numpy as np

from .film_finish_water import WaterPass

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


def stabilize_luma(gray, current, previous, amount):
    """Warp previous luminance only where motion and exposure agree."""
    old_gray, old_luma = previous
    if cv2.absdiff(gray, old_gray).mean() > 26:
        return current

    def flow(a, b):
        return cv2.calcOpticalFlowFarneback(a, b, None, 0.5, 3, 17, 3, 5, 1.2, 0)

    back = flow(gray, old_gray)
    y, x = np.indices(gray.shape, dtype=np.float32)
    px, py = x + back[:, :, 0], y + back[:, :, 1]
    valid = (px >= 0) & (py >= 0) & (px <= x.shape[1] - 1) & (py <= x.shape[0] - 1)

    def warp(a):
        return cv2.remap(a, px, py, cv2.INTER_LINEAR)

    cycle = back + warp(flow(old_gray, gray))
    confidence = np.clip(1 - np.sum(cycle**2, axis=2) / 2.25, 0, 1)
    mismatch = cv2.absdiff(gray, warp(old_gray)).astype(np.float32)
    confidence *= valid * np.clip(1 - mismatch / 18, 0, 1)
    luma = cv2.cvtColor(current, cv2.COLOR_BGR2GRAY)
    delta = np.clip(warp(old_luma) - luma, -8, 8)
    return current + (amount * confidence * delta)[:, :, None]


class DetailTrack:
    """One moving crop with its own temporal history, in source pixel coordinates."""

    def __init__(self, keys, size, count, radius, stability=0):
        self.stability = stability
        self.previous_luma = None
        points = np.asarray(keys, dtype=np.float64)
        if (
            points.ndim != 2
            or points.shape[1] != 3
            or len(points) < 2
            or not np.isfinite(points).all()
            or np.any(np.diff(points[:, 0]) <= 0)
            or np.any(points[:, 0] % 1)
            or points[0, 0] < 0
            or points[-1, 0] >= count
            or np.any(points[:, 1:] < radius)
            or np.any(points[:, 1:] > np.array(size) - radius)
        ):
            raise ValueError(
                "expected increasing [frame, x, y] keys with the full crop inside the shot"
            )
        self.keys = points
        self.radius = radius
        y, x = np.mgrid[-radius:radius, -radius:radius]
        t = np.clip((1 - np.hypot(x, y) / radius) / 0.4, 0, 1)
        self.mask = (t * t * (3 - 2 * t)).astype(np.float32)[:, :, None]
        self.temporal = TemporalDetail()

    def region(self, index):
        times = self.keys[:, 0]
        if not times[0] <= index <= times[-1]:
            return None
        r = self.radius
        x, y = (round(np.interp(index, times, axis)) for axis in self.keys[:, 1:].T)
        return np.s_[y - r : y + r, x - r : x + r]

    def apply(self, index, frame, output, model, strength, coverage):
        region = self.region(index)
        if region is None:
            return
        patch = frame[region]
        base = patch.astype(np.float32)
        clean = restore(patch, model, patch.shape[1::-1])
        # Limit haloing and keep colour changes out of the sharpening pass.
        luma = cv2.cvtColor(clean, cv2.COLOR_BGR2GRAY)
        band = luma - cv2.GaussianBlur(luma, (0, 0), 2.4)
        correction = np.clip(clean - base + band[:, :, None] * 0.85, -16, 16)
        residual = self.temporal.blend(base, correction)
        fade = min(
            1, (index - self.keys[0, 0] + 1) / 3, (self.keys[-1, 0] - index + 1) / 3
        )
        # Overlapping crops compete by feather weight, never double-sharpen.
        weight = fade * self.mask
        active = weight[:, :, 0] > coverage[region]
        if self.stability:
            enhanced = base + strength * residual
            gray = cv2.cvtColor(patch, cv2.COLOR_BGR2GRAY)
            if self.previous_luma is not None:
                enhanced = stabilize_luma(
                    gray, enhanced, self.previous_luma, self.stability
                )
            self.previous_luma = (gray, cv2.cvtColor(enhanced, cv2.COLOR_BGR2GRAY))
            result = base + weight * (enhanced - base)
        else:
            result = base + strength * weight * residual
        output[region][active] = np.clip(result[active].round(), 0, 255).astype(
            np.uint8
        )
        np.maximum(coverage[region], weight[:, :, 0], out=coverage[region])


def finish(
    source,
    out,
    weights=None,
    height=1080,
    strength=0.55,
    device="cuda",
    tracks=None,
    radius=112,
    stability=0,
    water=None,
    water_reflection=1.0,
    water_foam=1.0,
):
    if out.exists():
        raise FileExistsError(out)
    if not 0 <= strength <= 1 or height not in (1080, 1440):
        raise ValueError("expected 1080 or 1440 lines and strength 0..1")
    if not 0 <= stability <= 0.6 or (stability and tracks is None):
        raise ValueError("stability requires tracks and a value in 0..0.6")
    if not source.is_file():
        raise FileNotFoundError(source)
    cv2.setNumThreads(3)
    if weights is None and (water is None or tracks is not None):
        raise ValueError("weights are required for neural or tracked finishing")
    if water is None and (water_reflection != 1 or water_foam != 1):
        raise ValueError("water controls require --water")
    model = load_network(weights, device) if weights is not None else None
    cap = cv2.VideoCapture(str(source))
    fps = cap.get(cv2.CAP_PROP_FPS)
    count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    if fps <= 0 or count < 1 or not cap.get(4):
        cap.release()
        raise ValueError("unreadable source")
    width = round(height * cap.get(3) / cap.get(4) / 2) * 2
    native = (int(cap.get(3)), int(cap.get(4)))
    if weights is None:
        width, height = native
    size = (width, height)
    temporal = TemporalDetail()
    out.parent.mkdir(exist_ok=True, parents=True)
    try:
        water_pass = (
            WaterPass(water, native, count, fps, water_reflection, water_foam)
            if water is not None
            else None
        )
        if tracks is not None:
            if not tracks or radius < 16 or size != (int(cap.get(3)), int(cap.get(4))):
                raise ValueError(
                    "tracked finish needs tracks, radius >=16 and native resolution"
                )
            regions = [
                DetailTrack(keys, size, count, radius, stability) for keys in tracks
            ]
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
                    for index in range(count):
                        ok, frame = cap.read()
                        if not ok:
                            raise ValueError("truncated source")
                        if water_pass is not None:
                            water_pass.apply(index, frame)
                        if weights is None:
                            proc.stdin.write(frame.tobytes())
                            continue
                        if tracks is not None:
                            result = frame.copy()
                            coverage = np.zeros(frame.shape[:2], np.float32)
                            for track in regions:
                                track.apply(
                                    index, frame, result, model, strength, coverage
                                )
                            proc.stdin.write(result.tobytes())
                            continue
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
        "cuts": temporal.cuts
        if tracks is None
        else sum(t.temporal.cuts for t in regions),
        "strength": strength if weights is not None else None,
        "stability": stability,
        "model": "realesr-general-x4v3" if weights is not None else None,
        **(
            {"water": {"reflection": water_reflection, "foam": water_foam}}
            if water is not None
            else {}
        ),
    }


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("--out", required=True, type=Path)
    cli.add_argument(
        "--weights",
        type=Path,
        help="optional only for native-resolution water finishing",
    )
    cli.add_argument(
        "--water", type=Path, help="matching capture guide directory with water.npz"
    )
    cli.add_argument("--water-reflection", type=float, default=1.0)
    cli.add_argument("--water-foam", type=float, default=1.0)
    cli.add_argument(
        "--height",
        type=int,
        choices=[1080, 1440],
        help="neural output height (default 1080)",
    )
    cli.add_argument("--strength", type=float, default=0.55)
    cli.add_argument("--device", default="cuda")
    cli.add_argument(
        "--tracks",
        type=Path,
        help="JSON array of [[frame,x,y], ...] tracks at native resolution",
    )
    cli.add_argument("--radius", type=int, default=112)
    cli.add_argument(
        "--stability",
        type=float,
        default=0,
        help="motion-compensated luma blend for tracked crops (0..0.6)",
    )
    args = cli.parse_args()
    if args.weights is None:
        if args.water is None or args.tracks is not None:
            cli.error("--weights is required unless using --water alone")
        if args.height is not None:
            cli.error(
                "native water finishing preserves resolution; --height requires --weights"
            )
    if args.height is None:
        args.height = 1080
    if args.tracks is not None:
        args.tracks = json.loads(args.tracks.read_text())
        if not isinstance(args.tracks, list):
            cli.error("expected a JSON array of tracks")
    print(json.dumps(finish(**vars(args))))


if __name__ == "__main__":
    main()
