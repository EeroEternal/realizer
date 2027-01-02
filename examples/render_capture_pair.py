"""Run a matched FL2VA pair against an explicitly selected local FastH3 service."""

import argparse
import hashlib
import json
import time
from io import BytesIO
from pathlib import Path

import httpx
from PIL import Image

PROMPTS = {
    "chase": "The drone smoothly orbits around the moving midpoint of two boats, with shoreline parallax. Two motorboats pass each other behind a stationary orange tower. The far white boat with a cyan roof moves left to right. The nearer ferry with a pink roof moves right to left, passing in front of the cyan boat. Each leaves its own wake.",
    "crossing": "The camera hovers still. Two motorboats pass each other behind a stationary orange tower. The far white boat with a cyan roof moves left to right. The nearer ferry with a pink roof moves right to left, passing in front of the cyan boat. Each leaves its own wake.",
    "boat": "The camera hovers still. A small white motorboat with a bright cyan roof travels left to right across the foreground water. It passes behind the orange tower, disappears briefly and emerges on the right. Keep the tower stationary.",
    "lower": "Fly backward steadily above Stanley waterfront, over a green bay with small moored boats, a sandy beach and forested hills.",
    "orbit": "Orbit slowly around the waterfront sailing club. Keep the shore architecture fixed in the world as the background shifts with parallax.",
    "sunset": "Warm sunset light and long shadows, the drone pulls back smoothly from the waterfront above the bay.",
    "edited": "The orange tower on the waterfront stays in place, together with the sailing club to its left. Fly backward smoothly over the bay.",
}


def run(folder, name, url, seed, *, anchors=None, out=None, strength=0.55, release=0.58):
    if not (0 < strength <= 1 and 0 < release <= 1):
        raise ValueError("expected positive guide strength and release at most one")
    if anchors is not None and out is None:
        raise ValueError("provide --out for a separate style comparison")
    out = out or folder
    paths = anchors if anchors is not None else (folder / "frame001.png", folder / "frame124.png")
    prompt = (
        "Photorealistic single continuous aerial drone shot in Stanley, Hong Kong. "
        + PROMPTS[name]
        + " Stable buildings, realistic water, no cuts. Silent, no music."
    )
    files = {}
    hashes = {}
    for key, path in zip(("input_reference", "last_reference"), paths, strict=True):
        content = path.read_bytes()
        with Image.open(BytesIO(content)) as image:
            if image.format != "PNG" or image.size != (640, 384) or image.is_animated:
                raise ValueError(f"expected a single 640x384 PNG at {path}")
            image.load()
        files[key] = (path.name, content, "image/png")
        hashes[key] = hashlib.sha256(content).hexdigest()
    out.mkdir(parents=True, exist_ok=True)
    variants = ("generated", "baseline")
    for variant in variants:
        for suffix in (".mp4", ".json"):
            target = out / (variant + suffix)
            if target.exists():
                raise FileExistsError(target)
    with httpx.Client(base_url=url, timeout=240, trust_env=False) as client:
        health = client.get("/health").raise_for_status().json()
        if health.get("geometry_grid") != [124, 384, 640]:
            raise ValueError("load the selected 124-frame 640x384 guide before rendering")
        for variant in variants:
            extra = {"duration": 5}
            if variant == "generated":
                extra["geometry_guide"] = {"strength": strength, "release": release}
            data = {
                "prompt": prompt,
                "width": 640,
                "height": 384,
                "fps": 24,
                "seed": seed,
                "num_inference_steps": 8,
                "extra_params": json.dumps(extra),
            }
            start = time.monotonic()
            response = client.post("/v1/videos/sync", data=data, files=files)
            response.raise_for_status()
            guide = response.headers.get("X-H3-Geometry-Guide")
            if guide != ("on" if variant == "generated" else "off"):
                raise ValueError("unexpected geometry guide state")
            record = {
                "data": data,
                "seconds": time.monotonic() - start,
                "guide": guide,
                "anchor_sha256": hashes,
            }
            with (out / f"{variant}.mp4").open("xb") as file:
                file.write(response.content)
            with (out / f"{variant}.json").open("x") as file:
                json.dump(record, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("shot", choices=PROMPTS)
    parser.add_argument("--url", required=True)
    parser.add_argument("--seed", type=int, default=3103)
    parser.add_argument(
        "--anchors",
        nargs=2,
        type=Path,
        metavar=("FIRST", "LAST"),
        help="ordered 640x384 style anchor PNGs",
    )
    parser.add_argument(
        "--out", type=Path, help="separate pair output directory (required with --anchors)"
    )
    parser.add_argument("--strength", type=float, default=0.55)
    parser.add_argument("--release", type=float, default=0.58)
    args = parser.parse_args()
    run(
        args.folder,
        args.shot,
        args.url,
        args.seed,
        anchors=args.anchors,
        out=args.out,
        strength=args.strength,
        release=args.release,
    )
