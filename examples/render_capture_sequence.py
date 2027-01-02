"""Render adjacent FL2VA segments through a sequence-enabled FastH3 server."""

import argparse
import json
from pathlib import Path

import httpx

from examples.render_capture_pair import PROMPTS


def run(sequence, url, prompt, *, seed=3103, carry=0.0, mix=0.0, name="continued"):
    if not 0 <= carry <= 1 or not 0 <= mix <= 1:
        raise ValueError("expected carry and mix in [0,1]")
    if not name or not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("expected a simple output stem")
    parts = json.loads(sequence.read_text())["segments"]
    folders = [sequence.parent / f"segment-{n + 1:03}" for n in range(len(parts))]
    for folder in folders:
        if (folder / f"{name}.mp4").exists():
            raise FileExistsError(folder / f"{name}.mp4")
    handoff = None
    with httpx.Client(base_url=url, timeout=240, trust_env=False) as client:
        health = client.get("/health").raise_for_status().json()
        if (
            not parts
            or health.get("geometry_segments") != len(parts)
            or health.get("geometry_grid") != [124, 384, 640]
        ):
            raise ValueError("load this 124-frame 640x384 guide sequence first")
        for n, folder in enumerate(folders, 1):
            capture = bool(carry or mix) and n < len(parts)
            settings = {"segment": n, "capture_tail": capture, "strength": 0.95, "release": 0.88}
            if handoff:
                settings.update(continuation=handoff, carry_strength=carry, boundary_mix=mix)
            files = {
                k: (f, (folder / f).read_bytes(), "image/png")
                for k, f in (
                    ("input_reference", "frame001.png"),
                    ("last_reference", "frame124.png"),
                )
            }
            data = {
                "prompt": prompt,
                "seed": seed,
                "width": 640,
                "height": 384,
                "fps": 24,
                "num_inference_steps": 8,
                "extra_params": json.dumps({"duration": 5, "geometry_guide": settings}),
            }
            response = client.post("/v1/videos/sync", data=data, files=files).raise_for_status()
            handoff = response.headers.get("X-H3-Continuation")
            if response.headers.get("X-H3-Geometry-Guide") != "on" or bool(handoff) != capture:
                raise RuntimeError("unexpected geometry or handoff state")
            with (folder / f"{name}.mp4").open("xb") as f:
                f.write(response.content)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--url", required=True)
    parser.add_argument("--name", default="continued")
    parser.add_argument("--carry", type=float, default=0)
    parser.add_argument("--mix", type=float, default=0)
    parser.add_argument("--seed", type=int, default=3103)
    parser.add_argument(
        "--prompt",
        default="Photorealistic single continuous aerial drone shot in Stanley, Hong Kong. "
        + PROMPTS["chase"]
        + " Stable buildings, realistic water, no cuts. Silent, no music.",
    )
    run(**vars(parser.parse_args()))
