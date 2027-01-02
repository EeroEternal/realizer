"""Run a matched FL2VA pair against an explicitly selected local FastH3 service."""

import argparse
import json
import time
from pathlib import Path

import httpx

PROMPTS = {
    "lower": "Fly backward steadily above Stanley waterfront, over a green bay with small moored boats, a sandy beach and forested hills.",
    "orbit": "Orbit slowly around the waterfront sailing club. Keep the shore architecture fixed in the world as the background shifts with parallax.",
    "sunset": "Warm sunset light and long shadows, the drone pulls back smoothly from the waterfront above the bay.",
    "edited": "The orange tower on the waterfront stays in place, together with the sailing club to its left. Fly backward smoothly over the bay.",
}


def run(folder, name, url, seed):
    prompt = (
        "Photorealistic single continuous aerial drone shot in Stanley, Hong Kong. "
        + PROMPTS[name]
        + " Stable buildings, realistic water, no cuts. Silent, no music."
    )
    files = {
        key: (file, (folder / file).read_bytes(), "image/png")
        for key, file in (("input_reference", "frame001.png"), ("last_reference", "frame124.png"))
    }
    variants = ("generated", "baseline")
    for variant in variants:
        for suffix in (".mp4", ".json"):
            target = folder / (variant + suffix)
            if target.exists():
                raise FileExistsError(target)
    with httpx.Client(base_url=url, timeout=240, trust_env=False) as client:
        health = client.get("/health").raise_for_status().json()
        if health.get("geometry_grid") != [124, 384, 640]:
            raise ValueError("load the selected 124-frame 640x384 guide before rendering")
        for variant in variants:
            extra = {"duration": 5}
            if variant == "generated":
                extra["geometry_guide"] = {"strength": 0.55, "release": 0.58}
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
            record = {"data": data, "seconds": time.monotonic() - start, "guide": guide}
            with (folder / f"{variant}.mp4").open("xb") as file:
                file.write(response.content)
            with (folder / f"{variant}.json").open("x") as file:
                json.dump(record, file, indent=2)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("shot", choices=PROMPTS)
    parser.add_argument("--url", required=True)
    parser.add_argument("--seed", type=int, default=3103)
    args = parser.parse_args()
    run(args.folder, args.shot, args.url, args.seed)
