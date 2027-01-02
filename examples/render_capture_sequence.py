"""Render adjacent FL2VA segments through a sequence-enabled FastH3 server."""

import argparse
import json
from pathlib import Path

import httpx

from examples.render_capture_pair import PROMPTS


def midpoint(path):
    """Both endpoints of a centered bridge are frame 63 of their parent clip."""
    import cv2

    cap = cv2.VideoCapture(str(path))
    try:
        for _ in range(62):
            if not cap.grab():
                raise ValueError(f"short segment: {path}")
        ok, image = cap.read()
        if not ok or image.shape[:2] != (384, 640):
            raise ValueError(f"invalid midpoint: {path}")
        ok, png = cv2.imencode(".png", image)
        if not ok:
            raise ValueError("failed to encode bridge reference")
        return png.tobytes()
    finally:
        cap.release()


def run(
    sequence,
    url,
    prompt,
    *,
    seed=3103,
    carry=0.0,
    mix=0.0,
    name="continued",
    bridges=False,
    late_strength=0.0,
):
    if not 0 <= late_strength <= 1:
        raise ValueError("expected late strength in [0,1]")
    if not 0 <= carry <= 1 or not 0 <= mix <= 1:
        raise ValueError("expected carry and mix in [0,1]")
    if not name or not name.replace("-", "").replace("_", "").isalnum():
        raise ValueError("expected a simple output stem")
    info = json.loads(sequence.read_text())
    parts = info["segments"]
    windows = info.get("bridges", []) if bridges else []
    if bridges and (not windows or len(windows) != len(parts) - 1):
        raise ValueError("expected a bridge per seam")
    extra = [sequence.parent / f"bridge-{n + 1:03}" for n in range(len(windows))]
    folders = [sequence.parent / f"segment-{n + 1:03}" for n in range(len(parts))]
    for folder in folders + extra:
        if not folder.is_dir():
            raise FileNotFoundError(folder)
        if (folder / f"{name}.mp4").exists():
            raise FileExistsError(folder / f"{name}.mp4")
    handoff = None
    with httpx.Client(base_url=url, timeout=240, trust_env=False) as client:
        health = client.get("/health").raise_for_status().json()
        if (
            not parts
            or health.get("geometry_segments") != len(parts)
            or (bridges and health.get("geometry_bridges") != len(extra))
            or health.get("geometry_grid") != [124, 384, 640]
        ):
            raise ValueError("load this 124-frame 640x384 guide sequence first")

        def submit(folder, settings, first, last):
            if late_strength:
                settings["late_strength"] = late_strength
            files = {
                "input_reference": ("frame001.png", first, "image/png"),
                "last_reference": ("frame124.png", last, "image/png"),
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
            if response.headers.get("X-H3-Geometry-Guide") != "on" or bool(handoff) != settings.get(
                "capture_tail", False
            ):
                raise RuntimeError("unexpected geometry or handoff state")
            with (folder / f"{name}.mp4").open("xb") as f:
                f.write(response.content)
            return handoff

        for n, folder in enumerate(folders, 1):
            capture = bool(carry or mix) and n < len(parts)
            settings = {"segment": n, "capture_tail": capture, "strength": 0.95, "release": 0.88}
            if handoff:
                settings.update(continuation=handoff, carry_strength=carry, boundary_mix=mix)
            handoff = submit(
                folder,
                settings,
                (folder / "frame001.png").read_bytes(),
                (folder / "frame124.png").read_bytes(),
            )
        if extra:
            first = midpoint(folders[0] / f"{name}.mp4")
            for n, folder in enumerate(extra, 1):
                last = midpoint(folders[n] / f"{name}.mp4")
                submit(folder, {"bridge": n, "strength": 0.95, "release": 0.88}, first, last)
                first = last


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("sequence", type=Path)
    parser.add_argument("--url", required=True)
    parser.add_argument(
        "--bridges", action="store_true", help="also render all centered bridge clips"
    )
    parser.add_argument("--name", default="continued")
    parser.add_argument("--carry", type=float, default=0)
    parser.add_argument("--mix", type=float, default=0)
    parser.add_argument(
        "--late-strength",
        type=float,
        default=0.0,
        help="local guidance floor through the final denoise step (requires --late-anchors)",
    )
    parser.add_argument("--seed", type=int, default=3103)
    parser.add_argument(
        "--prompt",
        default="Photorealistic single continuous aerial drone shot in Stanley, Hong Kong. "
        + PROMPTS["chase"]
        + " Stable buildings, realistic water, no cuts. Silent, no music.",
    )
    run(**vars(parser.parse_args()))
