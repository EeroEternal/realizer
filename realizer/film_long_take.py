"""Compile a continuous sequence into ordinary, independently anchored FL2VA shots."""

from __future__ import annotations

import argparse
import base64
import io
import json
import os
from pathlib import Path
from typing import Callable

import httpx
from PIL import Image, ImageChops, ImageOps, ImageStat

from .film_project import Project


def read_rgb(source):
    with Image.open(source) as image:
        return ImageOps.exif_transpose(image).convert("RGB")


Renderer = Callable[[Image.Image, Image.Image, str], Image.Image]


def preview(geometry: Image.Image, style: Image.Image, prompt: str) -> Image.Image:
    """Cheap color proof. Keep one fixed tint across all shots."""
    rgb = ImageStat.Stat(style).mean
    gray = sum(rgb) / 3
    return Image.merge("RGB", [
        channel.point(lambda x: x + (mean - gray))
        for channel, mean in zip(geometry.split(), rgb)
    ])


def png(image):
    stream = io.BytesIO()
    image.save(stream, "PNG")
    return stream.getvalue()


def image_editor(url: str, model: str) -> Renderer:
    """Explicit opt-in to an image[] multipart endpoint. Never retry a submission."""
    key = os.environ.get("REALIZER_STYLE_API_KEY")

    def edit(geometry, style, prompt):
        response = httpx.post(
            url,
            headers={"Authorization": f"Bearer {key}"} if key else {},
            data={"model": model, "prompt": prompt},
            files=[
                ("image[]", ("geometry.png", png(geometry), "image/png")),
                ("image[]", ("style.png", png(style), "image/png")),
            ],
            timeout=300,
        )
        response.raise_for_status()
        encoded = response.json()["data"][0]["b64_json"]
        return read_rgb(io.BytesIO(base64.b64decode(encoded, validate=True)))

    return edit


def previs_frames(folder: Path, count: int) -> list[Path]:
    frames = []
    for i in range(1, count + 1):
        stage = folder / f"shot-{i:03}"
        start = stage / "start.png"
        if not frames:
            frames.append(start)
        else:
            left, right = read_rgb(frames[-1]), read_rgb(start)
            # Downsample to tolerate Monte Carlo noise. This is a coarse cut check.
            delta = ImageChops.difference(left.resize((64, 36)), right.resize((64, 36)))
            if left.size != right.size or max(ImageStat.Stat(delta).mean) > 3:
                raise ValueError(f"previs discontinuity before shot {i}, check camera and blocking")
        frames.append(stage / "end.png")
    return frames


def plan(
    project: Project, frames: list[Path], style: Path, out: Path, *,
    render: Renderer, mode: str,
) -> Path:
    shots = project.shots
    if len(frames) != len(shots) + 1:
        raise ValueError("N shots require N+1 geometry frames")
    for i, shot in enumerate(shots, 1):
        if shot.scene != shots[0].scene:
            raise ValueError(f"shot {i}: a long take must stay in one scene")
        if (shot.first_frame or shot.last_frame or shot.portrait_of or shot.sources
                or shot.reference_images or shot.use_ref2va or shot.resume_scene):
            raise ValueError(f"shot {i}: conflicting source or anchor")
    # Validate the entire chain before making any potentially billable requests.
    master = read_rgb(style)
    size = read_rgb(frames[0]).size
    for frame in frames[1:]:
        if read_rgb(frame).size != size:
            raise ValueError(f"inconsistent geometry dimensions: {frame}")

    out.mkdir(parents=True, exist_ok=False)
    master.save(out / "style.png")
    contexts = []
    state = project.story
    for shot in shots:
        contexts.append(project.prompt(shot, state))
        state = state.advance(shot.updates)

    anchors = []
    time = 0
    for i, frame in enumerate(frames):
        prompt = (
            "Redraw image 1 as a full-scale live-action film still. Preserve its camera, "
            "perspective, framing, subject positions and pose. Use image 2 only for lighting, "
            "materials, palette and lens rendering. No miniature effect, text or collage."
        )
        if i:
            prompt += f" End of action: {contexts[i - 1]}"
        if i < len(shots):
            prompt += f" Start of action: {contexts[i]}"
        image = render(read_rgb(frame), master, prompt)
        if image.size != size:
            if image.width * size[1] != image.height * size[0]:
                raise ValueError(f"anchor {i}: expected aspect ratio of {size}, got {image.size}")
            image = image.resize(size, Image.Resampling.LANCZOS)
        name = f"anchor-{i:03}.png"
        image.save(out / name)
        anchors.append(dict(seconds=time, geometry=str(frame.resolve()), file=name, prompt=prompt))
        if i < len(shots):
            time += shots[i].duration

    data = project.model_dump(mode="json", exclude_defaults=True)
    for i, (shot, row) in enumerate(zip(shots, data["shots"])):
        row.pop("continue_previous", None)
        row.pop("use_previs", None)
        row.update(
            first_frame=anchors[i]["file"],
            last_frame=anchors[i + 1]["file"],
            prompt=f"Single continuous shot, no cuts or camera jumps. [0-{shot.duration}s] {shot.prompt}",
        )
    path = out / "project.json"
    Project.model_validate(data, context={"base": out.resolve()})
    manifest = dict(mode=mode, style="style.png", duration=time, anchors=anchors)
    (out / "timeline.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    return path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("--style", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    geometry = cli.add_mutually_exclusive_group(required=True)
    geometry.add_argument("--previs", type=Path)
    geometry.add_argument("--frames", type=Path, nargs="+")
    mode = cli.add_mutually_exclusive_group(required=True)
    mode.add_argument("--preview", action="store_true", help="offline tint proof only")
    mode.add_argument("--edit-url", help="send both images and shot text to this image editor")
    cli.add_argument("--model")
    args = cli.parse_args()
    if (args.preview and args.model) or (not args.preview and not (args.edit_url and args.model)):
        cli.error("--edit-url and --model must be used together")
    project = Project.load(args.project)
    frames = args.frames or previs_frames(args.previs, len(project.shots))
    renderer = preview if args.preview else image_editor(args.edit_url, args.model)
    print(plan(project, frames, args.style, args.out, render=renderer,
               mode="preview" if args.preview else f"edit/{args.model}"))


if __name__ == "__main__":
    main()
