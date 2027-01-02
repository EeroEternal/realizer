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

from .film_project import Project, Shot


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


def compose_style_board(style: Image.Image, actor_sheet: Image.Image) -> Image.Image:
    """Pair scene style (left) with character face/wardrobe sheet (right) for 2-image editors."""
    target_h = style.height
    scaled_w = max(1, round(actor_sheet.width * (target_h / actor_sheet.height)))
    right = actor_sheet.resize((scaled_w, target_h), Image.Resampling.LANCZOS)
    board = Image.new("RGB", (style.width + scaled_w, target_h))
    board.paste(style, (0, 0))
    board.paste(right, (style.width, 0))
    return board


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


def _instant_pose_hint(shots: list[Shot], index: int) -> str:
    """Extract instantaneous 3D camera & cast boundary coordinates at anchor `index`."""
    if index < len(shots):
        cam = shots[index].camera
        cam_pos = cam.start
        lens_mm = cam.lens_mm
        cast_pos = {
            name: role.start
            for name, role in shots[index].cast.items()
            if role.start is not None
        }
    else:
        cam = shots[-1].camera
        cam_pos = cam.end
        lens_mm = cam.lens_mm
        cast_pos = {
            name: (role.end if role.end is not None else role.start)
            for name, role in shots[-1].cast.items()
            if (role.end is not None or role.start is not None)
        }
    bits = [f"{lens_mm:g}mm camera at ({cam_pos[0]:g}, {cam_pos[1]:g}, {cam_pos[2]:g})"]
    for name, pos in cast_pos.items():
        bits.append(f"{name} at ({pos[0]:g}, {pos[1]:g}, {pos[2]:g})")
    return ", ".join(bits)


def build_anchor_prompt(
    shots: list[Shot],
    contexts: list[str],
    index: int,
    seconds: float,
    *,
    has_actor_sheet: bool = False,
    chained_from_first: bool = False,
) -> str:
    """Build a single-moment still redraw prompt without multi-moment ghosting."""
    if has_actor_sheet and chained_from_first:
        ref_clause = (
            "Use image 2 (left: rendered opening frame of this take; right: character face and "
            "costume turnaround) to lock identical facial identity, wardrobe, lighting and palette."
        )
    elif has_actor_sheet:
        ref_clause = (
            "Use image 2 (left: global scene style and lighting master; right: character face and "
            "costume reference) to lock exact facial features, wardrobe, materials and palette."
        )
    elif chained_from_first:
        ref_clause = (
            "Use image 2 (the opening live-action frame of this continuous shot) to lock identical "
            "character facial identity, costume, environment materials, lighting and color temperature."
        )
    else:
        ref_clause = "Use image 2 only for lighting, materials, palette and lens rendering."

    pose_hint = _instant_pose_hint(shots, index)
    prompt = (
        "Redraw image 1 as a full-scale live-action film still. Preserve its camera, "
        f"perspective, framing, subject positions and pose ({pose_hint}). {ref_clause} "
        f"Single instantaneous freeze-frame at t={seconds:g}s: sharp facial features, "
        "no double exposure, no duplicate subjects, no miniature effect, text or collage."
    )
    if index and index < len(shots):
        prompt += (
            f" Instantaneous handoff pose completing ({contexts[index - 1]}) "
            f"and entering ({contexts[index]})."
        )
    elif index:
        prompt += f" Final resting state at completion of: {contexts[index - 1]}"
    else:
        prompt += f" Opening state at start of: {contexts[0]}"
    return prompt


def plan(
    project: Project,
    frames: list[Path],
    style: Path,
    out: Path,
    *,
    render: Renderer,
    mode: str,
    actor_sheet: Path | None = None,
    chain_first: bool = False,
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
    raw_style = read_rgb(style)
    actor_img = read_rgb(actor_sheet) if actor_sheet is not None else None
    master = compose_style_board(raw_style, actor_img) if actor_img is not None else raw_style
    size = read_rgb(frames[0]).size
    for frame in frames[1:]:
        if read_rgb(frame).size != size:
            raise ValueError(f"inconsistent geometry dimensions: {frame}")

    out.mkdir(parents=True, exist_ok=False)
    master.save(out / "style.png")
    if actor_img is not None:
        actor_img.save(out / "actor_sheet.png")
    contexts = []
    state = project.story
    for shot in shots:
        contexts.append(project.prompt(shot, state))
        state = state.advance(shot.updates)

    anchors = []
    time = 0
    first_rendered: Image.Image | None = None
    for i, frame in enumerate(frames):
        use_chained = bool(chain_first and i > 0 and first_rendered is not None)
        if use_chained:
            style_ref = (
                compose_style_board(first_rendered, actor_img)
                if actor_img is not None
                else first_rendered
            )
        else:
            style_ref = master
        prompt = build_anchor_prompt(
            shots,
            contexts,
            i,
            time,
            has_actor_sheet=actor_img is not None,
            chained_from_first=use_chained,
        )
        image = render(read_rgb(frame), style_ref, prompt)
        if image.size != size:
            if image.width * size[1] != image.height * size[0]:
                raise ValueError(f"anchor {i}: expected aspect ratio of {size}, got {image.size}")
            image = image.resize(size, Image.Resampling.LANCZOS)
        if i == 0:
            first_rendered = image
        name = f"anchor-{i:03}.png"
        image.save(out / name)
        anchors.append(
            dict(
                seconds=time,
                geometry=str(frame.resolve()),
                file=name,
                chained_from_anchor_0=use_chained,
                prompt=prompt,
            )
        )
        if i < len(shots):
            time += shots[i].duration

    data = project.model_dump(mode="json", exclude_defaults=True)
    for i, (shot, row) in enumerate(zip(shots, data["shots"])):
        row.pop("continue_previous", None)
        row.pop("use_previs", None)
        if i > 0:
            row.setdefault("check_color_continuity", True)
        row.update(
            first_frame=anchors[i]["file"],
            last_frame=anchors[i + 1]["file"],
            prompt=(
                "How the reference pictures align with the target video — "
                f"Picture 1 aligns with the 0.00-second mark; Picture 2 aligns with the {shot.duration:.2f}-second mark. "
                f"Single continuous shot, no cuts or camera jumps. [0-{shot.duration}s] {shot.prompt}"
            ),
        )
    path = out / "project.json"
    Project.model_validate(data, context={"base": out.resolve()})
    manifest = dict(
        mode=mode,
        style="style.png",
        actor_sheet="actor_sheet.png" if actor_img is not None else None,
        chain_first=chain_first,
        duration=time,
        anchors=anchors,
    )
    (out / "timeline.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2))
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2))
    return path


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("project", type=Path)
    cli.add_argument("--style", type=Path, required=True)
    cli.add_argument("--actor-sheet", type=Path, help="optional character face/costume sheet paired with --style")
    cli.add_argument("--chain-first", action="store_true", help="lock anchors 1..N to anchor-000.png identity and lighting")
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
    print(
        plan(
            project,
            frames,
            args.style,
            args.out,
            render=renderer,
            mode="preview" if args.preview else f"edit/{args.model}",
            actor_sheet=args.actor_sheet,
            chain_first=args.chain_first,
        )
    )


if __name__ == "__main__":
    main()
