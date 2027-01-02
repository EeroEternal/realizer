"""Bob 3D previs renderer. Generates a .pipe stage script and renders stills and optional video via `bob eval`."""

from __future__ import annotations

import json
import math
import os
import re
import shutil
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .film_previs import trajectory
from .film_previs_motion import biped_lines, prop_lines
from .media import ffmpeg_path

PREVIS_WIDTH = 672
PREVIS_HEIGHT = 384
PREVIS_SPP = 16
ACTOR_COLORS = (
    (0.85, 0.22, 0.06),
    (0.05, 0.32, 0.58),
    (0.20, 0.60, 0.22),
)


def find_bob(explicit: str | None = None) -> str:
    """Locate a Bob executable from an explicit path, env var, PATH, or local checkout."""
    if explicit and explicit != "auto":
        return explicit
    env_bin = os.environ.get("REALIZER_BOB_BIN")
    if env_bin:
        return env_bin
    on_path = shutil.which("bob")
    if on_path:
        return on_path
    fallback = Path.home() / "github" / "bob" / "dist" / "bob-linux-x86_64"
    if fallback.is_file() and os.access(fallback, os.X_OK):
        return str(fallback)
    raise FileNotFoundError(
        "Bob executable not found; pass --bob /path/to/bob, set REALIZER_BOB_BIN, or put `bob` on PATH"
    )


def lens_mm_to_vfov(
    lens_mm: float,
    width: int = PREVIS_WIDTH,
    height: int = PREVIS_HEIGHT,
    sensor_width_mm: float = 36.0,
) -> float:
    """Convert a Blender full-frame focal length (mm) to Bob's vertical FOV (degrees)."""
    half_h = sensor_width_mm / (2.0 * lens_mm)
    half_v = half_h * (height / width) if width >= height else half_h
    return 2.0 * math.degrees(math.atan(half_v))


def _fmt(value: float) -> str:
    return f"{float(value):.6g}"


def _lerp_expr(start: float, end: float) -> str:
    if start == end:
        return _fmt(start)
    return f"({_fmt(start)} + ({_fmt(end - start)}) * progress)"


def _safe_ident(name: str, idx: int) -> str:
    cleaned = re.sub(r"[^a-zA-Z0-9_]+", "_", name).strip("_").lower()
    if not cleaned or cleaned[0].isdigit():
        cleaned = f"actor_{idx}"
    return f"cast_{idx}_{cleaned}"


def _vector(values):
    return "(" + ",".join(map(_fmt, values)) + ")"


def camera_plan(job: dict) -> dict:
    camera = job["camera"]
    fps = job.get("fps", 24)
    if type(fps) is not int or not 1 <= fps <= 120:
        raise ValueError("previs fps must be an integer from 1 to 120")
    frames = max(1, round(job.get("duration", 5) * fps))
    keys = trajectory(camera, max(2, frames))
    return {
        "fps": fps,
        "frames": frames,
        "path": camera.get("path", "manual"),
        "lens_mm": camera["lens_mm"],
        "roll_deg": camera.get("roll_deg", 0),
        "keys": [
            {"frame": i - 1, "position": pos, "target": aim}
            for i, pos, aim in keys
            if i <= frames
        ],
    }


def _camera_expr(plan, field):
    keys = plan["keys"]
    if all(k[field] == keys[0][field] for k in keys):
        return _vector(keys[0][field])
    pairs = ",".join(f"({k['frame']},{_vector(k[field])})" for k in keys)
    return f'keys(progress * {plan["frames"] - 1},[{pairs}],ease="linear")'


def geometry_lines(stage: dict, cast: dict, *, floor: bool = True) -> list[str]:
    """Use the same geometry for reusable GLB assets and animated shot scripts."""
    lines = (
        [
            (
                f"floor = plane(100, 100) | move(0,0,{_fmt(stage.get('height', 0))})"
                f" | mat(color={_vector(stage.get('floor', (0.45,) * 3))}, roughness=0.85)"
            ),
        ]
        if floor
        else []
    )

    prop_ids = {name: i for i, name in enumerate(stage.get("props", {}))}
    for name, i in prop_ids.items():
        prop = stage["props"][name]
        start = prop["center"]
        end = prop.get("end", start)
        xyz = [_lerp_expr(a, b) for a, b in zip(start, end, strict=True)]
        lines.extend(prop_lines(i, prop, xyz, _vector(prop["color"])))

    for idx, (name, role) in enumerate(cast.items()):
        idx = role.get("slot", idx)
        start = role.get("start") or (0, 0, 0)
        end = role.get("end") or start
        r, g, b = ACTOR_COLORS[idx % len(ACTOR_COLORS)]
        ident = _safe_ident(name, idx)
        if role.get("rig") == "biped":
            lines.extend(biped_lines(ident, role, _vector((r, g, b)), prop_ids))
            continue
        px = _lerp_expr(start[0], end[0])
        py = _lerp_expr(start[1], end[1])
        pz = _lerp_expr(start[2], end[2])
        lines.extend(
            [
                f"_{ident}_x = {px}",
                f"_{ident}_y = {py}",
                f"_{ident}_z = {pz}",
                f"_{ident}_torso = sphere(1, segs=24, rings=16) | scale(0.26, 0.26, 0.73) | move(_{ident}_x, _{ident}_y, _{ident}_z + 0.73)",
                f"_{ident}_head = sphere(1, segs=20, rings=14) | scale(0.18, 0.18, 0.2) | move(_{ident}_x, _{ident}_y, _{ident}_z + 1.62)",
                f"{ident} = join([_{ident}_torso, _{ident}_head]) | smooth() | mat(color=({_fmt(r)}, {_fmt(g)}, {_fmt(b)}), roughness=0.6)",
            ]
        )

    return lines


def build_pipe(
    job: dict,
    *,
    width: int = PREVIS_WIDTH,
    height: int = PREVIS_HEIGHT,
    spp: int = PREVIS_SPP,
) -> str:
    """Emit a Bob-Pipe script matching `film_previs.py`'s stage layout."""
    spec = job["camera"]
    plan = camera_plan(job)
    stage = job.get("stage", {})
    last = plan["frames"] - 1
    vfov = lens_mm_to_vfov(spec["lens_mm"], width=width, height=height)

    lines = [
        "# Generated by realizer.film_previs_bob",
        f"progress = frame / {last}" if last and job.get("video") else "progress = 0.0",
        *geometry_lines(stage, job.get("cast", {})),
    ]

    position = _camera_expr(plan, "position")
    target = _camera_expr(plan, "target")
    roll = f", roll={_fmt(plan['roll_deg'])} * progress" if plan["roll_deg"] else ""
    world = (
        "(0.68, 0.82, 1)"
        if stage.get("layout") in ("pier", "street")
        else "(0.12, 0.14, 0.18)"
    )
    lines.extend(
        [
            f"world(color={world}, strength=0.6)",
            'light("area", at=(-2, -3, 6), look=(0, 0, 0), power=950, size=4)',
            f"camera({position}, {target}, fov={_fmt(vfov)}{roll})",
            f"render(size=({width}, {height}), spp={spp}, ground=false, denoise=true)",
            "",
        ]
    )
    return "\n".join(lines)


def render(job: dict, executable: str | None = None) -> Path:
    """Render start/middle/end previs PNGs and stage.glb with Bob, returning start.png."""
    bob_bin = find_bob(executable)
    out = Path(job["out"])
    pipe_path = out / "stage.pipe"
    pipe_path.write_text(build_pipe(job), encoding="utf8")

    plan = camera_plan(job)
    (out / "camera.json").write_text(json.dumps(plan, indent=2), encoding="utf8")
    last = plan["frames"] - 1
    frames = [(0, "start"), (last // 2, "middle"), (last, "end")]
    with (out / "bob.log").open("w", encoding="utf8") as log:
        for frame, label in frames:
            progress = frame / last if last else 0
            cmd = [bob_bin, "eval", "--set", f"progress={progress}"]
            if label == "start":
                cmd.extend(["--scene", "--out", str(out / "stage.glb")])
            cmd.extend(["--render", str(out / f"{label}.png"), str(pipe_path)])
            subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
        if job.get("video"):
            with TemporaryDirectory(dir=out) as tmp:
                raw = Path(tmp) / "motion.y4m"
                cmd = [bob_bin, "eval"]
                if job.get("fast"):
                    cmd.append("--fast")
                cmd.extend(
                    [
                        "--frames",
                        str(plan["frames"]),
                        "--fps",
                        str(plan["fps"]),
                        "--render",
                        str(raw),
                        str(pipe_path),
                    ]
                )
                subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
                _encode(
                    [
                        "-i",
                        str(raw),
                        "-c:v",
                        "libx264",
                        "-pix_fmt",
                        "yuv420p",
                        "-crf",
                        "17",
                    ],
                    out / "previs.mp4",
                )
    return out / "start.png"


def _encode(args, output):
    with TemporaryDirectory(dir=output.parent) as tmp:
        staged = Path(tmp) / "previs.mp4"
        subprocess.run(
            [
                ffmpeg_path(),
                "-nostdin",
                "-v",
                "error",
                "-xerror",
                *args,
                "-an",
                "-movflags",
                "+faststart",
                str(staged),
            ],
            check=True,
        )
        staged.replace(output)


def join_previews(out: Path, shots: int) -> None:
    """Concatenate identically encoded shots without another lossy encode."""
    with TemporaryDirectory(dir=out) as tmp:
        manifest = Path(tmp) / "shots.txt"
        manifest.write_text(
            "".join(f"file '../shot-{i:03}/previs.mp4'\n" for i in range(1, shots + 1))
        )
        _encode(
            ["-f", "concat", "-safe", "0", "-i", str(manifest), "-c:v", "copy"],
            out / "previs.mp4",
        )
