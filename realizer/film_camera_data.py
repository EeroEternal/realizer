"""Render paired Blender clips and measured camera poses for H3 training."""

import argparse
import json
import random
import subprocess
from pathlib import Path

import bpy
import mathutils

from realizer.film_previs import trajectory


def correspondences(scene, poses, lens, *, exclude=(), cast=None):
    """Exclude moving texture carriers by object name, retaining their occlusion."""
    if cast is None:
        deps = bpy.context.evaluated_depsgraph_get()

        def cast(origin, direction):
            hit, point, _, _, obj, _ = scene.ray_cast(deps, origin, direction)
            return (point, obj.name) if hit else (None, None)

    def pose(sample):
        _, origin, aim = sample
        origin = mathutils.Vector(origin)
        return origin, (mathutils.Vector(aim) - origin).to_track_quat("-Z", "Y")

    a, ra = pose(poses[0])
    b, rb = pose(poses[-1])
    inverse = rb.inverted()
    matches = []
    for i in range(24):
        for j in range(40):
            x, y = (j + 0.5) / 40, (i + 0.5) / 24
            direction = ra @ mathutils.Vector(((x - 0.5) * 36, (0.5 - y) * 21.6, -lens))
            point, name = cast(a, direction.normalized())
            if point is None or name in exclude:
                continue
            local = inverse @ (point - b)
            if local.z >= 0:
                continue
            u = 0.5 - local.x * lens / (36 * local.z)
            v = 0.5 + local.y * lens / (21.6 * local.z)
            if not (0 < u < 1 and 0 < v < 1):
                continue
            dest, _ = cast(b, (point - b).normalized())
            if dest is not None and (dest - point).length < 0.01:
                matches.append([round(n, 6) for n in (x, y, u, v, (point - a).length)])
    if not matches:
        raise ValueError("no visible static scene points")
    return matches


def render(out, seed, validation=False, *, geometry=False, frames=22, clean=False):
    if frames not in (22, 124):
        raise ValueError("expected 22 training frames or 124 inference frames")
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 16 if clean else 4
    scene.cycles.max_bounces = 0
    scene.cycles.use_animated_seed = not clean
    scene.cycles.use_denoising = clean
    scene.render.threads_mode = "FIXED"
    scene.render.threads = 4
    scene.render.resolution_x = 320
    scene.render.resolution_y = 192
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.world = bpy.data.worlds.new("Sky")
    scene.world.color = (0.55, 0.66, 0.8)
    bpy.ops.object.light_add(type="SUN", rotation=(0.5, 0.6, 0.2))
    bpy.context.object.data.energy = 4

    def box(x, y, z, w, h, d, color):
        bpy.ops.mesh.primitive_cube_add(location=(x, y, z))
        ob = bpy.context.object
        ob.scale = (w, h, d)
        mat = bpy.data.materials.new("Brick")
        mat.diffuse_color = (*color, 1)
        ob.data.materials.append(mat)

    random.seed(20 + seed)
    box(0, 0, -0.1, 35, 35, 0.1, (0.38, 0.35, 0.31))
    for i in range(6):
        for sign in [-1, 1]:
            x = sign * 5
            y = i * 4 - 5
            h = random.uniform(1.4, 2.8)
            box(x, y, h, 2, 1.96, h, (random.uniform(0.12, 0.4), 0.18, 0.12))
            box(x, y, h * 2, 2.25, 2, 0.18, (0.07, 0.08, 0.10))
            box(x - 2 * sign, y, 1.1, 0.1, 0.62, 1.1, (0.44, 0.08, 0.04))
            box(x - 2 * sign, y - 1.3, 1.55, 0.1, 0.36, 0.5, (0.04, 0.05, 0.07))
    for i in [-1, 0, 1]:
        box(i * 2, 8, 1, 0.55, 1, 1, (0.15, 0.23, 0.12))
    bpy.ops.object.camera_add()
    cam = scene.camera = bpy.context.object
    cam.data.lens = 32
    rows = []
    for k, path in enumerate(["track", "push", "orbit", "track", "pull", "crane"]):
        if validation and k != 3:
            continue
        spec = {
            "start": [random.uniform(-0.6, 0.6), -7, random.uniform(1.4, 2.1)],
            "target": [0, 2, 1.4],
            "lens_mm": 32,
            "path": path,
            "arc_deg": random.choice([-15, 15]),
            "travel_m": random.uniform(1, 1.6) * (-1 if k == 3 else 1),
        }
        poses = trajectory(spec, frames)
        for j, pos, aim in poses:
            scene.frame_set(j)
            cam.location = pos
            cam.rotation_euler = (
                (mathutils.Vector(aim) - mathutils.Vector(pos))
                .to_track_quat("-Z", "Y")
                .to_euler()
            )
            scene.render.filepath = str(out / f"frame{j:03d}.png")
            bpy.ops.render.render(write_still=True)
        video = f"scene{seed}-move{k}.mp4"
        subprocess.run(
            [
                "ffmpeg",
                "-v",
                "error",
                "-n",
                "-framerate",
                "24",
                "-i",
                str(out / "frame%03d.png"),
                "-pix_fmt",
                "yuv420p",
                "-crf",
                "13",
                str(out / video),
            ],
            check=True,
        )
        rows.append(
            {
                "video": video,
                "prompt": "A continuous shot along an empty street between low buildings.",
                "camera": {
                    "lens_mm": 32,
                    "poses": [[j, *pos, *aim] for j, pos, aim in poses],
                },
            }
        )
        if geometry:
            # H3 maps 17*n+5 source frames onto 5*n+2 time bins. Cast each
            # endpoint independently so newly occluded surfaces are excluded.
            tracks = []
            intervals = (frames - 5) // 17 * 5 + 1
            for step in range(1, intervals + 1):
                t = step / intervals
                index = t * (len(poses) - 1)
                lo = int(index)
                hi = min(lo + 1, len(poses) - 1)
                alpha = index - lo
                sample = [index + 1]
                for axis in (1, 2):
                    sample.append(
                        [
                            a + alpha * (b - a)
                            for a, b in zip(
                                poses[lo][axis], poses[hi][axis], strict=True
                            )
                        ]
                    )
                pairs = correspondences(scene, [poses[0], sample], cam.data.lens)
                if step == intervals:
                    rows[-1]["tracks"] = pairs
                tracks.append(pairs)
            rows[-1]["trajectory_tracks"] = tracks
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--scenes", type=int, default=3)
    cli.add_argument("--geometry", action="store_true")
    cli.add_argument(
        "--guide-seed",
        type=int,
        help="render only one 124-frame Blender tracking guide with geometry",
    )
    cli.add_argument(
        "--clean-guide",
        action="store_true",
        help="use a fixed Cycles seed, 16 samples and spatial denoising",
    )
    args = cli.parse_args()
    if args.clean_guide and args.guide_seed is None:
        cli.error("--clean-guide requires --guide-seed")
    if args.scenes < 1:
        cli.error("positive scene count required")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    if args.guide_seed is not None:
        rows = render(
            out,
            args.guide_seed,
            True,
            geometry=True,
            frames=124,
            clean=args.clean_guide,
        )
    else:
        for seed in range(args.scenes):
            rows.extend(render(out, seed, geometry=args.geometry))
        rows.extend(render(out, args.scenes, True, geometry=args.geometry))
    for frame in out.glob("frame???.png"):
        frame.unlink()
    (out / "manifest.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
