"""Render paired Blender clips and measured camera poses for H3 training."""

import argparse
import json
import random
import subprocess
from pathlib import Path

import bpy
import mathutils

from realizer.film_previs import trajectory


def correspondences(scene, poses, lens):
    """Ray-cast a static scene, discard occluded first-to-last correspondences."""
    deps = bpy.context.evaluated_depsgraph_get()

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
            hit, point, *_ = scene.ray_cast(deps, a, direction.normalized())
            if not hit:
                continue
            local = inverse @ (point - b)
            if local.z >= 0:
                continue
            u = 0.5 - local.x * lens / (36 * local.z)
            v = 0.5 + local.y * lens / (21.6 * local.z)
            if not (0 < u < 1 and 0 < v < 1):
                continue
            visible, dest, *_ = scene.ray_cast(deps, b, (point - b).normalized())
            if visible and (dest - point).length < 0.01:
                matches.append([round(n, 6) for n in (x, y, u, v, (point - a).length)])
    if not matches:
        raise ValueError("no visible static scene points")
    return matches


def render(out, seed, validation=False, *, geometry=False):
    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 4
    scene.cycles.max_bounces = 0
    scene.cycles.use_animated_seed = True
    scene.cycles.use_denoising = False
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
        poses = trajectory(spec, 22)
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
            rows[-1]["tracks"] = correspondences(scene, poses, cam.data.lens)
    return rows


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("out", type=Path)
    cli.add_argument("--scenes", type=int, default=3)
    cli.add_argument("--geometry", action="store_true")
    args = cli.parse_args()
    if args.scenes < 1:
        cli.error("positive scene count required")
    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=False)
    rows = []
    for seed in range(args.scenes):
        rows.extend(render(out, seed, geometry=args.geometry))
    rows.extend(render(out, args.scenes, True, geometry=args.geometry))
    for frame in out.glob("frame???.png"):
        frame.unlink()
    (out / "manifest.json").write_text(json.dumps(rows, indent=2))


if __name__ == "__main__":
    main()
