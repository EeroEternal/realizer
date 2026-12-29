"""Render a 124-frame H3 camera guide from an existing static Blender set."""

import argparse
import json
import subprocess
from pathlib import Path

import bpy
from mathutils import Vector

from realizer.film_camera_data import correspondences
from realizer.film_previs import trajectory


def static_cast():
    """Reuse one world-space visibility tree for opaque static mesh sets."""
    from mathutils.bvhtree import BVHTree

    vertices, faces, names = [], [], []
    for instance in bpy.context.evaluated_depsgraph_get().object_instances:
        obj = instance.object
        if obj.type != "MESH" or obj.hide_render or not obj.visible_camera:
            continue
        mesh = obj.data
        offset = len(vertices)
        matrix = instance.matrix_world.copy()
        vertices.extend(matrix @ v.co for v in mesh.vertices)
        faces.extend(
            tuple(offset + i for i in tri.vertices) for tri in mesh.loop_triangles
        )
        names.extend([obj.name] * len(mesh.loop_triangles))
    if not faces:
        raise ValueError("no visible mesh surfaces")
    tree = BVHTree.FromPolygons(vertices, faces, all_triangles=True)

    def cast(origin, direction):
        point, _, index, _ = tree.ray_cast(origin, direction)
        return point, names[index] if index is not None else None

    return cast


def plate_coverage(cast, poses, lens, names, *, rows=12, cols=20):
    """Fraction of each latent patch occupied by a visible movie surface."""
    result = []
    for _, origin, aim in poses:
        eye = Vector(origin)
        rotation = (Vector(aim) - eye).to_track_quat("-Z", "Y")
        grid = [[0.0] * cols for _ in range(rows)]
        for i in range(rows * 4):
            y = (0.5 - (i + 0.5) / (rows * 4)) * 21.6
            for j in range(cols * 4):
                x = ((j + 0.5) / (cols * 4) - 0.5) * 36
                _, name = cast(eye, rotation @ Vector((x, y, -lens)).normalized())
                if name in names:
                    grid[i // 4][j // 4] += 1 / 16
        result.append(grid)
    return result


def prepare(source, spec):
    if spec["path"] not in {"track", "push", "pull", "orbit", "crane"}:
        raise ValueError("use a continuous camera path")
    bpy.ops.wm.open_mainfile(
        filepath=str(source.resolve()), load_ui=False, use_scripts=False
    )
    scene = bpy.context.scene
    exclude = set(spec.get("exclude", []))
    if exclude.difference(scene.objects.keys()):
        raise ValueError("unknown excluded Blender object")
    if not set(spec.get("plates", [])) <= exclude:
        raise ValueError("movie plates must also be excluded from static tracks")
    for img in bpy.data.images:
        if (
            img.source == "MOVIE"
            and not img.packed_file
            and not Path(bpy.path.abspath(img.filepath)).is_file()
        ):
            raise ValueError(f"missing movie texture {img.name}")
    if "movie_offset" in spec:
        for material in bpy.data.materials:
            if not material.use_nodes:
                continue
            for node in material.node_tree.nodes:
                if (
                    node.type == "TEX_IMAGE"
                    and node.image
                    and node.image.source == "MOVIE"
                ):
                    node.image_user.frame_offset = spec["movie_offset"]
    # Build an independent camera so existing keyframes cannot change the path.
    data = bpy.data.cameras.new("Guide")
    data.sensor_fit = "HORIZONTAL"
    data.sensor_width = 36
    data.lens = spec["lens_mm"]
    cam = bpy.data.objects.new("Guide", data)
    scene.collection.objects.link(cam)
    scene.camera = cam
    r = scene.render
    r.engine = "CYCLES"
    r.resolution_x, r.resolution_y = 640, 384
    r.resolution_percentage = 100
    r.pixel_aspect_x = r.pixel_aspect_y = 1
    r.use_border = r.use_motion_blur = r.use_sequencer = r.use_compositing = False
    r.use_persistent_data = True
    r.image_settings.file_format = "PNG"
    r.image_settings.color_mode = "RGB"
    r.fps, r.fps_base = 24, 1.0
    scene.cycles.samples = spec.get("samples", 5)
    scene.cycles.use_animated_seed = False
    scene.cycles.use_denoising = True
    return scene, cam, exclude


def render(source, spec, out):
    scene, cam, exclude = prepare(source, spec)
    poses = trajectory(spec, 124)
    out.mkdir(parents=True, exist_ok=False)
    for frame, origin, aim in poses:
        scene.frame_set(frame)
        scene.camera = cam
        cam.location = origin
        cam.rotation_euler = (
            (Vector(aim) - Vector(origin)).to_track_quat("-Z", "Y").to_euler()
        )
        bpy.context.view_layer.update()
        scene.render.filepath = str(out / f"frame{frame:03d}.png")
        bpy.ops.render.render(write_still=True)
    video = out / "guide.mp4"
    subprocess.run(
        [
            "ffmpeg",
            "-v",
            "error",
            "-n",
            "-framerate",
            "24",
            "-start_number",
            "1",
            "-i",
            str(out / "frame%03d.png"),
            "-pix_fmt",
            "yuv420p",
            "-crf",
            "13",
            str(video),
        ],
        check=True,
    )
    # Evaluate the same continuous path at the 37 latent timestamps.
    lens = cam.data.lens
    cast = static_cast()
    tracks = [
        correspondences(scene, [poses[0], pose], lens, exclude=exclude, cast=cast)
        for pose in trajectory(spec, 37)[1:]
    ]
    row = {
        "video": video.name,
        "prompt": spec.get("prompt", ""),
        "camera": {
            "lens_mm": lens,
            "poses": [[frame, *p, *a] for frame, p, a in poses],
        },
        "trajectory_tracks": tracks,
        "tracks": tracks[-1],
    }
    if spec.get("plates"):
        row["plate_coverage"] = plate_coverage(
            cast, trajectory(spec, 37), lens, set(spec["plates"])
        )
    (out / "manifest.json").write_text(json.dumps([row]))


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("spec", type=Path)
    cli.add_argument("out", type=Path)
    args = cli.parse_args()
    render(args.source, json.loads(args.spec.read_text()), args.out.resolve())
