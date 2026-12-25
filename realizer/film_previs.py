"""Standalone Blender 4 worker, run via blender -b -P or a Python with bpy."""

import json
import sys
from pathlib import Path


def render(job):
    import bpy

    bpy.ops.wm.read_factory_settings(use_empty=True)
    scene = bpy.context.scene
    scene.render.engine = "CYCLES"
    scene.cycles.samples = 3
    scene.render.resolution_x, scene.render.resolution_y = 672, 384
    scene.render.resolution_percentage = 100
    scene.render.fps = 24
    scene.frame_end = 24 * job["duration"]
    scene.world = bpy.data.worlds.new("Stage")
    scene.world.color = (0.12, 0.14, 0.18)
    bpy.ops.mesh.primitive_plane_add(size=100)
    bpy.ops.object.light_add(type="AREA", location=(-2, -3, 6))
    bpy.context.object.data.energy = 950
    bpy.context.object.data.size = 4
    bpy.ops.object.camera_add()
    cam = scene.camera = bpy.context.object
    spec = job["camera"]
    cam.data.lens = spec["lens_mm"]
    for frame, pos in [(1, spec["start"]), (scene.frame_end, spec["end"])]:
        cam.location = pos
        cam.keyframe_insert("location", frame=frame)
    bpy.ops.object.empty_add(location=spec["target"])
    constraint = cam.constraints.new("TRACK_TO")
    constraint.target = bpy.context.object
    constraint.track_axis = "TRACK_NEGATIVE_Z"
    constraint.up_axis = "UP_Y"
    for idx, (name, role) in enumerate(job["cast"].items()):
        bpy.ops.object.empty_add()
        root = bpy.context.object
        root.name = name
        mat = bpy.data.materials.new(name)
        mat.diffuse_color = [(0.85, 0.22, 0.06, 1), (0.05, 0.32, 0.58, 1), (0.2, 0.6, 0.22, 1)][idx % 3]
        for z, radius, height in [(0.73, 0.26, 0.73), (1.62, 0.18, 0.2)]:
            bpy.ops.mesh.primitive_uv_sphere_add(location=(0, 0, z))
            part = bpy.context.object
            part.parent = root
            part.scale = (radius, radius, height)
            part.data.materials.append(mat)
        for frame, pos in [(1, role["start"]), (scene.frame_end, role["end"] or role["start"])]:
            root.location = pos
            root.keyframe_insert("location", frame=frame)
    out = Path(job["out"])
    scene.frame_set(1)
    bpy.ops.wm.save_as_mainfile(filepath=str(out / "stage.blend"))
    poses = []
    for f in range(1, scene.frame_end + 1):
        scene.frame_set(f)
        m = cam.matrix_world
        poses.append(
            {
                "frame": f - 1,
                "extrinsics_c2w": [[round(float(m[r][c]), 6) for c in range(4)] for r in range(4)],
            }
        )
    (out / "blender_camera_poses.json").write_text(json.dumps({"fps": 24, "frames": poses}, indent=2))
    for frame, label in [(1, "start"), (scene.frame_end // 2, "middle"), (scene.frame_end, "end")]:
        scene.frame_set(frame)
        scene.render.filepath = str(out / f"{label}.png")
        bpy.ops.render.render(write_still=True)


if __name__ == "__main__":
    render(json.loads(Path(sys.argv[-1]).read_text()))
