"""Export one Bob shot as an H3 FL2VA guide with visible mesh correspondences."""

import argparse
import itertools
import json
import math
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

import numpy as np

from .film_previs_bob import _encode, build_pipe, camera_plan, find_bob
from .film_previs_world import plan_world
from .film_project import Project
from .media import ffmpeg_path


def camera(eye, aim, roll, lens, width, height):
    """OpenCV world-to-camera transform, pixel centers at (i+.5, j+.5)."""
    forward = np.subtract(aim, eye, dtype=float)
    if np.linalg.norm(forward) < 1e-8:
        raise ValueError("camera is at target")
    forward /= np.linalg.norm(forward)
    right = np.cross(forward, [0, 0, 1])
    if np.linalg.norm(right) < 1e-6:
        right = np.array([1.0, 0.0, 0.0])
    right /= np.linalg.norm(right)
    angle = math.radians(roll)
    right = right * math.cos(angle) + np.cross(right, forward) * math.sin(angle)
    rotation = np.stack([right, np.cross(forward, right), forward])
    focal = max(width, height) * lens / 36
    k = np.array([[focal, 0, width / 2], [0, focal, height / 2], [0, 0, 1]])
    return k, np.column_stack([rotation, -rotation @ eye])


def read_mesh(path):
    """Bob --scene OBJ uses global, one-based vertex IDs and convex faces."""
    vertices, faces, ids, names = [], [], [], []
    for line in path.read_text().splitlines():
        if line.startswith("o "):
            names.append(line[2:])
        elif line.startswith("v "):
            vertices.append([float(x) for x in line.split()[1:]])
        elif line.startswith("f "):
            face = [int(x) - 1 for x in line.split()[1:]]
            for a, b in itertools.pairwise(face[1:]):
                faces.append((face[0], a, b))
                ids.append(len(names))
    if not faces or not names:
        raise ValueError("empty Bob scene")
    return np.array(vertices), np.array(faces), np.array(ids, dtype=np.uint16), names


def rasterize(triangles, width, height):
    """Ray-triangle intersections in homogeneous pixel space, including near-plane crossings."""
    inv_z = np.zeros((height, width))
    index = np.full((height, width), -1, dtype=np.int32)
    z = triangles[:, :, 2]
    valid = (z.max(axis=1) > 0) & (np.abs(np.linalg.det(triangles)) > 1e-10)
    selected = np.flatnonzero(valid)
    tri = triangles[selected]
    xy = tri[:, :, :2] / np.maximum(tri[:, :, 2:], 1e-9)
    bounds = np.array([width, height])
    lo = np.floor(xy.min(axis=1)).clip(0, bounds).astype(int)
    hi = np.ceil(xy.max(axis=1)).clip(0, bounds).astype(int)
    # A triangle crossing the eye plane can extend outside its projected box.
    crossing = tri[:, :, 2].min(axis=1) <= 0
    lo[crossing], hi[crossing] = 0, bounds
    matrices = np.linalg.inv(tri)
    xs, ys = np.arange(width) + 0.5, np.arange(height) + 0.5
    for i, (x, y), (u, v), m in zip(selected, lo, hi, matrices, strict=True):
        if u <= x or v <= y:
            continue
        # [x,y,1] @ inverse yields perspective weights divided by camera Z.
        terms = xs[x:u, None] * m[0] + m[2]
        w = terms[None, :, :] + ys[y:v, None, None] * m[1]
        depth = w[:, :, 0] + w[:, :, 1] + w[:, :, 2]
        old = inv_z[y:v, x:u]
        keep = (
            (w[:, :, 0] >= -1e-10)
            & (w[:, :, 1] >= -1e-10)
            & (w[:, :, 2] >= -1e-10)
            & (depth > old)
        )
        old[keep] = depth[keep]
        index[y:v, x:u][keep] = i
    depth = np.divide(1, inv_z, out=np.zeros_like(inv_z), where=inv_z > 0)
    return depth, index


def samples(triangles, index, step):
    y, x = np.mgrid[
        step // 2 : index.shape[0] : step, step // 2 : index.shape[1] : step
    ]
    ids = index[y, x]
    found = ids >= 0
    ids = ids[found]
    pixels = np.column_stack([x[found] + 0.5, y[found] + 0.5, np.ones(len(ids))])
    unique, lookup = np.unique(ids, return_inverse=True)
    inverse = np.linalg.inv(triangles[unique])
    weights = np.einsum("ni,nij->nj", pixels, inverse[lookup])
    return pixels[:, :2], ids, weights / weights.sum(axis=1, keepdims=True)


def reproject(source, triangles, depth, objects, ids):
    """Advect surface samples by their triangle barycentrics, rejecting occlusion."""
    xy, faces, weights = source
    p = np.einsum("ni,nij->nj", weights, triangles[faces])
    z = p[:, 2]
    uv = p[:, :2] / np.maximum(z[:, None], 1e-9)
    h, w = depth.shape
    inside = np.flatnonzero((z > 0) & (uv >= 0).all(axis=1) & (uv < [w, h]).all(axis=1))
    x, y = uv[inside].astype(int).T
    visible = (objects[y, x] == ids[faces[inside]]) & np.isclose(
        depth[y, x], z[inside], rtol=0.006, atol=0.002
    )
    pick = inside[visible]
    return np.column_stack([xy[pick], uv[pick], z[pick]])


def render(project, out, shot_number=1, duration=5, bob=None, width=640, height=384):
    if not 1 <= shot_number <= len(project.shots) or not 5 <= duration <= 14:
        raise ValueError("choose an existing shot and duration 5..14 seconds")
    if min(width, height) < 32 or width % 32 or height % 32:
        raise ValueError("width and height must be multiples of 32")
    bob = find_bob(bob)
    frames = math.ceil((duration * 24 - 5) / 17) * 17 + 5
    latent = (frames - 5) // 17 * 5 + 2
    project = project.model_copy(deep=True)
    project.shots = project.shots[:shot_number]
    shot = project.shots[-1]
    shot.duration = duration
    step = plan_world(project)[1][-1]
    job = {
        "camera": shot.camera.model_dump(mode="json"),
        "duration": frames / 24,
        "stage": step.stage,
        "cast": step.cast,
        "video": True,
        "fps": 24,
    }
    plan = camera_plan(job)
    out.mkdir(parents=True, exist_ok=False)
    pipe = out / "stage.pipe"
    pipe.write_text(build_pipe(job, width=width, height=height))
    layers = out / "layers"
    layers.mkdir()
    poses, extrinsics, tracks = [], [], []
    keys = plan["keys"]
    key_times = [key["frame"] / (frames - 1) for key in keys]
    video = {i / (frames - 1): i + 1 for i in range(frames)}
    latent_times = {i / (latent - 1) for i in range(1, latent)}
    previous = None
    with TemporaryDirectory(dir=out) as folder:
        mesh = Path(folder) / "stage.obj"
        for t in sorted(video.keys() | latent_times):
            subprocess.run(
                [
                    bob,
                    "eval",
                    "--scene",
                    "--set",
                    f"progress={t}",
                    "--out",
                    str(mesh),
                    str(pipe),
                ],
                check=True,
                stdout=subprocess.DEVNULL,
            )
            vertices, faces, ids, names = read_mesh(mesh)
            if t == 0:
                topology = faces, ids, names
            elif (
                names != topology[2]
                or not np.array_equal(faces, topology[0])
                or not np.array_equal(ids, topology[1])
            ):
                raise ValueError("Bob mesh topology changed during the shot")
            eye, aim = [
                [
                    float(np.interp(t, key_times, axis))
                    for axis in zip(*(key[field] for key in keys), strict=True)
                ]
                for field in ("position", "target")
            ]
            k, rt = camera(
                eye, aim, t * plan["roll_deg"], plan["lens_mm"], width, height
            )
            triangles = (vertices @ (k @ rt[:, :3]).T + k @ rt[:, 3])[faces]
            depth, index = rasterize(triangles, width, height)
            objects = np.where(index >= 0, ids[index], 0)
            if t == 0:
                first = samples(triangles, index, 8)
            if t in latent_times:
                points = reproject(first, triangles, depth, objects, ids)
                tracks.append(
                    (points / [width, height, width, height, 1]).round(7).tolist()
                )
            if t in video:
                frame = video[t]
                poses.append([frame, *eye, *aim])
                extrinsics.append(rt.tolist())
                if previous is not None:
                    points = reproject(previous, triangles, depth, objects, ids)
                    np.savez_compressed(
                        layers / f"flow{frame - 1:03}.npz",
                        xy=points[:, :2].astype("f4"),
                        delta=(points[:, 2:4] - points[:, :2]).astype("f4"),
                    )
                previous = samples(triangles, index, 1)
                np.savez_compressed(
                    layers / f"frame{frame:03}.npz",
                    depth=depth.astype("f4"),
                    object_id=objects,
                )
        raw = Path(folder) / "guide.y4m"
        subprocess.run(
            [
                bob,
                "eval",
                "--fast",
                "--frames",
                str(frames),
                "--fps",
                "24",
                "--render",
                str(raw),
                str(pipe),
            ],
            check=True,
            stdout=subprocess.DEVNULL,
        )
        _encode(
            ["-i", str(raw), "-c:v", "libx264", "-pix_fmt", "yuv420p", "-crf", "13"],
            out / "guide.mp4",
        )
        subprocess.run(
            [
                ffmpeg_path(),
                "-v",
                "error",
                "-i",
                str(raw),
                "-vf",
                f"select='eq(n,0)+eq(n,{frames - 1})'",
                "-fps_mode",
                "vfr",
                str(Path(folder) / "%d.png"),
            ],
            check=True,
        )
        for i, n in [(1, 1), (2, frames)]:
            (Path(folder) / f"{i}.png").replace(out / f"frame{n:03}.png")
    row = {
        "video": "guide.mp4",
        "prompt": shot.prompt,
        "camera": {"lens_mm": plan["lens_mm"], "poses": poses},
        "trajectory_tracks": tracks,
        "tracks": tracks[-1],
    }
    (out / "manifest.json").write_text(json.dumps([row], separators=(",", ":")))
    (out / "geometry.json").write_text(
        json.dumps(
            {
                "K": k.tolist(),
                "world_to_camera": extrinsics,
                "width": width,
                "height": height,
                "objects": dict(enumerate(names, 1)),
                "props": list(step.stage["props"]),
                "duration": duration,
                "frames": frames,
            },
            indent=2,
        )
    )


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("source", type=Path)
    cli.add_argument("out", type=Path)
    cli.add_argument("--shot", type=int, default=1)
    cli.add_argument("--duration", type=int, default=5)
    cli.add_argument("--width", type=int, default=640)
    cli.add_argument("--height", type=int, default=384)
    cli.add_argument("--bob")
    args = cli.parse_args()
    render(
        Project.load(args.source),
        args.out,
        args.shot,
        args.duration,
        args.bob,
        width=args.width,
        height=args.height,
    )
