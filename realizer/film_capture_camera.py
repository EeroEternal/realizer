"""Import a DroneToBlender SIMPLE_RADIAL survey without running its Python code."""

import json
import math
from pathlib import Path

import cv2
import numpy as np

from .film_capture_layout import buildings

WIDTH, HEIGHT, FPS, FRAMES = 640, 384, 24, 124
CREDIT = (
    "Stanley Hong Kong Drone 2020 by Bert Brothers, "
    "https://commons.wikimedia.org/wiki/File:Stanley_Hong_Kong_Drone_2020.webm "
    "CC BY 3.0 https://creativecommons.org/licenses/by/3.0/ . "
    "Survey by https://github.com/pradeepxkapoor/DroneToBlender . "
    "Resampled, cropped and reprojected by Realizer."
)


class Survey:
    """OpenCV world-to-camera rotations, camera centers and zero-based source times."""

    def __init__(self, poses, width, height, fps):
        items = sorted((int(k), v) for k, v in poses.items())
        self.times = np.array([k for k, _ in items], dtype=float)
        if (
            len(items) < 2
            or self.times[0] < 0
            or not np.all(np.diff(self.times) > 0)
            or not all(math.isfinite(x) and x > 0 for x in (width, height, fps))
        ):
            raise ValueError("invalid survey timing or dimensions")
        self.fps = fps
        self.centers = np.array([p["C"] for _, p in items], dtype=float)
        self.rotations = np.array([p["R"] for _, p in items], dtype=float)
        r = self.rotations
        if (
            self.centers.shape != (len(items), 3)
            or not np.isfinite(self.centers).all()
            or r.shape != (len(items), 3, 3)
            or not np.isfinite(r).all()
            or not np.allclose(r @ r.transpose(0, 2, 1), np.eye(3), atol=1e-6)
            or not np.allclose(np.linalg.det(r), 1)
        ):
            raise ValueError("expected finite centers and proper rotations")
        intrinsics = np.array(
            [[p["f"], p["cx"], p["cy"], p.get("k", 0)] for _, p in items], dtype=float
        )
        f, cx, cy, self.k = intrinsics[0]
        if (
            f <= 0
            or not np.isfinite(intrinsics).all()
            or not np.allclose(intrinsics, intrinsics[0])
        ):
            raise ValueError("expected one fixed SIMPLE_RADIAL lens")
        # Render undistorted points. Scale both axes equally, then center crop.
        scale = max(WIDTH / width, HEIGHT / height)
        self.K = np.array(
            [
                [scale * f, 0, WIDTH / 2 + scale * (cx - width / 2)],
                [0, scale * f, HEIGHT / 2 + scale * (cy - height / 2)],
                [0, 0, 1],
            ]
        )

    def sample(self, frame):
        if not self.times[0] <= frame <= self.times[-1]:
            raise ValueError("requested frame outside calibrated interval")
        i = int(np.searchsorted(self.times, frame))
        if self.times[i] == frame:
            return self.centers[i], self.rotations[i]
        a = (frame - self.times[i - 1]) / (self.times[i] - self.times[i - 1])
        center = self.centers[i - 1] * (1 - a) + self.centers[i] * a
        start = self.rotations[i - 1]
        axis = cv2.Rodrigues(self.rotations[i] @ start.T)[0]
        return center, cv2.Rodrigues(axis * a)[0] @ start

    def path(self, start, segments=1, *, fixed_source=False, match_reference=False):
        if segments < 1:
            raise ValueError("expected at least one segment")
        frames = start + np.arange(1 + (FRAMES - 1) * segments) * self.fps / FPS
        if fixed_source:
            frames.fill(start)
        if match_reference:
            # reference() decodes nearest integer frames, including ties to even.
            self.sample(frames[0])
            self.sample(frames[-1])
            frames = np.rint(frames)
        poses, matrices = [], []
        for i, frame in enumerate(frames):
            center, rotation = self.sample(frame)
            poses.append([i + 1, *center, *(center + rotation[2])])
            matrices.append(np.column_stack((rotation, -rotation @ center)))
        return {
            "poses": poses,
            "world_to_camera": np.array(matrices).tolist(),
            "K": self.K.tolist(),
            "source_frames": frames.tolist(),
            "lens_mm": self.K[0, 0] * 36 / WIDTH,
        }


def load_cloud(path: Path, dense: bool):
    with np.load(path, allow_pickle=False) as data:
        names = ("confidence", "support") if dense else ("err", "count")
        cloud = {k: data[k] for k in ("xyz", "rgb", *names)}
    xyz, rgb = cloud["xyz"], cloud["rgb"]
    quality, count = (cloud[k] for k in names)
    n = len(xyz)
    if (
        not n
        or xyz.shape != (n, 3)
        or rgb.shape != xyz.shape
        or rgb.dtype != np.uint8
        or not np.isfinite(xyz).all()
        or quality.shape != (n,)
        or count.shape != (n,)
        or not np.isfinite(quality).all()
        or quality.min() < 0
        or (dense and quality.max() > 1)
        or count.dtype.kind not in "iu"
        or count.min() < (1 if dense else 2)
    ):
        raise ValueError("invalid survey point data")
    return cloud


def import_world(source: Path, out: Path, dense: Path | None = None):
    stanley = (source / "work/solve/poses.json").is_file()
    folder = source / "work/solve" if stanley else source
    if stanley:
        meta = {
            "width": 2048,
            "height": 1080,
            "fps": 25,
            "units": "estimated metres",
            "reference": "assumed 40 m pitch",
            "credit": CREDIT,
        }
    else:
        clip = json.loads((folder / "clip.json").read_text())
        meta = {k: clip[k] for k in ("width", "height", "fps")}
        meta["units"] = "arbitrary"
    footprints = source / "work/art/arch/footprints.json"
    if stanley and footprints.is_file():
        meta["objects"] = buildings(footprints)
    poses = json.loads((folder / "poses.json").read_text())
    survey = Survey(poses, meta["width"], meta["height"], meta["fps"])
    sparse = load_cloud(folder / "cloud.npz", False)
    points = load_cloud(dense, True) if dense else None
    meta.update(
        schema="realizer.capture.v1",
        poses=poses,
        sparse_points=len(sparse["xyz"]),
        observations=int(sparse["count"].sum()),
        mean_error_px=float(sparse["err"].mean()),
        dense_points=len(points["xyz"]) if points else 0,
        calibrated_frames=[survey.times[0], survey.times[-1]],
    )
    out.mkdir(parents=True, exist_ok=False)
    np.savez(out / "cloud.npz", **sparse)
    if points:
        np.savez(out / "mvs_cloud.npz", **points)
    (out / "world.json").write_text(json.dumps(meta, indent=2))
    return out / "world.json"
