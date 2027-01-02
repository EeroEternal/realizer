"""Reproject static geometry only where it is visible in both views."""

import json

import cv2
import numpy as np

from .film_capture_camera import FRAMES, HEIGHT, WIDTH
from .film_capture_edit import Building, shell, yaw


def plane_projection(projection, building, face):
    """Map two local surface coordinates to homogeneous image coordinates."""
    axis = face % 3
    rotation = yaw(building.yaw_rad)
    origin = np.array(building.corner, dtype=float)
    if face >= 3:
        origin += rotation[:, axis] * building.size[axis]
    basis = np.delete(rotation, axis, axis=1)
    return projection[:, :3] @ np.column_stack((basis, origin)) + np.outer(
        projection[:, 3], [0, 0, 1]
    )


def surface_file(n):
    return "static-lock.npz" if not n else f"static-lock-{n}.npz"


class Facade:
    def __init__(self, building):
        self.building = building
        local = (shell(building)[0] - building.corner) @ yaw(building.yaw_rad)
        self.faces = np.argmin(np.abs(np.column_stack((local, building.size - local))), axis=1)
        self.source_faces = None

    def load(self, path):
        with np.load(path) as data:
            self.pixels, ids, self.offsets = (
                data["pixels"],
                data["ids"],
                data["offsets"],
            )
        if (
            self.pixels.ndim != 1
            or ids.shape != self.pixels.shape
            or self.offsets.shape != (FRAMES + 1,)
            or any(a.dtype.kind != "i" for a in (self.pixels, ids, self.offsets))
            or self.offsets[0] != 0
            or self.offsets[-1] != len(ids)
            or (np.diff(self.offsets) < 0).any()
            or (self.pixels < 0).any()
            or (self.pixels >= HEIGHT * WIDTH).any()
            or (ids < 0).any()
            or (ids >= len(self.faces)).any()
        ):
            raise ValueError("invalid static lock samples")
        self.visible = self.faces[ids]

    def apply(self, out, i, projection, first, ref, strength):
        window = slice(self.offsets[i], self.offsets[i + 1])
        pixels, faces = self.pixels[window], self.visible[window]
        if self.source_faces is None:
            if not len(pixels):
                raise ValueError("locked building must be visible in the first frame")
            self.source_faces = np.full((HEIGHT, WIDTH), -1, np.int8)
            self.source_faces.ravel()[pixels] = faces
            return
        for face in np.unique(faces):
            current = plane_projection(projection, self.building, face)
            if np.linalg.matrix_rank(current) < 3:
                continue
            transform = plane_projection(first, self.building, face) @ np.linalg.inv(current)
            selected = pixels[faces == face]
            y, x = np.divmod(selected, WIDTH)
            dest = np.column_stack((x + 0.5, y + 0.5, np.ones(len(x))))
            uvz = dest @ transform.T
            u, v, z = uvz.T
            valid = (
                (z > 0)
                & (u >= 0.5 * z)
                & (v >= 0.5 * z)
                & (u < (WIDTH - 0.5) * z)
                & (v < (HEIGHT - 0.5) * z)
            )
            xy = np.clip(uvz[valid, :2] / z[valid, None] - 0.5, 0, [WIDTH - 1, HEIGHT - 1])
            p, q = np.minimum(np.floor(xy).astype(int), [WIDTH - 2, HEIGHT - 2]).T
            # All four bilinear taps must belong to the same unoccluded face.
            support = np.logical_and.reduce(
                [self.source_faces[q + dy, p + dx] == face for dx in (0, 1) for dy in (0, 1)]
            )
            if not support.any():
                continue
            p, q = p[support], q[support]
            a, b = (xy[support] - np.column_stack((p, q))).T
            color = (ref[q, p] * (1 - a[:, None]) + ref[q, p + 1] * a[:, None]) * (
                1 - b[:, None]
            ) + (ref[q + 1, p] * (1 - a[:, None]) + ref[q + 1, p + 1] * a[:, None]) * b[:, None]
            target = selected[valid][support]
            flat = out.reshape(-1, 3)
            flat[target] = np.rint(flat[target] * (1 - strength) + color * strength).astype(
                np.uint8
            )


class StaticLock:
    def __init__(self, root, strength, static_strength=0):
        self.root = root
        self.strength = strength
        self.static_strength = static_strength
        self.part = None
        self.reference = None
        self.facades = []

    def load(self, part):
        folder = self.root / f"segment-{part + 1:03}"
        row = json.loads((folder / "manifest.json").read_text())[0]
        camera = row["camera"]
        self.projections = np.asarray(camera["K"]) @ np.asarray(camera["world_to_camera"])
        if self.projections.shape != (FRAMES, 3, 4) or not np.isfinite(self.projections).all():
            raise ValueError("invalid static lock camera")
        if self.strength:
            names = [row.get("lock_object"), *row.get("extra_locks", [])]
            added = row.get("edit", {}).get("add", {})
            if len(set(names)) != len(names) or any(name not in added for name in names):
                raise ValueError(
                    "regenerate guides with --lock-object for distinct added buildings"
                )
            buildings = [Building.model_validate(added[name]) for name in names]
            if self.part is None:
                self.names = names
                self.facades = [Facade(b) for b in buildings]
            elif names != self.names or buildings != [f.building for f in self.facades]:
                raise ValueError("inconsistent locked buildings")
            for n, facade in enumerate(self.facades):
                facade.load(folder / surface_file(n))
        if self.static_strength:
            if not row.get("lock_static"):
                raise ValueError("regenerate guides with --lock-static")
            self.depth = np.load(folder / "static-depth.npy", mmap_mode="r")
            if self.depth.shape != (FRAMES, HEIGHT, WIDTH) or self.depth.dtype != np.float32:
                raise ValueError("invalid static depth")
        self.part = part

    def apply(self, frame, index):
        part = max(0, index - 1) // (FRAMES - 1)
        i = index - part * (FRAMES - 1)
        if part != self.part:
            self.load(part)
        projection = self.projections[i]
        initial = self.reference is None
        if initial:
            self.reference = frame.copy()
            self.first = projection
        out = frame if initial else frame.copy()
        if self.static_strength:
            depth = self.depth[i]
            if not np.isfinite(depth).all() or (depth < 0).any():
                raise ValueError("invalid static depth")
            if initial:
                self.source_depth = depth.copy()
            else:
                self.transfer(out, projection, depth)
        for facade in self.facades:
            facade.apply(out, i, projection, self.first, self.reference, self.strength)
        return out

    def transfer(self, out, projection, depth):
        # Invert the current camera at measured pixel centers, then project into frame 0.
        matrix = self.first[:, :3] @ np.linalg.inv(projection[:, :3])
        shift = self.first[:, 3] - matrix @ projection[:, 3]
        y, x = np.nonzero(depth)
        rays = np.array([x + 0.5, y + 0.5, np.ones(len(x))])
        u, v, z = (matrix @ rays) * depth[y, x] + shift[:, None]
        valid = (
            (z > 0)
            & (u >= 0.5 * z)
            & (v >= 0.5 * z)
            & (u < (WIDTH - 0.5) * z)
            & (v < (HEIGHT - 0.5) * z)
        )
        x, y, z = x[valid], y[valid], z[valid]
        u, v = u[valid] / z - 0.5, v[valid] / z - 0.5
        p = np.minimum(u.astype(int), WIDTH - 2)
        q = np.minimum(v.astype(int), HEIGHT - 2)
        # Reject holes, disocclusions and depth edges at all four interpolation taps.
        support = np.logical_and.reduce(
            [
                np.abs(self.source_depth[q + dy, p + dx] - z) <= 0.02 * z
                for dy in (0, 1)
                for dx in (0, 1)
            ]
        )
        x, y = x[support], y[support]
        coords = np.zeros((HEIGHT, WIDTH, 2), np.float32)
        coords[y, x, 0], coords[y, x, 1] = u[support], v[support]
        warped = cv2.remap(self.reference, coords, None, cv2.INTER_LINEAR)
        w = self.static_strength
        out[y, x] = cv2.addWeighted(out, 1 - w, warped, w, 0)[y, x]
