"""Reproject static geometry only where it is visible in both views."""

import json
from dataclasses import dataclass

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

    def samples(self, i):
        window = slice(self.offsets[i], self.offsets[i + 1])
        return self.pixels[window], self.visible[window]

    def face_map(self, i):
        pixels, faces = self.samples(i)
        source = np.full((HEIGHT, WIDTH), -1, np.int8)
        source.ravel()[pixels] = faces
        return source

    def apply(self, out, i, projection, keys, n, strength):
        pixels, faces = self.samples(i)
        for face in np.unique(faces):
            current = plane_projection(projection, self.building, face)
            if np.linalg.matrix_rank(current) < 3:
                continue
            inverse = np.linalg.inv(current)
            selected = pixels[faces == face]
            for key in keys:
                if not len(selected):
                    break
                transform = plane_projection(key.projection, self.building, face) @ inverse
                selected = self.paint(
                    out, selected, face, transform, key.faces[n], key.image, strength
                )

    @staticmethod
    def paint(out, selected, face, transform, source_faces, ref, strength):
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
            [source_faces[q + dy, p + dx] == face for dx in (0, 1) for dy in (0, 1)]
        )
        if not support.any():
            return selected
        p, q = p[support], q[support]
        a, b = (xy[support] - np.column_stack((p, q))).T
        color = (ref[q, p] * (1 - a[:, None]) + ref[q, p + 1] * a[:, None]) * (1 - b[:, None]) + (
            ref[q + 1, p] * (1 - a[:, None]) + ref[q + 1, p + 1] * a[:, None]
        ) * b[:, None]
        target = selected[valid][support]
        flat = out.reshape(-1, 3)
        flat[target] = np.rint(flat[target] * (1 - strength) + color * strength).astype(np.uint8)
        valid[valid] = support
        return selected[~valid]


@dataclass
class Keyframe:
    image: np.ndarray
    projection: np.ndarray
    depth: np.ndarray | None
    faces: list[np.ndarray]


class StaticLock:
    def __init__(self, root, strength, static_strength=0, fallback_scale=0.5):
        if not 0 < fallback_scale <= 1:
            raise ValueError("static fallback scale must be in (0, 1]")
        self.fallback_scale = fallback_scale
        self.root = root
        self.strength = strength
        self.static_strength = static_strength
        self.part = None
        self.keys = []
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

    def locate(self, index):
        part = max(0, index - 1) // (FRAMES - 1)
        i = index - part * (FRAMES - 1)
        if part != self.part:
            self.load(part)
        depth = self.depth[i] if self.static_strength else None
        if depth is not None and (not np.isfinite(depth).all() or (depth < 0).any()):
            raise ValueError("invalid static depth")
        return i, self.projections[i], depth

    def add_key(self, frame, index):
        """Store an unmodified joined view. Earlier views take priority at each pixel."""
        i, projection, depth = self.locate(index)
        self.keys.append(
            Keyframe(
                frame.copy(),
                projection,
                None if depth is None else depth.copy(),
                [f.face_map(i) for f in self.facades],
            )
        )

    def apply(self, frame, index):
        if index == 0:
            if not self.keys:
                self.add_key(frame, index)
            for n in range(len(self.facades)):
                if not any((key.faces[n] >= 0).any() for key in self.keys):
                    raise ValueError("locked building must be visible in at least one keyframe")
            return frame
        if not self.keys:
            raise ValueError("missing first frame")
        i, projection, depth = self.locate(index)
        out = frame.copy()
        if depth is not None:
            y, x = np.nonzero(depth)
            for key in self.keys:
                if not len(y):
                    break
                y, x = self.transfer(out, projection, depth, key, y, x)
        for n, facade in enumerate(self.facades):
            facade.apply(out, i, projection, self.keys, n, self.strength)
        return out

    def transfer(self, out, projection, depth, key, y, x):
        # Invert the current camera at measured pixel centers, then project into the keyframe.
        matrix = key.projection[:, :3] @ np.linalg.inv(projection[:, :3])
        shift = key.projection[:, 3] - matrix @ projection[:, 3]
        rays = np.array([x + 0.5, y + 0.5, np.ones(len(x))])
        u, v, z = (matrix @ rays) * depth[y, x] + shift[:, None]
        valid = (
            (z > 0)
            & (u >= 0.5 * z)
            & (v >= 0.5 * z)
            & (u < (WIDTH - 0.5) * z)
            & (v < (HEIGHT - 0.5) * z)
        )
        z = z[valid]
        u, v = u[valid] / z - 0.5, v[valid] / z - 0.5
        p = np.minimum(u.astype(int), WIDTH - 2)
        q = np.minimum(v.astype(int), HEIGHT - 2)
        # Reject holes, disocclusions and depth edges at all four interpolation taps.
        support = np.logical_and.reduce(
            [np.abs(key.depth[q + dy, p + dx] - z) <= 0.02 * z for dy in (0, 1) for dx in (0, 1)]
        )
        valid[valid] = support
        remaining = y[~valid], x[~valid]
        x, y = x[valid], y[valid]
        coords = np.zeros((HEIGHT, WIDTH, 2), np.float32)
        coords[y, x, 0], coords[y, x, 1] = u[support], v[support]
        warped = cv2.remap(key.image, coords, None, cv2.INTER_LINEAR)
        # A weaker secondary view limits flicker as noisy depth switches sources.
        w = self.static_strength * (1 if key is self.keys[0] else self.fallback_scale)
        out[y, x] = cv2.addWeighted(out, 1 - w, warped, w, 0)[y, x]
        return remaining
