"""Reproject a generated building facade only where it is visible in both views."""

import json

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


class StaticLock:
    def __init__(self, root, strength):
        self.root = root
        self.strength = strength
        self.part = None
        self.reference = None

    def load(self, part):
        folder = self.root / f"segment-{part + 1:03}"
        row = json.loads((folder / "manifest.json").read_text())[0]
        name = row.get("lock_object")
        if not name or name not in row["edit"]["add"]:
            raise ValueError("regenerate guides with --lock-object for an added building")
        building = Building.model_validate(row["edit"]["add"][name])
        if self.part is None:
            self.name, self.building = name, building
            local = (shell(building)[0] - building.corner) @ yaw(building.yaw_rad)
            self.faces = np.argmin(np.abs(np.column_stack((local, building.size - local))), axis=1)
        elif name != self.name or building != self.building:
            raise ValueError("inconsistent locked building")
        camera = row["camera"]
        self.projections = np.asarray(camera["K"]) @ np.asarray(camera["world_to_camera"])
        with np.load(folder / "static-lock.npz") as data:
            self.pixels, ids, self.offsets = data["pixels"], data["ids"], data["offsets"]
        if (
            self.projections.shape != (FRAMES, 3, 4)
            or not np.isfinite(self.projections).all()
            or self.pixels.ndim != 1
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
        self.part = part

    def apply(self, frame, index):
        part = max(0, index - 1) // (FRAMES - 1)
        i = index - part * (FRAMES - 1)
        if part != self.part:
            self.load(part)
        window = slice(self.offsets[i], self.offsets[i + 1])
        pixels, faces = self.pixels[window], self.visible[window]
        if self.reference is None:
            if not len(pixels):
                raise ValueError("locked building must be visible in the first frame")
            self.reference = frame.copy()
            self.first = self.projections[i]
            self.source_faces = np.full((HEIGHT, WIDTH), -1, np.int8)
            self.source_faces.ravel()[pixels] = faces
            return frame

        out = frame.copy()
        for face in np.unique(faces):
            current = plane_projection(self.projections[i], self.building, face)
            if np.linalg.matrix_rank(current) < 3:
                continue
            transform = plane_projection(self.first, self.building, face) @ np.linalg.inv(current)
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
            ref = self.reference
            color = (ref[q, p] * (1 - a[:, None]) + ref[q, p + 1] * a[:, None]) * (
                1 - b[:, None]
            ) + (ref[q + 1, p] * (1 - a[:, None]) + ref[q + 1, p + 1] * a[:, None]) * b[:, None]
            target = selected[valid][support]
            flat = out.reshape(-1, 3)
            flat[target] = np.rint(
                flat[target] * (1 - self.strength) + color * self.strength
            ).astype(np.uint8)
        return out
