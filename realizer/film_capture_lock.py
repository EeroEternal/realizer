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
    texture: np.ndarray
    quality: np.ndarray | None


def depth_interior(depth):
    """Keep complete 3x3 neighborhoods on a single measured depth layer."""
    low = cv2.erode(depth, None)
    high = cv2.dilate(depth, None)
    return (low > 0) & (high - low <= 0.02 * depth)


@dataclass
class DetailHistory:
    index: int
    projection: np.ndarray
    depth: np.ndarray
    residual: np.ndarray


def static_texture(image, depth, detail, select):
    """Measure local contrast and recover bounded luminance detail inside depth surfaces."""
    if depth is None or not (select or detail):
        return image, None
    gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY).astype(np.float32)
    interior = depth_interior(depth)
    quality = None
    if select:
        dx = cv2.Sobel(gray, cv2.CV_32F, 1, 0, scale=0.125)
        dy = cv2.Sobel(gray, cv2.CV_32F, 0, 1, scale=0.125)
        contrast = np.minimum(cv2.magnitude(dx, dy), 32)
        contrast[~interior] = 0
        quality = cv2.GaussianBlur(contrast, (11, 11), 2)
    if detail:
        residual = gray - cv2.GaussianBlur(gray, (3, 3), 0)
        boost = detail * np.clip(residual, -12, 12)
        boost[~interior] = 0
        image = np.clip(np.rint(image + boost[..., None]), 0, 255).astype(np.uint8)
    return image, quality


class StaticLock:
    def __init__(
        self,
        root,
        strength,
        static_strength=0,
        fallback_scale=0.5,
        *,
        select=False,
        detail=0,
        temporal=0,
        bidirectional=False,
    ):
        if not 0 <= temporal <= 1 or (temporal and not static_strength):
            raise ValueError(
                "temporal detail requires positive static strength and weight in [0, 1]"
            )
        if bidirectional and not temporal:
            raise ValueError("bidirectional filtering requires positive temporal detail")
        self.bidirectional = bidirectional
        self.pending = None
        self.temporal = temporal
        self.history = None
        if not 0 <= detail <= 1:
            raise ValueError("static detail must be in [0, 1]")
        self.select = select
        self.detail = detail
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
        """Keep an unmodified joined view for facades and prepare its static texture."""
        i, projection, depth = self.locate(index)
        image = frame.copy()
        texture, quality = static_texture(image, depth, self.detail, self.select)
        self.keys.append(
            Keyframe(
                image,
                projection,
                None if depth is None else depth.copy(),
                [f.face_map(i) for f in self.facades],
                texture,
                quality,
            )
        )

    def push(self, frame, index):
        """Emit immediately or delay one frame to obtain the next unfiltered detail band."""
        if not self.bidirectional:
            return self.apply(frame, index)
        if self.pending is None and index != 0:
            raise ValueError("expected frame 0")
        if self.pending is not None and index != self.history.index + 1:
            raise ValueError("expected consecutive frames")
        previous = self.history if self.pending is not None else None
        out = self.apply(frame, index)
        ready = self._finish_pending(self.history)
        self.pending = (out, previous, self.history)
        return ready

    def _finish_pending(self, following):
        if self.pending is None:
            return None
        out, previous, current = self.pending
        self.pending = None
        if current.index:
            self.blend_detail(out, current, (previous, following))
        return out

    def flush(self):
        """Emit the final buffered frame using only its preceding neighbor."""
        return self._finish_pending(None)

    def apply(self, frame, index):
        if index == 0:
            self.history = None
            if not self.keys:
                self.add_key(frame, index)
            for n in range(len(self.facades)):
                if not any((key.faces[n] >= 0).any() for key in self.keys):
                    raise ValueError("locked building must be visible in at least one keyframe")
            if self.temporal:
                key = self.keys[0]
                self.stabilize(frame, index, key.projection, key.depth, key.depth > 0)
            return frame
        if not self.keys:
            raise ValueError("missing first frame")
        i, projection, depth = self.locate(index)
        out = frame.copy()
        if depth is not None:
            y, x = np.nonzero(depth)
            if self.temporal:
                supported = np.zeros(depth.shape, bool)
            best = np.zeros(depth.shape, np.float32) if self.select else None
            for key in self.keys:
                if not len(y):
                    break
                valid, u, v, z = self.project(projection, depth, key, y, x)
                rows, cols = y[valid], x[valid]
                if best is None:
                    y, x = y[~valid], x[~valid]
                else:
                    # Prefer finer projected sampling and strong local edges. Require
                    # a clear gain before switching away from an earlier view.
                    score = (
                        2 + key.quality[np.rint(v).astype(int), np.rint(u).astype(int)]
                    ) * np.clip(depth[rows, cols] / z, 0.5, 2)
                    take = score > 1.5 * best[rows, cols]
                    rows, cols, u, v = rows[take], cols[take], u[take], v[take]
                    best[rows, cols] = score[take]
                if len(rows):
                    self.transfer(frame, out, key, rows, cols, u, v)
                    if self.temporal:
                        supported[rows, cols] = True
            if self.temporal:
                self.stabilize(out, index, projection, depth, supported)
        for n, facade in enumerate(self.facades):
            facade.apply(out, i, projection, self.keys, n, self.strength)
        return out

    def stabilize(self, out, index, projection, depth, supported):
        """Blend only the aligned high band, without feeding filtered pixels back."""
        gray = cv2.cvtColor(out, cv2.COLOR_BGR2GRAY).astype(np.float32)
        residual = gray - cv2.GaussianBlur(gray, (3, 3), 0)
        mask = supported & depth_interior(depth)
        previous = self.history
        self.history = DetailHistory(index, projection, np.where(mask, depth, 0), residual)
        if not self.bidirectional and previous is not None and previous.index + 1 == index:
            self.blend_detail(out, self.history, (previous,))

    def blend_detail(self, out, current, neighbors):
        y, x = np.nonzero(current.depth)
        total = np.zeros(len(y), np.float32)
        count = np.zeros(len(y), np.uint8)
        for source in neighbors:
            if source is None:
                continue
            valid, u, v, _ = self.project(current.projection, current.depth, source, y, x)
            rows, cols = y[valid], x[valid]
            coords = np.zeros((*current.depth.shape, 2), np.float32)
            coords[rows, cols, 0], coords[rows, cols, 1] = u, v
            aligned = cv2.remap(source.residual, coords, None, cv2.INTER_LINEAR)
            delta = aligned[rows, cols] - current.residual[rows, cols]
            total[valid] += np.clip(delta, -8, 8)
            count[valid] += 1
        supported = count > 0
        y, x = y[supported], x[supported]
        correction = self.temporal * total[supported] / count[supported]
        out[y, x] = np.clip(np.rint(out[y, x] + correction[:, None]), 0, 255).astype(np.uint8)

    @staticmethod
    def project(projection, depth, key, y, x):
        # Invert the current camera at measured pixel centers, then project into the keyframe.
        height, width = key.depth.shape
        matrix = key.projection[:, :3] @ np.linalg.inv(projection[:, :3])
        shift = key.projection[:, 3] - matrix @ projection[:, 3]
        rays = np.array([x + 0.5, y + 0.5, np.ones(len(x))])
        u, v, z = (matrix @ rays) * depth[y, x] + shift[:, None]
        valid = (
            (z > 0)
            & (u >= 0.5 * z)
            & (v >= 0.5 * z)
            & (u < (width - 0.5) * z)
            & (v < (height - 0.5) * z)
        )
        z = z[valid]
        u, v = u[valid] / z - 0.5, v[valid] / z - 0.5
        p = np.minimum(u.astype(int), width - 2)
        q = np.minimum(v.astype(int), height - 2)
        # Reject holes, disocclusions and depth edges at all four interpolation taps.
        support = np.logical_and.reduce(
            [np.abs(key.depth[q + dy, p + dx] - z) <= 0.02 * z for dy in (0, 1) for dx in (0, 1)]
        )
        valid[valid] = support
        return valid, u[support], v[support], z[support]

    def transfer(self, frame, out, key, y, x, u, v):
        coords = np.zeros((HEIGHT, WIDTH, 2), np.float32)
        coords[y, x, 0], coords[y, x, 1] = u, v
        warped = cv2.remap(key.texture, coords, None, cv2.INTER_LINEAR)
        # A weaker secondary view limits flicker as noisy depth switches sources.
        w = self.static_strength * (1 if key is self.keys[0] else self.fallback_scale)
        out[y, x] = cv2.addWeighted(frame, 1 - w, warped, w, 0)[y, x]
