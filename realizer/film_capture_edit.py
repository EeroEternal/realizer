"""Non-destructive Z-up camera and building edits on calibrated capture assets."""

from __future__ import annotations

from typing import Annotated

import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

Vec = tuple[float, float, float]
Positive = Annotated[float, Field(gt=0)]
Channel = Annotated[int, Field(ge=0, le=255)]


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False)


class MotionLimits(Spec):
    max_speed: Positive | None = None
    max_acceleration: Positive | None = None
    max_jerk: Positive | None = None

    @model_validator(mode="after")
    def require_limit(self):
        if not self.model_dump(exclude_none=True):
            raise ValueError("motion_limits requires at least one bound")
        return self


class CameraMove(Spec):
    motion_limits: MotionLimits | None = None
    offset: Vec = (0, 0, 0)
    end_offset: Vec | None = None
    pivot: Vec | str | None = None
    orbit_deg: float = Field(default=0, ge=-180, le=180)
    orbit_bend_deg: float = Field(default=0, ge=-15, le=15)
    tilt_deg: float = Field(default=0, ge=-90, le=90)
    fixed_source: bool = False
    follow: tuple[str, ...] = ()

    @model_validator(mode="after")
    def check_pivot(self):
        if self.orbit_bend_deg and not self.follow:
            raise ValueError("orbit_bend_deg requires follow")
        if self.follow and self.pivot is not None:
            raise ValueError("follow supplies its own pivot")
        if len(set(self.follow)) != len(self.follow):
            raise ValueError("follow requires distinct boats")
        if self.orbit_deg and self.pivot is None and not self.follow:
            raise ValueError("orbit requires a pivot")
        return self

    def follow_targets(self, boats):
        if missing := set(self.follow) - boats.keys():
            raise ValueError(f"unknown follow targets: {sorted(missing)}")
        return [boats[name] for name in self.follow]


class Building(Spec):
    corner: Vec
    size: tuple[Positive, Positive, Positive]
    yaw_rad: float = 0
    color: tuple[Channel, Channel, Channel]
    spacing: Positive = 0.2
    floors: int = Field(default=0, ge=0, le=200)
    confidence: float = Field(default=0.5, ge=0, le=1)


class Sun(Spec):
    azimuth_deg: float
    altitude_deg: float = Field(gt=0, le=90)
    cell: Positive = 1
    bias: float = Field(default=1, ge=0)
    shadow: float = Field(default=0.6, ge=0, le=1)


def sunlight(xyz, sun):
    """First point facing a directional light wins in each orthographic shadow cell."""
    az, alt = np.deg2rad([sun.azimuth_deg, sun.altitude_deg])
    light = np.array([np.cos(alt), 0, np.sin(alt)]) @ yaw(az).T
    right = np.array([-np.sin(az), np.cos(az), 0])
    uv = xyz @ np.stack([right, np.cross(light, right)], axis=1)
    grid = np.floor((uv - uv.min(axis=0)) / sun.cell)
    if not np.isfinite(grid).all() or grid.max() > 2**30:
        raise ValueError("shadow cells too small for this world")
    u, v = grid.astype(np.int64).T
    _, ids = np.unique(u + (u.max() + 1) * v, return_inverse=True)
    z = xyz @ light
    front = np.full(ids.max() + 1, -np.inf)
    np.maximum.at(front, ids, z)
    return np.where(front[ids] - z > sun.bias, sun.shadow, 1.0)


class Boat(Spec):
    route: tuple[tuple[float, float], tuple[float, float], tuple[float, float]]
    size: tuple[Positive, Positive, Positive] = (14, 4, 3)
    color: tuple[Channel, Channel, Channel] = (0, 218, 241)
    confidence: float = Field(default=1, ge=0, le=1)

    def center_xy(self, t):
        a, b, c = np.asarray(self.route)
        return (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c

    @model_validator(mode="after")
    def forward(self):
        a, b, c = np.asarray(self.route)
        if min((b - a) @ (c - a), (c - b) @ (c - a)) <= 0:
            raise ValueError("boat route must progress toward the endpoint")
        return self


class Water(Spec):
    bounds: tuple[tuple[float, float], tuple[float, float]]
    foam: float = Field(default=0.9, ge=0, le=1)
    reflection: float = Field(default=0.45, ge=0, le=1)
    lifetime: Positive = Field(default=3, le=30)

    @model_validator(mode="after")
    def ascending(self):
        if np.any(np.array(self.bounds[0]) >= self.bounds[1]):
            raise ValueError("water bounds must be ascending")
        return self


class Edit(Spec):
    auto_frame: bool = False
    refine_orbit: bool = False
    camera: CameraMove = Field(default_factory=CameraMove)
    boats: dict[str, Boat] = Field(default_factory=dict)
    remove: list[str] = Field(default_factory=list)
    move: dict[str, Vec] = Field(default_factory=dict)
    add: dict[str, Building] = Field(default_factory=dict)
    margin: float = Field(default=0, ge=0)
    plate_box: tuple[Vec, Vec] | None = None
    min_density: float = Field(default=0, ge=0, le=1)
    water_z: float | None = None
    water: Water | None = None
    sun: Sun | None = None
    gain: tuple[Positive, Positive, Positive] = (1, 1, 1)

    @model_validator(mode="after")
    def check_ids(self):
        if self.plate_box and np.any(np.array(self.plate_box[0]) >= self.plate_box[1]):
            raise ValueError("plate_box needs ascending lower and upper bounds")
        if self.water and not self.boats:
            raise ValueError("water effects require boats")
        if self.boats and self.water_z is None:
            raise ValueError("boat routes require water_z")
        if self.refine_orbit and not self.camera.follow:
            raise ValueError("refine_orbit requires camera.follow")
        if self.auto_frame and not self.camera.follow:
            raise ValueError("auto_frame requires camera.follow")
        self.camera.follow_targets(self.boats)
        names = [*self.remove, *self.move, *self.add, *self.boats]
        if len(set(names)) != len(names) or any(
            not n.strip() or not n.isprintable() for n in names
        ):
            raise ValueError("each object needs one unique printable ID")
        return self


def yaw(angle):
    c, s = np.cos(angle), np.sin(angle)
    return np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])


def camera_path(camera, move, objects, *, boats=None):
    """Rigidly rotate both eye and basis so roll and off-axis framing survive."""
    targets = move.follow_targets(boats or {})

    def midpoint(t):
        return np.array([*np.mean([boat.center_xy(t) for boat in targets], axis=0), 0.0])

    pivot = midpoint(0) if targets else move.pivot
    if isinstance(pivot, str):
        if pivot not in objects:
            raise ValueError(f"unknown pivot {pivot}")
        obj = objects[pivot]
        pivot = np.array(obj["corner"]) + yaw(obj["yaw_rad"]) @ (np.array(obj["size"]) / 2)
    pivot = np.zeros(3) if pivot is None else np.asarray(pivot)
    angle = np.deg2rad(move.tilt_deg)
    c, s = np.cos(angle), np.sin(angle)
    tilt = np.array([[1, 0, 0], [0, c, -s], [0, s, c]])
    poses, extrinsics = [], []
    path = camera["world_to_camera"]
    for i, rt in enumerate(path):
        t = i / (len(path) - 1)
        rt = np.asarray(path[0] if move.fixed_source else rt)
        spin = yaw(np.deg2rad(move.orbit_deg) * t)
        center = -rt[:, :3].T @ rt[:, 3]
        shift = (1 - t) * np.array(move.offset) + t * np.array(move.end_offset or move.offset)
        # Z-axis orbit only needs the horizontal coordinates of the water plane.
        current = midpoint(t) if targets else pivot
        center = current + spin @ (center - pivot) + shift
        rotation = tilt @ rt[:, :3] @ spin.T
        if move.orbit_bend_deg:
            # Preserve both boundary poses and velocities. Rotate the entire rig
            # after translation so the tracked midpoint stays on its original ray.
            weight = 16 * t**2 * (1 - t) ** 2
            bend = yaw(np.deg2rad(move.orbit_bend_deg * weight))
            center = current + bend @ (center - current)
            rotation = rotation @ bend.T
        poses.append([i + 1, *center, *(center + rotation[2])])
        extrinsics.append(np.column_stack((rotation, -rotation @ center)).tolist())
    return {**camera, "poses": poses, "world_to_camera": extrinsics}


def shell(b):
    """Sample the five visible faces in local coordinates, with stable point identities."""
    size = np.array(b.size)
    counts = np.ceil(size / b.spacing)
    if not np.isfinite(counts).all() or (counts > 1_000_000).any():
        raise ValueError("building sampling grid too large")
    nx, ny, nz = counts.astype(int)
    if nx * ny + 2 * (nx + ny) * nz > 2_000_000:
        raise ValueError("building sampling grid too large")
    points, colors = [], []
    for axis, side, shade in [(2, 1, 1), (0, 0, 0.72), (0, 1, 0.85), (1, 0, 0.9), (1, 1, 0.65)]:
        grid = [(np.arange(n) + 0.5) / n if j != axis else [side] for j, n in enumerate(counts)]
        local = np.stack(np.meshgrid(*grid, indexing="ij"), axis=-1).reshape(-1, 3) * size
        points.append(local @ yaw(b.yaw_rad).T + b.corner)
        face = np.broadcast_to(np.array(b.color) * shade, local.shape).copy()
        if b.floors:
            # Use object coordinates so the facade never slides under camera motion.
            if axis == 2:
                edge = np.minimum(local[:, :2], size[:2] - local[:, :2]).min(axis=1)
                face[edge > 0.6] = [144, 145, 136]
                face[edge <= 0.6] = [226, 205, 169]
            else:
                span = size[1 - axis]
                bays = max(1, round(span * b.floors / size[2]))
                u = local[:, 1 - axis] * bays / span % 1
                v = local[:, 2] * b.floors / size[2] % 1
                window = (abs(u - 0.5) < 0.28) & (v > 0.25) & (v < 0.83)
                face[window] = np.array([52, 82, 99]) * shade
                face[v < 0.1] = np.array([224, 203, 170]) * shade
        colors.append(face)
    return np.concatenate(points).astype(np.float32), np.concatenate(colors).astype(np.uint8)


def edit_scene(meta, cloud, edit):
    objects = dict(meta.get("objects", {}))
    unknown = (set(edit.remove) | edit.move.keys()) - objects.keys()
    collisions = (edit.add.keys() | edit.boats.keys()) & objects.keys()
    if unknown or collisions:
        raise ValueError(f"unknown or duplicate building IDs: {sorted(unknown | collisions)}")
    xyz = cloud["xyz"].astype(np.float32, copy=True)
    owner = np.zeros(len(xyz), np.int32)
    keep = np.ones(len(xyz), bool)
    changes = {}
    # Classify using the original measurements; moving into another edit must not
    # cause the same point to move a second time.
    for name in [*edit.remove, *edit.move]:
        obj = objects[name]
        local = (cloud["xyz"] - obj["corner"]) @ yaw(obj["yaw_rad"])
        inside = ((local >= -edit.margin) & (local <= np.array(obj["size"]) + edit.margin)).all(1)
        if not inside.any() or owner[inside].any():
            raise ValueError(f"empty or overlapping selection for {name}")
        owner[inside] = len(changes) + 1
        if name in edit.move:
            xyz[inside] += edit.move[name]
            corner = np.add(obj["corner"], edit.move[name]).tolist()
            objects[name] = {**obj, "corner": corner, "source": "translated"}
        else:
            del objects[name]
            keep[inside] = False
        changes[name] = int(inside.sum())
    if edit.plate_box:
        lo, hi = edit.plate_box
        region = ((xyz >= lo) & (xyz <= hi)).all(axis=1) & (owner == 0)
        keep[region] = False
    else:
        region = None
    result = {k: cloud[k][keep] for k in ("rgb", "confidence")}
    result["xyz"] = xyz[keep]
    result["source_id"] = np.flatnonzero(keep).astype(np.int32)
    result["object_id"] = owner[keep]
    for name, b in edit.add.items():
        added, rgb = shell(b)
        objects[name] = {**b.model_dump(), "kind": "building", "source": "synthetic"}
        for key, value in (
            ("xyz", added),
            ("rgb", rgb),
            ("confidence", np.full(len(added), b.confidence, np.float32)),
            ("source_id", np.full(len(added), -1, np.int32)),
            ("object_id", np.full(len(added), len(changes) + 1, np.int32)),
        ):
            result[key] = np.concatenate([result[key], value])
        changes[name] = len(added)
    if not len(result["xyz"]):
        raise ValueError("no geometry after edits")
    color = result["rgb"] * edit.gain
    if edit.sun:
        color *= sunlight(result["xyz"], edit.sun)[:, None]
    result["rgb"] = np.clip(color, 0, 255).astype(np.uint8)
    if region is not None:
        result["plate_region"] = region
    return objects, result, changes
