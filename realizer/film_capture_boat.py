"""Rigid motorboats on quadratic water-plane routes with stable surface IDs."""

import numpy as np

from .film_capture_edit import yaw


def pose(boat, water_z, t):
    a, b, c = np.asarray(boat.route)
    center = (1 - t) ** 2 * a + 2 * t * (1 - t) * b + t * t * c
    direction = (1 - t) * (b - a) + t * (c - b)
    return np.array([*center, water_z]), float(np.arctan2(direction[1], direction[0]))


def hull(boat):
    """Local +X is the bow. Taper the hull along the keel and at the stem."""
    length, beam, height = boat.size
    points, colors = [], []

    def add(grid, color):
        points.append(grid)
        colors.append(np.broadcast_to(color, grid.shape))

    def surface(a, b):
        return np.meshgrid(np.linspace(-1, 1, a), np.linspace(-1, 1, b))

    def width(x):
        return (1 - np.maximum(0, x) ** 2) * (1 + 0.09 * np.minimum(0, x))

    def layer(x, y, z):
        return np.stack((x * length / 2, y * beam / 2, z * height), axis=-1).reshape(-1, 3)

    x, y = surface(161, 55)
    add(layer(x, y * width(x), np.full_like(x, 0.36)), [245, 240, 219])
    add(layer(0.5 * x - 0.1, 0.74 * y, np.ones_like(x)), boat.color)
    x, h = surface(161, 25)
    v = (h + 1) / 2
    for sign in (-1, 1):
        add(layer(x, sign * width(x) * (0.78 + 0.22 * v), 0.36 * v), [35, 63, 83])
        windows = (v > 0.32) & (v < 0.86) & (np.abs(x * 4 - np.round(x * 4)) > 0.07)
        add(
            layer(0.5 * x - 0.1, sign * 0.74 * np.ones_like(x), 0.36 + 0.64 * v),
            np.where(windows.reshape(-1, 1), [22, 50, 67], [242, 238, 218]),
        )
        add(layer(np.full_like(x, 0.5 * sign - 0.1), 0.74 * x, 0.36 + 0.64 * v), [53, 84, 98])
    add(layer(-np.ones_like(x), x * width(-1) * (0.78 + 0.22 * v), 0.36 * v), [35, 63, 83])
    return np.concatenate(points).astype(np.float32), np.concatenate(colors).astype(np.uint8)


def attach_boats(edit, cloud, changes):
    """Append dynamic ranges after static points. Never move a measured point."""
    motions = {}
    for name, boat in edit.boats.items():
        local, rgb = hull(boat)
        start = len(cloud["xyz"])
        motions[name] = (slice(start, start + len(local)), local)
        for key, value in (
            ("xyz", local),
            ("rgb", np.clip(rgb * edit.gain, 0, 255).astype(np.uint8)),
            ("confidence", np.full(len(local), boat.confidence, np.float32)),
            ("source_id", np.full(len(local), -1, np.int32)),
            ("object_id", np.full(len(local), len(changes) + 1, np.int32)),
        ):
            cloud[key] = np.concatenate([cloud[key], value])
        changes[name] = len(local)
    return motions


def position_boats(xyz, motions, edit, t):
    poses = {}
    for name, (span, local) in motions.items():
        center, angle = pose(edit.boats[name], edit.water_z, t)
        xyz[span] = local @ yaw(angle).T + center
        poses[name] = [*center.tolist(), angle]
    return poses
