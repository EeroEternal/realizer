"""Bake a calibrated RGB reference onto visible points of an added building."""

import hashlib

import cv2
import numpy as np

from .film_capture_edit import yaw


def bind_texture(cloud, building, owner, index, projection, reference, views=()):
    """Use the first view's winning face, including subpixel samples of that face."""
    height, width = index.shape
    ids = np.flatnonzero(cloud["object_id"] == owner)
    xyz = cloud["xyz"][ids]
    geometry = hashlib.sha256(xyz.astype("<f4", copy=False).tobytes()).hexdigest()
    if reference.suffix.lower() == ".npz":
        with np.load(reference, allow_pickle=False) as data:
            if str(data["geometry"]) != geometry:
                raise ValueError("texture does not match the sampled building")
            offsets, xy, rgb = data["offsets"], data["source_xy"], data["rgb"]
            digest = str(data["sha256"])
            sources = data["sources"] if "sources" in data else np.array([digest])
            source_id = (
                data["source_id"] if "source_id" in data else np.zeros(offsets.shape, np.int32)
            )
        if (
            offsets.dtype != np.int32
            or offsets.ndim != 1
            or not len(offsets)
            or (offsets < 0).any()
            or (offsets >= len(ids)).any()
            or not (offsets[1:] > offsets[:-1]).all()
            or xy.shape != (len(offsets), 2)
            or xy.dtype != np.int32
            or (xy < 0).any()
            or (xy >= [width, height]).any()
            or sources.ndim != 1
            or sources.dtype.kind != "U"
            or not len(sources)
            or sources[0] != digest
            or source_id.shape != offsets.shape
            or source_id.dtype != np.int32
            or (source_id < 0).any()
            or (source_id >= len(sources)).any()
            or rgb.shape != (len(offsets), 3)
            or rgb.dtype != np.uint8
        ):
            raise ValueError("invalid texture samples")
    else:
        offsets, xy, rgb, digest = _project(
            cloud["object_id"], owner, building, ids, xyz, index, projection, reference
        )
        sources = np.array([digest])
        source_id = np.zeros(offsets.shape, np.int32)
    # Stable first-view priority avoids double windows on imperfectly registered views.
    for other_index, other_projection, image in views:
        extra, pixels, colors, sha = _project(
            cloud["object_id"], owner, building, ids, xyz, other_index, other_projection, image
        )
        offsets, take = np.unique(np.concatenate((offsets, extra)), return_index=True)
        xy = np.concatenate((xy, pixels))[take]
        rgb = np.concatenate((rgb, colors))[take]
        source_id = np.concatenate((source_id, np.full(len(extra), len(sources), np.int32)))[take]
        sources = np.append(sources, sha)
    selected = ids[offsets]
    cloud["rgb"][selected] = rgb
    return {
        "point_id": selected.astype(np.int32),
        "source_xy": xy.astype(np.int32),
        "rgb": rgb,
        "offsets": offsets,
        "geometry": geometry,
        "sha256": digest,
        "sources": sources,
        "source_id": source_id,
    }


def _project(owners, owner, building, ids, xyz, index, projection, reference):
    height, width = index.shape
    payload = reference.read_bytes()
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR) if payload else None
    if image is None or image.shape[:2] != (height, width):
        raise ValueError(f"texture needs a matching {width}x{height} first frame")
    offsets, xy = visible_samples(owners, owner, building, ids, xyz, index, projection)
    if not len(offsets):
        raise ValueError("no front-facing texture samples visible in the reference frame")
    rgb = image[xy[:, 1], xy[:, 0], ::-1].copy()
    return offsets, xy, rgb, hashlib.sha256(payload).hexdigest()


def visible_samples(owners, owner, building, ids, xyz, index, projection):
    height, width = index.shape
    local = (xyz - building.corner) @ yaw(building.yaw_rad)
    # Shell samples lie on one plane and strictly inside both other intervals.
    faces = np.argmin(np.abs(np.column_stack((local, building.size - local))), axis=1)
    camera = np.linalg.solve(projection[:, :3], -projection[:, 3])
    eye = (camera - building.corner) @ yaw(building.yaw_rad)
    facing = np.r_[eye < 0, eye > building.size]
    uvz = xyz @ projection[:, :3].T + projection[:, 3]
    u, v, z = uvz.T
    candidates = np.flatnonzero(
        facing[faces] & (z > 0) & (u >= 0) & (v >= 0) & (u < width * z) & (v < height * z)
    )
    uv = uvz[candidates, :2] / z[candidates, None]
    x, y = np.minimum(uv.astype(int), [width - 1, height - 1]).T
    winners = index[y, x]
    valid = (winners >= 0) & (owners[winners] == owner)
    visible = candidates[valid]
    # Occlusion by another face of this same building must also reject a sample.
    same = faces[visible] == faces[np.searchsorted(ids, winners[valid])]
    offsets = visible[same].astype(np.int32)
    return offsets, np.column_stack((x[valid][same], y[valid][same])).astype(np.int32)


def filter_texture(rgb, binding, building, xyz, owners, owner, index, projection, bound):
    """Box filter bound point colors within a visible face at the output resolution."""
    ids = binding["point_id"]
    # A winner without a binding must retain its procedural material.
    target = np.where(bound[index], index, -1)
    offsets, xy = visible_samples(owners, owner, building, ids, xyz[ids], target, projection)
    if not len(offsets):
        return
    pixels, inverse, counts = np.unique(
        xy[:, 1] * index.shape[1] + xy[:, 0], return_inverse=True, return_counts=True
    )
    colors = binding["rgb"][offsets]
    sums = np.stack([np.bincount(inverse, weights=c) for c in colors.T], axis=1)
    rgb.reshape(-1, 3)[pixels] = np.rint(sums / counts[:, None]).astype(np.uint8)
