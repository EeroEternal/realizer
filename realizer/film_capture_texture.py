"""Bake a calibrated RGB reference onto visible points of an added building."""

import hashlib

import cv2
import numpy as np

from .film_capture_edit import yaw


def bind_texture(cloud, building, owner, index, projection, reference):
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
            or rgb.shape != (len(offsets), 3)
            or rgb.dtype != np.uint8
        ):
            raise ValueError("invalid texture samples")
    else:
        offsets, xy, rgb, digest = _project(
            cloud["object_id"], owner, building, ids, xyz, index, projection, reference
        )
    selected = ids[offsets]
    cloud["rgb"][selected] = rgb
    return {
        "point_id": selected.astype(np.int32),
        "source_xy": xy.astype(np.int32),
        "rgb": rgb,
        "offsets": offsets,
        "geometry": geometry,
        "sha256": digest,
    }


def _project(owners, owner, building, ids, xyz, index, projection, reference):
    height, width = index.shape
    payload = reference.read_bytes()
    image = cv2.imdecode(np.frombuffer(payload, np.uint8), cv2.IMREAD_COLOR) if payload else None
    if image is None or image.shape[:2] != (height, width):
        raise ValueError(f"texture needs a matching {width}x{height} first frame")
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
    if not len(offsets):
        raise ValueError("no front-facing texture samples visible in the first frame")
    xy = np.column_stack((x[valid][same], y[valid][same]))
    rgb = image[xy[:, 1], xy[:, 0], ::-1].copy()
    return offsets, xy, rgb, hashlib.sha256(payload).hexdigest()
