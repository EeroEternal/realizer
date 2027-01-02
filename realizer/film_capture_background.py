"""Project a matched reference into missing regions without claiming depth evidence."""

import json
from pathlib import Path

import cv2
import numpy as np

from .film_capture_camera import HEIGHT, WIDTH


def sparse_pixels(index, threshold, owners=None):
    """Reject isolated samples before they spread into the RGB guide. Preserve edits."""
    visible = index >= 0
    density = cv2.blur(visible.astype(np.float32), (13, 13))
    drop = visible & (density < threshold)
    if owners is not None:
        drop[drop] = owners[index[drop]] == 0
    return drop


def plate_coordinates(rays, k, source, target, water_z):
    """Map target rays to a source plate, treating sky as infinitely far away."""
    rt = np.array(target)
    direction = rays @ rt[:, :3]
    origin = -rt[:, :3].T @ rt[:, 3]
    source_origin = -source[:, :3].T @ source[:, 3]
    # Homogeneous plane intersection below the horizon; use infinity for sky.
    if water_z is not None:
        height = origin[2] - water_z
        if height <= 0:
            raise ValueError("camera at or below the background water plane")
        direction += np.maximum(-direction[:, :, 2:], 0) * ((origin - source_origin) / height)
    uvz = direction @ (k @ source[:, :3]).T
    xy = (uvz[:, :, :2] / np.maximum(uvz[:, :, 2:], 1e-8) - 0.5).astype(np.float32)
    return xy, uvz[:, :, 2] > 0


class Background:
    def __init__(self, folder: Path, original, source_xyz, edit, rasterize):
        info = json.loads((folder / "reference.json").read_text())
        indices = np.rint(original["source_frames"]).astype(int).tolist()
        # A fixed plate only reads its first frame, even for extended virtual shots.
        if edit.camera.fixed_source:
            indices = indices[:1]
            actual = info["source_frames"][:1]
        else:
            actual = info["source_frames"]
        if actual != indices:
            raise ValueError("background reference must match the guide source frames")
        self.original = original
        self.source_xyz = source_xyz
        self.edit = edit
        self.rasterize = rasterize
        self.cap = cv2.VideoCapture(str(folder / "reference.mp4"))
        self.k = np.array(original["K"])
        y, x = np.indices((HEIGHT, WIDTH))
        self.rays = np.stack([x + 0.5, y + 0.5, np.ones_like(x)], axis=-1) @ np.linalg.inv(self.k).T
        self.frame = None
        self.frame_index = None

    def close(self):
        self.cap.release()

    def fill(self, i, target, rgb, index, *, overlay_owners=None):
        fixed = self.edit.camera.fixed_source
        source = np.array(self.original["world_to_camera"][0 if fixed else i])
        # Adjacent guide segments request their shared boundary twice.
        if self.frame is None or (not fixed and i != self.frame_index):
            if (
                self.frame_index is not None
                and i != self.frame_index + 1
                and not self.cap.set(cv2.CAP_PROP_POS_FRAMES, i)
            ):
                raise ValueError("cannot seek to overlapping reference frame")
            self.frame_index = i
            ok, frame = self.cap.read()
            if not ok or frame.shape[:2] != (HEIGHT, WIDTH):
                raise ValueError("invalid reference frame")
            self.frame = np.clip(frame[:, :, ::-1] * self.edit.gain, 0, 255).astype(np.uint8)
            self.open = None
        if overlay_owners is not None:
            if not np.allclose(target, source, rtol=0, atol=1e-7):
                raise ValueError("reference overlay requires unchanged camera poses")
            empty = index < 0
            keep = empty | (overlay_owners[index] == 0)
            rgb[keep] = self.frame[keep]
            return empty
        if self.open is None:
            _, original = self.rasterize(self.source_xyz, (self.k @ source).astype(np.float32))
            if self.edit.min_density:
                original[sparse_pixels(original, self.edit.min_density)] = -1
            # Exclude old silhouettes including edited and removed buildings.
            self.open = cv2.dilate((original >= 0).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        xy, front = plate_coordinates(self.rays, self.k, source, target, self.edit.water_z)
        valid = cv2.remap(self.open.astype(np.uint8), xy, None, cv2.INTER_NEAREST).astype(bool)
        empty = cv2.dilate((index >= 0).astype(np.uint8), np.ones((7, 7), np.uint8)) == 0
        mask = empty & valid & front
        projected = cv2.remap(
            self.frame, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REPLICATE
        )
        rgb[mask] = projected[mask]
        # Extrapolate RGB only. Small gaps borrow the nearest observed color;
        # beyond the plate boundary reflect the plate instead of stretching a column.
        unclipped = (
            (xy[:, :, 0] >= 0)
            & (xy[:, :, 0] <= WIDTH - 1)
            & (xy[:, :, 1] >= 0)
            & (xy[:, :, 1] <= HEIGHT - 1)
        )
        mask &= unclipped
        outside = empty & ~unclipped & front
        if outside.any():
            mirrored = cv2.remap(
                self.frame, xy, None, cv2.INTER_LINEAR, borderMode=cv2.BORDER_REFLECT_101
            )
            clear = cv2.remap(
                self.open.astype(np.uint8),
                xy,
                None,
                cv2.INTER_NEAREST,
                borderMode=cv2.BORDER_REFLECT_101,
            )
            outside &= clear.astype(bool)
            rgb[outside] = mirrored[outside]
        unknown = empty & ~mask & ~outside
        if unknown.any() and not unknown.all():
            # Inpaint at reduced resolution to avoid hard seams at the old silhouette.
            small = (WIDTH // 4, HEIGHT // 4)
            holes = cv2.resize(unknown.astype(np.uint8), small, interpolation=cv2.INTER_NEAREST)
            filled = cv2.inpaint(
                cv2.resize(rgb, small, interpolation=cv2.INTER_AREA), holes, 3, cv2.INPAINT_NS
            )
            rgb[unknown] = cv2.resize(filled, (WIDTH, HEIGHT))[unknown]
        return mask
