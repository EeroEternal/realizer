"""Attach depth-gated donor offsets to a courier video encoded on Bob's grid."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np
from safetensors import safe_open
from safetensors.numpy import save_file

from examples.eval_bob_courier import case_masks, yellow_regions
from realizer.film_bob_regions import coverage


def field(mask, depth, shift, *, protect_background=False):
    """A soft footprint around the visible case. Leave nearer occluders in place."""
    if not mask.any() or mask.shape != depth.shape or not np.isfinite(depth).all():
        raise ValueError("invalid case depth")
    if not np.isfinite(shift).all() or np.linalg.norm(shift) > 80:
        raise ValueError("donor too far from target, align shot timing first")
    distance = cv2.distanceTransform((~mask).astype(np.uint8), cv2.DIST_L2, 5)
    radius = max(48, 2 * np.linalg.norm(shift))
    u = np.clip((distance - 6) / radius, 0, 1)
    influence = 1 - u * u * (3 - 2 * u)
    if protect_background:
        # Restrict the displacement to the case's swept silhouette plus nearby
        # geometry (hand/arm). Do not pull the far railing up with the handle.
        swept = mask.astype(np.uint8)
        for t in np.linspace(0, 1, 9)[1:]:
            dx, dy = t * shift
            placed = cv2.warpAffine(
                mask.astype(np.uint8),
                np.float32([[1, 0, dx], [0, 1, dy]]),
                mask.shape[::-1],
                flags=cv2.INTER_NEAREST,
            )
            swept |= placed
        near = (depth > 0) & (depth <= np.median(depth[mask]) + 0.55)
        support = cv2.GaussianBlur((near | (swept > 0)).astype(np.float32), (0, 0), 5)
        influence *= np.where(mask, 1, support)
    influence[(depth > 0) & (depth < np.median(depth[mask]) - 0.15) & ~mask] = 0
    return influence[8::16, 8::16, None] * shift / 16


def offsets(folder, video, *, protect_background=False, arm_model=None):
    masks = case_masks(folder)
    cap = cv2.VideoCapture(str(video))
    shifts = []
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS) - 24) > 0.01:
            raise ValueError("expected 24 fps donor")
        for mask in masks:
            ok, image = cap.read()
            if not ok or image.shape[:2] != mask.shape or not mask.any():
                raise ValueError("expected video matching Bob guide with visible case")
            source, count, _ = yellow_regions(image)
            if count != 1:
                raise ValueError("expected one yellow case")
            shifts.append(
                (np.argwhere(source).mean(0) - np.argwhere(mask).mean(0))[::-1]
            )
        if cap.read()[0]:
            raise ValueError("donor video too long")
    finally:
        cap.release()
    frames = len(masks)
    if arm_model:
        from realizer.film_bob_arm import arm_field, observe_arm

        joints = observe_arm(video, arm_model)
        if len(joints) != frames:
            raise ValueError("pose frame count differs from guide")
    times = np.rint(np.linspace(0, frames - 1, (frames - 5) // 17 * 5 + 2)).astype(int)
    result = []
    for i in times:
        delta = np.mean(shifts[max(0, i - 2) : i + 3], axis=0)
        with np.load(folder / "layers" / f"frame{i + 1:03}.npz") as layer:
            result.append(
                field(
                    masks[i],
                    layer["depth"],
                    delta,
                    protect_background=protect_background,
                )
            )
            if arm_model and 0.12 <= i / (frames - 1) <= 0.78:
                arm = joints[i - 2 : i + 3].mean(axis=0)
                flow, weight = arm_field(arm, delta, masks[i].shape)
                # Respect the case geometry and surfaces closer than the case.
                depth = layer["depth"]
                allowed = (depth >= np.median(depth[masks[i]]) - 0.15) & ~masks[i]
                weight *= allowed[8::16, 8::16, None]
                result[-1] = result[-1] * (1 - weight) + flow * weight
    result[0][:] = 0
    result[-1][:] = 0
    return np.stack(result).astype(np.float32)


def attach(folder, video, source, output, *, protect_background=False, arm_model=None):
    if output.exists():
        raise FileExistsError(output)
    regions, size = coverage(folder, ["case"])
    with safe_open(str(source), framework="numpy") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format_version") != "realizer-geometry-1"
            or tuple(int(meta[k]) for k in ("frames", "height", "width")) != size
        ):
            raise ValueError("expected matching H3 guide")
        if (
            "donor_sha256" in meta
            and meta["donor_sha256"] != hashlib.sha256(video.read_bytes()).hexdigest()
        ):
            raise ValueError("donor video differs from the encoded source")
        keys = f.keys()
        tensors = {k: f.get_tensor(k) for k in keys}
    if tensors["guide"].shape != (len(regions), 96):
        raise ValueError("incorrect guide shape")
    tensors.update(
        regions=regions,
        motion_offsets=offsets(
            folder, video, protect_background=protect_background, arm_model=arm_model
        ),
    )
    meta.update(
        arm_guidance=str(bool(arm_model)),
        protect_background=str(protect_background),
        bob_props=json.dumps(["case"]),
        donor=video.name,
    )
    save_file(tensors, str(output), metadata=meta)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    for name in ("folder", "video", "source", "output"):
        cli.add_argument(name, type=Path)
    cli.add_argument("--protect-background", action="store_true")
    cli.add_argument(
        "--arm-model", type=Path, help="MediaPipe pose model for the side-view courier"
    )
    args = cli.parse_args()
    attach(**vars(args))
