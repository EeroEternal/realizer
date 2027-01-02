"""Build H3 feature offsets between paired, camera-matched Bob object passes."""

import argparse
import hashlib
import json
from pathlib import Path

import cv2
import numpy as np

from .film_bob_regions import split_coverage


def mesh_ids(meta, props):
    """Use stable prop names across passes, never assume matching numeric mesh IDs."""
    ids = {name: int(i) for i, name in meta["objects"].items()}
    if not props or len(set(props)) != len(props):
        raise ValueError("select distinct prop names")
    try:
        return [ids[f"prop_{meta['props'].index(name)}"] for name in props]
    except (ValueError, KeyError) as exc:
        raise ValueError("unknown prop in paired Bob passes") from exc


def separation_factor(labels, mesh, others):
    """Fade corrections when another selected prop is within two H3 cells."""
    nearby = np.isin(labels, others)
    if not nearby.any():
        return 1.0
    distance = cv2.distanceTransform((~nearby).astype(np.uint8), cv2.DIST_L2, 5)
    t = np.clip((distance[labels == mesh].min() - 32) / 32, 0.0, 1.0)
    return t * t * (3 - 2 * t)


def compose(source, target, pairs, *, guard=False):
    """Map target cells back to visible source cells, retaining the closest swept prop."""
    src = source["object_id"]
    dst = target["object_id"]
    z = target["depth"]
    if src.shape != dst.shape or dst.shape != z.shape or not np.isfinite(z).all():
        raise ValueError("invalid object passes")
    h, w = dst.shape
    y, x = np.mgrid[8:h:16, 8:w:16]
    result = np.zeros((*x.shape, 2), np.float32)
    best = np.full(x.shape, np.inf)
    for a, b in pairs:
        old, new = src == a, dst == b
        if not old.any() or not new.any():
            continue

        # Partial occlusions change centroids. Match the silhouette extents instead.
        def bounds(mask):
            left, top, width, height = cv2.boundingRect(mask.astype(np.uint8))
            return np.array([left + width / 2, top + height / 2]), np.array(
                [width, height]
            )

        origin, osize = bounds(old)
        center, size = bounds(new)
        if np.any(np.minimum(osize, size) < 0.65 * np.maximum(osize, size)):
            continue
        delta = origin - center
        if np.linalg.norm(delta) > 80 * max(1.0, w / 640.0):
            raise ValueError("prop displacement exceeds 80 pixels")
        depth = np.median(z[new])
        inside = new[y, x]
        u = np.rint(x + delta[0]).astype(int)
        v = np.rint(y + delta[1]).astype(int)
        on_screen = (u >= 0) & (v >= 0) & (u < w) & (v < h)
        sampled = src[v.clip(0, h - 1), u.clip(0, w - 1)]
        # Clear the old silhouette only where the background is exposed. Never
        # move a nearer actor, or use another prop as this prop's source.
        occluded = (z[y, x] > 0) & (z[y, x] < depth - 0.12)
        clear = (
            old[y, x] & ~inside & ~occluded & ~np.isin(dst[y, x], [j for _, j in pairs])
        )
        # If the translated cell still points inside the prop, skip that trail.
        valid = on_screen & (
            (inside & (sampled == a))
            | (clear & ~np.isin(sampled, [i for i, _ in pairs]))
        )
        use = valid & (depth < best)
        scale = 1.0
        if guard:
            scale = min(
                separation_factor(src, a, [i for i, _ in pairs if i != a]),
                separation_factor(dst, b, [j for _, j in pairs if j != b]),
            )
        result[use] = scale * delta / 16
        best[use] = depth
    return result


def paired_offsets(source, target, props, *, guard=False):
    first, second = [
        json.loads((p / "geometry.json").read_text()) for p in (source, target)
    ]
    for key in ("frames", "width", "height", "K", "world_to_camera"):
        if not np.array_equal(first[key], second[key]):
            raise ValueError("paired passes require matching cameras and frame grids")
    pairs = list(zip(mesh_ids(first, props), mesh_ids(second, props), strict=True))
    frames = first["frames"]
    times = np.rint(np.linspace(1, frames, (frames - 5) // 17 * 5 + 2)).astype(int)
    result = []
    for i in times:
        path = Path("layers") / f"frame{i:03}.npz"
        with np.load(source / path) as a, np.load(target / path) as b:
            result.append(compose(a, b, pairs, guard=guard))
    result = np.stack(result)
    result[[0, -1]] = 0
    return result


def attach(source, target, artifact, out, props, *, guard=False):
    from safetensors import safe_open
    from safetensors.numpy import save_file

    if out.exists():
        raise FileExistsError(out)
    regions, size, parts = split_coverage(target, props)
    with safe_open(str(artifact), framework="numpy") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format_version") != "realizer-geometry-1"
            or tuple(int(meta[k]) for k in ("frames", "height", "width")) != size
        ):
            raise ValueError("expected a matching H3 guide")
        if (
            meta.get("donor_sha256")
            != hashlib.sha256((source / "guide.mp4").read_bytes()).hexdigest()
        ):
            raise ValueError("encode source/guide.mp4 as the donor")
        keys = f.keys()
        tensors = {k: f.get_tensor(k) for k in keys}
    if tensors["guide"].shape != (len(regions), 96):
        raise ValueError("incorrect guide shape")
    tensors.update(
        regions=regions,
        prop_regions=parts,
        motion_offsets=paired_offsets(source, target, props, guard=guard),
    )
    meta["proximity_guard"] = str(guard)
    meta["bob_props"] = json.dumps(props)
    save_file(tensors, str(out), metadata=meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("source", "target", "artifact", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--prop", dest="props", action="append", required=True)
    parser.add_argument("--guard", action="store_true")
    attach(**vars(parser.parse_args()))
