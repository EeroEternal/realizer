"""Add actor and selected prop coverage to a previously encoded Bob guide."""

import argparse
import json
from pathlib import Path

import numpy as np


def split_coverage(folder, props):
    if len(set(props)) != len(props):
        raise ValueError("select distinct prop names")
    meta = json.loads((folder / "geometry.json").read_text())
    unknown = set(props) - set(meta["props"])
    if unknown:
        raise ValueError(f"unknown props: {sorted(unknown)}")
    selected = [f"prop_{meta['props'].index(name)}" for name in props]
    objects = meta["objects"]
    actors = [int(i) for i, name in objects.items() if name.startswith("cast_")]
    lookup = {name: int(i) for i, name in objects.items()}
    if set(selected) - lookup.keys() or not (selected or actors):
        raise ValueError("no matching Bob meshes")
    ordered = [lookup[name] for name in selected]
    frames, h, w = meta["frames"], meta["height"], meta["width"]
    latent = (frames - 5) // 17 * 5 + 2
    if h % 32 or w % 32:
        raise ValueError("expected whole H3 patches")

    def pool(mask):
        return mask.reshape(h // 32, 32, w // 32, 32).mean(
            axis=(1, 3), dtype=np.float32
        )

    result = []
    for frame in np.rint(np.linspace(1, frames, latent)).astype(int):
        with np.load(folder / "layers" / f"frame{frame:03}.npz") as layer:
            ids = layer["object_id"]
        if ids.shape != (h, w):
            raise ValueError("object map size differs from guide")
        # Reduce one mesh at a time to avoid a full resolution H x W x props array.
        channels = [pool(np.isin(ids, actors))]
        channels.extend(pool(ids == i) for i in ordered)
        result.append(np.stack(channels, axis=-1))
    cells = np.stack(result).reshape(-1, len(props) + 1)
    parts = np.ascontiguousarray(cells[:, 1:])
    regions = np.column_stack((cells[:, 0], parts.sum(axis=1)))
    return regions, (frames, h, w), parts


def coverage(folder, props):
    return split_coverage(folder, props)[:2]


def attach(folder, source, output, props):
    from safetensors import safe_open
    from safetensors.numpy import save_file

    if output.exists():
        raise FileExistsError(output)
    regions, size, parts = split_coverage(folder, props)
    with safe_open(str(source), framework="numpy") as f:
        meta = f.metadata() or {}
        if meta.get("format_version") != "realizer-geometry-1" or size != tuple(
            int(meta[key]) for key in ("frames", "height", "width")
        ):
            raise ValueError("expected a matching H3 geometry guide")
        keys = f.keys()
        tensors = {key: f.get_tensor(key) for key in keys}
    if tensors["weights"].shape != (len(regions), 1):
        raise ValueError("incorrect guide grid")
    tensors.pop("prop_regions", None)
    if props:
        tensors["prop_regions"] = parts
    meta["bob_props"] = json.dumps(props)
    save_file({**tensors, "regions": regions}, str(output), metadata=meta)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--prop", action="append", default=[])
    args = parser.parse_args()
    attach(args.folder, args.source, args.output, args.prop)
