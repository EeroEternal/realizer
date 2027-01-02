"""Optional Z-up building proxies. Fitted footprints stay separate from measured points."""

import json
from pathlib import Path

import numpy as np


def buildings(path: Path):
    objects = {}
    for item in json.loads(path.read_text()):
        name = item["name"]
        if not name or name in objects or not name.isprintable():
            raise ValueError("expected unique printable building names")
        objects[name] = {
            "kind": item["kind"],
            "source": "fitted_footprint",
            "fit_rmse": item["rmse"],
            "corner": [item["x"], item["y"], item["z"]],
            "size": [item["w"], item["d"], item["h"]],
            "yaw_rad": item["t"],
        }
    return objects


def export_layout(world: Path, output: Path):
    meta = json.loads((world / "world.json").read_text())
    return write_layout(meta, output)


def write_layout(meta, output: Path):
    if not meta.get("objects"):
        raise ValueError("world has no fitted buildings")
    lines = ["# Z-up, " + meta["units"], "# " + meta.get("credit", "")]
    for i, (name, obj) in enumerate(meta["objects"].items()):
        corner = np.array(obj["corner"], dtype=float)
        size = np.array(obj["size"], dtype=float)
        yaw = float(obj["yaw_rad"])
        if (
            not name.isprintable()
            or not name
            or corner.shape != (3,)
            or size.shape != (3,)
            or not np.isfinite([*corner, *size, yaw]).all()
            or min(size) <= 0
        ):
            raise ValueError("invalid building transform")
        c, s = np.cos(yaw), np.sin(yaw)
        rotation = np.array([[c, -s, 0], [s, c, 0], [0, 0, 1]])
        lines.append(f"o {name}")
        for z in (0, 1):
            for x, y in ((0, 0), (1, 0), (1, 1), (0, 1)):
                vertex = corner + rotation @ (size * [x, y, z])
                lines.append("v " + " ".join(f"{v:.6f}" for v in vertex))
        for face in (
            (4, 3, 2, 1),
            (5, 6, 7, 8),
            (1, 2, 6, 5),
            (2, 3, 7, 6),
            (3, 4, 8, 7),
            (4, 1, 5, 8),
        ):
            lines.append("f " + " ".join(str(i * 8 + j) for j in face))
    with output.open("x") as file:
        file.write("\n".join(lines) + "\n")
    return output
