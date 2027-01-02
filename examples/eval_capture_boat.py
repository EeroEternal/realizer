"""Measure cyan and pink roofs in the boat and crossing examples."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from examples.eval_capture_edit import frames
from realizer.film_capture import rasterize
from realizer.film_capture_boat import hull
from realizer.film_capture_camera import FRAMES
from realizer.film_capture_edit import Boat, yaw

ROOFS = {
    "cyan": ((80, 100, 180), (98, 255, 255)),
    "pink": ((145, 100, 180), (169, 255, 255)),
}


def score(images, masks, color="cyan", *, include_matches=False):
    # One fixed search region for the entire clip. Do not steer detection by frame.
    y, x = np.nonzero(masks.any(axis=0))
    if not len(x):
        raise ValueError("no visible anchor")
    left, top = max(0, x.min() - 15), max(0, y.min() - 15)
    distances, hidden, leaks, matched, visible = [], [], [], [], []
    for i, (image, mask) in enumerate(zip(images, masks, strict=True)):
        if i in (0, len(masks) - 1):
            continue
        crop = image[top : y.max() + 16, left : x.max() + 16]
        roof = cv2.inRange(cv2.cvtColor(crop, cv2.COLOR_BGR2HSV), *ROOFS[color])
        _, _, stats, centers = cv2.connectedComponentsWithStats(roof)
        candidates = np.flatnonzero(stats[1:, 4] >= 6) + 1
        if not mask.any():
            hidden.append(i)
            if len(candidates):
                leaks.append(i)
            continue
        visible.append(i)
        if len(candidates):
            best = candidates[np.argmax(stats[candidates, 4])]
            target = np.array(np.nonzero(mask)).mean(axis=1)[::-1]
            error = np.linalg.norm(centers[best] + [left, top] - target)
            distances.append(float(error))
            if error <= 8:
                matched.append(i)
    return {
        **({"matches": matched} if include_matches else {}),
        "visible": len(visible),
        "detected_visible": len(distances),
        "within_8px": len(matched),
        "median_px": float(np.median(distances)) if distances else None,
        "hidden": hidden,
        "leaks": leaks,
        "first_match_after_occlusion": next(
            (i for i in matched if hidden and i > hidden[-1]), None
        ),
    }


def hull_depth(local, pose, projection):
    x, y, z, a = pose
    points = (local @ yaw(a).T + [x, y, z]).astype(np.float32)
    return rasterize(points, projection)[0]


def projected_leaks(row, images, name, color, hidden):
    """Look for a matching component within 8 pixels of the hidden hull."""
    if not hidden:
        return []
    local = hull(Boat.model_validate(row["edit"]["boats"][name]))[0]
    camera = row["camera"]
    leaks = []
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (17, 17))
    for i in hidden:
        projection = (np.asarray(camera["K"]) @ camera["world_to_camera"][i]).astype(np.float32)
        depth = hull_depth(local, row["boat_poses_xyz_yaw_rad"][i][name], projection)
        region = cv2.dilate((depth > 0).astype(np.uint8), kernel)
        roof = cv2.inRange(cv2.cvtColor(images[i], cv2.COLOR_BGR2HSV), *ROOFS[color])
        _, _, stats, _ = cv2.connectedComponentsWithStats(roof & region)
        if (stats[1:, 4] >= 6).any():
            leaks.append(i)
    return leaks


def overlap_frames(row, masks):
    """Use the unoccluded hull projections to locate actual boat-on-boat overlap."""
    bodies = {name: hull(Boat.model_validate(row["edit"]["boats"][name]))[0] for name in masks}
    camera = row["camera"]
    overlap = []
    for i, (rt, poses) in enumerate(
        zip(camera["world_to_camera"], row["boat_poses_xyz_yaw_rad"], strict=True)
    ):
        projection = (np.asarray(camera["K"]) @ rt).astype(np.float32)
        depths = {
            name: hull_depth(local, poses[name], projection) for name, local in bodies.items()
        }
        near, far = depths["Ferry"], depths["Launch"]
        shared = (near > 0) & (far > 0)
        visible = masks["Ferry"][i] | masks["Launch"][i]
        if (shared & visible.astype(bool)).any():
            overlap.append(i)
    return overlap


def crossing(folder, videos):
    row = json.loads((folder / "manifest.json").read_text())[0]
    anchors = (
        [row["object_anchor"], *row.get("additional_anchors", [])] if "object_anchor" in row else []
    )
    masks = {}
    for anchor in anchors:
        name = anchor["name"]
        if name in ("Launch", "Ferry"):
            key = int(anchor["object_id"])
            filename = "object-anchor.npz" if anchor is anchors[0] else f"object-anchor-{key}.npz"
            with np.load(folder / filename) as archive:
                masks[name] = archive["visible"]
    if set(masks) != {"Launch", "Ferry"}:
        raise ValueError("crossing needs Launch and Ferry anchors")
    both = np.logical_and(*(m.any(axis=(1, 2)) for m in masks.values()))
    overlap = [i for i in overlap_frames(row, masks) if 0 < i < FRAMES - 1 and both[i]]
    report = {}
    for video in videos:
        scores = {
            name: score(frames(video, range(FRAMES)), masks[name], color, include_matches=True)
            for name, color in (("Launch", "cyan"), ("Ferry", "pink"))
        }
        matched = set(scores["Launch"].pop("matches")) & set(scores["Ferry"].pop("matches"))
        report[str(video)] = {
            **scores,
            "both_visible": int(both[1:-1].sum()),
            "both_within_8px": len(matched),
            "overlap_frames": overlap,
            "overlap_within_8px": len(matched.intersection(overlap)),
        }
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guide", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument(
        "--crossing", action="store_true", help="score both boats from boat-crossing.json"
    )
    args = parser.parse_args()
    if args.crossing:
        print(json.dumps(crossing(args.guide, args.videos), indent=2))
        raise SystemExit
    with np.load(args.guide / "object-anchor.npz") as archive:
        masks = archive["visible"]
    print(
        json.dumps({str(p): score(frames(p, range(FRAMES)), masks) for p in args.videos}, indent=2)
    )
