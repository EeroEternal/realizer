"""Compare courier shots to the Bob case mask. Requires numpy and opencv-python."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np


def case_masks(folder):
    meta = json.loads((folder / "geometry.json").read_text())
    name = "prop_" + str(meta["props"].index("case"))
    case = next(int(key) for key, value in meta["objects"].items() if value == name)
    masks = []
    for frame in range(1, meta["frames"] + 1):
        with np.load(folder / "layers" / f"frame{frame:03}.npz") as data:
            masks.append(data["object_id"] == case)
    return masks


def yellow_regions(image):
    """Pick the largest yellow region of plausible shape without looking at ground truth."""
    hsv = cv2.cvtColor(image, cv2.COLOR_BGR2HSV)
    yellow = cv2.inRange(hsv, (19, 120, 130), (36, 255, 255))
    return case_components(yellow)


def case_components(yellow):
    _, labels, stats, _ = cv2.connectedComponentsWithStats(yellow)
    candidates = [
        i
        for i, (_, _, w, h, area) in enumerate(stats)
        if i and area >= 550 and 0.55 < w / h < 2.4
    ]
    largest = max(candidates, key=lambda i: stats[i, cv2.CC_STAT_AREA], default=-1)
    return labels == largest, len(candidates), int(np.count_nonzero(yellow))


def yellow_component(image):
    return yellow_regions(image)[0]


def mask_center(mask):
    """Return the centroid in screen (x, y) pixels, positive y downward."""
    moments = cv2.moments(mask.astype(np.uint8), binaryImage=True)
    if not moments["m00"]:
        raise ValueError("expected a nonempty mask")
    return np.array([moments["m10"], moments["m01"]]) / moments["m00"]


def static_strips(image):
    """Outer pier edges avoid the courier, case and moving shadow in this locked view."""
    return np.concatenate((image[80:288, :48], image[80:288, -48:]), axis=1)


def score(video, reference, background=None):
    cap = cv2.VideoCapture(str(video))
    n = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
    distances, overlaps, errors = [], [], []
    vertical = []
    multiple = excess = 0
    rail_errors = []
    try:
        if n < 2:
            raise ValueError(f"cannot read {video}")
        for i in np.rint(np.linspace(0, len(reference) - 1, n)).astype(int):
            ok, image = cap.read()
            truth = reference[i]
            if not ok or image.shape[:2] != truth.shape or not truth.any():
                raise ValueError("expected full 640x384 video and a visible case")
            if background is not None:
                if background.shape != image.shape:
                    raise ValueError("reference image and video dimensions differ")
                # During the crossing the two strips are clear of both reference poses.
                center = round(np.where(truth)[1].mean())
                if 240 <= center <= 400:
                    for x in (center - 90, center + 50):
                        rail = np.s_[164:192, x : x + 40]
                        rail_errors.append(
                            float(cv2.absdiff(background[rail], image[rail]).mean())
                        )
                errors.append(
                    float(
                        cv2.absdiff(
                            static_strips(background), static_strips(image)
                        ).mean()
                    )
                )
            mask, count, area = yellow_regions(image)
            multiple += int(count > 1)
            excess += int(area > 1.4 * truth.sum())
            overlaps.append(float((mask & truth).sum() / (mask | truth).sum()))
            if mask.any():
                displacement = mask_center(mask) - mask_center(truth)
                vertical.append(displacement[1])
                distances.append(float(np.linalg.norm(displacement)))
    finally:
        cap.release()
    return {
        **({"edge_rgb_mae": float(np.mean(errors))} if errors else {}),
        **({"rail_rgb_mae": float(np.mean(rail_errors))} if rail_errors else {}),
        "frames": n,
        "multiple_yellow_candidates": multiple,
        "excess_yellow_area": excess,
        "detections": len(distances),
        "mean_signed_y_px_detected": float(np.mean(vertical)) if vertical else None,
        "mean_abs_y_px_detected": float(np.mean(np.abs(vertical))) if vertical else None,
        "mean_iou_all_frames": float(np.mean(overlaps)),
        "median_center_px_detected": float(np.median(distances)) if distances else None,
        "mean_center_px_detected": float(np.mean(distances)) if distances else None,
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument(
        "--background", type=Path, help="reference frame for fixed outer strips"
    )
    args = parser.parse_args()
    background = None
    if args.background:
        background = cv2.imread(str(args.background))
        if background is None:
            parser.error("cannot read background reference")
    masks = case_masks(args.folder)
    print(
        json.dumps(
            {str(path): score(path, masks, background) for path in args.videos},
            indent=2,
        )
    )
