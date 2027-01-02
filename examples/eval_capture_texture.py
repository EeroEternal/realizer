"""Track luma variation on projected building samples, using the same camera for all videos."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from examples.eval_capture_edit import frames
from realizer.film_capture import rasterize
from realizer.film_capture_camera import FRAMES
from realizer.film_capture_edit import Building, shell
from realizer.film_capture_texture import visible_samples

STRIDE = 7


def track_luma(folder):
    row = json.loads((folder / "manifest.json").read_text())[0]
    name = row["object_anchor"]["name"]
    building = Building.model_validate(row["edit"]["add"][name])
    xyz = shell(building)[0]
    ids = np.arange(len(xyz))
    owners = np.ones(len(xyz), np.uint8)
    camera = row["camera"]
    with np.load(folder / "object-anchor.npz") as data:
        masks = data["visible"]
    # A fixed subset of surface points, excluding silhouette and occlusion boundaries.
    for rt, mask in zip(camera["world_to_camera"], masks, strict=True):
        projection = (np.array(camera["K"]) @ rt).astype(np.float32)
        _, index = rasterize(xyz, projection)
        interior = cv2.erode(mask, np.ones((3, 3), np.uint8)).astype(bool)
        index[~interior] = -1
        visible, _ = visible_samples(owners, 1, building, ids, xyz, index, projection)
        sample = visible[visible % STRIDE == 0]
        uvz = xyz[sample] @ projection[:, :3].T + projection[:, 3]
        yield sample, uvz[:, :2] / uvz[:, 2:] - 0.5


def metrics(values):
    # Inputs are ordered by time. NaN marks occlusion. Float arithmetic avoids uint8 wrap.
    delta = np.diff(values, n=2, axis=0)
    valid = np.isfinite(delta)
    if not valid.any():
        raise ValueError("no samples visible for three consecutive frames")
    return {
        "triples": int(valid.sum()),
        "temporal_second_difference": float(np.abs(delta[valid]).mean()),
        "luma_std": float(
            np.nanmean([np.std(f[np.isfinite(f)]) for f in values if np.isfinite(f).any()])
        ),
    }


def evaluate(folder, videos):
    tracks = list(track_luma(folder))
    columns = max((int(s.max()) for s, _ in tracks if len(s)), default=0) // STRIDE + 1
    report = {}
    for video in videos:
        values = np.full((FRAMES, columns), np.nan, np.float32)
        for i, (frame, (sample, uv)) in enumerate(
            zip(frames(video, range(FRAMES)), tracks, strict=True)
        ):
            if len(sample):
                gray = cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY)
                # Split for OpenCV's signed 16-bit output dimension limit.
                for start in range(0, len(sample), 30000):
                    part = slice(start, start + 30000)
                    values[i, sample[part] // STRIDE] = cv2.remap(
                        gray,
                        uv[part, None, :],
                        None,
                        cv2.INTER_LINEAR,
                        borderMode=cv2.BORDER_REPLICATE,
                    ).ravel()
        report[str(video)] = metrics(values)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guide", type=Path)
    parser.add_argument("videos", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps(evaluate(args.guide, args.videos), indent=2))
