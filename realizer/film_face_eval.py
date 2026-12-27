"""Compare same-seed takes on matched frames of a single actor."""

import argparse
import json
import math
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from .film_identity import detector, extract, images, sface_encoder


def compare(reference, paths, stride=8, *, sface=False):
    if len(paths) < 2 or stride < 1:
        raise ValueError("need at least two videos and a positive frame stride")
    with ExitStack() as stack:
        reader = stack.enter_context(detector())
        encoder = sface_encoder() if sface else None
        ref = extract(next(images([reference])), reader, encoder)
        if ref is None:
            raise ValueError("reference needs one clear face")
        caps = []
        for path in paths:
            cap = cv2.VideoCapture(str(path))
            stack.callback(cap.release)
            fps = cap.get(cv2.CAP_PROP_FPS)
            if not cap.isOpened() or fps <= 0:
                raise ValueError(f"cannot read {path}")
            if caps and not math.isclose(
                fps, caps[0].get(cv2.CAP_PROP_FPS), abs_tol=0.001
            ):
                raise ValueError("mismatched frame rates")
            caps.append(cap)
        valid = [0] * len(caps)
        matched = []
        index = sampled = 0
        while True:
            ok = [c.grab() for c in caps]
            if not any(ok):
                break
            if not all(ok):
                raise ValueError("mismatched video lengths")
            index += 1
            if (index - 1) % stride != stride // 2:
                continue
            sampled += 1
            row = []
            for i, cap in enumerate(caps):
                ready, frame = cap.retrieve()
                if not ready:
                    raise ValueError(f"cannot decode frame {index}")
                face = extract(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), reader, encoder)
                if face is not None:
                    valid[i] += 1
                    row.append([float(face[0] @ ref[0]), face[2]])
            if len(row) == len(caps):
                matched.append(row)
    return {
        "encoder": "sface-2021dec" if sface else "texture",
        **summarize(paths, sampled, valid, matched),
    }


def summarize(paths, sampled, valid, matched):
    report = {"sampled": sampled, "matched": len(matched), "takes": []}
    values = np.asarray(matched)
    for i, path in enumerate(paths):
        take = {"path": str(path), "detected": valid[i]}
        if matched:
            scores = values[:, i, 0]
            take.update(
                appearance_median=round(float(np.median(scores)), 4),
                paired_delta_median=round(
                    float(np.median(scores - values[:, 0, 0])), 4
                ),
                sharpness_median=round(float(np.median(values[:, i, 1])), 2),
            )
        report["takes"].append(take)
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--sface", action="store_true")
    args = parser.parse_args()
    print(
        json.dumps(
            compare(args.reference, args.videos, args.stride, sface=args.sface),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
