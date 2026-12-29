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
    return compare_many([reference], paths, stride, sface=sface)[0]


def compare_many(references, paths, stride=8, *, sface=False):
    """Decode and detect once so every reference sees the same matched frames."""
    if not references:
        raise ValueError("at least one reference required")
    if len(paths) < 2 or stride < 1:
        raise ValueError("need at least two videos and a positive frame stride")
    with ExitStack() as stack:
        reader = stack.enter_context(detector())
        encoder = sface_encoder() if sface else None
        refs = []
        for reference in references:
            ref = extract(next(images([reference])), reader, encoder)
            if ref is None:
                raise ValueError("reference needs one clear face")
            refs.append(ref[0])
        refs = np.stack(refs)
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
        matched = [[] for _ in refs]
        frame_ids = []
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
                    row.append((refs @ face[0], face[2]))
            if len(row) == len(caps):
                for j, samples in enumerate(matched):
                    samples.append([[float(scores[j]), sharp] for scores, sharp in row])
                frame_ids.append(index - 1)
    return [
        {
            "encoder": "sface-2021dec" if sface else "texture",
            "stride": stride,
            "fps": fps,
            **summarize(
                paths,
                sampled,
                valid,
                samples,
                frame_ids=frame_ids,
                stride=stride,
                width=max(2, round(fps * 0.5 / stride)),
            ),
        }
        for samples in matched
    ]


def weakest_run(scores, frame_ids, stride, width):
    """Find a sustained low score without bridging missing faces."""
    if len(scores) < width:
        return None
    windows = np.lib.stride_tricks.sliding_window_view
    frames = windows(frame_ids, width)
    continuous = (np.diff(frames, axis=1) == stride).all(axis=1)
    if not continuous.any():
        return None
    means = windows(scores, width).mean(axis=1)
    i = np.argmin(np.where(continuous, means, np.inf))
    return {
        "start_frame": int(frames[i, 0]),
        "last_sample_frame": int(frames[i, -1]),
        "samples": width,
        "mean": round(float(means[i]), 4),
    }


def summarize(paths, sampled, valid, matched, *, frame_ids=None, stride=1, width=3):
    report = {"sampled": sampled, "matched": len(matched), "takes": []}
    values = np.asarray(matched)
    if frame_ids is not None and len(frame_ids) != len(matched):
        raise ValueError("expected one frame number per matched row")
    for i, path in enumerate(paths):
        take = {"path": str(path), "detected": valid[i]}
        if matched:
            scores = values[:, i, 0]
            if frame_ids is not None:
                take["weakest_run"] = weakest_run(scores, frame_ids, stride, width)
            delta = scores - values[:, 0, 0]
            take.update(
                appearance_p10=round(float(np.percentile(scores, 10)), 4),
                paired_improved=int(np.count_nonzero(delta > 0)),
                paired_declined=int(np.count_nonzero(delta < 0)),
                appearance_median=round(float(np.median(scores)), 4),
                paired_delta_median=round(float(np.median(delta)), 4),
                sharpness_median=round(float(np.median(values[:, i, 1])), 2),
            )
        report["takes"].append(take)
    return report


def cut_similarity(previous, following):
    """Require visible faces at both sides of the cut, without filling gaps."""
    if not previous or not following or previous[-1] is None or following[0] is None:
        return None
    vectors = []
    for window in (previous, following):
        valid = [x for x in window if x is not None]
        if len(valid) < max(3, 0.8 * len(window)):
            return None
        vectors.append(np.stack(valid))
    return round(float(np.median(vectors[0] @ vectors[1].T)), 4)


def compare_sequence(reference, paths):
    """Score ordered shots independently of their length and frame rate."""
    from collections import deque

    if len(paths) < 2:
        raise ValueError("need at least two shots")
    shots = []
    previous = None
    with detector() as reader:
        encoder = sface_encoder()
        ref = extract(next(images([reference])), reader, encoder)
        if ref is None:
            raise ValueError("reference needs one clear face")
        for path in paths:
            cap = cv2.VideoCapture(str(path))
            try:
                fps = cap.get(cv2.CAP_PROP_FPS)
                if not 5 <= fps <= 120:
                    raise ValueError(f"invalid frame rate for {path}")
                width = max(3, round(0.5 * fps))
                opening = []
                closing = deque(maxlen=width)
                scores = []
                frames = 0
                while True:
                    ready, frame = cap.read()
                    if not ready:
                        break
                    face = extract(
                        cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), reader, encoder
                    )
                    vector = face[0] if face is not None else None
                    if vector is not None:
                        scores.append(float(vector @ ref[0]))
                    if frames < width:
                        opening.append(vector)
                    closing.append(vector)
                    frames += 1
                if not frames or frames != int(cap.get(cv2.CAP_PROP_FRAME_COUNT)):
                    raise ValueError(f"incomplete decode for {path}")
            finally:
                cap.release()
            report = {"path": str(path), "frames": frames, "detected": len(scores)}
            if len(scores) >= max(3, 0.8 * frames):
                report.update(
                    appearance_median=round(float(np.median(scores)), 4),
                    appearance_p10=round(float(np.percentile(scores, 10)), 4),
                )
            if previous is not None:
                report["cut_similarity"] = cut_similarity(previous, opening)
            previous = closing
            shots.append(report)
    return {"encoder": "sface-2021dec", "shots": shots}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--stride", type=int, default=8)
    parser.add_argument("--sface", action="store_true")
    parser.add_argument(
        "--sequence",
        action="store_true",
        help="use SFace to evaluate successive shots at every frame",
    )
    args = parser.parse_args()
    if args.sequence:
        print(json.dumps(compare_sequence(args.reference, args.videos), indent=2))
        return
    print(
        json.dumps(
            compare(args.reference, args.videos, args.stride, sface=args.sface),
            indent=2,
        )
    )


if __name__ == "__main__":
    main()
