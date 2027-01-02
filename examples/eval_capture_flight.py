"""Validate temporal detail on actual rectified drone frames with a matched encode control."""

import argparse
import json
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np

from examples.eval_capture_temporal import evaluate
from realizer.film_camera_eval import projection_samples
from realizer.film_capture import encode
from realizer.film_capture_camera import FPS, FRAMES, HEIGHT, WIDTH, Survey
from realizer.film_capture_lock import StaticLock


class FlightFilter(StaticLock):
    """Use measured depth for temporal visibility without replacing real pixels with keyframes."""

    def apply(self, frame, index):
        _, projection, depth = self.locate(index)
        self.measured = int(np.count_nonzero(depth))
        out = frame.copy()
        self.stabilize(out, index, projection, depth, depth > 0)
        return out


def validate(world, sequence, reference):
    info = json.loads(sequence.read_text())
    ref = json.loads((reference / "reference.json").read_text())
    meta = json.loads((world / "world.json").read_text())
    survey = Survey(meta["poses"], meta["width"], meta["height"], meta["fps"])
    parts = info["segments"]
    camera = survey.path(ref["boundaries"][0], len(parts), match_reference=True)
    frames = camera["source_frames"]
    if (
        frames != ref["source_frames"]
        or len(frames) != info["frames"]
        or info["fps"] != FPS
        or ref["fps"] != FPS
    ):
        raise ValueError("reference and survey timing differ")
    for n, part in enumerate(parts):
        start = n * (FRAMES - 1)
        name = f"segment-{n + 1:03}/manifest.json"
        if part["manifest"] != name or part["start"] != start or part["end"] != start + FRAMES - 1:
            raise ValueError("invalid segment order or offset")
        row = json.loads((sequence.parent / name).read_text())[0]
        actual = row["camera"]
        if (
            not row.get("lock_static")
            or row.get("edit")
            or actual["K"] != camera["K"]
            or actual["source_frames"] != frames[start : start + FRAMES]
            or not np.allclose(
                actual["world_to_camera"],
                camera["world_to_camera"][start : start + FRAMES],
                atol=1e-7,
                rtol=0,
            )
        ):
            raise ValueError("expected unedited survey poses with --match-reference --lock-static")
    centers = np.asarray(camera["poses"])[:, 1:4]
    distance = np.linalg.norm(np.diff(centers, axis=0), axis=1).sum()
    if distance == 0:
        raise ValueError("expected moving camera")
    return {
        "frames": len(frames),
        "source_range": [frames[0], frames[-1]],
        "path_length": float(distance),
        "units": meta["units"],
        "credit": meta.get("credit", ""),
    }


def track_reference(sequence, reference):
    """Track real pixels independently of the survey's predicted image motion."""
    results = []
    for part in json.loads(sequence.read_text())["segments"]:
        row = json.loads((sequence.parent / part["manifest"]).read_text())[0]
        rows = [
            r
            for r, _ in projection_samples(
                reference / "reference.mp4",
                row["trajectory_tracks"],
                frames=FRAMES,
                size=(WIDTH, HEIGHT),
                offset=part["start"],
            )
        ]
        errors = [r["median_px"] for r in rows if r["median_px"] is not None]
        results.append(
            {
                "start": part["start"],
                "samples": len(rows),
                "supported": len(errors),
                "mean_median_px": float(np.mean(errors)) if errors else None,
            }
        )
    return results


def run(world, sequence, reference, out, weight):
    if not 0 < weight <= 1:
        raise ValueError("expected temporal weight in (0, 1]")
    report = validate(world, sequence, reference)
    filters = {
        "forward": FlightFilter(sequence.parent, 0, 1, temporal=weight),
        "bidirectional": FlightFilter(sequence.parent, 0, 1, temporal=weight, bidirectional=True),
    }
    videos = {name: out / f"{name}.mp4" for name in ("control", *filters)}
    audit = {name: {"changed": 0, "absolute_difference": 0, "outside": 0} for name in filters}
    out.mkdir(parents=True, exist_ok=False)
    with ExitStack() as stack:
        cap = cv2.VideoCapture(str(reference / "reference.mp4"))
        stack.callback(cap.release)
        if not cap.isOpened() or not np.isclose(cap.get(cv2.CAP_PROP_FPS), FPS):
            raise ValueError("invalid reference video")
        streams = {
            name: stack.enter_context(
                encode(path, report["credit"] + " Temporal comparison: " + name)
            )
            for name, path in videos.items()
        }
        counts = dict.fromkeys(videos, 0)
        measured = interior = 0

        def emit(name, frame, original, mask):
            if frame is None:
                return
            if name in audit:
                delta = cv2.absdiff(original, frame)
                changed = delta.any(axis=2)
                audit[name]["changed"] += int(changed.sum())
                audit[name]["absolute_difference"] += int(delta.sum())
                audit[name]["outside"] += int((changed & ~mask).sum())
            streams[name].write(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB).tobytes())
            counts[name] += 1

        last = last_mask = None
        for index in range(report["frames"]):
            ok, image = cap.read()
            if not ok or image.shape != (HEIGHT, WIDTH, 3):
                raise ValueError(f"invalid reference frame {index}")
            emit("control", image, None, None)
            forward = filters["forward"].push(image, index)
            depth = filters["forward"].history.depth
            mask = depth > 0
            interior += int(mask.sum())
            measured += filters["forward"].measured
            emit("forward", forward, image, mask)
            emit("bidirectional", filters["bidirectional"].push(image, index), last, last_mask)
            last, last_mask = image, mask
        emit("bidirectional", filters["bidirectional"].flush(), last, last_mask)
        if cap.grab() or set(counts.values()) != {report["frames"]}:
            raise ValueError("unexpected video length")
    for row in audit.values():
        row["input_mae"] = row["absolute_difference"] / (report["frames"] * HEIGHT * WIDTH * 3)
    report.update(weight=weight, measured=measured, interior=interior, audit=audit)
    report["trajectory"] = track_reference(sequence, reference)
    (out / "audit.json").write_text(json.dumps(report, indent=2))
    scores = evaluate(sequence, list(videos.values()))
    report["metrics"] = {name: scores[str(path)] for name, path in videos.items()}
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("world", "sequence", "reference", "out"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--weight", type=float, default=0.65)
    args = parser.parse_args()
    print(
        json.dumps(run(args.world, args.sequence, args.reference, args.out, args.weight), indent=2)
    )
