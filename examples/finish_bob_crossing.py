"""Align and select silent 24 fps takes for the yellow case / cyan cart example."""

import argparse
import json
import subprocess
import tempfile
from pathlib import Path

import cv2
import numpy as np

from examples.bob_crossing_crop import crop_options, reframe
from examples.eval_bob_crossing import rank_takes, scores
from realizer.media import ffmpeg_path


def frame_map(length, target, observed, *, local=False):
    """One-based events, zero-based output indices. Keep normal speed around the pass."""
    if target is None or observed is None:
        return None
    guard = 3 if local else 8
    left, right = target - 1 - guard, target - 1 + guard
    shift = observed - target
    # Smoothstep has peak slope 1.5. Keep the continuous playback rate in [0.5, 1.5].
    margin = min(left, length - 1 - right)
    if margin <= 0 or 3 * abs(shift) > margin:
        return None
    t = np.arange(length)
    if local:
        width = max(6, 3 * abs(shift))
        distance = np.maximum(0, np.maximum(left - t, t - right))
        ramp = np.maximum(0, 1 - distance / width)
    else:
        ramp = np.minimum(
            1.0, np.minimum(t / left, (length - 1 - t) / (length - 1 - right))
        )
    return np.rint(t + shift * ramp**2 * (3 - 2 * ramp)).astype(int)


def silent_edit(source, out, indices, *, crop=None):
    """Use only original video frames. Never interpolate through the occlusion."""
    cap = cv2.VideoCapture(str(source))
    try:
        if abs(cap.get(cv2.CAP_PROP_FPS) - 24) > 0.01:
            raise ValueError("expected a 24 fps take")
        if crop is None and np.array_equal(indices, np.arange(len(indices))):
            subprocess.run(
                [
                    ffmpeg_path(),
                    "-nostdin",
                    "-v",
                    "error",
                    "-n",
                    "-i",
                    str(source),
                    "-map",
                    "0:v:0",
                    "-c:v",
                    "copy",
                    "-an",
                    "-movflags",
                    "+faststart",
                    str(out),
                ],
                check=True,
            )
            return
        w, h = (
            int(cap.get(key))
            for key in (cv2.CAP_PROP_FRAME_WIDTH, cv2.CAP_PROP_FRAME_HEIGHT)
        )
        cmd = [
            ffmpeg_path(),
            "-nostdin",
            "-v",
            "error",
            "-n",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            "24",
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-crf",
            "12",
            "-pix_fmt",
            "yuv420p",
            "-movflags",
            "+faststart",
            str(out),
        ]
        with subprocess.Popen(cmd, stdin=subprocess.PIPE) as process:
            current = -1
            for i, index in enumerate(indices):
                while current < index:
                    ok, frame = cap.read()
                    if not ok:
                        raise ValueError("incomplete input video")
                    current += 1
                image = reframe(frame, i, len(indices), crop) if crop else frame
                process.stdin.write(image.tobytes())
            process.stdin.close()
            if process.wait():
                raise RuntimeError("ffmpeg failed to encode the silent edit")
    finally:
        cap.release()


def select(results, originals):
    """Keep uncertain events, persistent artifacts and missed silhouettes out of auto-selection."""
    ranking = rank_takes(results)
    for row in ranking:
        key = row["video"]
        error = results[key]["timing"]["error_frames"]
        row["regressions"] = [
            f"{obj}.{metric}"
            for obj in ("case", "cart")
            for metric in ("iou", "crossing_iou")
            if results[key][obj][metric] + 0.02 < originals[key][obj][metric]
        ]
        row["eligible"] = (
            not row["review_cart"]
            and not row["review_duplicates"]
            and error is not None
            and abs(error) <= 1
            and row["floor"] >= 0.10
            and not row["regressions"]
        )
    return ranking, next((r["video"] for r in ranking if r["eligible"]), None)


def choose_crop(variants, original):
    """Compare decoded alternatives, always retaining the unmodified edit as fallback."""
    rows, _ = select(variants, dict.fromkeys(variants, original))
    baseline = next(iter(variants))
    eligible = [row for row in rows if row["eligible"]]
    if not eligible:
        return baseline
    return min(
        eligible,
        key=lambda row: (
            len(variants[row["video"]]["cart"]["spill_frames"]),
            -row["floor"],
            -row["mean"],
            row["video"] != baseline,
        ),
    )["video"]


def finish(folder, videos, out, *, local=False, crop=False):
    out.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=out.parent) as temp:
        return _render(folder, videos, out, Path(temp), local, crop)


def _render(folder, videos, out, temp, local, crop):
    if not videos or len({v.stem for v in videos}) != len(videos):
        raise ValueError("expected distinct take names")
    before = scores(folder, videos, check_duplicates=True)
    length = json.loads((folder / "geometry.json").read_text())["frames"]
    out.mkdir(parents=True, exist_ok=False)
    edits = {}
    skipped = []
    candidates = {}
    for source in videos:
        timing = before[str(source)]["timing"]
        indices = frame_map(
            length, timing["target_frame"], timing["observed_frame"], local=local
        )
        if indices is None:
            skipped.append(str(source))
            continue
        video = out / (source.stem + ".mp4")
        variants = {}
        for n, adjustment in enumerate(
            crop_options(folder, source, indices) if crop else [None]
        ):
            candidate = temp / f"{len(edits)}-{n}.mp4"
            silent_edit(source, candidate, indices, crop=adjustment)
            variants[str(candidate)] = adjustment
        candidates[str(video)] = variants
        edits[str(video)] = {
            "source": str(source),
            "source_frames_zero_based": indices.tolist(),
            "repeats": int(np.count_nonzero(np.diff(indices) == 0)),
        }
    paths = [Path(k) for variants in candidates.values() for k in variants]
    decoded = scores(folder, paths, check_duplicates=True) if paths else {}
    after = {}
    for video, variants in candidates.items():
        results = {k: decoded[k] for k in variants}
        chosen = choose_crop(results, before[edits[video]["source"]])
        Path(chosen).replace(video)
        after[video] = decoded[chosen]
        if crop:
            edits[video]["crop"] = variants[chosen]
            edits[video]["options"] = [
                {"crop": v, "scores": decoded[k]} for k, v in variants.items()
            ]
    ranking, winner = select(after, {k: before[v["source"]] for k, v in edits.items()})
    report = {
        "local": local,
        "before": before,
        "after": after,
        "edits": edits,
        "skipped": skipped,
        "ranking": ranking,
        "winner": winner,
    }
    (out / "report.json").write_text(json.dumps(report, indent=2))
    return winner


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument(
        "--local",
        action="store_true",
        help="confine speed changes to the crossing neighborhood",
    )
    cli.add_argument(
        "--crop",
        action="store_true",
        help="apply a shared zoom up to 1.15x during the crossing",
    )
    cli.add_argument("folder", type=Path)
    cli.add_argument(
        "out", type=Path, help="new folder for silent edits and report.json"
    )
    cli.add_argument("videos", nargs="+", type=Path)
    args = cli.parse_args()
    print(
        finish(args.folder, args.videos, args.out, local=args.local, crop=args.crop)
        or "Review required"
    )
