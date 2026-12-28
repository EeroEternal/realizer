"""Prepare one CREMA-D actor from local silent 24 fps MKVs for FastH3."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .film_identity import detector, extract, sface_encoder
from .film_identity_grid import prepare

EMOTIONS = {
    "ANG": "angry",
    "DIS": "disgusted",
    "FEA": "fearful",
    "HAP": "happy",
    "NEU": "neutral",
    "SAD": "sad",
}


def split(sentence):
    if sentence in {"IWW", "ITS"}:
        return "validation"
    if sentence in {"WSI", "TIE"}:
        return "test"
    return "train"


def read(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened() or abs(cap.get(cv2.CAP_PROP_FPS) - 24) > 0.01:
            raise ValueError(f"expected 24 fps video: {path}")
        frames = []
        while True:
            ok, image = cap.read()
            if not ok:
                break
            frames.append(image)
        if len(frames) < 22:
            raise ValueError(f"short clip: {path}")
        return frames
    finally:
        cap.release()


def build(actor, root):
    from safetensors.numpy import save_file

    paths = sorted(root.glob(f"{actor}_*.mkv"))
    ref = root / f"{actor}_DFA_NEU_XX.mkv"
    if ref not in paths:
        raise ValueError("missing neutral reference video")
    frames = read(ref)
    rows = []
    skipped = []
    encoder = sface_encoder()
    with detector() as reader:
        candidates = []
        for i, frame in enumerate(frames[::4]):
            info = extract(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB), reader, encoder)
            if info is not None:
                candidates.append((info[1] == "front", info[2], i * 4, info[0]))
        if not candidates:
            raise ValueError("no usable reference")
        _, _, ref_index, vector = max(candidates, key=lambda t: t[:3])
        if not cv2.imwrite(str(root / "reference.png"), frames[ref_index]):
            raise OSError("cannot save reference")
        grids = {"reference": vector}
        for path in paths:
            if path == ref:
                continue
            _, sentence, emotion, intensity = path.stem.split("_")
            frames = read(path)
            offset = (len(frames) - 22) // 2
            boxes = []
            try:
                grid, idx = prepare(
                    {"video": str(path), "offset": offset}, reader, encoder, boxes=boxes
                )
            except ValueError as exc:
                skipped.append([path.name, str(exc)])
                continue
            if len(idx) < 18:
                skipped.append([path.name, f"only {len(idx)} faces"])
                continue
            points = np.array(boxes)
            box = (
                np.r_[points[:, :2].min(0) - 0.025, points[:, 2:].max(0) + 0.025]
                .clip(0, 1)
                .round(5)
                .tolist()
            )
            i = len(rows)
            grids[f"grid{i}"] = grid
            grids[f"indices{i}"] = idx
            rows.append(
                {
                    "video": path.name,
                    "offset": offset,
                    "split": split(sentence),
                    "cache": "cache/" + path.stem + ".safetensors",
                    "condition": {"box": box},
                    "prompt": f"A single adult speaking English with a {EMOTIONS[emotion]} expression. Fixed camera.",
                    "sentence": sentence,
                    "emotion": emotion,
                    "intensity": intensity,
                    "aligned": len(idx),
                }
            )
    if {r["split"] for r in rows} != {"train", "validation", "test"}:
        raise ValueError("missing split")
    (root / "cache").mkdir(exist_ok=True)
    clips = [(r["video"], r["offset"]) for r in rows]
    save_file(
        grids, str(root / "aligned.safetensors"), metadata={"clips": json.dumps(clips)}
    )
    (root / "clips.json").write_text(json.dumps(rows, indent=2))
    (root / "quality.json").write_text(
        json.dumps(
            {
                "reference_video": ref.name,
                "reference_frame": ref_index,
                "skipped": skipped,
            },
            indent=2,
        )
    )
    print(actor, len(rows), sum(r["aligned"] for r in rows), len(skipped), flush=True)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("actor", nargs="+")
    args = p.parse_args()
    for actor in args.actor:
        build(actor, args.root / actor)
