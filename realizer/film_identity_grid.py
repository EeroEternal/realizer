"""Prepare fixed alignment grids from clean 320x192 training clips, outside autograd."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from .film_identity import detector, extract, images, sface_detection, sface_encoder


def prepare(row, reader, encoder, *, boxes=None):
    import mediapipe as mp

    cap = cv2.VideoCapture(row["video"])
    grids = []
    indices = []
    xy = np.stack(np.meshgrid(np.arange(320), np.arange(192)), axis=-1).astype(
        np.float32
    )
    xy = (xy + 0.5) / [160, 96] - 1
    coords = np.dstack([xy, np.ones((192, 320))]).astype(np.float32)
    try:
        cap.set(cv2.CAP_PROP_POS_FRAMES, row.get("offset", 0))
        for i in range(22):
            ok, img = cap.read()
            if not ok:
                raise ValueError("expected 22 video frames")
            h, w = img.shape[:2]
            scale = max(320 / w, 192 / h)
            frame = cv2.resize(
                img, (round(w * scale), round(h * scale)), interpolation=cv2.INTER_AREA
            )
            y, x = (frame.shape[0] - 192) // 2, (frame.shape[1] - 320) // 2
            frame = cv2.cvtColor(frame[y : y + 192, x : x + 320], cv2.COLOR_BGR2RGB)
            faces = reader.detect(
                mp.Image(image_format=mp.ImageFormat.SRGB, data=frame)
            ).face_landmarks
            if len(faces) != 1:
                continue
            face = np.float32([(p.x * 320, p.y * 192) for p in faces[0]])
            if face[263, 0] - face[33, 0] < 16:
                continue
            grid = encoder.alignCrop(coords, sface_detection(face))
            grid[grid[:, :, 2] < 0.99, :2] = -2
            if boxes is not None:
                points = face / [320, 192]
                boxes.append(np.r_[points.min(0), points.max(0)])
            grids.append(grid[:, :, :2])
            indices.append(i)
    finally:
        cap.release()
    if not indices:
        raise ValueError(f"no aligned faces in {row['video']}")
    return np.array(grids), np.array(indices)


def main():
    from safetensors.numpy import save_file

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("manifest", type=Path)
    p.add_argument("reference", type=Path)
    p.add_argument("output", type=Path)
    a = p.parse_args()
    if a.output.exists():
        p.error("choose a new grid path")
    encoder = sface_encoder()
    with detector() as reader:
        ref = extract(next(images([a.reference])), reader, encoder)
        if ref is None:
            raise ValueError("invalid reference")
        data = {"reference": ref[0]}
        rows = json.loads(a.manifest.read_text())
        for i, row in enumerate(rows):
            data[f"grid{i}"], data[f"indices{i}"] = prepare(row, reader, encoder)
            print(i, len(data[f"indices{i}"]))
    clips = [(r["video"], r.get("offset", 0)) for r in rows]
    save_file(data, str(a.output), metadata={"clips": json.dumps(clips)})


if __name__ == "__main__":
    main()
