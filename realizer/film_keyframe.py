"""Select a full-frame, resting dialogue reference from matched FastH3 takes."""

import argparse
import json
from collections import deque
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from pathlib import Path

import cv2
import numpy as np

from .film_identity import (
    detector,
    extract,
    extract_landmarks,
    images,
    sface_encoder,
    solo_landmarks,
)


@dataclass(frozen=True)
class Candidate:
    video: str
    frame: int
    actor: float
    reference: float
    sharpness: float
    motion: float


def choose(rows):
    """Rank once across takes. Equal measurements get the same rank."""
    if not rows:
        raise ValueError("no eligible dialogue frames")
    scores = np.zeros(len(rows))
    for field, weight in (
        ("actor", 0.4),
        ("reference", 0.3),
        ("sharpness", 0.15),
        ("motion", -0.15),
    ):
        values = np.array([getattr(row, field) for row in rows])
        if not np.isfinite(values).all():
            raise ValueError("invalid frame measurement")
        ordered = np.sort(values)
        scores += weight * np.searchsorted(ordered, values) / max(len(rows) - 1, 1)
    return rows[int(scores.argmax())]


def resting(face):
    def distance(a, b):
        return float(np.linalg.norm(face[a] - face[b]))

    # Reject blinks, speaking mouths and collapsed landmarks.
    for a, b, c, d in [(159, 145, 33, 133), (386, 374, 362, 263)]:
        if distance(c, d) <= 0 or distance(a, b) < 0.22 * distance(c, d):
            return False
    return distance(61, 291) > 0 and distance(13, 14) <= 0.08 * distance(61, 291)


@contextmanager
def opened(path):
    cap = cv2.VideoCapture(str(path))
    try:
        if not cap.isOpened():
            raise ValueError(f"cannot open {path}")
        yield cap
    finally:
        cap.release()


def candidates(path, reader, encoder, refs):
    # A five-frame window bounds memory independently of the duration.
    window = deque(maxlen=5)
    with opened(path) as cap:
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count <= 0:
            raise ValueError(f"unknown frame count for {path}")
        for i in range(count):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"cannot decode frame {i} of {path}")
            window.append(bgr)
            index = i - 2
            if not 6 <= index < count - 6:
                continue
            rgb = cv2.cvtColor(window[2], cv2.COLOR_BGR2RGB)
            face = solo_landmarks(rgb, reader)
            if face is None or not resting(face):
                continue
            item = extract_landmarks(rgb, face, encoder)
            if item is None:
                continue
            x, y = np.rint(face[1]).astype(int)
            radius = round(0.78 * float(np.linalg.norm(face[33] - face[263])))
            roi = np.s_[
                max(0, y - radius) : y + radius, max(0, x - radius) : x + radius
            ]
            if not bgr[roi].size:
                continue
            gray = np.stack(
                [cv2.cvtColor(frame[roi], cv2.COLOR_BGR2GRAY) for frame in window]
            )
            motion = float(np.abs(np.diff(gray.astype(np.float32), axis=0)).mean())
            yield Candidate(
                str(path),
                index,
                float(refs[0] @ item[0]),
                float(refs[1] @ item[0]),
                item[2],
                motion,
            )


def export(best, out):
    # Sequential decoding also works when the input has long GOPs.
    with opened(best.video) as cap:
        for _ in range(best.frame):
            if not cap.grab():
                raise ValueError("incomplete second decode")
        ok, frame = cap.read()
        if not ok:
            raise ValueError("missing selected frame")
        ok, png = cv2.imencode(".png", frame)
        if not ok:
            raise ValueError("PNG encoding failed")
        with out.open("xb") as f:
            f.write(png)


def main():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("videos", nargs="+", type=Path)
    cli.add_argument("--actor", type=Path, required=True)
    cli.add_argument("--reference", type=Path, required=True)
    cli.add_argument("--out", type=Path, required=True)
    args = cli.parse_args()
    if args.out.suffix.lower() != ".png" or args.out.exists():
        cli.error("--out must be a new PNG file")
    encoder = sface_encoder()
    with detector() as reader:
        refs = []
        for path in (args.actor, args.reference):
            item = extract(next(images([path])), reader, encoder)
            if item is None:
                cli.error(f"need a single clear face in {path}")
            refs.append(item[0])
        rows = [
            row
            for path in args.videos
            for row in candidates(path, reader, encoder, refs)
        ]
    best = choose(rows)
    export(best, args.out)
    print(
        json.dumps(
            {"eligible": len(rows), "selected": asdict(best)}, ensure_ascii=False
        )
    )


if __name__ == "__main__":
    main()
