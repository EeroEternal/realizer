"""Transfer visible boat pixels from the guide or chroma from a second generated take."""

import argparse
import json
from pathlib import Path
from tempfile import TemporaryDirectory

import cv2
import numpy as np

from realizer.film_capture import encode, read_segment
from realizer.film_capture_camera import FPS, FRAMES, HEIGHT, WIDTH


def boat_mask(folder):
    row = json.loads((folder / "manifest.json").read_text())[0]
    boats = set(row["edit"]["boats"])
    anchors = [row["object_anchor"], *row.get("additional_anchors", [])]
    mask = np.zeros((FRAMES, HEIGHT, WIDTH), bool)
    if not boats or not boats.issubset({a["name"] for a in anchors}):
        raise ValueError("all boats need visible anchor masks")
    for anchor in anchors:
        if anchor["name"] in boats:
            with np.load(folder / anchor["masks"]) as data:
                visible = data["visible"]
            if visible.shape != mask.shape or not np.isin(visible, [0, 1]).all():
                raise ValueError("invalid boat masks")
            mask |= visible.astype(bool)
    return mask


def blend_chroma(before, donor, strength):
    """Blend Cr and Cb only, retaining the primary take's luma before gamut clipping."""
    base = cv2.cvtColor(before[:, None], cv2.COLOR_BGR2YCrCb)
    color = cv2.cvtColor(donor[:, None], cv2.COLOR_BGR2YCrCb)
    base[:, :, 1:] = cv2.addWeighted(base[:, :, 1:], 1 - strength, color[:, :, 1:], strength, 0)
    return cv2.cvtColor(base, cv2.COLOR_YCrCb2BGR)[:, 0]


def joined_frame(cap):
    ok, image = cap.read()
    if not ok or image.shape != (HEIGHT, WIDTH, 3):
        raise ValueError("invalid joined frame")
    return image


def finish(sequence, source, output, strength, chroma_source=None):
    if not 0 <= strength <= 1:
        raise ValueError("expected boat strength in [0,1]")
    if output.exists():
        raise FileExistsError(output)
    info = json.loads(sequence.read_text())
    if info["fps"] != FPS or info["frames"] != 1 + len(info["segments"]) * (FRAMES - 1):
        raise ValueError("invalid timing")
    output.parent.mkdir(exist_ok=True, parents=True)
    credit = info.get("credit", "") + f" FastH3 and guide boat composite, strength {strength}."
    if chroma_source is not None:
        credit = info.get("credit", "") + f" FastH3 boat chroma transfer, strength {strength}."
    cap = cv2.VideoCapture(str(source))
    donor = cv2.VideoCapture(str(chroma_source)) if chroma_source is not None else None
    changed = visible = 0
    try:
        for clip in (cap, donor):
            if clip is not None and (
                not clip.isOpened() or not np.isclose(clip.get(cv2.CAP_PROP_FPS), FPS)
            ):
                raise ValueError("invalid joined clip")
        with TemporaryDirectory(dir=output.parent) as tmp:
            video = Path(tmp) / "boats.mp4"
            with encode(video, credit) as stream:
                for n, part in enumerate(info["segments"]):
                    folder = sequence.parent / f"segment-{n + 1:03}"
                    if (
                        part["start"] != n * (FRAMES - 1)
                        or part["end"] != (n + 1) * (FRAMES - 1)
                        or part["manifest"] != folder.name + "/manifest.json"
                    ):
                        raise ValueError("unexpected segment order")
                    masks = boat_mask(folder)
                    guides = (
                        read_segment(folder / "guide.mp4") if donor is None else [None] * FRAMES
                    )
                    for i, guide in enumerate(guides):
                        if n and not i:
                            continue
                        image = joined_frame(cap)
                        if donor is not None:
                            guide = joined_frame(donor)
                        selected = masks[i]
                        visible += int(selected.sum())
                        if selected.any() and strength:
                            before = image[selected]
                            if donor is None:
                                after = cv2.addWeighted(
                                    before, 1 - strength, guide[selected], strength, 0
                                )
                            else:
                                after = blend_chroma(before, guide[selected], strength)
                            changed += int((before != after).any(axis=1).sum())
                            image[selected] = after
                        stream.write(cv2.cvtColor(image, cv2.COLOR_BGR2RGB).tobytes())
                if cap.grab() or (donor is not None and donor.grab()):
                    raise ValueError("too many joined frames")
            output.hardlink_to(video)
    finally:
        cap.release()
        if donor is not None:
            donor.release()
    return {"visible": visible, "changed": changed, "strength": strength}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    for name in ("sequence", "source", "output"):
        parser.add_argument(name, type=Path)
    parser.add_argument("--chroma-source", type=Path, help="matched joined take for chroma only")
    parser.add_argument("--strength", type=float, default=0.85)
    print(json.dumps(finish(**vars(parser.parse_args()))))
