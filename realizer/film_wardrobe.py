"""Compare costume colour in director-marked regions, independent of vision APIs."""

from pathlib import Path

import numpy as np
from PIL import Image

from .film_project import Wardrobe


def palette(crop: Image.Image) -> np.ndarray:
    # Soft circular hue bins prevent a discontinuity at red. Keep neutrals separate.
    hue, sat, val = np.asarray(crop.convert("HSV"), dtype=float).reshape(-1, 3).T
    hue *= 12 / 255
    chroma = np.clip((sat - 30) / 70, 0, 1) * np.clip((val - 8) / 25, 0, 1)
    base = hue.astype(int)
    frac = hue - base
    colors = np.bincount(base % 12, weights=chroma * (1 - frac), minlength=12)
    colors += np.bincount((base + 1) % 12, weights=chroma * frac, minlength=12)
    neutrals = np.bincount((val / 86).astype(int), weights=1 - chroma, minlength=3)
    return np.concatenate([colors, neutrals]) / len(hue)


def representative(colors: np.ndarray) -> int:
    # Use the sample closest to all others so one occlusion cannot set the baseline.
    distances = np.abs(colors[:, None] - colors[None, :]).sum(axis=(1, 2))
    return int(distances.argmin())


def inspect_wardrobe(
    frames: list[Image.Image], spec: Wardrobe, strip: Path, reference: Path | None
) -> dict:
    if not frames:
        raise ValueError("wardrobe inspection requires sampled frames")
    crops = []
    for i, frame in enumerate(frames):
        t = (i + 0.5) / len(frames)
        box = [(1 - t) * a + t * b for a, b in zip(spec.box, spec.end_box or spec.box)]
        w, h = frame.size
        x, y, r, b = box
        crop = frame.crop((int(x * w), int(y * h), int(np.ceil(r * w)), int(np.ceil(b * h))))
        crops.append(crop.resize((96, 96), Image.Resampling.BILINEAR))
    evidence = Image.new("RGB", (96 * len(crops), 96))
    for i, crop in enumerate(crops):
        evidence.paste(crop, (96 * i, 0))
    evidence.save(strip)
    colors = np.stack([palette(c) for c in crops])
    baseline = colors
    if reference:
        with Image.open(reference) as image:
            baseline = np.stack(
                [palette(image.crop((x, 0, x + 96, 96))) for x in range(0, image.width, 96)]
            )
    ref_index = representative(baseline)
    scores = [round(float(np.minimum(c, baseline[ref_index]).sum()) * 100, 2) for c in colors]
    # Tolerate a single transient obstruction. Number samples left to right starting at 1.
    order = sorted(range(len(scores)), key=scores.__getitem__)
    ignored = order.pop(0) + 1 if len(order) > 1 else None
    score = scores[order[0]]
    return {
        "strip": str(strip),
        "reference": str(reference) if reference else "current_strip",
        "reference_sample": ref_index + 1,
        "samples": scores,
        "ignored_sample": ignored,
        "min_match": spec.min_match,
        "score": score,
        "passed": spec.min_match is None or score >= spec.min_match,
    }
