"""Compare full-clip human defect annotations across fixed FastH3 branches."""

import hashlib
import json

import numpy as np

from .film_lsp_baseline import Shot
from .film_lsp_eval import _sha256
from .film_lsp_review import DefectReview, score


def _measure(folder, mode, digest, shape, shot, min_confidence):
    raw = (folder / f"{mode}.review.json").read_bytes()
    review = DefectReview.model_validate_json(raw)
    if review.video_sha256 != digest or _sha256(folder / f"{mode}.mkv") != digest:
        raise ValueError("review or video differs from comparison")

    path = folder / f"{mode}.defect.npy"
    labels = np.load(path, allow_pickle=False, mmap_mode="r")
    if not isinstance(labels, np.ndarray) or labels.shape != shape:
        raise ValueError("expected defect mask matching comparison dimensions")
    if labels.dtype != np.uint8 or labels.max() > 1:
        raise ValueError("expected binary uint8 defect mask")

    # A new defect outside the edit window is still a true positive for localization.
    result = score(review, labels, start=0, stop=shape[0], min_confidence=min_confidence)
    areas = np.count_nonzero(labels, axis=(1, 2))
    inside = areas[shot.start:shot.stop]
    visible = int(np.count_nonzero(inside))
    pixels = int(inside.sum())
    return {
        **result,
        "review_sha256": hashlib.sha256(raw).hexdigest(),
        "labels_sha256": _sha256(path),
        "human": {
            "inside_frames": visible, "inside_pixels": pixels,
            "outside_frames": result["visible_frames"] - visible,
            "outside_pixels": int(areas.sum()) - pixels,
        },
    }


def summarize_defects(comparison, root, min_confidence=0.8):
    data = comparison.read_bytes()
    report = json.loads(data)
    shot = Shot.model_validate(report["shot"])
    seeds = {}
    defect = None
    counts = {mode: dict(reduced=0, unchanged=0, increased=0) for mode in ("local", "retake")}
    for seed in map(str, shot.seeds):
        runs = report["results"][seed]
        clip = runs["local"]
        shape = (clip["frames"], clip["height"], clip["width"])
        if shot.stop > shape[0]:
            raise ValueError(f"{seed}: edit window outside clip")
        reviews = {}
        for mode in ("reference", "local", "retake"):
            digest = (report["sha256"][f"{seed}/reference.mkv"] if mode == "reference"
                      else runs[mode]["candidate_sha256"])
            try:
                entry = _measure(root / seed, mode, digest, shape, shot, min_confidence)
            except (ValueError, OSError, EOFError) as exc:
                raise ValueError(f"{seed}/{mode}: {exc}") from exc
            defect = defect or entry["review"]["defect"]
            if entry["review"]["defect"] != defect:
                raise ValueError(f"{seed}/{mode}: expected the same defect across all reviews")
            reviews[mode] = entry

        reference = reviews["reference"]["human"]
        deltas = {}
        for mode, tally in counts.items():
            values = reviews[mode]["human"]
            delta = {key: values[key] - value for key, value in reference.items()}
            deltas[mode] = delta
            change = delta["inside_pixels"]
            tally["reduced" if change < 0 else "increased" if change > 0 else "unchanged"] += 1
        seeds[seed] = {
            "reviews": reviews, "delta_from_reference": deltas,
            "manual_review": [mode for mode, item in reviews.items() if item["manual_review"]],
            "drift": {mode: runs[mode]["drift"] for mode in counts},
        }
    return {
        "comparison_sha256": hashlib.sha256(data).hexdigest(),
        "registration_sha256": report["registration_sha256"],
        "shot": shot.model_dump(), "defect": defect,
        "inside_pixel_change_counts": counts, "seeds": seeds,
    }
