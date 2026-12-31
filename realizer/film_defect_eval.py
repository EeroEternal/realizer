"""Score one localized silent review against human annotations, entirely offline."""

import argparse
import json
from pathlib import Path
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field

from .film_gemini import Annotation, LocalizedVerdict, manual_indices


class GroundTruth(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)
    video_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    findings: list[Annotation]


class Review(LocalizedVerdict):
    video: str
    video_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    model: str
    duration_s: float = Field(gt=0, le=30, allow_inf_nan=False)
    status: Literal["review", "no_findings"]
    manual_review: list[int]


def _intersection(a, b, c, d):
    return max(0.0, min(b, d) - max(a, c))


def _overlap(a, b):
    dt = _intersection(a.start_s, a.end_s, b.start_s, b.end_s)
    time = dt / (a.end_s - a.start_s + (b.end_s - b.start_s) - dt)
    x, y = a.box, b.box
    area = _intersection(x.left, x.right, y.left, y.right) * _intersection(
        x.top, x.bottom, y.top, y.bottom
    )
    union = (
        (x.right - x.left) * (x.bottom - x.top)
        + (y.right - y.left) * (y.bottom - y.top)
        - area
    )
    return time, area / union if union else 0.0


def _match(predictions, annotations, threshold):
    # At most ten predictions. Keep the best assignment per used prediction set.
    states = {0: (0.0, ())}
    for j, truth in enumerate(annotations):
        updated = states.copy()
        for i, pred in enumerate(predictions):
            if pred.category != truth.category:
                continue
            t, box = _overlap(pred, truth)
            if min(t, box) < threshold:
                continue
            for mask, (score, pairs) in states.items():
                key = mask | (1 << i)
                if key == mask:
                    continue
                new_score = score + t * box
                if key not in updated or new_score > updated[key][0]:
                    updated[key] = new_score, pairs + ((i, j, t, box),)
        states = updated
    return max(states.values(), key=lambda item: (len(item[1]), item[0]))[1]


def evaluate(rows, annotations, *, threshold=0.5):
    if not isinstance(rows, list) or len(rows) != 1:
        raise ValueError("expected one review in a JSON array")
    if not 0 < threshold <= 1:
        raise ValueError("expected 0 < threshold <= 1")
    review = Review.model_validate(rows[0])
    truth = GroundTruth.model_validate(annotations)
    if review.video_sha256 != truth.video_sha256:
        raise ValueError("video SHA-256 mismatch")
    predictions, targets = review.findings, truth.findings
    if (review.status == "review") != bool(predictions):
        raise ValueError("inconsistent findings status")
    if review.manual_review != manual_indices(predictions):
        raise ValueError("inconsistent manual review queue")
    if any(f.end_s > review.duration_s for f in predictions + targets):
        raise ValueError("time window outside shot")
    pairs = _match(predictions, targets, threshold)
    return {
        "video_sha256": truth.video_sha256,
        "model": review.model,
        "duration_s": review.duration_s,
        "iou_threshold": threshold,
        "manual_review": review.manual_review,
        "matches": [
            {"prediction": i, "annotation": j, "time_iou": t, "box_iou": box}
            for i, j, t, box in pairs
        ],
        "false_positives": sorted(set(range(len(predictions))) - {p[0] for p in pairs}),
        "false_negatives": sorted(set(range(len(targets))) - {p[1] for p in pairs}),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("review", type=Path)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("--threshold", type=float, default=0.5)
    args = parser.parse_args()
    try:
        report = evaluate(
            json.loads(args.review.read_text(encoding="utf-8")),
            json.loads(args.annotations.read_text(encoding="utf-8")),
            threshold=args.threshold,
        )
    except (OSError, ValueError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
