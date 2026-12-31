"""Score a local, single-defect review against a tracked human mask."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .film_lsp_eval import _local_file, _sha256, validate_labels


class BoxSpan(BaseModel):
    """One pixel box held for a half-open interval of source frames."""

    model_config = ConfigDict(extra="forbid", strict=True)
    start: int = Field(ge=0)
    stop: int
    left: int = Field(ge=0)
    top: int = Field(ge=0)
    right: int
    bottom: int

    @model_validator(mode="after")
    def check_extent(self):
        if self.start >= self.stop or self.left >= self.right or self.top >= self.bottom:
            raise ValueError("empty or reversed interval or box")
        return self


class DefectReview(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, str_strip_whitespace=True)
    video_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reviewer: str = Field(min_length=1, max_length=200)
    defect: str = Field(min_length=1, max_length=200)
    evidence: str = Field(min_length=1, max_length=1600)
    confidence: float = Field(ge=0, le=1)
    uncertain: bool
    spans: list[BoxSpan]

    @model_validator(mode="after")
    def check_order(self):
        if any(a.stop > b.start for a, b in zip(self.spans, self.spans[1:])):
            raise ValueError("expected ordered, non-overlapping spans")
        return self


def score(review: DefectReview, labels, *, start, stop, min_confidence=0.8):
    """Compare visible frames and pixels, retaining predictions outside the human window."""
    validate_labels(labels, start=start, stop=stop)
    if not 0 <= min_confidence <= 1:
        raise ValueError("min_confidence must be in [0, 1]")
    frames, height, width = labels.shape
    for box in review.spans:
        if box.stop > frames or box.right > width or box.bottom > height:
            raise ValueError("review span outside clip bounds")

    predicted_frames = sum(box.stop - box.start for box in review.spans)
    predicted_pixels = sum(
        (box.stop - box.start) * (box.right - box.left) * (box.bottom - box.top)
        for box in review.spans
    )
    visible = shared = hits = 0
    target_pixels = intersection = shared_union = 0
    spans = iter(review.spans)
    box = next(spans, None)
    for index in range(start, stop):
        target = labels[index] == 1
        area = int(np.count_nonzero(target))
        if not area:
            continue
        visible += 1
        target_pixels += area
        while box and box.stop <= index:
            box = next(spans, None)
        if box and box.start <= index:
            shared += 1
            overlap = int(np.count_nonzero(target[box.top:box.bottom, box.left:box.right]))
            hits += int(overlap > 0)
            intersection += overlap
            shared_union += area + (box.right - box.left) * (box.bottom - box.top) - overlap

    union = visible + predicted_frames - shared
    return {
        "review": review.model_dump(),
        "shape": list(labels.shape),
        "window": [start, stop],
        "min_confidence": min_confidence,
        "manual_review": review.uncertain or review.confidence < min_confidence,
        "temporal_iou": shared / union if union else None,
        "region_iou": intersection / shared_union if shared_union else None,
        "visible_frames": visible,
        "predicted_frames": predicted_frames,
        "shared_frames": shared,
        "hit_frames": hits,
        "false_positive_frames": predicted_frames - hits,
        "missed_frames": visible - hits,
        "false_positive_pixels": predicted_pixels - intersection,
        "missed_pixels": target_pixels - intersection,
    }


def _check_video(path, shape):
    frames, height, width = shape
    cap = cv2.VideoCapture(str(path))
    try:
        for index in range(frames):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (height, width):
                raise ValueError(f"video does not match labels at frame {index}")
        if cap.read()[0]:
            raise ValueError("decoded extra frames beyond labels")
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not np.isfinite(fps) or fps <= 0:
            raise ValueError("invalid video frame rate")
        return fps
    finally:
        cap.release()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("video", type=Path)
    parser.add_argument("labels", type=Path)
    parser.add_argument("review", type=Path)
    parser.add_argument("--start", type=int, required=True)
    parser.add_argument("--stop", type=int, required=True)
    parser.add_argument("--min-confidence", type=float, default=0.8)
    args = parser.parse_args()
    try:
        review = DefectReview.model_validate_json(args.review.read_bytes())
        video = _local_file(args.video, "video")
        if review.video_sha256 != _sha256(video):
            raise ValueError("review video hash mismatch")
        report = score(
            review, np.load(args.labels, allow_pickle=False, mmap_mode="r"),
            start=args.start, stop=args.stop, min_confidence=args.min_confidence,
        )
        report["fps"] = _check_video(video, report["shape"])
        report["labels_sha256"] = _sha256(args.labels)
        report["review_sha256"] = _sha256(args.review)
    except (ValueError, OSError, EOFError, cv2.error) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
