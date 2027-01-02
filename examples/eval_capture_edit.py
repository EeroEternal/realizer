"""Score matched FL2VA takes against an edited guide, excluding the supplied endpoints."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np

from realizer.film_camera_eval import projection_samples
from realizer.film_capture_camera import FRAMES, HEIGHT, WIDTH


def orange_scores(frame, target):
    """Orange landmark proxy. Compare the most overlapping component, not background colors."""
    if not target.any():
        return None
    hsv = cv2.cvtColor(frame, cv2.COLOR_BGR2HSV)
    orange = cv2.inRange(hsv, (3, 100, 90), (23, 255, 255))
    count, labels, stats, _ = cv2.connectedComponentsWithStats(orange, connectivity=8)
    overlap = np.bincount(labels[target], minlength=count)[1:]
    union = target.sum() + stats[1:, cv2.CC_STAT_AREA] - overlap
    if not overlap.any():
        return 0.0, 0.0, None
    scores = overlap / union
    best = int(np.argmax(scores))
    x, y, w, h = stats[best + 1, :4]
    a, b, width, height = cv2.boundingRect(target.astype(np.uint8))
    intersection = max(0, min(x + w, a + width) - max(x, a)) * max(
        0, min(y + h, b + height) - max(y, b)
    )
    box_iou = intersection / (w * h + width * height - intersection)
    distance = np.hypot(x + w / 2 - a - width / 2, y + h / 2 - b - height / 2)
    return float(scores[best]), float(box_iou), float(distance)


def shared_errors(tracks):
    """Only evaluate points recovered by every variant, with equal weight per sample."""
    medians = []
    for samples in zip(*tracks, strict=True):
        errors = np.stack(samples)
        valid = np.isfinite(errors).all(axis=0)
        if valid.sum() >= max(12, errors.shape[1] * 0.1):
            medians.append(np.median(errors[:, valid], axis=1))
    if not medians:
        return 0, [None] * len(tracks)
    return len(medians), np.mean(medians, axis=0).tolist()


def frames(path, indices):
    cap = cv2.VideoCapture(str(path))
    try:
        for i in range(FRAMES):
            ok, frame = cap.read()
            if not ok or frame.shape[:2] != (HEIGHT, WIDTH):
                raise ValueError(f"invalid frame {i} of {path}")
            if i in indices:
                yield frame
        if cap.grab():
            raise ValueError(f"too many frames in {path}")
    finally:
        cap.release()


def evaluate(folder, videos, orange_object=None):
    row = json.loads((folder / "manifest.json").read_text())[0]
    if len(videos) < 2 or len(set(videos)) != len(videos):
        raise ValueError("expected distinct videos for paired evaluation")
    indices = row["sample_indices"][1:-1]
    background, targets = [], []
    if orange_object:
        ids = {name: int(k) for k, name in row["object_ids"].items()}
        object_id = ids[orange_object]
        with np.load(folder / "provenance.npz") as provenance:
            owners = provenance["object_id"]
    for i in indices:
        with np.load(folder / f"sample-{i:03}.npz") as sample:
            background.append(sample.get("background"))
            if orange_object:
                pixels = sample["point_id"]
                targets.append((pixels >= 0) & (owners[pixels] == object_id))
    guide = list(frames(folder / row["video"], indices))
    report, tracks = {}, []
    for video in videos:
        samples = list(projection_samples(video, row["trajectory_tracks"], temporal=False))
        if [r["frame"] for r, _ in samples[:-1]] != indices:
            raise ValueError("inconsistent guide sampling times")
        tracks.append([errors for _, errors in samples[:-1]])
        diff, ious, boxes, centers = [], [], [], []
        for j, img in enumerate(frames(video, indices)):
            mask = background[j]
            if mask is not None and mask.any():
                diff.append(float(cv2.absdiff(img, guide[j])[mask].mean()))
            if orange_object:
                score = orange_scores(img, targets[j])
                if score is not None:
                    ious.append(score[0])
                    boxes.append(score[1])
                    if score[2] is not None:
                        centers.append(score[2])
        valid = [r for r, _ in samples[:-1] if r["visible"]]
        result = {
            "tracked_fraction": float(np.mean([r["matched"] / r["visible"] for r in valid]))
            if valid
            else None,
            "background_rgb_mae_vs_guide": float(np.mean(diff)) if diff else None,
        }
        if orange_object:
            result.update(
                orange_samples=len(ious),
                box_iou=float(np.mean(boxes)) if boxes else None,
                center_samples=len(centers),
                center_median_px=float(np.median(centers)) if centers else None,
                orange_iou=float(np.mean(ious)) if ious else None,
                orange_iou_at_least_half=sum(i >= 0.5 for i in ious),
            )
        report[str(video)] = result
    support, means = shared_errors(tracks)
    for result, mean in zip(report.values(), means, strict=True):
        result.update(shared_samples=support, shared_error_px=mean)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("guide", type=Path)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument(
        "--orange-object", help="optional named orange building in the edited scene"
    )
    args = parser.parse_args()
    print(json.dumps(evaluate(args.guide, args.videos, args.orange_object), indent=2))
