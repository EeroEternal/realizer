"""Offline single-prop continuity diagnostics over annotated FastH3 frames."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from pathlib import Path
from statistics import fmean
from typing import Literal

from pydantic import Field, model_validator

from .film_project import Spec
from .memory import FilmMemory, ObjectFeature, SceneMemory
from .memory.object_memory import Box, latest_visible, resolve_anchor


class Detection(Spec):
    bbox: Box
    view: str = Field(min_length=1)
    feature: ObjectFeature | None = None


class Case(Spec):
    scene_id: str = Field(min_length=1)
    object_id: str = Field(min_length=1)
    shot_index: int = Field(strict=True, ge=1)
    frame_index: int = Field(strict=True, ge=0)
    event: Literal["occlusion", "return"]
    expected_bbox: Box
    detections: list[Detection]


class Trial(Spec):
    model_version: str = Field(min_length=1)
    seed: int = Field(strict=True, ge=0)
    cases: list[Case] = Field(min_length=1)

    @model_validator(mode="after")
    def unique_frames(self):
        keys = {(c.scene_id, c.object_id, c.shot_index, c.frame_index) for c in self.cases}
        if len(keys) != len(self.cases):
            raise ValueError("duplicate object frame")
        return self


def _iou(a: Box, b: Box) -> float:
    def area(box):
        return (box[2] - box[0]) * (box[3] - box[1])

    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    overlap = width * height
    return overlap / (area(a) + area(b) - overlap)


def _appearance(source: ObjectFeature, candidate: ObjectFeature):
    if len(candidate.values) != len(source.values):
        return None, "dimension_mismatch"
    units = []
    for vector in (source.values, candidate.values):
        scale = max(map(abs, vector))
        if not scale:
            return None, "zero_vector"
        scaled = [v / scale for v in vector]
        norm = math.hypot(*scaled)
        units.append([v / norm for v in scaled])
    cosine = math.fsum(a * b for a, b in zip(*units))
    return max(-1.0, min(1.0, cosine)), "feature"


def _evaluate(scenes: SceneMemory, case: Case):
    target = case.shot_index, case.frame_index
    if any(case.shot_index in rec.approved_shots for scene, rec in scenes.records.items()
           if scene != case.scene_id):
        raise ValueError(f"{target}: target shot belongs to another scene")
    record = scenes.records.get(case.scene_id)
    history = record.objects if record else []
    source = latest_visible(history, case.object_id, target)
    if source is None:
        raise ValueError(f"{target}: no earlier visible object in this scene")
    if case.event == "occlusion":
        if source.shot_index != case.shot_index or not any(
            item.object_id == case.object_id and source.time < item.time < target
            and not item.visibility for item in history
        ):
            raise ValueError(f"{target}: expected same-shot occlusion after last sighting")
    elif not any(
        source.shot_index < shot < case.shot_index
        for scene, rec in scenes.records.items() if scene != case.scene_id
        for shot in rec.approved_shots
    ):
        raise ValueError(f"{target}: expected intervening shot in another scene")

    count = len(case.detections)
    row = {
        **case.model_dump(exclude={"detections"}),
        "source": source.time, "count": count, "iou": None, "cosine": None,
    }
    # Never select the best-looking duplicate or silently drop a missed prop.
    if count != 1:
        return {**row, "reason": "missing" if not count else "duplicate"}

    detection = case.detections[0]
    row["iou"] = _iou(case.expected_bbox, detection.bbox)
    anchor = resolve_anchor(
        source, view=detection.view,
        model_version=detection.feature.model_version if detection.feature else None,
    )
    if anchor is None:
        return {**row, "reason": "fallback_unavailable"}
    if anchor.image is not None:
        row["reference_image"] = str(anchor.image)
    if anchor.source.feature is None:
        return {**row, "reason": anchor.reason}
    assert detection.feature is not None
    row["cosine"], row["reason"] = _appearance(anchor.source.feature, detection.feature)
    return row


def _summary(rows):
    result = {
        "frames": len(rows),
        "missing": sum(row["count"] == 0 for row in rows),
        "duplicate": sum(row["count"] > 1 for row in rows),
    }
    for key in ("iou", "cosine"):
        values = [row[key] for row in rows if row[key] is not None]
        result[key] = {"scored": len(values), "mean": fmean(values) if values else None}
    return result


def evaluate_objects(memory: Path, annotations: Path):
    raw_memory, raw_cases = memory.read_bytes(), annotations.read_bytes()
    scenes = FilmMemory.from_dict(json.loads(raw_memory)).scenes
    trial = Trial.model_validate_json(raw_cases)
    rows = [_evaluate(scenes, case) for case in trial.cases]
    return {
        "model_version": trial.model_version, "seed": trial.seed,
        "memory_sha256": hashlib.sha256(raw_memory).hexdigest(),
        "annotations_sha256": hashlib.sha256(raw_cases).hexdigest(),
        "summary": {event: _summary([r for r in rows if r["event"] == event])
                    for event in ("occlusion", "return")},
        "frames": rows,
    }


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("memory", type=Path)
    parser.add_argument("annotations", type=Path)
    args = parser.parse_args(argv)
    try:
        report = evaluate_objects(args.memory, args.annotations)
    except (OSError, ValueError, KeyError, TypeError, AttributeError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
