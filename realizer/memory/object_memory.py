"""Opt-in, frame-indexed prop observations for approved shots (Issue #35)."""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
from typing import Annotated

from pydantic import AfterValidator, Field, model_validator

from ..film_project import Spec

Unit = Annotated[float, Field(strict=True, ge=0, le=1)]


def _positive_box(box):
    left, top, right, bottom = box
    if left >= right or top >= bottom or (right - left) * (bottom - top) == 0:
        raise ValueError("object box must have positive width and height")
    return box


Box = Annotated[tuple[Unit, Unit, Unit, Unit], AfterValidator(_positive_box)]


class ObjectFeature(Spec, frozen=True):
    """Small appearance descriptor. The version identifies the full extraction pipeline."""

    model_version: str = Field(min_length=1)
    values: tuple[Annotated[float, Field(strict=True)], ...] = Field(min_length=1)


class ObjectObservation(Spec, frozen=True):
    object_id: str = Field(min_length=1)
    shot_index: int = Field(strict=True, ge=1)
    frame_index: int = Field(strict=True, ge=0)
    view: str = Field(min_length=1)
    visibility: Unit
    bbox: Box | None = None
    reference_image: str | None = Field(default=None, min_length=1)
    feature: ObjectFeature | None = None

    @model_validator(mode="after")
    def check_visibility(self) -> ObjectObservation:
        if self.visibility == 0:
            if any(item is not None for item in (self.bbox, self.reference_image, self.feature)):
                raise ValueError("hidden objects cannot supply a box, reference or feature")
        else:
            if self.bbox is None or self.reference_image is None:
                raise ValueError("visible objects need a box and reference image")
        return self

    @property
    def time(self) -> tuple[int, int]:
        return self.shot_index, self.frame_index


@dataclass(frozen=True)
class ObjectAnchor:
    source: ObjectObservation
    image: Path | None
    reason: str


def latest_visible(
    history: list[ObjectObservation], object_id: str, target: tuple[int, int],
) -> ObjectObservation | None:
    return max(
        (item for item in history if item.object_id == object_id
         and item.time < target and item.visibility > 0),
        key=lambda item: item.time,
        default=None,
    )


def select_anchor(
    history: list[ObjectObservation],
    object_id: str,
    *,
    shot_index: int,
    frame_index: int,
    view: str,
    model_version: str,
) -> ObjectAnchor | None:
    """Use the latest visible observation strictly before the target, never a future frame."""
    source = latest_visible(history, object_id, (shot_index, frame_index))
    if source is None:
        return None

    return resolve_anchor(source, view=view, model_version=model_version)


def resolve_anchor(
    source: ObjectObservation, *, view: str, model_version: str | None,
) -> ObjectAnchor | None:
    """Resolve a visible source against the target's available descriptor."""
    assert source.reference_image is not None
    image = Path(source.reference_image)
    if not image.is_file():
        image = None
    if model_version is None:
        reason = "missing_feature"
    elif source.view != view:
        reason = "view_mismatch"
    elif source.feature is None:
        reason = "no_feature"
    elif source.feature.model_version != model_version:
        reason = "model_mismatch"
    else:
        return ObjectAnchor(source, image, "feature")

    if image is None:
        return None
    return ObjectAnchor(source.model_copy(update={"feature": None}), image, reason)
