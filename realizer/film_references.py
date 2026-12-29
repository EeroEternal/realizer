"""Reference-image and keyframe planning models for the agent film pipeline.

The agent plans reference images and shot keyframes as structured JSON; these
models are the contract it returns and the typed values the image pipeline
(first and last frames, reference images) consumes.  The module also owns the
reference-image generation/review retries (and the shared single-image attempt
helper the keyframe stage reuses), while the models stay independent of the
Studio project types.
"""

from __future__ import annotations

import copy
import hashlib
import inspect
import io
import logging
import re
import shutil
from collections.abc import Callable
from pathlib import Path
from typing import Any, Literal, NamedTuple

from PIL import Image
from pydantic import BaseModel, ConfigDict, Field, field_validator

from .config import Settings
from .director import loads_json_object
from .h3 import RATIOS, _OMNI_SIZES, clamp_plan
from .scene import ScriptPlan, extract_json_object
from .world import ShotPlan

log = logging.getLogger(__name__)


class ImageReview(BaseModel):
    """The agent's verdict on one generated image."""

    accepted: bool
    score: float = Field(default=0.0, ge=0, le=100)
    issues: list[str] = Field(default_factory=list)
    feedback: str | None = None

    @field_validator("accepted", mode="before")
    @classmethod
    def coerce_bool(cls, value: Any) -> Any:
        if isinstance(value, str):
            text = value.strip().lower()
            if text in {"1", "true", "yes", "on"}:
                return True
            if text in {"0", "false", "no", "off"}:
                return False
        return value

    @field_validator("issues", mode="before")
    @classmethod
    def coerce_issues(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return value


class ReferenceImageSpec(BaseModel):
    """One planned reference image inside a character or scene plan."""

    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    prompt: str = Field(min_length=1)
    reference_ids: list[str] = Field(default_factory=list)


class CharacterReferencePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    character_id: str = Field(min_length=1)
    views: list[ReferenceImageSpec] = Field(min_length=1)


class SceneReferencePlan(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_index: int = Field(ge=0)
    images: list[ReferenceImageSpec] = Field(min_length=1)


class ReferencePlan(BaseModel):
    """All reference images the film needs, in generation order."""

    model_config = ConfigDict(extra="forbid")

    characters: list[CharacterReferencePlan] = Field(default_factory=list)
    scenes: list[SceneReferencePlan] = Field(default_factory=list)


class ReferenceAsset(BaseModel):
    """One accepted reference image, its final review and attempt history."""

    id: str
    kind: Literal["character", "scene"]
    owner: str
    prompt: str
    references: list[str] = Field(default_factory=list)
    path: str
    review: ImageReview
    attempts: list[dict[str, Any]] = Field(default_factory=list)


class KeyframePlan(BaseModel):
    """The first/last-frame image prompts and reference selection for a shot."""

    model_config = ConfigDict(extra="forbid")

    first_frame_prompt: str | None = None
    last_frame_prompt: str = Field(min_length=1)
    reference_image_ids: list[str] = Field(default_factory=list)


class KeyframeAsset(BaseModel):
    """One shot's accepted first/last frames and their generation history."""

    first_frame: str
    last_frame: str
    first_source: str
    last_source: str
    first_prompt: str | None
    last_prompt: str
    reference_image_ids: list[str] = Field(default_factory=list)
    attempts: list[dict[str, Any]] = Field(default_factory=list)


class ImageStageError(RuntimeError):
    """Raised when an image stage cannot proceed (bad plan or unknown id)."""

    def __init__(
        self,
        message: str = "",
        *,
        stage: str | None = None,
        owner: str | None = None,
        attempts: int = 0,
        review: ImageReview | None = None,
    ) -> None:
        super().__init__(message)
        self.stage = stage
        self.owner = owner
        self.attempts = attempts
        self.review = review


class ImageStagePaused(ImageStageError):
    """Raised when one image still fails review after all allowed attempts."""

    def __init__(
        self,
        message: str | None = None,
        *,
        stage: str,
        owner: str,
        attempts: int,
        review: ImageReview | None = None,
        attempt_records: list[dict[str, Any]] | None = None,
        error: str | None = None,
        accepted_assets: list[ReferenceAsset] | None = None,
        partial_keyframes: dict[str, Any] | None = None,
    ) -> None:
        super().__init__(
            message
            or error
            or f"{stage} image {owner!r} was not accepted after {attempts} attempt(s)",
            stage=stage,
            owner=owner,
            attempts=attempts,
            review=review,
        )
        self.attempt_records = copy.deepcopy(attempt_records or [])
        self.error = error or str(self)
        self.accepted_assets = list(accepted_assets or [])
        self.partial_keyframes = copy.deepcopy(partial_keyframes)


_2K_SIZES: dict[tuple[str, str], tuple[int, int]] = {
    ("2K", "16:9"): (2560, 1440),
    ("2K", "9:16"): (1440, 2560),
    ("2K", "4:3"): (1920, 1440),
    ("2K", "3:4"): (1440, 1920),
    ("2K", "1:1"): (1440, 1440),
    ("2K", "21:9"): (3360, 1440),
}
_SAND_SIZES: dict[tuple[str, str], tuple[int, int]] = {
    ("1080p", "16:9"): (1920, 1080),
    ("1080p", "9:16"): (1080, 1920),
    ("1080p", "4:3"): (1440, 1080),
    ("1080p", "3:4"): (1080, 1440),
    ("1080p", "1:1"): (1080, 1080),
    ("1080p", "21:9"): (2520, 1080),
}
_KEYFRAME_SIZES = {**_OMNI_SIZES, **_2K_SIZES, **_SAND_SIZES}


def keyframe_ratio(settings: Settings) -> str:
    """Return the concrete ratio used for frames and frame-driven video plans."""
    return settings.h3_ratio if settings.h3_ratio in RATIOS - {"adaptive"} else "16:9"


def keyframe_size(settings: Settings) -> str:
    """Return explicit dimensions for the provider's effective video settings.

    Sand always renders at 1080p, while MiniMax's effective resolution depends
    on the model. Reusing ``clamp_plan`` keeps those fallbacks aligned with the
    video request. A configured value with no explicit dimensions is an error,
    never a silent 768P substitution.
    """
    effective = clamp_plan(
        ShotPlan(
            prompt="keyframe sizing",
            mode="t2v",
            resolution=settings.h3_resolution,
            ratio=keyframe_ratio(settings),
        ),
        settings,
    )
    resolution = effective.resolution or settings.h3_resolution
    ratio = keyframe_ratio(settings)
    dimensions = _KEYFRAME_SIZES.get((resolution, ratio))
    if dimensions is None:
        raise ImageStageError(
            f"no keyframe size mapping for provider {settings.h3_provider!r}, "
            f"resolution {resolution!r}, ratio {ratio!r}"
        )
    width, height = dimensions
    return f"{width}x{height}"


def _unwrap(data: dict[str, Any], key: str, marker: str) -> dict[str, Any]:
    """Accept a reply wrapped as ``{"<key>": {...}}`` for tolerance."""
    wrapped = data.get(key)
    if isinstance(wrapped, dict) and marker not in data:
        return wrapped
    return data


def parse_reference_plan(content: str) -> ReferencePlan:
    data = loads_json_object(extract_json_object(content))
    data = _unwrap(data, "reference_plan", "characters")
    return ReferencePlan.model_validate(data)


def parse_keyframe_plan(content: str) -> KeyframePlan:
    data = loads_json_object(extract_json_object(content))
    data = _unwrap(data, "keyframe_plan", "last_frame_prompt")
    return KeyframePlan.model_validate(data)


def parse_image_review(content: str) -> ImageReview:
    data = loads_json_object(extract_json_object(content))
    data = _unwrap(data, "review", "accepted")
    return ImageReview.model_validate(data)


MAX_IMAGE_REQUEST_REFERENCES = 10
_IDENTIFIER_COMPONENT = re.compile(r"^[^\W_][\w-]*$", re.UNICODE)
_IMAGE_SUFFIXES = {"PNG": ".png", "JPEG": ".jpg", "WEBP": ".webp"}


def _validate_identifier_component(value: str, label: str) -> None:
    if len(value) > 80 or not _IDENTIFIER_COMPONENT.fullmatch(value):
        raise ImageStageError(f"unsafe {label}: {value!r}")


class _PlannedImage(NamedTuple):
    """One reference image flattened out of the plan, in generation order."""

    id: str
    kind: Literal["character", "scene"]
    owner: str
    spec: ReferenceImageSpec


def _planned_images(plan: ReferencePlan) -> list[_PlannedImage]:
    """Validate the plan and flatten it into global-id generation order.

    Duplicate owners/ids, empty groups and reference ids that are unknown or
    point forward in the plan are rejected before anything is generated.
    """
    planned: list[_PlannedImage] = []
    character_ids: set[str] = set()
    for character in plan.characters:
        _validate_identifier_component(character.character_id, "character id")
        if character.character_id in character_ids:
            raise ImageStageError(
                f"duplicate character id: {character.character_id!r}"
            )
        character_ids.add(character.character_id)
        if not character.views:
            raise ImageStageError(
                f"character {character.character_id!r} must have at least one view"
            )
        for view in character.views:
            _validate_identifier_component(view.id, "reference view id")
            planned.append(
                _PlannedImage(
                    id=f"character:{character.character_id}:{view.id}",
                    kind="character",
                    owner=character.character_id,
                    spec=view,
                )
            )

    scene_indexes: set[int] = set()
    for scene in plan.scenes:
        if scene.scene_index in scene_indexes:
            raise ImageStageError(f"duplicate scene index: {scene.scene_index}")
        scene_indexes.add(scene.scene_index)
        if not scene.images:
            raise ImageStageError(
                f"scene {scene.scene_index} must have at least one image"
            )
        for image in scene.images:
            _validate_identifier_component(image.id, "scene image id")
            planned.append(
                _PlannedImage(
                    id=f"scene:{scene.scene_index}:{image.id}",
                    kind="scene",
                    owner=str(scene.scene_index),
                    spec=image,
                )
            )

    available: set[str] = set()
    for image in planned:
        if image.id in available:
            raise ImageStageError(f"duplicate reference id: {image.id}")
        reference_ids = image.spec.reference_ids
        if len(set(reference_ids)) != len(reference_ids):
            raise ImageStageError(
                f"duplicate reference id in {image.id}: {reference_ids}"
            )
        for reference_id in reference_ids:
            if reference_id not in available:
                raise ImageStageError(
                    f"unknown reference id {reference_id!r} for {image.id}"
                )
        available.add(image.id)
    return planned


def _safe_id(image_id: str) -> str:
    """Return a readable slug plus a stable hash of the full global id."""
    slug = re.sub(r"[^\w-]+", "-", image_id, flags=re.UNICODE).strip("-")
    slug = slug[:80].rstrip("-") or "image"
    digest = hashlib.sha256(image_id.encode("utf-8")).hexdigest()[:12]
    return f"{slug}-{digest}"


def _image_suffix(data: bytes) -> str:
    """Fully decode image bytes and return the suffix for their actual format."""
    try:
        with Image.open(io.BytesIO(data)) as image:
            image_format = image.format
            image.verify()
        # ``verify`` checks structure/CRCs; loading a fresh decoder also catches
        # truncated pixel streams, especially JPEGs.
        with Image.open(io.BytesIO(data)) as image:
            image.load()
    except Exception as exc:
        raise ValueError(f"image generation returned not a valid image: {exc}") from exc
    suffix = _IMAGE_SUFFIXES.get(image_format or "")
    if suffix is None:
        raise ValueError(
            f"image generation returned not a valid image: unsupported format "
            f"{image_format!r}"
        )
    return suffix


def _safe_destination(out_dir: Path, filename: str) -> Path:
    root = Path(out_dir).resolve()
    destination = (root / filename).resolve(strict=False)
    try:
        destination.relative_to(root)
    except ValueError as exc:
        raise ImageStageError(
            f"image output path escapes destination directory: {destination}"
        ) from exc
    return destination


def _review_context(
    image: _PlannedImage, script_plan: ScriptPlan | None
) -> dict[str, Any]:
    if image.kind == "character":
        context: dict[str, Any] = {
            "character_id": image.owner,
            "view_id": image.spec.id,
        }
        if script_plan is not None:
            character = next(
                item for item in script_plan.characters if item.id == image.owner
            )
            context["character"] = character.model_dump(mode="json")
        return context
    context = {"scene_index": int(image.owner), "image_id": image.spec.id}
    if script_plan is not None:
        scene = script_plan.scenes[int(image.owner)]
        context["scene"] = scene.model_dump(mode="json")
    return context


async def _revise_image_prompt(
    director: Any,
    *,
    prompt: str,
    review: ImageReview,
    kind: str,
    context: dict[str, Any],
) -> str:
    """Ask the text LLM for a clean rewrite instead of appending feedback.

    The image model never sees raw reviewer prose. If no rewriter is available
    (for example a test double), keep the clean base prompt rather than
    accumulating feedback in the prompt text.
    """
    reviser = getattr(director, "revise_image_prompt", None)
    feedback = review.feedback or "; ".join(review.issues)
    if not callable(reviser) or not feedback:
        return prompt
    try:
        revised = await _maybe_await(
            reviser(
                prompt=prompt,
                feedback=feedback,
                kind=kind,
                context=context,
            )
        )
    except Exception as exc:
        log.warning("image prompt revision failed; keeping base prompt: %s", exc)
        return prompt
    if isinstance(revised, str) and revised.strip():
        return revised.strip()
    return prompt


async def _maybe_await(value: Any) -> Any:
    """Support both sync test doubles and the real async clients."""
    if inspect.isawaitable(value):
        return await value
    return value


def _review_failure(review: ImageReview) -> str:
    detail = review.feedback or "; ".join(review.issues) or (
        f"accepted={review.accepted}, score={review.score}"
    )
    return f"review rejected: {detail}"


async def _generate_reviewed_image(
    *,
    prompt: str,
    reference_ids: list[str],
    reference_paths: list[Path],
    out_dir: Path,
    stem: str,
    director: Any,
    seedream: Any,
    threshold: float,
    context: dict[str, Any],
    kind: str,
    stage: str,
    owner: str,
    max_attempts: int,
    size: str | None = None,
    on_attempt: Callable[[list[dict[str, Any]]], None] | None = None,
    content_address: bool = True,
) -> tuple[str, str, ImageReview, list[dict[str, Any]]]:
    """Generate/review one image with durable, attempt-specific evidence."""
    if len(reference_paths) > MAX_IMAGE_REQUEST_REFERENCES:
        raise ImageStageError(
            f"at most {MAX_IMAGE_REQUEST_REFERENCES} image references are allowed "
            f"per generation request; {stage} received {len(reference_paths)}"
        )
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    attempts: list[dict[str, Any]] = []
    last_review: ImageReview | None = None
    current_prompt = prompt

    def notify() -> None:
        if on_attempt is not None:
            on_attempt(copy.deepcopy(attempts))

    def pause(record: dict[str, Any]) -> ImageStagePaused:
        review = (
            ImageReview.model_validate(record["review"])
            if record.get("review") is not None
            else last_review
        )
        error = record.get("error") or (
            _review_failure(review) if review is not None else "image attempt failed"
        )
        return ImageStagePaused(
            stage=stage,
            owner=owner,
            attempts=len(attempts),
            review=review,
            attempt_records=attempts,
            error=error,
        )

    for attempt_no in range(1, max_attempts + 1):
        record: dict[str, Any] = {
            "attempt": attempt_no,
            "prompt": current_prompt,
            "reference_ids": list(reference_ids),
            "image_path": None,
            "review": None,
            "error": None,
        }
        attempts.append(record)

        generate_kwargs: dict[str, Any] = {"images": list(reference_paths)}
        if size is not None:
            generate_kwargs["size"] = size
        try:
            data = await _maybe_await(
                seedream.generate(current_prompt, **generate_kwargs)
            )
            if not isinstance(data, (bytes, bytearray)) or not data:
                raise ValueError("image generation returned no image bytes")
            payload = bytes(data)
            suffix = _image_suffix(payload)
            destination = _safe_destination(
                out_dir, f"{stem}-attempt-{attempt_no:02d}{suffix}"
            )
            destination.write_bytes(payload)
            record["image_path"] = str(destination)
        except Exception as exc:
            record["error"] = f"generation failed: {exc}"
            notify()
            if attempt_no >= max_attempts:
                raise pause(record) from exc
            continue

        try:
            review = await _maybe_await(
                director.review_image(
                    image_path=destination,
                    prompt=current_prompt,
                    references=list(reference_paths),
                    context=context,
                    kind=kind,
                    attempt=attempt_no,
                    policy={"accept_score_min": threshold},
                )
            )
            if isinstance(review, dict):
                review = ImageReview.model_validate(review)
            if not isinstance(review, ImageReview):
                raise TypeError(
                    "review_image returned "
                    f"{type(review).__name__}, expected ImageReview"
                )
        except Exception as exc:
            record["error"] = f"review failed: {exc}"
            notify()
            if attempt_no >= max_attempts:
                raise pause(record) from exc
            continue

        record["review"] = review.model_dump(mode="json")
        last_review = review
        if review.accepted and review.score >= threshold:
            try:
                accepted_name = f"{stem}{suffix}"
                if content_address:
                    digest = hashlib.sha256(payload).hexdigest()[:12]
                    accepted_name = f"{stem}-{digest}{suffix}"
                accepted_path = _safe_destination(out_dir, accepted_name)
                shutil.copyfile(destination, accepted_path)
                record["accepted_path"] = str(accepted_path)
            except Exception as exc:
                record["error"] = f"saving accepted image failed: {exc}"
                notify()
                if attempt_no >= max_attempts:
                    raise pause(record) from exc
                continue
            # Keep the accepted prompt equal to the prompt that actually
            # produced and passed review. Earlier attempts remain in history.
            return str(accepted_path), current_prompt, review, attempts

        notify()
        if attempt_no >= max_attempts:
            raise pause(record)
        current_prompt = await _revise_image_prompt(
            director,
            prompt=prompt,
            review=review,
            kind=kind,
            context=context,
        )

    raise ImageStagePaused(
        stage=stage,
        owner=owner,
        attempts=max_attempts,
        review=last_review,
        attempt_records=attempts,
    )


async def generate_reference_images(
    *,
    plan: ReferencePlan,
    director: Any,
    seedream: Any,
    out_dir: Path,
    threshold: float,
    max_attempts: int = 3,
    script_plan: ScriptPlan | None = None,
    on_asset: Callable[[ReferenceAsset], None] | None = None,
) -> list[ReferenceAsset]:
    """Generate and review every reference image in ``plan`` order.

    The plan is validated first (required groups, duplicate ids, unknown or
    forward reference ids) so a bad plan fails before any image is generated.
    Each image gets up to ``max_attempts`` generation+review rounds; only a
    review with ``accepted`` true and ``score >= threshold`` is kept. The
    configured ``image_size`` is left to the Seedream client, so no ``size`` is
    passed for reference images. A failed image pauses the stage with
    :class:`ImageStagePaused` (``stage="reference"``, ``owner`` is the global
    image id).
    """
    if max_attempts < 1:
        raise ImageStageError("max_attempts must be at least 1")

    planned = _planned_images(plan)
    out_dir = Path(out_dir)
    stems: dict[str, str] = {}
    for image in planned:
        stem = _safe_id(image.id)
        if stem in stems:
            raise ImageStageError(
                f"output path collision for reference ids {stems[stem]!r} and "
                f"{image.id!r}"
            )
        stems[stem] = image.id
        _safe_destination(out_dir, f"{stem}.png")
    accepted_by_id: dict[str, ReferenceAsset] = {}
    assets: list[ReferenceAsset] = []

    for image in planned:
        references = [accepted_by_id[ref] for ref in image.spec.reference_ids]
        reference_paths = [Path(asset.path) for asset in references]
        try:
            path, prompt, review, attempts = await _generate_reviewed_image(
                prompt=image.spec.prompt,
                reference_ids=image.spec.reference_ids,
                reference_paths=reference_paths,
                out_dir=out_dir,
                stem=_safe_id(image.id),
                director=director,
                seedream=seedream,
                threshold=threshold,
                context=_review_context(image, script_plan),
                kind=image.kind,
                stage="reference",
                owner=image.id,
                max_attempts=max_attempts,
            )
        except ImageStagePaused as exc:
            exc.accepted_assets = list(assets)
            raise
        asset = ReferenceAsset(
            id=image.id,
            kind=image.kind,
            owner=image.owner,
            prompt=prompt,
            references=list(image.spec.reference_ids),
            path=path,
            review=review,
            attempts=attempts,
        )
        assets.append(asset)
        accepted_by_id[image.id] = asset
        if on_asset is not None:
            on_asset(asset)
    return assets


_REUSED_FIRST_SOURCES = {"previous", "from_shot", "previous_video"}


async def generate_shot_keyframes(
    *,
    shot_id: str,
    plan: KeyframePlan,
    shot_context: dict[str, Any],
    references: list[ReferenceAsset],
    first_frame_source: str,
    first_frame: Path | None,
    out_dir: Path,
    director: Any,
    seedream: Any,
    threshold: float,
    size: str,
    max_attempts: int = 3,
    on_progress: Callable[[dict[str, Any]], None] | None = None,
) -> KeyframeAsset:
    """Generate/review frames from an already curated per-shot reference set.

    Both frames receive exactly the deduplicated ``references`` catalog; the
    last additionally receives the accepted first. Every attempt is preserved
    under its own filename, accepted attempts are copied to ``first.<ext>`` or
    ``last.<ext>``, and ``on_progress`` receives a complete partial report after
    every failed or accepted attempt.
    """
    if max_attempts < 1:
        raise ImageStageError("max_attempts must be at least 1")

    by_id: dict[str, ReferenceAsset] = {}
    curated: list[ReferenceAsset] = []
    for asset in references:
        previous = by_id.get(asset.id)
        if previous is not None:
            if previous.path != asset.path:
                raise ImageStageError(
                    f"shot {shot_id!r} has conflicting assets for {asset.id!r}"
                )
            continue
        by_id[asset.id] = asset
        curated.append(asset)
    unknown = [
        image_id for image_id in plan.reference_image_ids if image_id not in by_id
    ]
    if unknown:
        raise ImageStageError(
            f"shot {shot_id!r} names unknown reference id(s): "
            + ", ".join(unknown)
        )
    # The last-frame request also includes the first frame. Check the largest
    # request before generating either frame so a bad plan never spends on a
    # first frame that cannot be used for the last.
    if len(curated) + 1 > MAX_IMAGE_REQUEST_REFERENCES:
        raise ImageStageError(
            f"at most {MAX_IMAGE_REQUEST_REFERENCES} image references are allowed "
            "per keyframe request, including the first frame; "
            f"shot {shot_id!r} would send {len(curated) + 1}"
        )

    reference_ids = [asset.id for asset in curated]
    reference_paths = [Path(asset.path) for asset in curated]
    out_dir = Path(out_dir)
    context = {**shot_context, "shot_id": shot_id}
    reused = first_frame_source in _REUSED_FIRST_SOURCES
    first_path: Path | None = None
    last_path: Path | None = None
    first_source = first_frame_source if reused else "generated"
    first_prompt: str | None = None if reused else plan.first_frame_prompt
    last_prompt = plan.last_frame_prompt
    first_attempts: list[dict[str, Any]] = []
    last_attempts: list[dict[str, Any]] = []

    def snapshot() -> dict[str, Any]:
        return copy.deepcopy(
            {
                "first_frame": str(first_path) if first_path is not None else None,
                "last_frame": str(last_path) if last_path is not None else None,
                "first_source": first_source,
                "last_source": "generated",
                "first_prompt": first_prompt,
                "last_prompt": last_prompt,
                "reference_image_ids": reference_ids,
                "attempts": [
                    {**record, "frame": "first"} for record in first_attempts
                ]
                + [{**record, "frame": "last"} for record in last_attempts],
            }
        )

    def emit() -> None:
        if on_progress is not None:
            on_progress(snapshot())

    def on_first_attempt(records: list[dict[str, Any]]) -> None:
        nonlocal first_attempts
        first_attempts = records
        emit()

    def on_last_attempt(records: list[dict[str, Any]]) -> None:
        nonlocal last_attempts
        last_attempts = records
        emit()

    if reused:
        if plan.first_frame_prompt is not None:
            raise ImageStageError(
                f"shot {shot_id!r} first_frame_prompt must be null when the "
                f"first frame source is {first_frame_source!r}"
            )
        if first_frame is None:
            raise ImageStageError(
                f"shot {shot_id!r} needs a {first_frame_source} first frame; "
                "none was supplied"
            )
        first_path = Path(first_frame)
        if not first_path.is_file():
            raise ImageStageError(
                f"shot {shot_id!r} needs a {first_frame_source} first frame, "
                f"but {first_path} does not exist"
            )
    else:
        if not plan.first_frame_prompt:
            raise ImageStageError(
                f"shot {shot_id!r} needs first_frame_prompt to generate "
                "its first frame"
            )
        try:
            generated_first, first_prompt, _review, first_attempts = (
                await _generate_reviewed_image(
                    prompt=plan.first_frame_prompt,
                    reference_ids=reference_ids,
                    reference_paths=reference_paths,
                    out_dir=out_dir,
                    stem="first",
                    director=director,
                    seedream=seedream,
                    threshold=threshold,
                    context={**context, "frame": "first"},
                    kind="first_frame",
                    stage="first_frame",
                    owner=shot_id,
                    max_attempts=max_attempts,
                    size=size,
                    on_attempt=on_first_attempt,
                )
            )
        except ImageStagePaused as exc:
            first_attempts = exc.attempt_records
            exc.attempt_records = snapshot()["attempts"]
            exc.partial_keyframes = snapshot()
            raise
        first_path = Path(generated_first)
        emit()

    assert first_path is not None
    try:
        generated_last, last_prompt, _review, last_attempts = (
            await _generate_reviewed_image(
                prompt=plan.last_frame_prompt,
                reference_ids=reference_ids,
                reference_paths=[*reference_paths, first_path],
                out_dir=out_dir,
                stem="last",
                director=director,
                seedream=seedream,
                threshold=threshold,
                context={
                    **context,
                    "frame": "last",
                    "first_frame": str(first_path),
                },
                kind="last_frame",
                stage="last_frame",
                owner=shot_id,
                max_attempts=max_attempts,
                size=size,
                on_attempt=on_last_attempt,
            )
        )
    except ImageStagePaused as exc:
        last_attempts = exc.attempt_records
        exc.attempt_records = snapshot()["attempts"]
        exc.partial_keyframes = snapshot()
        raise
    last_path = Path(generated_last)
    emit()

    return KeyframeAsset(
        first_frame=str(first_path),
        last_frame=str(last_path),
        first_source=first_source,
        last_source="generated",
        first_prompt=first_prompt,
        last_prompt=last_prompt,
        reference_image_ids=reference_ids,
        attempts=snapshot()["attempts"],
    )
