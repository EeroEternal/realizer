"""Host-agnostic workflow stage orchestration.

The host supplies already-constructed ports as an object with planning,
generation, review, inspection and mixing attributes plus ``out_dir``,
``threshold`` and an optional ``store``. Reference images live under
``out_dir / "references"``; per-shot artifacts live under ``out_dir / "shots"``.

The existing :mod:`realizer.film_references` attempt helpers remain the single
owner of image generation/review retries, feedback prompts, validation and
attempt records. This module owns canonical stage transitions, frame sources,
fixed-frame video requests, persistence and policy gates without importing a
host or starting a later stage implicitly.
"""

from __future__ import annotations

import asyncio
import copy
import re
from pathlib import Path
from typing import Any, Literal

from ..film_references import (
    ImageReview,
    ImageStageError,
    ImageStagePaused,
    ReferenceAsset,
    ReferencePlan,
    _generate_reviewed_image,
    _planned_images,
    _review_context,
    _review_failure,
    _safe_destination,
    _safe_id,
    generate_shot_keyframes,
)
from ..media import extract_last_frame
from ..world import ShotPlan
from .models import (
    FirstFrameSource,
    KeyframeMode,
    KeyframeSet,
    ShotState,
    VideoAttempt,
    WorkflowPause,
    WorkflowResult,
    WorkflowState,
)
from .policies import WorkflowPolicy


class WorkflowEngine:
    """Execute workflow commands against neutral state and injected ports."""

    def __init__(self, ports: Any, policy: WorkflowPolicy) -> None:
        self.ports = ports
        self.policy = policy

    @property
    def _reference_dir(self) -> Path:
        return Path(self.ports.out_dir) / "references"

    @property
    def _threshold(self) -> float:
        return float(getattr(self.ports, "threshold", 60.0))

    def _save(self, state: WorkflowState) -> None:
        store = getattr(self.ports, "store", None)
        if store is not None:
            store.save(state)

    @staticmethod
    def _upsert(state: WorkflowState, asset: ReferenceAsset) -> None:
        for index, existing in enumerate(state.references):
            if existing.id == asset.id:
                state.references[index] = asset
                return
        state.references.append(asset)

    def _validate_output_paths(self, plan: ReferencePlan) -> None:
        """Reject stem collisions before the first generation request."""
        stems: dict[str, str] = {}
        for image in _planned_images(plan):
            stem = _safe_id(image.id)
            if stem in stems:
                raise ImageStageError(
                    f"output path collision for reference ids {stems[stem]!r} "
                    f"and {image.id!r}"
                )
            stems[stem] = image.id
            _safe_destination(self._reference_dir, f"{stem}.png")

    def _checkpoint_attempts(
        self,
        state: WorkflowState,
        owner: str,
        attempts: list[dict[str, Any]],
    ) -> None:
        """Persist the actual current-cycle records in reloadable state."""
        review = next(
            (
                ImageReview.model_validate(record["review"])
                for record in reversed(attempts)
                if record.get("review") is not None
            ),
            None,
        )
        latest_error = attempts[-1].get("error") if attempts else None
        if latest_error is None and review is not None:
            latest_error = _review_failure(review)
        state.pause = WorkflowPause(
            stage="reference",
            image_id=owner,
            owner=owner,
            attempts=len(attempts),
            attempt_history=attempts,
            review=review,
            error=latest_error,
        )
        self._save(state)

    def _paused(
        self,
        state: WorkflowState,
        error: ImageStagePaused,
        *,
        shot_id: str | None = None,
    ) -> WorkflowResult:
        pause = WorkflowPause(
            stage=error.stage or "reference",
            shot_id=shot_id,
            image_id=error.owner,
            owner=error.owner,
            attempts=error.attempts,
            attempt_history=error.attempt_records,
            review=error.review,
            error=error.error,
        )
        state.status = "paused"
        state.gate = None
        state.pause = pause
        gate = self.policy.image_failure(state, pause)
        state.gate = gate
        self._save(state)
        return WorkflowResult(state=state, gate=gate, pause=pause)

    def _reference_success(self, state: WorkflowState) -> WorkflowResult:
        try:
            self._validate_reference_coverage(state)
        except ImageStageError:
            state.status = "failed"
            state.gate = None
            self._save(state)
            raise
        state.pause = None
        gate = self.policy.after_references(state)
        state.gate = gate
        state.status = "awaiting_user" if gate is not None else "running"
        self._save(state)
        return WorkflowResult(state=state, gate=gate)

    async def plan_scene(
        self,
        state: WorkflowState,
        script: str,
        constraints: dict[str, Any] | None = None,
    ) -> WorkflowResult:
        """Plan the screenplay and persist it without starting a later stage."""
        plan = await self.ports.scene_planner.plan_scene(
            script, constraints=constraints
        )
        state.scene_plan = plan
        if not state.title or state.title == "Untitled":
            state.title = plan.title or "Untitled"
        state.status = "running"
        state.gate = None
        state.pause = None
        self._save(state)
        return WorkflowResult(state=state)

    def _validate_reference_coverage(self, state: WorkflowState) -> None:
        """Enforce required coverage when a host enables the shared check.

        Existing accepted assets satisfy coverage just like newly planned
        groups, which lets Studio retain imported/legacy character and scene
        media without replanning or regenerating it.
        """
        if not getattr(self.ports, "require_reference_coverage", False):
            return
        assert state.scene_plan is not None and state.reference_plan is not None
        accepted = {
            (asset.kind, asset.owner)
            for asset in state.references
            if asset.path and asset.review.accepted
        }
        expected_characters = {item.id for item in state.scene_plan.characters}
        planned_characters = {
            item.character_id for item in state.reference_plan.characters
        }
        invented_characters = sorted(planned_characters - expected_characters)
        if invented_characters:
            raise ImageStageError(
                "reference plan contains invented character views: "
                + ", ".join(invented_characters)
            )
        missing_characters = [
            item.id
            for item in state.scene_plan.characters
            if item.id not in planned_characters
            and ("character", item.id) not in accepted
        ]
        if missing_characters:
            raise ImageStageError(
                "reference plan is missing required character views: "
                + ", ".join(missing_characters)
            )
        expected_scenes = set(range(len(state.scene_plan.scenes)))
        planned_scenes = {item.scene_index for item in state.reference_plan.scenes}
        invented_scenes = sorted(planned_scenes - expected_scenes)
        if invented_scenes:
            raise ImageStageError(
                "reference plan contains unexpected scene images: "
                + ", ".join(str(index) for index in invented_scenes)
            )
        missing_scenes = [
            str(index)
            for index in range(len(state.scene_plan.scenes))
            if index not in planned_scenes and ("scene", str(index)) not in accepted
        ]
        if missing_scenes:
            raise ImageStageError(
                "reference plan is missing required scene images: "
                + ", ".join(missing_scenes)
            )

    async def prepare_references(self, state: WorkflowState) -> WorkflowResult:
        """Plan once, then generate missing references in validated plan order.

        Existing accepted assets and an existing (possibly edited) plan are
        retained. A later failure never removes accepted assets; its failed
        cycle is returned as a structured pause.
        """
        if state.scene_plan is None:
            raise ImageStageError("scene plan is required before references")

        if state.reference_plan is None:
            state.reference_plan = await self.ports.reference_planner.plan_references(
                state.scene_plan
            )
        state.status = "running"
        state.gate = None
        state.pause = None
        self._save(state)
        try:
            self._validate_reference_coverage(state)
            planned = _planned_images(state.reference_plan)
            self._validate_output_paths(state.reference_plan)
        except ImageStageError:
            state.status = "failed"
            self._save(state)
            raise

        accepted_by_id = {asset.id: asset for asset in state.references}
        for image in planned:
            if image.id in accepted_by_id:
                continue
            reference_paths: list[Path] = []
            for reference_id in image.spec.reference_ids:
                dependency = accepted_by_id.get(reference_id)
                if dependency is None:
                    raise ImageStageError(
                        f"reference id {reference_id!r} for {image.id} has no "
                        "accepted asset; retry it first"
                    )
                reference_paths.append(Path(dependency.path))

            try:
                path, prompt, review, attempts = await _generate_reviewed_image(
                    prompt=image.spec.prompt,
                    reference_ids=list(image.spec.reference_ids),
                    reference_paths=reference_paths,
                    out_dir=self._reference_dir,
                    stem=_safe_id(image.id),
                    director=self.ports.image_reviewer,
                    seedream=self.ports.image_generator,
                    threshold=self._threshold,
                    context=_review_context(image, state.scene_plan),
                    kind=image.kind,
                    stage="reference",
                    owner=image.id,
                    max_attempts=3,
                    on_attempt=lambda records, owner=image.id: self._checkpoint_attempts(
                        state, owner, records
                    ),
                )
            except ImageStagePaused as error:
                return self._paused(state, error)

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
            self._upsert(state, asset)
            accepted_by_id[image.id] = asset
            state.pause = None
            self._save(state)

        return self._reference_success(state)

    async def retry_reference(
        self, state: WorkflowState, asset_id: str
    ) -> WorkflowResult:
        """Run one fresh three-attempt cycle for a single planned reference."""
        if state.reference_plan is None:
            raise ImageStageError("reference plan is required before retry")

        planned = _planned_images(state.reference_plan)
        image = next((item for item in planned if item.id == asset_id), None)
        if image is None:
            raise ImageStageError(f"unknown reference id: {asset_id!r}")

        accepted_by_id = {asset.id: asset for asset in state.references}
        existing = accepted_by_id.get(asset_id)
        reference_paths: list[Path] = []
        for reference_id in image.spec.reference_ids:
            dependency = accepted_by_id.get(reference_id)
            if dependency is None:
                raise ImageStageError(
                    f"reference id {reference_id!r} for {image.id} has no "
                    "accepted asset; retry it first"
                )
            reference_paths.append(Path(dependency.path))

        state.status = "running"
        state.gate = None
        state.pause = None
        self._save(state)
        try:
            path, prompt, review, attempts = await _generate_reviewed_image(
                prompt=existing.prompt if existing is not None else image.spec.prompt,
                reference_ids=list(image.spec.reference_ids),
                reference_paths=reference_paths,
                out_dir=self._reference_dir,
                stem=_safe_id(image.id),
                director=self.ports.image_reviewer,
                seedream=self.ports.image_generator,
                threshold=self._threshold,
                context=_review_context(image, state.scene_plan),
                kind=image.kind,
                stage="reference",
                owner=image.id,
                max_attempts=3,
                on_attempt=lambda records, owner=image.id: self._checkpoint_attempts(
                    state, owner, records
                ),
            )
        except ImageStagePaused as error:
            return self._paused(state, error)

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
        self._upsert(state, asset)
        accepted_by_id[image.id] = asset
        self._invalidate_reference_dependents(state, image.id)
        state.pause = None
        self._save(state)

        # Retrying one item must not implicitly generate later missing items or
        # claim the film-wide reference stage is complete.
        if all(item.id in accepted_by_id for item in planned):
            return self._reference_success(state)
        state.status = "running"
        state.gate = None
        state.pause = None
        self._save(state)
        return WorkflowResult(state=state)

    # ---------------------------------------------------------------- keyframes

    @property
    def _keyframe_size(self) -> str | None:
        # Hosts migrating from AgentFilmRunner provide keyframe_size(settings).
        # Leaving it unset retains Seedream's configured default for neutral ports.
        return getattr(self.ports, "keyframe_size", None)

    @staticmethod
    def _find_shot(state: WorkflowState, shot_id: str) -> tuple[int, ShotState]:
        for index, shot in enumerate(state.shots):
            if shot.id == shot_id:
                return index, shot
        raise ImageStageError(f"unknown shot id: {shot_id!r}")

    def _shot_dir(self, shot: ShotState) -> Path:
        return Path(self.ports.out_dir) / "shots" / _safe_id(shot.id)

    def _keyframe_context(
        self,
        state: WorkflowState,
        shot: ShotState,
        first_frame_source: FirstFrameSource,
    ) -> dict[str, Any]:
        if state.scene_plan is None:
            raise ImageStageError("scene plan is required before keyframes")
        try:
            scene = state.scene_plan.scenes[shot.scene_index]
        except IndexError as exc:
            raise ImageStageError(
                f"shot {shot.id!r} has invalid scene index {shot.scene_index}"
            ) from exc
        characters = {item.id: item for item in state.scene_plan.characters}
        return {
            "shot_id": shot.id,
            "scene_heading": scene.heading,
            "beat": shot.beat,
            "characters": list(shot.characters),
            "character_details": [
                characters[item].model_dump(mode="json")
                for item in shot.characters
                if item in characters
            ],
            "scene": scene.model_dump(mode="json"),
            "duration": shot.duration,
            "dialogue": list(shot.dialogue),
            "screen_text": list(shot.screen_text),
            "shot_design": shot.shot_design,
            "prompt_brief": shot.prompt_brief,
            "continuity": shot.continuity,
            "from_shot": shot.from_shot,
            "first_frame_source": first_frame_source,
            "effective_video_mode": "fl2va",
            "prompt_feedback": None,
        }

    @staticmethod
    def _frame_review(
        attempts: list[dict[str, Any]], frame: Literal["first", "last"]
    ) -> ImageReview | None:
        return next(
            (
                ImageReview.model_validate(record["review"])
                for record in reversed(attempts)
                if record.get("frame") == frame and record.get("review") is not None
            ),
            None,
        )

    @classmethod
    def _keyframe_set(
        cls, mode: KeyframeMode, snapshot: dict[str, Any]
    ) -> KeyframeSet:
        attempts = copy.deepcopy(list(snapshot.get("attempts") or []))
        return KeyframeSet(
            mode=mode,
            first_frame=snapshot.get("first_frame"),
            last_frame=snapshot.get("last_frame"),
            first_source=snapshot.get("first_source") or "generated",
            last_source=snapshot.get("last_source")
            or ("none" if mode == "first_only" else "generated"),
            first_prompt=snapshot.get("first_prompt"),
            last_prompt=snapshot.get("last_prompt"),
            reference_image_ids=list(snapshot.get("reference_image_ids") or []),
            committed_revision=int(snapshot.get("committed_revision") or 0),
            first_review=cls._frame_review(attempts, "first"),
            last_review=cls._frame_review(attempts, "last"),
            attempts=attempts,
        )

    def _checkpoint_keyframes(
        self,
        state: WorkflowState,
        shot: ShotState,
        mode: KeyframeMode,
        snapshot: dict[str, Any],
    ) -> None:
        snapshot = dict(snapshot)
        snapshot.setdefault(
            "committed_revision",
            shot.keyframes.committed_revision if shot.keyframes is not None else 0,
        )
        keyframes = self._keyframe_set(mode, snapshot)
        shot.keyframes = keyframes
        attempts = keyframes.attempts
        review = next(
            (
                ImageReview.model_validate(record["review"])
                for record in reversed(attempts)
                if record.get("review") is not None
            ),
            None,
        )
        latest_error = attempts[-1].get("error") if attempts else None
        if latest_error is None and review is not None and not review.accepted:
            latest_error = _review_failure(review)
        frame = attempts[-1].get("frame") if attempts else "first"
        state.pause = WorkflowPause(
            stage="last_frame" if frame == "last" else "first_frame",
            shot_id=shot.id,
            owner=shot.id,
            attempts=len(attempts),
            attempt_history=copy.deepcopy(attempts),
            review=review,
            error=latest_error,
        )
        self._save(state)

    @staticmethod
    def _invalidate_video(shot: ShotState) -> None:
        # Attempts are immutable provenance. Deselecting them and clearing the
        # current prompt makes them stale without destroying legacy history.
        shot.plan = None
        shot.storyboard_prompt = None
        shot.selected_attempt = None

    @classmethod
    def _clear_keyframes(cls, shot: ShotState) -> None:
        shot.keyframes = None
        cls._invalidate_video(shot)
        shot.status = "needs_keyframes"

    def _invalidate_frame_dependents(
        self,
        state: WorkflowState,
        source_ids: set[str],
        *,
        first_sources: set[str] | None = None,
    ) -> None:
        """Recursively clear reused frames whose predecessor was replaced."""
        invalidated = set(source_ids)
        pending = list(source_ids)
        while pending:
            source_id = pending.pop()
            for index, candidate in enumerate(state.shots):
                if candidate.id in invalidated or candidate.keyframes is None:
                    continue
                first_source = candidate.keyframes.first_source
                if first_source == "generated":
                    continue
                if first_sources is not None and first_source not in first_sources:
                    continue
                predecessor = self._predecessor(state, index, candidate)
                if predecessor is None or predecessor.id != source_id:
                    continue
                self._clear_keyframes(candidate)
                invalidated.add(candidate.id)
                pending.append(candidate.id)

    def _invalidate_reference_dependents(
        self, state: WorkflowState, reference_id: str
    ) -> None:
        invalidated = {
            shot.id
            for shot in state.shots
            if shot.keyframes is not None
            and reference_id in shot.keyframes.reference_image_ids
        }
        for shot in state.shots:
            if shot.id in invalidated:
                self._clear_keyframes(shot)
        self._invalidate_frame_dependents(state, invalidated)

    def _deselect_video(self, state: WorkflowState, shot: ShotState) -> None:
        if shot.selected_attempt is not None:
            self._invalidate_frame_dependents(
                state, {shot.id}, first_sources={"previous_video"}
            )
        shot.selected_attempt = None

    def _keyframe_success(
        self, state: WorkflowState, shot: ShotState
    ) -> WorkflowResult:
        state.pause = None
        gate = self.policy.after_keyframes(state, shot.id)
        state.gate = gate
        state.status = "awaiting_user" if gate is not None else "running"
        shot.status = "keyframes_reviewed" if gate is not None else "needs_prompt"
        self._save(state)
        return WorkflowResult(state=state, gate=gate)

    def _blocked_keyframe_source(
        self, state: WorkflowState, shot: ShotState, message: str
    ) -> WorkflowResult:
        pause = WorkflowPause(
            stage="first_frame",
            shot_id=shot.id,
            owner=shot.id,
            attempts=0,
            attempt_history=[],
            error=message,
        )
        state.status = "paused"
        state.pause = pause
        state.gate = self.policy.image_failure(state, pause)
        self._save(state)
        return WorkflowResult(state=state, gate=state.gate, pause=pause)

    @staticmethod
    def _predecessor(
        state: WorkflowState, index: int, shot: ShotState
    ) -> ShotState | None:
        if shot.continuity == "from_shot":
            return next((item for item in state.shots if item.id == shot.from_shot), None)
        if shot.continuity == "continue_previous" and index > 0:
            return state.shots[index - 1]
        return None

    @staticmethod
    def _selected_accepted_attempt(shot: ShotState) -> VideoAttempt | None:
        return next(
            (
                attempt
                for attempt in shot.attempts
                if attempt.attempt == shot.selected_attempt and attempt.accepted
            ),
            None,
        )

    async def _accepted_video_last_frame(
        self, state: WorkflowState, shot: ShotState
    ) -> Path | None:
        del state  # The attempt stores all source metadata; extraction is lazy.
        attempt = self._selected_accepted_attempt(shot)
        if attempt is None:
            return None
        for key in ("last_frame", "selected_last_frame", "selected_frame"):
            value = attempt.technical.get(key)
            if value and Path(value).is_file():
                return Path(value)
        if not attempt.clip or not Path(attempt.clip).is_file():
            return None
        # Older neutral states did not have a selected-frame field. Lazily create
        # the accepted attempt's immutable last-frame artifact.
        destination = self._shot_dir(shot) / f"attempt-{attempt.attempt:02d}-last.jpg"
        destination.parent.mkdir(parents=True, exist_ok=True)
        if not destination.is_file():
            await asyncio.to_thread(extract_last_frame, Path(attempt.clip), destination)
        attempt.technical["last_frame"] = str(destination)
        return destination

    async def _first_frame_dependency(
        self,
        state: WorkflowState,
        index: int,
        shot: ShotState,
        mode: KeyframeMode,
    ) -> tuple[FirstFrameSource, Path | None, str | None]:
        if shot.continuity == "hard_cut":
            return "generated", None, None
        predecessor = self._predecessor(state, index, shot)
        reference = predecessor.id if predecessor is not None else shot.from_shot
        source: FirstFrameSource = (
            "from_shot" if shot.continuity == "from_shot" else "previous"
        )
        generated_last = (
            predecessor.keyframes.last_frame
            if predecessor is not None and predecessor.keyframes is not None
            else None
        )
        if generated_last and Path(generated_last).is_file():
            return source, Path(generated_last), None
        try:
            video_last = (
                await self._accepted_video_last_frame(state, predecessor)
                if predecessor is not None
                else None
            )
        except Exception as exc:
            return (
                "previous_video",
                None,
                f"shot {shot.id!r} cannot continue from {reference!r}: "
                f"accepted video last frame extraction failed: {exc}",
            )
        if video_last is not None:
            return "previous_video", video_last, None
        return (
            "previous_video",
            None,
            f"shot {shot.id!r} cannot continue from {reference!r}: "
            "predecessor has no generated last keyframe or accepted video last frame",
        )

    def _curated_references(
        self, state: WorkflowState, shot: ShotState, reference_ids: list[str]
    ) -> list[ReferenceAsset]:
        by_id = {asset.id: asset for asset in state.references}
        unknown = [image_id for image_id in reference_ids if image_id not in by_id]
        if unknown:
            raise ImageStageError(
                f"shot {shot.id!r} names unknown reference id(s): "
                + ", ".join(unknown)
            )
        return [by_id[image_id] for image_id in reference_ids]

    async def generate_keyframes(
        self, state: WorkflowState, shot_id: str, mode: KeyframeMode
    ) -> WorkflowResult:
        """Plan and review one shot's fixed keyframes without advancing stages."""
        if mode not in {"first_last", "first_only"}:
            raise ImageStageError(f"unknown keyframe mode: {mode!r}")
        if mode == "first_only" and self.policy.auto_accept_video:
            raise ImageStageError("first_only is Studio-only; automation uses first_last")
        index, shot = self._find_shot(state, shot_id)
        if state.scene_plan is None:
            raise ImageStageError("scene plan is required before keyframes")
        original_keyframes = (
            shot.keyframes.model_copy(deep=True) if shot.keyframes is not None else None
        )
        previous_last = shot.keyframes.last_frame if shot.keyframes is not None else None
        source, first_frame, dependency_error = await self._first_frame_dependency(
            state, index, shot, mode
        )
        if dependency_error is not None:
            return self._blocked_keyframe_source(state, shot, dependency_error)

        state.status = "running"
        state.gate = None
        state.pause = None
        self._save(state)
        plan = await self.ports.keyframe_planner.plan_keyframes(
            shot=shot,
            scene_plan=state.scene_plan,
            references=state.references,
            first_frame_source=source,
        )
        references = self._curated_references(
            state, shot, list(plan.reference_image_ids)
        )
        context = self._keyframe_context(state, shot, source)
        shot_dir = self._shot_dir(shot)

        if mode == "first_last":
            try:
                asset = await generate_shot_keyframes(
                    shot_id=shot.id,
                    plan=plan,
                    shot_context=context,
                    references=references,
                    first_frame_source=source,
                    first_frame=first_frame,
                    out_dir=shot_dir,
                    director=self.ports.image_reviewer,
                    seedream=self.ports.image_generator,
                    threshold=self._threshold,
                    size=self._keyframe_size,
                    max_attempts=3,
                    on_progress=lambda snapshot: self._checkpoint_keyframes(
                        state, shot, mode, snapshot
                    ),
                )
            except ImageStagePaused as error:
                if original_keyframes is not None:
                    shot.keyframes = original_keyframes
                elif error.partial_keyframes is not None:
                    shot.keyframes = self._keyframe_set(mode, error.partial_keyframes)
                return self._paused(state, error, shot_id=shot.id)
            snapshot = asset.model_dump(mode="python")
        elif source == "generated":
            if not plan.first_frame_prompt:
                raise ImageStageError(
                    f"shot {shot.id!r} needs first_frame_prompt to generate "
                    "its first frame"
                )
            first_attempts: list[dict[str, Any]] = []

            def on_first_attempt(records: list[dict[str, Any]]) -> None:
                nonlocal first_attempts
                first_attempts = records
                self._checkpoint_keyframes(
                    state,
                    shot,
                    mode,
                    {
                        "first_frame": None,
                        "last_frame": None,
                        "first_source": "generated",
                        "last_source": "none",
                        "first_prompt": plan.first_frame_prompt,
                        "last_prompt": None,
                        "reference_image_ids": list(plan.reference_image_ids),
                        "attempts": [
                            {**record, "frame": "first"} for record in records
                        ],
                    },
                )

            try:
                generated_first, first_prompt, _review, first_attempts = (
                    await _generate_reviewed_image(
                        prompt=plan.first_frame_prompt,
                        reference_ids=list(plan.reference_image_ids),
                        reference_paths=[Path(asset.path) for asset in references],
                        out_dir=shot_dir,
                        stem="first",
                        director=self.ports.image_reviewer,
                        seedream=self.ports.image_generator,
                        threshold=self._threshold,
                        context={**context, "frame": "first"},
                        kind="first_frame",
                        stage="first_frame",
                        owner=shot.id,
                        max_attempts=3,
                        size=self._keyframe_size,
                        on_attempt=on_first_attempt,
                    )
                )
            except ImageStagePaused as error:
                if original_keyframes is not None:
                    shot.keyframes = original_keyframes
                return self._paused(state, error, shot_id=shot.id)
            snapshot = {
                "first_frame": generated_first,
                "last_frame": None,
                "first_source": "generated",
                "last_source": "none",
                "first_prompt": first_prompt,
                "last_prompt": None,
                "reference_image_ids": list(plan.reference_image_ids),
                "attempts": [
                    {**record, "frame": "first"} for record in first_attempts
                ],
            }
        else:
            # A reused first-only frame needs no new image generation/review.
            snapshot = {
                "first_frame": str(first_frame),
                "last_frame": None,
                "first_source": source,
                "last_source": "none",
                "first_prompt": None,
                "last_prompt": None,
                "reference_image_ids": list(plan.reference_image_ids),
                "attempts": [],
            }

        snapshot["committed_revision"] = (
            original_keyframes.committed_revision if original_keyframes is not None else 0
        ) + 1
        shot.keyframes = self._keyframe_set(mode, snapshot)
        self._deselect_video(state, shot)
        self._invalidate_video(shot)
        if mode == "first_last" or previous_last is not None:
            self._invalidate_frame_dependents(state, {shot.id})
        return self._keyframe_success(state, shot)

    async def retry_keyframe(
        self,
        state: WorkflowState,
        shot_id: str,
        frame: Literal["first", "last"],
    ) -> WorkflowResult:
        """Run one fresh image cycle while preserving the other fixed frame."""
        if frame not in {"first", "last"}:
            raise ImageStageError(f"unknown keyframe: {frame!r}")
        _index, shot = self._find_shot(state, shot_id)
        keyframes = shot.keyframes
        if keyframes is None:
            raise ImageStageError(f"shot {shot.id!r} has no keyframes to retry")
        original_keyframes = keyframes.model_copy(deep=True)
        if frame == "first" and keyframes.first_source != "generated":
            raise ImageStageError(
                f"shot {shot.id!r} reuses its first frame; retry the predecessor"
            )
        if frame == "last" and keyframes.mode != "first_last":
            raise ImageStageError(f"shot {shot.id!r} has no last keyframe to retry")
        prompt = keyframes.first_prompt if frame == "first" else keyframes.last_prompt
        if not prompt:
            raise ImageStageError(f"shot {shot.id!r} has no {frame} keyframe prompt")
        if frame == "last" and not keyframes.first_frame:
            raise ImageStageError("last keyframe retry requires the first keyframe")

        references = self._curated_references(
            state, shot, list(keyframes.reference_image_ids)
        )
        reference_paths = [Path(asset.path) for asset in references]
        if frame == "last":
            reference_paths.append(Path(keyframes.first_frame))
        context = self._keyframe_context(state, shot, keyframes.first_source)
        context["frame"] = frame
        if frame == "last":
            context["first_frame"] = keyframes.first_frame
        unaffected = [
            copy.deepcopy(record)
            for record in keyframes.attempts
            if record.get("frame") != frame
        ]
        state.status = "running"
        state.gate = None
        state.pause = None
        self._save(state)

        def on_attempt(records: list[dict[str, Any]]) -> None:
            snapshot = keyframes.model_dump(mode="python")
            snapshot["attempts"] = unaffected + [
                {**record, "frame": frame} for record in records
            ]
            self._checkpoint_keyframes(state, shot, keyframes.mode, snapshot)

        try:
            path, final_prompt, review, records = await _generate_reviewed_image(
                prompt=prompt,
                reference_ids=list(keyframes.reference_image_ids),
                reference_paths=reference_paths,
                out_dir=self._shot_dir(shot),
                stem=frame,
                director=self.ports.image_reviewer,
                seedream=self.ports.image_generator,
                threshold=self._threshold,
                context=context,
                kind=f"{frame}_frame",
                stage=f"{frame}_frame",
                owner=shot.id,
                max_attempts=3,
                size=self._keyframe_size,
                on_attempt=on_attempt,
            )
        except ImageStagePaused as error:
            shot.keyframes = original_keyframes
            return self._paused(state, error, shot_id=shot.id)

        updated = keyframes.model_copy(deep=True)
        setattr(updated, f"{frame}_frame", path)
        setattr(updated, f"{frame}_prompt", final_prompt)
        setattr(updated, f"{frame}_review", review)
        updated.attempts = unaffected + [
            {**record, "frame": frame} for record in records
        ]
        updated.committed_revision = keyframes.committed_revision + 1
        shot.keyframes = updated
        self._deselect_video(state, shot)
        self._invalidate_video(shot)
        if frame == "last":
            self._invalidate_frame_dependents(state, {shot.id})
        return self._keyframe_success(state, shot)

    # ------------------------------------------------------------- shot/video

    @staticmethod
    def _fixed_frame_plan(plan: ShotPlan, shot: ShotState) -> ShotPlan:
        keyframes = shot.keyframes
        if keyframes is None:
            return plan.model_copy(deep=True)
        return plan.model_copy(
            update={
                "mode": "i2v",
                "first_frame": keyframes.first_frame,
                "last_frame": (
                    keyframes.last_frame if keyframes.mode == "first_last" else None
                ),
                "hard_cut": shot.continuity == "hard_cut",
                "reference_images": [],
                "reference_videos": [],
                "reference_audios": [],
            }
        )

    @staticmethod
    def _require_complete_keyframes(shot: ShotState) -> None:
        keyframes = shot.keyframes
        if keyframes is None:
            return
        if not keyframes.first_frame:
            raise ImageStageError(
                f"shot {shot.id!r} requires a first keyframe before video"
            )
        if keyframes.mode == "first_last" and not keyframes.last_frame:
            raise ImageStageError(
                f"shot {shot.id!r} mode 'first_last' requires both first and last "
                "keyframes"
            )

    async def plan_shot(self, state: WorkflowState, shot_id: str) -> WorkflowResult:
        """Plan motion from the current fixed frames, with optional retry feedback."""
        index, shot = self._find_shot(state, shot_id)
        keyframes = shot.keyframes
        if state.scene_plan is None:
            raise ImageStageError("scene plan is required before shot planning")
        if keyframes is None or not keyframes.first_frame:
            raise ImageStageError(
                f"shot {shot.id!r} requires a first keyframe before shot planning"
            )
        self._require_complete_keyframes(shot)
        feedback = None
        if shot.attempts and shot.status in {"video_reviewed", "failed"}:
            review = shot.attempts[-1].review
            if review is not None and review.needs_prompt_revision:
                feedback = (
                    review.prompt_feedback
                    or "; ".join(review.issues)
                    or "Revise the prompt to address the review issues."
                )
        previous_shots = [
            self._shot_prompt_context(previous)
            for previous in state.shots[:index]
        ]
        previous = previous_shots[-1] if previous_shots else None
        result = await self.ports.shot_planner.plan_shot(
            shot=shot,
            scene_plan=state.scene_plan,
            first_frame=Path(keyframes.first_frame),
            last_frame=(
                Path(keyframes.last_frame)
                if keyframes.mode == "first_last" and keyframes.last_frame
                else None
            ),
            feedback=feedback,
            previous=previous,
            previous_shots=previous_shots,
        )
        shot.plan = self._fixed_frame_plan(result.plan, shot)
        shot.storyboard_prompt = result.storyboard_prompt or result.plan.prompt
        self._deselect_video(state, shot)
        shot.status = "prompt_ready"
        state.status = "running"
        state.gate = None
        state.pause = None
        self._save(state)
        return WorkflowResult(state=state)

    @staticmethod
    def _shot_prompt_context(shot: ShotState) -> dict[str, Any]:
        """Compact context from the preceding shot for continuity-aware prompts."""
        keyframes = shot.keyframes
        context: dict[str, Any] = {
            "id": shot.id,
            "continuity": shot.continuity,
            "from_shot": shot.from_shot,
            "shot_design": shot.shot_design,
            "prompt_brief": shot.prompt_brief,
            "plan_prompt": shot.plan.prompt if shot.plan is not None else None,
            "storyboard_prompt": shot.storyboard_prompt,
            "selected_attempt": shot.selected_attempt,
        }
        if keyframes is not None:
            context["keyframe_prompts"] = {
                "first": keyframes.first_prompt,
                "last": keyframes.last_prompt,
            }
            context["keyframe_reference_ids"] = list(
                keyframes.reference_image_ids
            )
            context["first_frame"] = keyframes.first_frame
            context["last_frame"] = keyframes.last_frame
        selected = next(
            (
                attempt
                for attempt in shot.attempts
                if attempt.attempt == shot.selected_attempt
            ),
            None,
        )
        if selected is not None:
            context["selected_attempt_review"] = (
                selected.review.model_dump(mode="json")
                if selected.review is not None
                else None
            )
        return context

    def _next_attempt_number(self, shot: ShotState) -> int:
        """Avoid persisted numbers and media retained after shot re-addition."""
        allocator = getattr(self.ports, "attempt_number_allocator", None)
        if allocator is not None:
            return int(allocator(shot))
        numbers = {attempt.attempt for attempt in shot.attempts}
        shot_dir = self._shot_dir(shot)
        if shot_dir.is_dir():
            for path in shot_dir.iterdir():
                match = re.match(r"^attempt-(\d+)(?:\.|-)", path.name)
                if match:
                    numbers.add(int(match.group(1)))
        return max(numbers, default=0) + 1

    async def generate_video(self, state: WorkflowState, shot_id: str) -> WorkflowResult:
        """Generate and inspect exactly one attempt; never review or auto-accept."""
        index, shot = self._find_shot(state, shot_id)
        if shot.plan is None:
            raise ImageStageError(f"shot {shot.id!r} requires a shot plan before video")
        self._require_complete_keyframes(shot)
        request = self._fixed_frame_plan(shot.plan, shot)
        attempt_no = self._next_attempt_number(shot)
        seed = int(getattr(self.ports, "base_seed", 1101)) + index * 100 + attempt_no
        clip_path = self._shot_dir(shot) / f"attempt-{attempt_no:02d}.mp4"
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        attempt = VideoAttempt(
            attempt=attempt_no,
            seed=seed,
            plan=request,
            storyboard_prompt=shot.storyboard_prompt,
        )
        shot.attempts.append(attempt)
        self._deselect_video(state, shot)
        shot.status = "needs_video"
        state.status = "running"
        state.gate = None
        state.pause = None
        self._save(state)
        try:
            generated = await self.ports.video_generator.generate_video(
                plan=request, clip_path=clip_path, seed=seed
            )
            if not generated.clip:
                raise ValueError("video generation returned no clip")
            attempt.clip = generated.clip
            attempt.task = generated.task
        except Exception as exc:
            attempt.error = str(exc)
            self._save(state)
            raise
        self._save(state)
        try:
            inspection = await self.ports.technical_inspector.inspect(
                state=state,
                shot=shot,
                clip=Path(attempt.clip),
                attempt=attempt_no,
            )
            attempt.contact_sheet = inspection.contact_sheet
            attempt.technical = dict(inspection.technical)
            attempt.technical_pass = inspection.technical_pass
        except Exception as exc:
            attempt.error = str(exc)
            self._save(state)
            raise
        self._save(state)
        return WorkflowResult(state=state)

    @staticmethod
    def _accept_attempt(shot: ShotState, selected: VideoAttempt) -> int | None:
        previous_selection = shot.selected_attempt
        for attempt in shot.attempts:
            attempt.accepted = attempt is selected
        shot.selected_attempt = selected.attempt
        if selected.plan is not None:
            shot.plan = selected.plan.model_copy(deep=True)
        shot.storyboard_prompt = selected.storyboard_prompt or shot.storyboard_prompt
        shot.status = "accepted"
        return previous_selection

    def _invalidate_changed_video_dependents(
        self,
        state: WorkflowState,
        shot: ShotState,
        previous_selection: int | None,
    ) -> None:
        if previous_selection not in {None, shot.selected_attempt}:
            self._invalidate_frame_dependents(
                state, {shot.id}, first_sources={"previous_video"}
            )

    @staticmethod
    def _require_current_attempt(shot: ShotState, attempt: VideoAttempt) -> None:
        # Legacy Studio attempts may omit their per-attempt plan. Every attempt
        # that has one must match the current plan, even after keyframes and the
        # current plan were cleared as part of reference invalidation.
        missing_new_flow_plan = shot.keyframes is not None and attempt.plan is None
        stale_plan = attempt.plan is not None and attempt.plan != shot.plan
        if missing_new_flow_plan or stale_plan:
            raise ImageStageError(
                f"shot {shot.id!r} attempt is stale; generate against the "
                "current shot state"
            )

    async def review_video(self, state: WorkflowState, shot_id: str) -> WorkflowResult:
        """Review the latest attempt and apply only the policy's acceptance rule."""
        _index, shot = self._find_shot(state, shot_id)
        attempt = shot.attempts[-1] if shot.attempts else None
        if attempt is None or not attempt.clip:
            raise ImageStageError(f"shot {shot.id!r} has no generated video to review")
        self._require_current_attempt(shot, attempt)
        try:
            review = await self.ports.video_reviewer.review_video(
                state=state, shot=shot, attempt=attempt
            )
        except Exception as exc:
            attempt.error = str(exc)
            self._save(state)
            raise
        attempt.review = review
        attempt.error = None
        eligible = bool(
            attempt.technical_pass
            and review.accepted
            and review.score >= self._threshold
        )
        gate = None
        if eligible and self.policy.auto_accept_video:
            previous_selection = self._accept_attempt(shot, attempt)
            self._invalidate_changed_video_dependents(
                state, shot, previous_selection
            )
            state.status = "running"
        elif (
            not eligible
            and self.policy.auto_accept_video
            and len(shot.attempts) >= int(getattr(self.ports, "max_retries", 2)) + 1
        ):
            attempt.accepted = False
            self._deselect_video(state, shot)
            shot.status = "failed"
            state.status = "failed"
        else:
            attempt.accepted = False
            self._deselect_video(state, shot)
            shot.status = "video_reviewed"
            gate = self.policy.after_video(state, shot.id)
            state.status = "awaiting_user" if gate is not None else "running"
        state.pause = None
        state.gate = gate
        self._save(state)
        return WorkflowResult(state=state, gate=gate)

    async def accept_video(self, state: WorkflowState, shot_id: str) -> WorkflowResult:
        """Explicitly accept the latest reviewed attempt, including legacy routes."""
        _index, shot = self._find_shot(state, shot_id)
        attempt = shot.attempts[-1] if shot.attempts else None
        if attempt is None or not attempt.clip:
            raise ImageStageError(f"shot {shot.id!r} has no video attempt to accept")
        self._require_current_attempt(shot, attempt)
        review = attempt.review
        if not attempt.technical_pass:
            raise ImageStageError(
                f"shot {shot.id!r} attempt failed the technical gate"
            )
        if review is None or not review.accepted or review.score < self._threshold:
            raise ImageStageError(
                f"shot {shot.id!r} attempt was rejected or scored below "
                f"{self._threshold}"
            )
        previous_selection = self._accept_attempt(shot, attempt)
        self._invalidate_changed_video_dependents(state, shot, previous_selection)
        state.status = "running"
        state.gate = None
        state.pause = None
        self._save(state)
        return WorkflowResult(state=state)

    async def mix(self, state: WorkflowState) -> WorkflowResult:
        """Mix selected accepted attempts, including shots on legacy routes."""
        for shot in state.shots:
            if self._selected_accepted_attempt(shot) is None:
                raise ImageStageError(
                    f"shot {shot.id!r} has no selected accepted video attempt"
                )
        out_path = Path(self.ports.out_dir) / "master.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        await self.ports.mixer.mix(state=state, out_path=out_path)
        state.status = "complete"
        state.gate = None
        state.pause = None
        self._save(state)
        return WorkflowResult(state=state)
