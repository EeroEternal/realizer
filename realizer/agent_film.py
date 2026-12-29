"""Agent-driven screenplay film pipeline.

``AgentFilmRunner`` is the automatic host of the shared film workflow engine.
It owns provider lifetimes, the legacy command-line interface and the existing
``report.json``/``shot-NNN`` output layout. The engine owns stage transitions,
image retries, fixed keyframes, video review and acceptance policy.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import re
import time
from dataclasses import asdict
from pathlib import Path
from types import SimpleNamespace
from typing import Any, Sequence

from .agent import AgentDirector
from .config import Settings
from .film_mix import mix
from .film_performance import analyze as analyze_performance
from .film_project import Actor, Blocking, Project as FilmProject, Sound, Speech
from .film_project import Shot as FilmShot
from .film_references import (
    ImageStageError,
    KeyframePlan,
    ReferenceAsset,
    ReferencePlan,
    keyframe_ratio,
    keyframe_size,
)
from .h3 import H3Error, build_h3, clamp_plan
from .media import MediaError, extract_last_frame
from .scene import PlanShot, ScriptPlan, ShotReview
from .seedream import SeedreamClient
from .studio import ShotQualityReport, inspect_clip
from .workflow.adapters import (
    AgentImageReviewer,
    AgentKeyframePlanner,
    AgentReferencePlanner,
    AgentScenePlanner,
    AgentVideoReviewer,
    InspectionAdapter,
    MixAdapter,
    RunStoreAdapter,
    SeedreamImageGenerator,
    VideoAdapter,
)
from .workflow.engine import WorkflowEngine
from .workflow.models import (
    ShotPlanResult,
    ShotState,
    VideoAttempt,
    WorkflowPause,
    WorkflowState,
)
from .workflow.policies import AutoPolicy, technical_pass as _technical_pass
from .world import Character, DirectorDecision, ShotPlan, WorldState

log = logging.getLogger(__name__)

# Video backends that can generate between a first and a last frame (fl2va).
_FL2VA_PROVIDERS = frozenset({"seedance", "sand", "minimax", "mock"})


class AgentFilmError(RuntimeError):
    pass


class AgentFilmPaused(AgentFilmError):
    """An image stage exhausted its reviews; the run is paused, not failed."""

    def __init__(self, message: str, *, pause: dict[str, Any]) -> None:
        super().__init__(message)
        self.pause = pause


def _provider_supports_fl2va(settings: Settings) -> bool:
    """Return whether the configured provider supports first+last-frame video."""
    return (settings.h3_provider or "").strip().lower() in _FL2VA_PROVIDERS


def save_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _combine_feedback(current: str | None, extra: str) -> str:
    current = (current or "").strip()
    extra = extra.strip()
    if current and extra:
        return current + "\n" + extra
    return current or extra


def _review_policy(score_threshold: float) -> dict[str, Any]:
    return {
        "accept_score_min": score_threshold,
        "verify_audio_content": False,
        "verify_screen_text_exact": False,
        "technical_gate_mandatory": True,
        "note": (
            "Accept only when the technical gate passed and the visual take "
            "matches the shot brief. Ignore unreadable small screen text and "
            "audio/dialogue content in this version; those are post-production."
        ),
    }


def _technical_payload(report: ShotQualityReport) -> dict[str, Any]:
    """Retain ProjectService's legacy technical-review serialization."""
    data = asdict(report)
    return {
        "name": data["name"],
        "passed": data["passed"],
        "video_duration_s": data["video_duration_s"],
        "audio_duration_s": data["audio_duration_s"],
        "av_sync_drift_s": data["av_sync_drift_s"],
        "mean_luma": data["mean_luma"],
        "motion_score": data["motion_score"],
        "seam_psnr_db": data["seam_psnr_db"],
        "notes": data["notes"],
        "lighting": data["lighting"],
        "has_audio": data["audio_duration_s"] > 0,
    }


async def _create_task(client: Any, plan: ShotPlan, *, seed: int, provider: str) -> str:
    """Retain ProjectService's provider-specific H3 create boundary."""
    if provider in {"mock", "omni"}:
        return await client.create(plan, seed=seed)
    return await client.create(plan)


def _check_reference_coverage(
    plan: ScriptPlan, reference_plan: ReferencePlan
) -> None:
    """Require at least one reference for every script character and scene."""
    expected_characters = {item.id for item in plan.characters}
    planned_characters = {item.character_id for item in reference_plan.characters}
    invented_characters = sorted(planned_characters - expected_characters)
    if invented_characters:
        raise AgentFilmError(
            "reference plan contains invented character views: "
            + ", ".join(invented_characters)
        )
    missing_characters = [
        item.id for item in plan.characters if item.id not in planned_characters
    ]
    if missing_characters:
        raise AgentFilmError(
            "reference plan is missing required character views: "
            + ", ".join(missing_characters)
        )
    expected_scenes = set(range(len(plan.scenes)))
    planned_scenes = {item.scene_index for item in reference_plan.scenes}
    invented_scenes = sorted(planned_scenes - expected_scenes)
    if invented_scenes:
        raise AgentFilmError(
            "reference plan contains unexpected scene images: "
            + ", ".join(str(index) for index in invented_scenes)
        )
    missing_scenes = [
        str(index)
        for index, _ in enumerate(plan.scenes)
        if index not in planned_scenes
    ]
    if missing_scenes:
        raise AgentFilmError(
            "reference plan is missing required scene images: "
            + ", ".join(missing_scenes)
        )


def _curate_keyframe_plan(
    *,
    shot: ShotState,
    keyframe_plan: KeyframePlan,
    references: list[ReferenceAsset],
) -> KeyframePlan:
    """Retain Agent selections and add the shot's required visual anchors."""
    by_id = {asset.id: asset for asset in references}
    selected_ids = list(dict.fromkeys(keyframe_plan.reference_image_ids))
    unknown = [image_id for image_id in selected_ids if image_id not in by_id]
    if unknown:
        raise AgentFilmError(
            f"shot {shot.id} names unknown keyframe reference id(s): "
            + ", ".join(unknown)
        )

    required_owners = [("character", owner) for owner in shot.characters]
    required_owners.append(("scene", str(shot.scene_index)))
    for kind, owner in required_owners:
        selected = [by_id[image_id] for image_id in selected_ids]
        if any(asset.kind == kind and asset.owner == owner for asset in selected):
            continue
        required = next(
            (
                asset
                for asset in references
                if asset.kind == kind and asset.owner == owner
            ),
            None,
        )
        if required is None:
            raise AgentFilmError(
                f"shot {shot.id} has no {kind} reference for {owner!r}"
            )
        selected_ids.append(required.id)

    keyframe_plan.reference_image_ids = selected_ids
    return keyframe_plan


class _AutomationReferencePlanner(AgentReferencePlanner):
    async def plan_references(self, plan: ScriptPlan) -> ReferencePlan:
        reference_plan = await super().plan_references(plan)
        _check_reference_coverage(plan, reference_plan)
        return reference_plan


class _AutomationKeyframePlanner(AgentKeyframePlanner):
    async def plan_keyframes(
        self,
        *,
        shot: ShotState,
        scene_plan: ScriptPlan,
        references: Sequence[ReferenceAsset],
        first_frame_source: str,
    ) -> KeyframePlan:
        plan = await super().plan_keyframes(
            shot=shot,
            scene_plan=scene_plan,
            references=references,
            first_frame_source=first_frame_source,
        )
        return _curate_keyframe_plan(
            shot=shot, keyframe_plan=plan, references=list(references)
        )


def _legacy_shot_context(
    scene_plan: ScriptPlan,
    shot: ShotState,
    *,
    feedback: str | None,
    first_frame: Path | None,
    last_frame: Path | None,
    previous: dict[str, Any] | None = None,
    previous_shots: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    scene = scene_plan.scenes[shot.scene_index]
    characters = {item.id: item for item in scene_plan.characters}
    first_source = (
        shot.keyframes.first_source if shot.keyframes is not None else "generated"
    )
    context: dict[str, Any] = {
        "shot_id": shot.id,
        "scene_heading": scene.heading,
        "beat": shot.beat,
        "characters": list(shot.characters),
        "character_details": [
            characters[character_id].model_dump(mode="json")
            for character_id in shot.characters
        ],
        "scene": scene.model_dump(mode="json"),
        "duration": shot.duration,
        "dialogue": list(shot.dialogue),
        "screen_text": list(shot.screen_text),
        "shot_design": shot.shot_design,
        "prompt_brief": shot.prompt_brief,
        "continuity": shot.continuity,
        "from_shot": shot.from_shot,
        "first_frame_source": first_source,
        "effective_video_mode": "fl2va",
        "prompt_feedback": feedback,
        "first_frame": str(first_frame) if first_frame is not None else None,
        "last_frame": str(last_frame) if last_frame is not None else None,
    }
    if previous is not None:
        context["previous_shot"] = previous
    if previous_shots:
        context["previous_shots"] = previous_shots
    return context


class _AutomationShotPlanner:
    """Keep the legacy per-scene WorldState lifecycle around engine planning."""

    def __init__(self, runner: Any, scene_plan: ScriptPlan) -> None:
        self.runner = runner
        self.scene_plan = scene_plan
        self.world: WorldState | None = None
        self.scene_index: int | None = None
        self.carry_narrative = ""
        self.previous_shot_id: str | None = None
        self.selected_clips: dict[str, Path] = {}
        self.decisions: dict[str, DirectorDecision] = {}

    def _world_for(self, shot: ShotState, first_frame: Path | None) -> WorldState:
        scene = self.scene_plan.scenes[shot.scene_index]
        if self.world is None or self.scene_index != shot.scene_index:
            self.world = WorldState(
                location=scene.location or "unspecified location",
                time_of_day=scene.time_of_day or "night",
                weather=scene.weather or "clear",
                objects=list(scene.objects),
                narrative=self.carry_narrative,
            )
            self.world.continuity.style = (
                self.runner.style or scene.style or self.world.continuity.style
            )
            self.world.characters = list(
                self.runner._characters(self.scene_plan).values()
            )
            self.scene_index = shot.scene_index
        reference = (
            self.previous_shot_id
            if shot.continuity == "continue_previous"
            else shot.from_shot
            if shot.continuity == "from_shot"
            else None
        )
        base_clip = self.selected_clips.get(reference) if reference else None
        continuity_frame = (
            first_frame if shot.continuity != "hard_cut" else None
        )
        self.world.continuity.last_frame = (
            str(continuity_frame) if continuity_frame is not None else None
        )
        self.world.continuity.last_clip = str(base_clip) if base_clip else None
        return self.world

    async def plan_shot(
        self,
        *,
        shot: ShotState,
        scene_plan: ScriptPlan,
        first_frame: Path | None,
        last_frame: Path | None,
        feedback: str | None = None,
        previous: dict[str, Any] | None = None,
        previous_shots: list[dict[str, Any]] | None = None,
    ) -> ShotPlanResult:
        planned_shot = PlanShot.model_validate(
            shot.model_dump(include=set(PlanShot.model_fields))
        )
        world = self._world_for(shot, first_frame)
        context = _legacy_shot_context(
            scene_plan,
            shot,
            feedback=feedback,
            first_frame=first_frame,
            last_frame=last_frame,
            previous=previous,
            previous_shots=previous_shots,
        )
        frames = (
            [first_frame, last_frame]
            if first_frame is not None and last_frame is not None
            else None
        )
        decision, plan = await self.runner._plan_for_shot(
            world,
            planned_shot,
            planned_shot.prompt_brief.strip() or planned_shot.beat,
            context,
            first_frame,
            last_frame,
            frames,
        )
        self.decisions[shot.id] = decision
        return ShotPlanResult(
            plan=plan,
            storyboard_prompt=decision.storyboard_prompt or plan.prompt,
        )

    def accepted(self, shot_id: str, last_frame: Path, clip: Path) -> None:
        assert self.world is not None
        self.decisions[shot_id].patch.apply(self.world)
        self.world.touch()
        self.world.continuity.last_frame = str(last_frame)
        self.world.continuity.last_clip = str(clip)
        self.carry_narrative = self.world.narrative
        self.selected_clips[shot_id] = clip
        self.previous_shot_id = shot_id


class _AutomationVideoReviewer(AgentVideoReviewer):
    """Preserve automation's exact review inputs around the neutral attempt."""

    _TECHNICAL_KEYS = (
        "name",
        "passed",
        "video_duration_s",
        "audio_duration_s",
        "av_sync_drift_s",
        "mean_luma",
        "motion_score",
        "seam_psnr_db",
        "notes",
        "lighting",
        "has_audio",
    )

    async def review_video(
        self,
        *,
        state: WorkflowState,
        shot: ShotState,
        attempt: VideoAttempt,
    ) -> ShotReview:
        if not attempt.clip:
            raise ValueError("video review requires an attempt clip")
        plan = attempt.plan or shot.plan
        if plan is None:
            raise ValueError(f"video review for {shot.id!r} requires a shot plan")
        raw_technical = dict(attempt.technical)
        performance = raw_technical.pop("performance", None)
        feedback = raw_technical.pop("prompt_feedback", None)
        first_frame = Path(plan.first_frame) if plan.first_frame else None
        last_frame = Path(plan.last_frame) if plan.last_frame else None
        context = _legacy_shot_context(
            state.scene_plan,
            shot,
            feedback=feedback,
            first_frame=first_frame,
            last_frame=last_frame,
        )
        if performance is not None:
            context["performance"] = performance
        technical = {
            key: raw_technical[key]
            for key in self._TECHNICAL_KEYS
            if key in raw_technical
        }
        return await self.director.review_shot(
            video_path=Path(attempt.clip),
            shot_context=context,
            plan_prompt=plan.prompt,
            storyboard_prompt=(
                attempt.storyboard_prompt or shot.storyboard_prompt or plan.prompt
            ),
            technical=technical,
            contact_sheet=Path(attempt.contact_sheet) if attempt.contact_sheet else None,
            first_frame=first_frame,
            policy=self.policy,
            attempt=attempt.attempt,
        )


class _AutomationInspector(InspectionAdapter):
    async def inspect(self, **kwargs: Any):
        try:
            result = await super().inspect(**kwargs)
        except Exception as exc:
            attempt = kwargs["attempt"]
            raise MediaError(
                f"inspection failed for attempt {attempt}: {exc}"
            ) from exc
        if not result.contact_sheet:
            raise AgentFilmError("inspect_clip returned no contact sheet")
        return result


class _AutomationEngine(WorkflowEngine):
    """Map neutral shot ids to automation's existing numbered directories."""

    def __init__(self, ports: Any, policy: AutoPolicy) -> None:
        self.shot_directories: dict[str, str] = {}
        super().__init__(ports, policy)

    def _shot_dir(self, shot: ShotState) -> Path:
        directory = self.shot_directories.get(shot.id)
        if directory is None:
            return super()._shot_dir(shot)
        return Path(self.ports.out_dir) / directory


class _AutomationRunStore(RunStoreAdapter):
    """Persist canonical state plus the legacy report's host-owned metadata."""

    def __init__(self, out: Path, **kwargs: Any) -> None:
        super().__init__(out, **kwargs)
        self.shot_directories: dict[str, str] = {}
        self.selected_last_frames: dict[str, str] = {}
        self.shot_errors: dict[str, str] = {}
        self.uncertain_attempts: dict[str, dict[int, bool]] = {}
        self.timeline: dict[str, Any] | None = None
        self.master: dict[str, Any] | None = None
        self.sound_warning: str | None = None
        self.error: str | None = None
        self.master_validated = False
        self.report: dict[str, Any] = {}

    def save(
        self,
        state: WorkflowState,
        *,
        pause: WorkflowPause | dict[str, Any] | None = None,
        error: str | None = None,
        timeline: dict[str, Any] | None = None,
        master: dict[str, Any] | None = None,
        selected_last_frames: dict[str, str] | None = None,
        shot_errors: dict[str, str] | None = None,
        uncertain_attempts: dict[str, dict[int, bool]] | None = None,
        sound_warning: str | None = None,
    ) -> None:
        if selected_last_frames:
            self.selected_last_frames.update(selected_last_frames)
        if shot_errors:
            self.shot_errors.update(shot_errors)
        if uncertain_attempts:
            for shot_id, attempts in uncertain_attempts.items():
                self.uncertain_attempts.setdefault(shot_id, {}).update(attempts)
        if timeline is not None:
            self.timeline = timeline
        if master is not None:
            self.master = master
        if sound_warning is not None:
            self.sound_warning = sound_warning
        if error is not None:
            self.error = error
        terminal_pause = (pause or state.pause) if state.status == "paused" else None
        persisted_state = state
        if state.status == "complete" and not self.master_validated:
            # WorkflowEngine.mix marks its stage complete before the host's
            # master inspection. Do not publish a completed run prematurely.
            persisted_state = state.model_copy(deep=True, update={"status": "running"})
        super().save(
            persisted_state,
            pause=terminal_pause,
            error=self.error,
            timeline=self.timeline,
            master=self.master,
            selected_last_frames=self.selected_last_frames,
            shot_errors=self.shot_errors,
            uncertain_attempts=self.uncertain_attempts,
            sound_warning=self.sound_warning,
        )
        self.report = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        neutral_shots = {shot.id: shot for shot in state.shots}
        for record in self.report["shots"]:
            shot = neutral_shots[record["shot_id"]]
            selection_ready = (
                shot.status == "accepted" and shot.id in self.selected_last_frames
            )
            record["status"] = (
                shot.status
                if shot.status == "failed" or selection_ready
                else "planning"
            )
            record["effective_video_mode"] = "fl2va"
            if not selection_ready:
                record.pop("selected_attempt", None)
                record.pop("selected", None)
        save_json(self.out / "report.json", self.report)
        if state.scene_plan is not None:
            save_json(self.out / "scene_plan.json", self.report["scene_plan"])
        for shot in self.report["shots"]:
            directory = self.shot_directories.get(shot["shot_id"])
            if directory is not None:
                save_json(self.out / directory / "shot.json", shot)


class AgentFilmRunner:
    """Plan, generate, review and assemble a film from a screenplay."""

    def __init__(
        self,
        settings: Settings,
        out: Path,
        *,
        director: Any | None = None,
        h3: Any | None = None,
        seedream: Any | None = None,
        max_retries: int = 2,
        score_threshold: float = 60.0,
        base_seed: int = 1101,
        max_shots: int = 10,
        style: str | None = None,
        sound: bool = False,
        music: str = "off",
        performance: bool = False,
        performance_model: Path | None = None,
    ) -> None:
        self.settings = settings
        self.out = Path(out)
        self.director = director
        self.h3 = h3
        self.seedream = seedream
        self.max_retries = max(0, int(max_retries))
        self.score_threshold = float(score_threshold)
        self.base_seed = int(base_seed)
        self.max_shots = int(max_shots)
        self.style = style
        self.sound = bool(sound or music != "off")
        self.music = music
        self.performance = bool(performance)
        self.performance_model = Path(performance_model or "data/models/face.task")
        self._h3_owned = h3 is None
        self._seedream_owned = seedream is None
        self.report: dict[str, Any] = {}

    def _save_report(self) -> None:
        save_json(self.out / "report.json", self.report)

    @staticmethod
    def _plan_shots(plan: ScriptPlan) -> list[PlanShot]:
        return [shot for scene in plan.scenes for shot in scene.shots]

    def _film_actors(self, plan: ScriptPlan) -> dict[str, Actor]:
        actors: dict[str, Actor] = {}
        for item in plan.characters:
            actors[item.id] = Actor(
                appearance=item.appearance or item.name or item.id,
                costume=item.costume,
            )
        return actors

    def _speech_lines(
        self,
        plan_shot: PlanShot,
        actors: dict[str, Actor],
        characters: list[Any],
        duration: int,
    ) -> list[Speech]:
        lookup: dict[str, str] = {}
        for item in characters:
            lookup[item.id] = item.id
            if item.name:
                lookup[item.name] = item.id
        lines: list[Speech] = []
        start = 0.3
        for raw in plan_shot.dialogue:
            raw = str(raw or "").strip()
            if not raw:
                continue
            match = re.match(r"^([^：:]{1,40})[：:]\s*(.+)$", raw)
            speaker = match.group(1) if match else ""
            text = match.group(2).strip() if match else raw
            actor = next(
                (actor_id for name, actor_id in lookup.items() if name and name in speaker),
                None,
            )
            if actor is None and plan_shot.characters:
                actor = plan_shot.characters[0]
            if actor not in actors or not re.search(r"[一-鿿]", text):
                continue
            if start >= duration:
                break
            lines.append(Speech(actor=actor, text=text[:120], start=round(start, 2)))
            start += max(1.0, len(text) / 4.5) + 0.2
        return lines

    def _build_film(
        self, plan: ScriptPlan, selected_shots: list[FilmShot], *, with_sound: bool
    ) -> FilmProject:
        """Compatibility wrapper for the existing sound-project unit boundary."""
        shots = [shot.model_copy(deep=True) for shot in selected_shots]
        if not with_sound:
            return FilmProject(
                title=self.report.get("title") or plan.title or "Untitled",
                seed=self.base_seed,
                shots=shots,
            )
        actors = self._film_actors(plan)
        plan_shots = self._plan_shots(plan)
        for film_shot, plan_shot in zip(shots, plan_shots, strict=True):
            film_shot.dialogue = self._speech_lines(
                plan_shot, actors, plan.characters, film_shot.duration
            )
            if film_shot.dialogue:
                film_shot.cast = {line.actor: Blocking() for line in film_shot.dialogue}
        voices = {
            item.id: (index * 17) % 174 for index, item in enumerate(plan.characters)
        }
        return FilmProject(
            title=self.report.get("title") or plan.title or "Untitled",
            seed=self.base_seed,
            actors=actors,
            shots=shots,
            sound=Sound(voices=voices, music=self.music),
            export_dialogue=True,
            duck_music=self.music != "off",
        )

    def _characters(self, plan: ScriptPlan) -> dict[str, Character]:
        """Retain the Studio replan caller's character-description conversion."""
        characters: dict[str, Character] = {}
        for item in plan.characters:
            parts = [f"{item.name}（{item.gender or '未指定性别'}，{item.age or '年龄未指定'}）"]
            if item.appearance:
                parts.append(item.appearance)
            if item.costume:
                parts.append(f"服装：{item.costume}")
            if item.notes:
                parts.append(item.notes)
            characters[item.id] = Character(id=item.id, description="；".join(parts))
        return characters

    async def _plan_for_shot(
        self,
        world: WorldState,
        shot: PlanShot,
        intent: str,
        shot_context: dict[str, Any],
        first_frame: Path | None,
        last_frame: Path | None = None,
        keyframe_paths: list[Path] | None = None,
    ) -> Any:
        """Retain the legacy Studio replan boundary used by ProjectService."""
        assert self.director is not None
        has_keyframes = keyframe_paths is not None
        if has_keyframes and (
            first_frame is None or last_frame is None or len(keyframe_paths) != 2
        ):
            raise AgentFilmError(
                f"shot {shot.id} fl2va planning requires first and last keyframes"
            )
        feedback = shot_context.get("prompt_feedback")
        last_exc: BaseException | None = None
        for attempt in range(2):
            ctx = dict(shot_context)
            ctx["prompt_feedback"] = feedback
            context: dict[str, Any] = {"shot_context": ctx}
            if keyframe_paths is not None:
                context["keyframe_paths"] = [str(path) for path in keyframe_paths]
            try:
                decision: DirectorDecision = await self.director.plan_shot(
                    world, intent, context=context
                )
            except Exception as exc:
                last_exc = exc
                if attempt == 1:
                    break
                feedback = _combine_feedback(
                    feedback,
                    "The previous plan reply failed: "
                    f"{exc}. Return only valid JSON and follow the shot context.",
                )
                continue

            if has_keyframes:
                plan = decision.plan.model_copy(
                    update={
                        "mode": "i2v",
                        "first_frame": str(first_frame),
                        "last_frame": str(last_frame),
                        "hard_cut": shot.continuity == "hard_cut",
                        "reference_images": [],
                        "reference_videos": [],
                        "reference_audios": [],
                    }
                )
                if self.settings.h3_provider == "sand":
                    plan.ratio = keyframe_ratio(self.settings)
            elif first_frame is not None:
                plan = decision.plan.model_copy(
                    update={
                        "mode": "i2v",
                        "first_frame": str(first_frame),
                        "hard_cut": False,
                    }
                )
            else:
                plan = decision.plan.model_copy(
                    update={"mode": "t2v", "first_frame": None, "hard_cut": True}
                )
            plan = clamp_plan(plan, self.settings)
            if has_keyframes:
                plan.mode = "i2v"
                plan.first_frame = str(first_frame)
                plan.last_frame = str(last_frame)
                plan.hard_cut = shot.continuity == "hard_cut"
                if self.settings.h3_provider == "sand":
                    plan.ratio = keyframe_ratio(self.settings)
            decision.plan = plan
            shot_context["prompt_feedback"] = feedback
            return decision, plan
        raise AgentFilmError(f"plan_shot failed for {shot.id}: {last_exc}") from last_exc

    def _paused_report(
        self,
        store: _AutomationRunStore,
        state: WorkflowState,
        pause: WorkflowPause,
        current_shot: ShotState | None,
    ) -> dict[str, Any]:
        shot_errors: dict[str, str] = {}
        if current_shot is not None:
            current_shot.status = "failed"
            message = pause.error or f"{pause.stage} image stage paused"
            shot_errors[current_shot.id] = f"AgentFilmPaused: {message}"
        store.save(state, pause=pause, shot_errors=shot_errors)
        self.report = store.report
        return self.report

    async def run(self, script: str, *, title: str | None = None) -> dict[str, Any]:
        if not script.strip():
            raise AgentFilmError("screenplay is empty")
        if self.out.exists():
            raise AgentFilmError(f"output directory already exists: {self.out}")
        self.out.mkdir(parents=True, exist_ok=False)
        (self.out / "script.txt").write_text(script, encoding="utf-8")
        self.report = {
            "title": title or "Untitled",
            "provider": self.settings.h3_provider,
            "script": script,
            "status": "planning",
            "created_at": time.time(),
            "shots": [],
            "scene_plan": None,
            "references": None,
        }
        self._save_report()
        created_at = self.report["created_at"]
        state = WorkflowState(project_id=self.out.name, title=title or "Untitled")
        store = _AutomationRunStore(
            self.out,
            provider=self.settings.h3_provider,
            script=script,
            created_at=created_at,
        )
        store.report = self.report
        current_shot: ShotState | None = None
        try:
            if not _provider_supports_fl2va(self.settings):
                raise AgentFilmError(
                    f"provider {self.settings.h3_provider!r} does not support "
                    "fl2va (first and last frame) generation; use seedance, "
                    "sand, minimax, or mock"
                )
            if self.director is None:
                self.director = AgentDirector(self.settings)
            if self.seedream is None:
                self.seedream = SeedreamClient(self.settings)

            ports = SimpleNamespace(
                scene_planner=AgentScenePlanner(self.director),
                reference_planner=_AutomationReferencePlanner(self.director),
                image_generator=SeedreamImageGenerator(self.seedream),
                image_reviewer=AgentImageReviewer(self.director),
                keyframe_planner=_AutomationKeyframePlanner(self.director),
                shot_planner=None,
                video_generator=None,
                video_reviewer=_AutomationVideoReviewer(
                    self.director, policy=_review_policy(self.score_threshold)
                ),
                technical_inspector=_AutomationInspector(
                    self.settings,
                    performance=self.performance,
                    performance_model=self.performance_model,
                    inspector=inspect_clip,
                    performance_analyzer=analyze_performance,
                ),
                mixer=None,
                store=store,
                out_dir=self.out,
                threshold=self.score_threshold,
                keyframe_size=keyframe_size(self.settings),
                base_seed=self.base_seed,
                max_retries=self.max_retries,
            )
            engine = _AutomationEngine(ports, AutoPolicy())
            constraints = {
                "max_shots": self.max_shots,
                "min_duration_s": 4,
                "max_duration_s": 12,
                "style": self.style or "",
                "acceptance": (
                    "visual + technical; exact on-screen text and dialogue "
                    "audio are handled in post-production"
                ),
            }
            await engine.plan_scene(state, script, constraints=constraints)
            result = await engine.prepare_references(state)
            if result.pause is not None:
                return self._paused_report(store, state, result.pause, None)

            shot_planner = _AutomationShotPlanner(self, state.scene_plan)
            ports.shot_planner = shot_planner
            if self.h3 is None:
                self.h3 = build_h3(self.settings)
            ports.video_generator = VideoAdapter(self.settings, client=self.h3)
            timelines: list[dict[str, Any]] = []

            def record_mix(*args: Any) -> dict[str, Any]:
                timeline = mix(*args)
                timelines.append(timeline)
                return timeline

            mix_adapter = MixAdapter(
                sound=self.sound,
                music=self.music,
                base_seed=self.base_seed,
                mixer=record_mix,
            )
            ports.mixer = mix_adapter

            shot_index = 0
            for scene_index, scene in enumerate(state.scene_plan.scenes):
                for planned_shot in scene.shots:
                    shot_index += 1
                    current_shot = ShotState(
                        **planned_shot.model_dump(), scene_index=scene_index
                    )
                    state.shots.append(current_shot)
                    directory = f"shot-{shot_index:03}"
                    engine.shot_directories[current_shot.id] = directory
                    store.shot_directories[current_shot.id] = directory
                    (self.out / directory).mkdir()
                    store.save(state)

                    result = await engine.generate_keyframes(
                        state, current_shot.id, "first_last"
                    )
                    if result.pause is not None:
                        return self._paused_report(
                            store, state, result.pause, current_shot
                        )
                    await engine.plan_shot(state, current_shot.id)
                    prompt_feedback: str | None = None

                    while True:
                        try:
                            await engine.generate_video(state, current_shot.id)
                        except H3Error as exc:
                            attempt = current_shot.attempts[-1]
                            uncertain = bool(getattr(exc, "uncertain", False))
                            store.save(
                                state,
                                uncertain_attempts={
                                    current_shot.id: {attempt.attempt: uncertain}
                                },
                            )
                            if uncertain:
                                raise AgentFilmError(
                                    f"shot {current_shot.id}: H3 task uncertain; "
                                    "stopping to avoid duplicate generation"
                                ) from exc
                            if attempt.attempt > self.max_retries:
                                raise AgentFilmError(
                                    f"shot {current_shot.id}: H3 failed after "
                                    f"{attempt.attempt} attempts: {exc}"
                                ) from exc
                            prompt_feedback = None
                            continue
                        except MediaError as exc:
                            attempt = current_shot.attempts[-1]
                            store.save(state)
                            if attempt.attempt > self.max_retries:
                                raise AgentFilmError(
                                    f"shot {current_shot.id}: inspection failed after "
                                    f"{attempt.attempt} attempts: {exc}"
                                ) from exc
                            prompt_feedback = None
                            continue

                        attempt = current_shot.attempts[-1]
                        attempt.technical["prompt_feedback"] = prompt_feedback
                        store.save(state)
                        await engine.review_video(state, current_shot.id)
                        if current_shot.selected_attempt is not None:
                            selected = next(
                                item
                                for item in current_shot.attempts
                                if item.attempt == current_shot.selected_attempt
                            )
                            selected_clip = Path(selected.clip)
                            last_frame = await asyncio.to_thread(
                                extract_last_frame,
                                selected_clip,
                                self.out / directory / "selected-last.jpg",
                            )
                            shot_planner.accepted(
                                current_shot.id, last_frame, selected_clip
                            )
                            store.save(
                                state,
                                selected_last_frames={
                                    current_shot.id: str(last_frame)
                                },
                            )
                            break
                        if state.status == "failed":
                            review = current_shot.attempts[-1].review
                            raise AgentFilmError(
                                f"shot {current_shot.id}: no accepted take after "
                                f"{len(current_shot.attempts)} attempts; "
                                f"review={review.issues if review else None}"
                            )
                        review = current_shot.attempts[-1].review
                        if review is not None and review.needs_prompt_revision:
                            prompt_feedback = (
                                review.prompt_feedback
                                or "; ".join(review.issues)
                                or "Revise the prompt to address the review issues."
                            )
                            await engine.plan_shot(state, current_shot.id)
                        else:
                            prompt_feedback = None

            current_shot = None
            try:
                await engine.mix(state)
            except Exception as exc:
                if not self.sound:
                    raise AgentFilmError(f"master mix failed: {exc}") from exc
                store.sound_warning = (
                    "local sound post-production failed; used original audio: "
                    f"{type(exc).__name__}: {exc}"
                )
                log.warning("sound post-production failed; retrying without it: %s", exc)
                mix_adapter.sound = False
                try:
                    await engine.mix(state)
                except Exception as fallback_exc:
                    raise AgentFilmError(
                        f"master mix failed: {fallback_exc}"
                    ) from fallback_exc

            master = self.out / "master.mp4"
            try:
                final = await asyncio.to_thread(
                    inspect_clip,
                    master,
                    name="master",
                    contact_sheet_out=self.out / "master.jpg",
                    allow_static=True,
                )
            except Exception as exc:
                raise AgentFilmError(f"master inspection failed: {exc}") from exc
            timeline = timelines[-1]
            store.save(state, timeline=timeline, master=asdict(final))
            if not final.passed or abs(
                final.video_duration_s - timeline["frames"] / 24
            ) > 1 / 24:
                raise AgentFilmError("master validation failed")
            store.master_validated = True
            store.save(state)
            self.report = store.report
            return self.report
        except AgentFilmPaused as exc:
            state.status = "paused"
            pause = WorkflowPause.model_validate(exc.pause)
            return self._paused_report(store, state, pause, current_shot)
        except Exception as exc:
            final_exc = (
                AgentFilmError(str(exc))
                if isinstance(exc, ImageStageError)
                and not isinstance(exc, AgentFilmError)
                else exc
            )
            state.status = "failed"
            error = f"{type(final_exc).__name__}: {final_exc}"
            shot_errors: dict[str, str] = {}
            if current_shot is not None:
                current_shot.status = "failed"
                shot_errors[current_shot.id] = error
            store.save(state, error=error, shot_errors=shot_errors)
            self.report = store.report
            if final_exc is exc:
                raise
            raise final_exc from exc
        finally:
            if self.h3 is not None and self._h3_owned:
                try:
                    await self.h3.aclose()
                except Exception:
                    log.exception("failed to close H3 client")
            if self.seedream is not None and self._seedream_owned:
                try:
                    await self.seedream.aclose()
                except Exception:
                    log.exception("failed to close Seedream client")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Agent-driven screenplay film pipeline: plan_scene, plan_shot, "
            "generate, review/retry, and mix."
        )
    )
    parser.add_argument("script", type=Path, help="screenplay text file")
    parser.add_argument(
        "--out",
        type=Path,
        help="new output directory (default: data/agent-film/<stem>-<timestamp>)",
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "omni", "minimax", "sand", "seedance"],
        default=None,
        help="override REALIZER_H3_PROVIDER",
    )
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--score", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--max-shots", type=int, default=10)
    parser.add_argument("--style", default=None)
    parser.add_argument("--title", default=None)
    parser.add_argument(
        "--sound",
        action="store_true",
        help="synthesize local Chinese dialogue and optionally music before final mix",
    )
    parser.add_argument(
        "--music",
        choices=["off", "warm", "bright", "mystery"],
        default="off",
        help="local instrumental underscore for the sound post-production stage",
    )
    parser.add_argument(
        "--performance",
        action="store_true",
        help="run local facial-performance analysis on every generated take",
    )
    parser.add_argument(
        "--performance-model",
        type=Path,
        default=Path("data/models/face.task"),
        help="MediaPipe Face Landmarker model for --performance",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    script_path: Path = args.script
    if not script_path.is_file():
        print(f"script not found: {script_path}")
        return 2
    script = script_path.read_text(encoding="utf-8")
    if not script.strip():
        print("script is empty")
        return 2
    settings = Settings.from_env()
    if args.provider:
        settings = settings.model_copy(update={"h3_provider": args.provider})
    out = args.out
    if out is None:
        out = (
            Path("data")
            / "agent-film"
            / f"{script_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
        )
    runner = AgentFilmRunner(
        settings,
        out,
        max_retries=args.retries,
        score_threshold=args.score,
        base_seed=args.seed,
        max_shots=args.max_shots,
        style=args.style,
        sound=args.sound,
        music=args.music,
        performance=args.performance,
        performance_model=args.performance_model,
    )
    try:
        report = asyncio.run(runner.run(script, title=args.title))
    except Exception as exc:
        print(f"failed: {exc}")
        if (out / "report.json").is_file():
            print(f"report: {out / 'report.json'}")
        return 1
    status = report.get("status")
    print(f"status: {status}")
    print(f"shots: {len(report['shots'])}")
    if status == "complete":
        print(f"master: {out / 'master.mp4'}")
    elif status == "paused":
        pause = report.get("pause") or {}
        print(
            f"pause: stage={pause.get('stage')} owner={pause.get('owner')} "
            f"attempts={pause.get('attempts')}"
        )
    print(f"report: {out / 'report.json'}")
    return 0 if status == "complete" else 1


if __name__ == "__main__":
    raise SystemExit(main())
