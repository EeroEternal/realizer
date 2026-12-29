"""Adapters from workflow ports to Realizer's existing services.

These classes deliberately contain no workflow retry or gate policy.  Agent
planning/review delegates to :class:`realizer.agent.AgentDirector`, including
its direct-vision image-review fallback, so candidate and reference paths are
never discarded by this layer.

Constructor choices left open by the ports are intentionally small:
``VideoAdapter(settings, client=None)`` builds H3 only when no client is
injected; ``InspectionAdapter`` and ``MixAdapter`` accept optional callables for
offline tests; ``ProjectStoreAdapter(store)`` requires projects to already
exist; and ``RunStoreAdapter(out, provider='', script='', created_at=None)``
receives CLI-only run metadata from its host.
"""

from __future__ import annotations

import asyncio
import json
import re
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Callable, Sequence

from ..agent import AgentDirector
from ..config import Settings
from ..film_mix import mix as mix_film
from ..film_performance import analyze as analyze_performance
from ..film_project import (
    Actor,
    Blocking,
    Project as FilmProject,
    Shot as FilmShot,
    Sound,
    Speech,
)
from ..film_references import (
    ImageReview,
    KeyframePlan,
    ReferenceAsset,
    ReferencePlan,
    keyframe_ratio,
)
from ..h3 import H3Error, TaskInfo, build_h3, clamp_plan
from ..project_store import ProjectStore
from ..projects import (
    Project,
    ProjectAttempt,
    ProjectScene,
    ProjectScenePlan,
    ProjectShot,
    ShotPromptPlan,
)
from ..reference_views import ReferenceView
from ..scene import PlanCharacter, PlanScene, PlanShot, ScriptPlan, ShotReview
from ..seedream import SeedreamClient
from ..studio import ShotQualityReport, inspect_clip
from ..world import Character, ShotPlan, WorldState
from .models import (
    FirstFrameSource,
    GeneratedVideo,
    InspectionResult,
    ShotPlanResult,
    ShotState,
    VideoAttempt,
    WorkflowPause,
    WorkflowState,
)
from .policies import technical_pass

_WORKFLOW_FILE = "workflow.json"
_CLI_TECHNICAL_FIELDS = (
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


def _write_json(path: Path, payload: Any) -> None:
    """Write adapter-owned JSON using the automation store's tmp+replace rule."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    temporary.replace(path)


def _plan_shot(shot: ShotState) -> PlanShot:
    return PlanShot(
        id=shot.id,
        beat=shot.beat,
        characters=list(shot.characters),
        duration=shot.duration,
        dialogue=list(shot.dialogue),
        screen_text=list(shot.screen_text),
        shot_design=shot.shot_design,
        prompt_brief=shot.prompt_brief,
        continuity=shot.continuity,
        from_shot=shot.from_shot,
        allow_static=shot.allow_static,
    )


def _scene(scene_plan: ScriptPlan, shot: ShotState) -> PlanScene:
    try:
        return scene_plan.scenes[shot.scene_index]
    except IndexError as exc:
        raise ValueError(
            f"shot {shot.id!r} has invalid scene index {shot.scene_index}"
        ) from exc


def _shot_context(
    scene_plan: ScriptPlan,
    shot: ShotState,
    *,
    first_frame_source: str | None = None,
    feedback: str | None = None,
    first_frame: Path | None = None,
    last_frame: Path | None = None,
    previous: dict[str, Any] | None = None,
    previous_shots: list[dict[str, Any]] | None = None,
) -> dict[str, Any]:
    scene = _scene(scene_plan, shot)
    characters = {character.id: character for character in scene_plan.characters}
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
        "scene_reference_shots": list(shot.scene_reference_shots),
        "first_frame_source": first_frame_source
        or (shot.keyframes.first_source if shot.keyframes else "generated"),
        "effective_video_mode": "fl2va",
        "prompt_feedback": feedback,
    }
    if previous is not None:
        context["previous_shot"] = previous
    if previous_shots:
        context["previous_shots"] = previous_shots
    if first_frame is not None:
        context["first_frame"] = str(first_frame)
    if last_frame is not None:
        context["last_frame"] = str(last_frame)
    return context


def _world_state(
    scene_plan: ScriptPlan, shot: ShotState, first_frame: Path | None
) -> WorldState:
    scene = _scene(scene_plan, shot)
    characters = []
    for item in scene_plan.characters:
        parts = [f"{item.name}（{item.gender or '未指定性别'}，{item.age or '年龄未指定'}）"]
        if item.appearance:
            parts.append(item.appearance)
        if item.costume:
            parts.append(f"服装：{item.costume}")
        if item.notes:
            parts.append(item.notes)
        characters.append(Character(id=item.id, description="；".join(parts)))
    world = WorldState(
        location=scene.location or "unspecified location",
        time_of_day=scene.time_of_day or "night",
        weather=scene.weather or "clear",
        objects=list(scene.objects),
        characters=characters,
    )
    if scene.style:
        world.continuity.style = scene.style
    world.continuity.last_frame = str(first_frame) if first_frame else None
    return world


def _reference_catalog(references: Sequence[ReferenceAsset]) -> list[dict[str, Any]]:
    return [
        asset.model_dump(
            mode="json",
            include={"id", "kind", "owner", "prompt", "references", "path"},
        )
        for asset in references
    ]


class AgentScenePlanner:
    def __init__(self, director: AgentDirector) -> None:
        self.director = director

    async def plan_scene(
        self, script: str, *, constraints: dict[str, Any] | None = None
    ) -> ScriptPlan:
        return await self.director.plan_scene(script, constraints=constraints)


class AgentReferencePlanner:
    def __init__(self, director: AgentDirector) -> None:
        self.director = director

    async def plan_references(self, plan: ScriptPlan) -> ReferencePlan:
        return await self.director.plan_references(plan)


class AgentKeyframePlanner:
    def __init__(self, director: AgentDirector) -> None:
        self.director = director

    async def plan_keyframes(
        self,
        *,
        shot: ShotState,
        scene_plan: ScriptPlan,
        references: Sequence[ReferenceAsset],
        first_frame_source: FirstFrameSource,
    ) -> KeyframePlan:
        return await self.director.plan_keyframes(
            shot=_plan_shot(shot),
            shot_context=_shot_context(
                scene_plan, shot, first_frame_source=first_frame_source
            ),
            references=_reference_catalog(references),
            first_frame_source=first_frame_source,
        )


class AgentImageReviewer:
    def __init__(self, director: AgentDirector) -> None:
        self.director = director

    async def revise_image_prompt(
        self,
        *,
        prompt: str,
        feedback: str,
        kind: str,
        context: dict[str, Any] | None = None,
    ) -> str:
        return await self.director.revise_image_prompt(
            prompt=prompt,
            feedback=feedback,
            kind=kind,
            context=context,
        )

    async def review_image(
        self,
        *,
        image_path: Path,
        prompt: str,
        references: Sequence[Path],
        context: dict[str, Any],
        kind: str,
        attempt: int,
        policy: dict[str, Any] | None = None,
    ) -> ImageReview:
        # AgentDirector owns direct chat vision and its agent-runtime fallback.
        return await self.director.review_image(
            image_path=image_path,
            prompt=prompt,
            references=references,
            context=context,
            kind=kind,
            attempt=attempt,
            policy=policy,
        )


class AgentShotPlanner:
    def __init__(
        self, director: AgentDirector, *, settings: Settings | None = None
    ) -> None:
        self.director = director
        self.settings = settings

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
        if first_frame is None and last_frame is not None:
            raise ValueError("a last keyframe requires a first keyframe")
        frames = [path for path in (first_frame, last_frame) if path is not None]
        context = _shot_context(
            scene_plan,
            shot,
            feedback=feedback,
            first_frame=first_frame,
            last_frame=last_frame,
            previous=previous,
            previous_shots=previous_shots,
        )
        decision = await self.director.plan_shot(
            _world_state(scene_plan, shot, first_frame),
            shot.prompt_brief.strip() or shot.beat,
            context={
                "shot_context": context,
                "keyframe_paths": [str(path) for path in frames],
            },
        )
        updates: dict[str, Any] = {
            "mode": "i2v" if first_frame is not None else "t2v",
            "first_frame": str(first_frame) if first_frame else None,
            "last_frame": str(last_frame) if last_frame else None,
            "hard_cut": shot.continuity == "hard_cut",
        }
        if first_frame is not None:
            # Frame-driven video cannot also carry reference roles.
            updates.update(
                {"reference_images": [], "reference_videos": [], "reference_audios": []}
            )
        plan = decision.plan.model_copy(update=updates)
        if self.settings is not None:
            plan = clamp_plan(plan, self.settings)
            # Clamping must not detach the fixed keyframes selected above.
            plan.first_frame = str(first_frame) if first_frame else None
            plan.last_frame = str(last_frame) if last_frame else None
            plan.mode = "i2v" if first_frame is not None else "t2v"
            plan.hard_cut = shot.continuity == "hard_cut"
            if first_frame is not None and self.settings.h3_provider == "sand":
                plan.ratio = keyframe_ratio(self.settings)
        return ShotPlanResult(
            plan=plan,
            storyboard_prompt=decision.storyboard_prompt or plan.prompt,
        )


class SeedreamImageGenerator:
    def __init__(self, client: SeedreamClient) -> None:
        self.client = client

    async def generate(
        self,
        prompt: str,
        *,
        images: Sequence[Path] | None = None,
        size: str | None = None,
    ) -> bytes:
        return await self.client.generate(
            prompt, images=list(images) if images is not None else None, size=size
        )


class VideoAdapter:
    def __init__(self, settings: Settings, *, client: Any | None = None) -> None:
        self.settings = settings
        self.client = client if client is not None else build_h3(settings)

    async def generate_video(
        self,
        *,
        plan: ShotPlan,
        clip_path: Path,
        seed: int | None = None,
    ) -> GeneratedVideo:
        provider = (self.settings.h3_provider or "").strip().lower()
        if provider in {"mock", "omni"}:
            task = await self.client.create(plan, seed=seed)
        else:
            # The pre-existing MiniMax/Sand/Seedance create methods take no seed.
            task = await self.client.create(plan)
        info: TaskInfo = await self.client.wait(task)
        if info.status != "succeeded" or not info.url:
            raise H3Error(info.error or f"task {task}: {info.status}")
        clip = await self.client.download(info.url, Path(clip_path))
        return GeneratedVideo(clip=str(clip), task=task)


def _cli_technical(technical: dict[str, Any]) -> dict[str, Any]:
    """Keep the existing CLI review/report payload, excluding mix-only probes."""
    return {
        key: technical[key] for key in _CLI_TECHNICAL_FIELDS if key in technical
    }


class InspectionAdapter:
    def __init__(
        self,
        settings: Settings,
        *,
        performance: bool = False,
        performance_model: Path | None = None,
        inspector: Callable[..., ShotQualityReport] | None = None,
        performance_analyzer: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.settings = settings
        self.performance = bool(performance)
        self.performance_model = Path(performance_model or "data/models/face.task")
        self.inspector = inspector or inspect_clip
        self.performance_analyzer = performance_analyzer or analyze_performance

    async def inspect(
        self,
        *,
        state: WorkflowState,
        shot: ShotState,
        clip: Path,
        attempt: int,
    ) -> InspectionResult:
        del state  # Technical inspection needs only the shot and generated clip.
        clip = Path(clip)
        plan = shot.plan
        anchor = (
            plan.first_frame
            if plan is not None and plan.first_frame
            else shot.keyframes.first_frame
            if shot.keyframes is not None
            else None
        )
        report = await asyncio.to_thread(
            self.inspector,
            clip,
            name=f"attempt-{attempt:02}",
            contact_sheet_out=clip.with_suffix(".jpg"),
            anchor_first_frame=anchor,
            min_seam_psnr=self.settings.seam_psnr_warn,
            allow_silent=True,
            allow_static=shot.allow_static,
        )
        # Keep full probe data in neutral state: MixAdapter needs dimensions,
        # while RunStoreAdapter filters these back to the existing CLI fields.
        technical = asdict(report)
        technical["has_audio"] = report.audio_duration_s > 0
        if self.performance:
            if not self.performance_model.is_file():
                technical["performance"] = {
                    "status": "skipped",
                    "reason": f"performance model not found: {self.performance_model}",
                }
            else:
                try:
                    technical["performance"] = await asyncio.to_thread(
                        self.performance_analyzer, clip, self.performance_model
                    )
                except Exception as exc:
                    technical["performance"] = {
                        "status": "error",
                        "error": f"{type(exc).__name__}: {exc}",
                    }
        return InspectionResult(
            contact_sheet=report.contact_sheet_path,
            technical=technical,
            technical_pass=technical_pass(report, plan, self.settings),
        )


class AgentVideoReviewer:
    def __init__(
        self, director: AgentDirector, *, policy: dict[str, Any] | None = None
    ) -> None:
        self.director = director
        self.policy = policy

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
        context = _shot_context(state.scene_plan, shot) if state.scene_plan else {}
        if performance is not None:
            context["performance"] = performance
        reference_ids = set(shot.keyframes.reference_image_ids) if shot.keyframes else set()
        references = [
            Path(asset.path) for asset in state.references if asset.id in reference_ids
        ]
        first_frame = plan.first_frame or (
            shot.keyframes.first_frame if shot.keyframes is not None else None
        )
        return await self.director.review_shot(
            video_path=Path(attempt.clip),
            shot_context=context,
            plan_prompt=plan.prompt,
            storyboard_prompt=(
                attempt.storyboard_prompt or shot.storyboard_prompt or plan.prompt
            ),
            technical=_cli_technical(raw_technical),
            contact_sheet=Path(attempt.contact_sheet) if attempt.contact_sheet else None,
            first_frame=Path(first_frame) if first_frame else None,
            reference_images=references,
            policy=self.policy,
            attempt=attempt.attempt,
        )


def _quality_report(attempt: VideoAttempt) -> ShotQualityReport:
    if not attempt.clip:
        raise ValueError("a selected video attempt has no clip")
    data = dict(attempt.technical)
    return ShotQualityReport(
        name=str(data.get("name") or f"attempt-{attempt.attempt:02}"),
        clip_path=attempt.clip,
        contact_sheet_path=attempt.contact_sheet,
        width=int(data["width"]),
        height=int(data["height"]),
        video_duration_s=float(data["video_duration_s"]),
        audio_duration_s=float(data["audio_duration_s"]),
        av_sync_drift_s=float(data["av_sync_drift_s"]),
        mean_luma=float(data["mean_luma"]),
        motion_score=float(data["motion_score"]),
        seam_psnr_db=data.get("seam_psnr_db"),
        passed=bool(data["passed"]),
        notes=list(data.get("notes") or []),
        lighting=dict(data.get("lighting") or {}),
    )


def _speech_lines(
    shot: ShotState,
    actors: dict[str, Actor],
    characters: Sequence[PlanCharacter],
    duration: int,
) -> list[Speech]:
    """Translate dialogue exactly as the existing automation film builder."""
    lookup: dict[str, str] = {}
    for item in characters:
        lookup[item.id] = item.id
        if item.name:
            lookup[item.name] = item.id
    lines: list[Speech] = []
    start = 0.3
    for raw in shot.dialogue:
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
        if actor is None and shot.characters:
            actor = shot.characters[0]
        if actor not in actors or not re.search(r"[一-鿿]", text):
            continue
        if start >= duration:
            break
        lines.append(Speech(actor=actor, text=text[:120], start=round(start, 2)))
        start += max(1.0, len(text) / 4.5) + 0.2
    return lines


class MixAdapter:
    def __init__(
        self,
        *,
        sound: bool = False,
        music: str = "off",
        base_seed: int = 1101,
        mixer: Callable[..., dict[str, Any]] | None = None,
    ) -> None:
        self.sound = bool(sound or music != "off")
        self.music = music
        self.base_seed = int(base_seed)
        self.mixer = mixer or mix_film

    def _build_film(
        self, state: WorkflowState, selected_shots: list[FilmShot]
    ) -> FilmProject:
        if not self.sound:
            return FilmProject(
                title=state.title, seed=self.base_seed, shots=selected_shots
            )
        if state.scene_plan is None:
            raise ValueError("sound mixing requires a scene plan")
        plan = state.scene_plan
        actors = {
            item.id: Actor(
                appearance=item.appearance or item.name or item.id,
                costume=item.costume,
            )
            for item in plan.characters
        }
        shots = [shot.model_copy(deep=True) for shot in selected_shots]
        for film_shot, shot in zip(shots, state.shots, strict=True):
            film_shot.dialogue = _speech_lines(
                shot, actors, plan.characters, film_shot.duration
            )
            if film_shot.dialogue:
                film_shot.cast = {
                    line.actor: Blocking() for line in film_shot.dialogue
                }
        voices = {
            item.id: (index * 17) % 174 for index, item in enumerate(plan.characters)
        }
        return FilmProject(
            title=state.title,
            seed=self.base_seed,
            actors=actors,
            shots=shots,
            sound=Sound(voices=voices, music=self.music),
            export_dialogue=True,
            duck_music=self.music != "off",
        )

    async def mix(
        self, *, state: WorkflowState, out_path: Path
    ) -> dict[str, Any]:
        selected_shots: list[FilmShot] = []
        reports: list[ShotQualityReport] = []
        for shot in state.shots:
            selected = next(
                (
                    attempt
                    for attempt in shot.attempts
                    if attempt.attempt == shot.selected_attempt
                ),
                None,
            )
            if selected is None:
                raise ValueError(f"shot {shot.id!r} has no selected video attempt")
            plan = selected.plan or shot.plan
            if plan is None:
                raise ValueError(f"shot {shot.id!r} has no selected shot plan")
            selected_shots.append(
                FilmShot(
                    prompt=plan.prompt,
                    duration=plan.duration or shot.duration,
                    original_db=0,
                )
            )
            reports.append(_quality_report(selected))
        film = self._build_film(state, selected_shots)
        return await asyncio.to_thread(self.mixer, film, reports, Path(out_path))


def _asset_path(store: ProjectStore, project_id: str, value: str) -> str:
    path = Path(value).expanduser()
    if not path.is_absolute():
        path = store.project_dir(project_id) / path
    return str(path.resolve())


def _stored_asset_path(store: ProjectStore, project_id: str, value: str) -> str:
    path = Path(value).expanduser()
    try:
        return path.resolve().relative_to(store.project_dir(project_id).resolve()).as_posix()
    except ValueError:
        return str(path)


def _legacy_assets(store: ProjectStore, project: Project) -> list[ReferenceAsset]:
    assets: list[ReferenceAsset] = []
    for actor, views in project.references.actor_views.items():
        for view in views:
            if not view.image:
                continue
            assets.append(
                ReferenceAsset(
                    id=f"character:{actor}:{view.id}",
                    kind="character",
                    owner=actor,
                    prompt=view.prompt or view.label or view.id,
                    path=_asset_path(store, project.id, view.image),
                    review=ImageReview(accepted=True, score=100),
                    attempts=[],
                )
            )
    return assets


def _project_scene_plan(plan: ScriptPlan | None) -> ProjectScenePlan | None:
    if plan is None:
        return None
    return ProjectScenePlan(
        title=plan.title,
        logline=plan.logline,
        characters=list(plan.characters),
        scenes=[
            ProjectScene(
                heading=scene.heading,
                location=scene.location,
                time_of_day=scene.time_of_day,
                weather=scene.weather,
                style=scene.style,
                objects=list(scene.objects),
            )
            for scene in plan.scenes
        ],
    )


def _script_plan(project: Project) -> ScriptPlan | None:
    if project.scene_plan is None:
        return None
    scenes = []
    for index, scene in enumerate(project.scene_plan.scenes):
        shots = [
            _plan_shot(ShotState(**_shot_design(shot), scene_index=index))
            for shot in project.shots
            if shot.scene_index == index
        ]
        scenes.append(
            PlanScene(
                heading=scene.heading,
                location=scene.location,
                time_of_day=scene.time_of_day,
                weather=scene.weather,
                style=scene.style,
                objects=list(scene.objects),
                shots=shots,
            )
        )
    return ScriptPlan(
        title=project.scene_plan.title,
        logline=project.scene_plan.logline,
        characters=list(project.scene_plan.characters),
        scenes=scenes,
    )


def _shot_design(shot: ProjectShot) -> dict[str, Any]:
    return {
        "id": shot.id,
        "beat": shot.beat,
        "characters": list(shot.characters),
        "duration": shot.duration,
        "dialogue": list(shot.dialogue),
        "screen_text": list(shot.screen_text),
        "shot_design": shot.shot_design,
        "prompt_brief": shot.prompt_brief,
        "continuity": shot.continuity,
        "from_shot": shot.from_shot,
        "allow_static": shot.allow_static,
    }


def _neutral_shot(shot: ProjectShot) -> ShotState:
    plan = None
    if shot.plan is not None:
        plan = ShotPlan(
            prompt=shot.plan.prompt,
            mode=shot.plan.mode,
            first_frame=shot.reference_first_frame,
            duration=shot.plan.duration,
            resolution=shot.plan.resolution,
            ratio=shot.plan.ratio,
            hard_cut=shot.plan.hard_cut,
            rationale=shot.plan.rationale,
        )
    attempts = [
        VideoAttempt(
            attempt=attempt.attempt,
            seed=attempt.seed,
            clip=attempt.clip,
            contact_sheet=attempt.contact_sheet,
            technical={
                **attempt.technical,
                **(
                    {"performance": attempt.performance}
                    if attempt.performance
                    else {}
                ),
            },
            technical_pass=attempt.technical_pass,
            review=ShotReview.model_validate(attempt.review)
            if attempt.review
            else None,
            accepted=attempt.accepted,
            error=attempt.error,
        )
        for attempt in shot.attempts
    ]
    status = (
        "accepted"
        if shot.status == "accepted"
        else "failed"
        if shot.status == "failed"
        else "needs_keyframes"
    )
    return ShotState(
        **_shot_design(shot),
        scene_index=shot.scene_index,
        plan=plan,
        storyboard_prompt=shot.storyboard_prompt,
        attempts=attempts,
        selected_attempt=shot.selected_attempt,
        status=status,
    )


def _project_attempt(
    attempt: VideoAttempt,
    state_revision: int,
    existing: ProjectAttempt | None = None,
) -> ProjectAttempt:
    technical = dict(attempt.technical)
    performance = technical.pop("performance", None) or {}
    data = existing.model_dump(mode="python") if existing is not None else {}
    data.update(
        {
            "attempt": attempt.attempt,
            "seed": attempt.seed or 0,
            "clip": attempt.clip or "",
            "contact_sheet": attempt.contact_sheet,
            "state_revision": state_revision,
            "technical": technical,
            "technical_pass": attempt.technical_pass,
            "review": attempt.review.model_dump(mode="json")
            if attempt.review
            else {},
            "performance": performance,
            "accepted": attempt.accepted,
            "error": attempt.error,
        }
    )
    return ProjectAttempt.model_validate(data)


def _project_shot(
    shot: ShotState, revision: int, existing: ProjectShot | None = None
) -> ProjectShot:
    plan = None
    if shot.plan is not None:
        plan = ShotPromptPlan(
            prompt=shot.plan.prompt,
            mode=shot.plan.mode,
            duration=shot.plan.duration or shot.duration,
            ratio=shot.plan.ratio or "16:9",
            resolution=shot.plan.resolution or "768P",
            hard_cut=shot.plan.hard_cut,
            rationale=shot.plan.rationale,
            effective_continuity=shot.continuity,
            first_frame_source=(
                shot.from_shot if shot.continuity == "from_shot" else None
            ),
        )
        if existing is not None and existing.plan is not None:
            plan.first_frame_attempt = existing.plan.first_frame_attempt
    existing_attempts = (
        {attempt.attempt: attempt for attempt in existing.attempts}
        if existing is not None
        else {}
    )
    data = existing.model_dump(mode="python") if existing is not None else {}
    data.update(
        {
            **_shot_design_from_neutral(shot),
            "scene_index": shot.scene_index,
            "plan": plan,
            "storyboard_prompt": shot.storyboard_prompt,
            "attempts": [
                _project_attempt(
                    attempt, revision, existing_attempts.get(attempt.attempt)
                )
                for attempt in shot.attempts
            ],
            "selected_attempt": shot.selected_attempt,
            "status": shot.status,
            "state_revision": revision,
        }
    )
    return ProjectShot.model_validate(data)


def _shot_design_from_neutral(shot: ShotState) -> dict[str, Any]:
    return {
        "id": shot.id,
        "beat": shot.beat,
        "characters": list(shot.characters),
        "duration": shot.duration,
        "dialogue": list(shot.dialogue),
        "screen_text": list(shot.screen_text),
        "shot_design": shot.shot_design,
        "prompt_brief": shot.prompt_brief,
        "continuity": shot.continuity,
        "from_shot": shot.from_shot,
        "allow_static": shot.allow_static,
    }


class ProjectStoreAdapter:
    """Persist neutral state beside an existing Studio project.

    ``ProjectStore`` remains the owner of ``project.json``.  Until Studio's
    additive workflow fields land in Task 6, the complete neutral document is
    stored in adapter-owned ``workflow.json``; legacy actor galleries are
    projected into reference assets and are never removed.
    """

    def __init__(self, store: ProjectStore) -> None:
        self.store = store

    def _workflow_path(self, project_id: str) -> Path:
        return self.store.project_dir(project_id) / _WORKFLOW_FILE

    def load(self, project_id: str) -> WorkflowState:
        project = self.store.load(project_id)
        path = self._workflow_path(project_id)
        if path.is_file():
            state = WorkflowState.model_validate_json(path.read_text(encoding="utf-8"))
        else:
            status = (
                project.status
                if project.status in {"complete", "failed"}
                else "running"
            )
            state = WorkflowState(
                project_id=project.id,
                title=project.title,
                scene_plan=_script_plan(project),
                shots=[_neutral_shot(shot) for shot in project.shots],
                status=status,
                revision=project.revision,
            )
        legacy = {asset.id: asset for asset in _legacy_assets(self.store, project)}
        references = list(state.references)
        known = {asset.id for asset in references}
        references.extend(
            asset for asset_id, asset in legacy.items() if asset_id not in known
        )
        state.references = references
        return state

    def save(self, state: WorkflowState) -> None:
        project = self.store.load(state.project_id)
        project.title = state.title
        project.revision = state.revision
        project.scene_plan = _project_scene_plan(state.scene_plan)
        existing_shots = {shot.id: shot for shot in project.shots}
        project.shots = [
            _project_shot(shot, state.revision, existing_shots.get(shot.id))
            for shot in state.shots
        ]
        # Preserve every existing slot, including empty and imported views.
        for asset in state.references:
            stored = _stored_asset_path(self.store, project.id, asset.path)
            if asset.kind == "scene":
                project.references.scenes[str(asset.owner)] = stored
                continue
            gallery = project.references.actor_views.setdefault(asset.owner, [])
            prefix = f"character:{asset.owner}:"
            view_id = asset.id[len(prefix) :] if asset.id.startswith(prefix) else asset.id
            view = next((item for item in gallery if item.id == view_id), None)
            if view is None:
                view = ReferenceView(id=view_id)
                gallery.append(view)
            changed = view.image != stored or view.prompt != asset.prompt
            view.prompt = asset.prompt
            view.image = stored
            view.source = view.source or "generated"
            if changed:
                view.stale = False
                view.error = None
        self.store.save(project)
        _write_json(self._workflow_path(state.project_id), state.model_dump(mode="json"))


def _run_attempt(
    attempt: VideoAttempt, *, uncertain: bool | None = None
) -> dict[str, Any]:
    technical = dict(attempt.technical)
    performance = technical.pop("performance", None)
    prompt_feedback = technical.pop("prompt_feedback", None)
    payload: dict[str, Any] = {
        "attempt": attempt.attempt,
        "seed": attempt.seed,
        "clip": attempt.clip,
        "contact_sheet": attempt.contact_sheet,
        "plan": attempt.plan.model_dump(mode="json") if attempt.plan else None,
        "storyboard_prompt": attempt.storyboard_prompt,
        "prompt_feedback": prompt_feedback,
        "technical": _cli_technical(technical) if technical else None,
        "technical_pass": attempt.technical_pass,
        "review": attempt.review.model_dump(mode="json") if attempt.review else None,
        "accepted": attempt.accepted,
    }
    if attempt.task is not None:
        payload["task"] = attempt.task
    if attempt.error is not None:
        payload["error"] = attempt.error
    if uncertain is not None:
        payload["uncertain"] = uncertain
    if performance is not None:
        payload["performance"] = performance
    return payload


def _run_shot(
    shot: ShotState,
    scene_plan: ScriptPlan | None,
    selected_last_frames: dict[str, str],
    shot_errors: dict[str, str],
    uncertain_attempts: dict[int, bool],
) -> dict[str, Any]:
    scene_heading = ""
    if scene_plan is not None and 0 <= shot.scene_index < len(scene_plan.scenes):
        scene_heading = scene_plan.scenes[shot.scene_index].heading
    attempts = [
        _run_attempt(
            attempt, uncertain=uncertain_attempts.get(attempt.attempt)
        )
        for attempt in shot.attempts
    ]
    selected = next(
        (
            attempt
            for attempt, payload in zip(shot.attempts, attempts)
            if attempt.attempt == shot.selected_attempt
        ),
        None,
    )
    selected_payload = None
    if selected is not None:
        selected_payload = {
            "attempt": selected.attempt,
            "seed": selected.seed,
            "clip": selected.clip,
            "last_frame": selected_last_frames.get(shot.id),
            "plan": selected.plan.model_dump(mode="json") if selected.plan else None,
            "storyboard_prompt": selected.storyboard_prompt,
        }
    keyframes = shot.keyframes.model_dump(mode="json") if shot.keyframes else None
    first_frame = (
        shot.keyframes.first_frame
        if shot.keyframes is not None
        else shot.plan.first_frame
        if shot.plan is not None
        else None
    )
    record = {
        "shot_id": shot.id,
        "scene_index": shot.scene_index,
        "scene_heading": scene_heading,
        "beat": shot.beat,
        "characters": list(shot.characters),
        "dialogue": list(shot.dialogue),
        "screen_text": list(shot.screen_text),
        "shot_design": shot.shot_design,
        "prompt_brief": shot.prompt_brief,
        "planned_continuity": shot.continuity,
        "continuity": shot.continuity,
        "from_shot": shot.from_shot,
        "first_frame": first_frame,
        "effective_video_mode": "fl2va" if shot.keyframes is not None else None,
        "status": shot.status,
        "plan": shot.plan.model_dump(mode="json") if shot.plan else None,
        "keyframes": keyframes,
        "storyboard_prompt": shot.storyboard_prompt,
        "attempts": attempts,
        "selected_attempt": shot.selected_attempt,
        "selected": selected_payload,
    }
    if shot.id in selected_last_frames:
        record["last_frame"] = selected_last_frames[shot.id]
    if shot.id in shot_errors:
        record["error"] = shot_errors[shot.id]
    return record


def _state_from_report(project_id: str, report: dict[str, Any]) -> WorkflowState:
    raw_references = report.get("references") or {}
    shots = []
    for raw in report.get("shots") or []:
        attempts = []
        for item in raw.get("attempts") or []:
            technical = dict(item.get("technical") or {})
            if item.get("performance") is not None:
                technical["performance"] = item["performance"]
            if item.get("prompt_feedback") is not None:
                technical["prompt_feedback"] = item["prompt_feedback"]
            attempts.append(
                VideoAttempt(
                    attempt=item["attempt"],
                    seed=item.get("seed"),
                    task=item.get("task"),
                    clip=item.get("clip"),
                    contact_sheet=item.get("contact_sheet"),
                    technical=technical,
                    technical_pass=bool(item.get("technical_pass")),
                    plan=ShotPlan.model_validate(item["plan"])
                    if item.get("plan")
                    else None,
                    storyboard_prompt=item.get("storyboard_prompt"),
                    review=ShotReview.model_validate(item["review"])
                    if item.get("review")
                    else None,
                    accepted=bool(item.get("accepted")),
                    error=item.get("error"),
                )
            )
        shots.append(
            ShotState(
                id=raw["shot_id"],
                scene_index=raw["scene_index"],
                beat=raw.get("beat") or "",
                characters=list(raw.get("characters") or []),
                dialogue=list(raw.get("dialogue") or []),
                screen_text=list(raw.get("screen_text") or []),
                shot_design=raw.get("shot_design") or "",
                prompt_brief=raw.get("prompt_brief") or "",
                continuity=raw.get("continuity") or "hard_cut",
                from_shot=raw.get("from_shot"),
                plan=ShotPlan.model_validate(raw["plan"])
                if raw.get("plan")
                else None,
                keyframes=raw.get("keyframes"),
                storyboard_prompt=raw.get("storyboard_prompt"),
                attempts=attempts,
                selected_attempt=raw.get("selected_attempt"),
                status=raw.get("status")
                if raw.get("status") in {
                    "needs_keyframes",
                    "keyframes_reviewed",
                    "needs_prompt",
                    "prompt_ready",
                    "needs_video",
                    "video_reviewed",
                    "accepted",
                    "failed",
                }
                else "needs_keyframes",
            )
        )
    status = report.get("status")
    if status not in {"running", "awaiting_user", "paused", "failed", "complete"}:
        status = "running"
    return WorkflowState(
        project_id=project_id,
        title=report.get("title") or "Untitled",
        scene_plan=ScriptPlan.model_validate(report["scene_plan"])
        if report.get("scene_plan")
        else None,
        reference_plan=ReferencePlan.model_validate(raw_references["plan"])
        if raw_references.get("plan")
        else None,
        references=[
            ReferenceAsset.model_validate(asset)
            for asset in raw_references.get("images") or []
        ],
        shots=shots,
        status=status,
    )


class RunStoreAdapter:
    """Write automation's report plus a canonical, adapter-owned state file.

    ``save(state)`` satisfies ``WorkflowStore``. Hosts may additionally pass
    CLI-only ``pause``, ``error``, ``timeline``, ``master``,
    ``selected_last_frames``, ``shot_errors``, ``uncertain_attempts`` and
    ``sound_warning`` values; they are report metadata, not engine state.
    """

    def __init__(
        self,
        out: Path,
        *,
        provider: str = "",
        script: str = "",
        created_at: float | None = None,
    ) -> None:
        self.out = Path(out)
        self.provider = provider
        self.script = script
        self.created_at = time.time() if created_at is None else float(created_at)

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
        references = None
        if state.reference_plan is not None or state.references:
            references = {
                "plan": state.reference_plan.model_dump(mode="json")
                if state.reference_plan
                else None,
                "images": [asset.model_dump(mode="json") for asset in state.references],
            }
        report: dict[str, Any] = {
            "title": state.title,
            "provider": self.provider,
            "script": self.script,
            "status": state.status,
            "created_at": self.created_at,
            "shots": [
                _run_shot(
                    shot,
                    state.scene_plan,
                    selected_last_frames or {},
                    shot_errors or {},
                    (uncertain_attempts or {}).get(shot.id, {}),
                )
                for shot in state.shots
            ],
            "scene_plan": state.scene_plan.model_dump(mode="json")
            if state.scene_plan
            else None,
            "references": references,
        }
        if state.scene_plan is not None:
            report["scenes"] = [
                {
                    "heading": scene.heading,
                    "location": scene.location,
                    "shots": [shot.id for shot in scene.shots],
                }
                for scene in state.scene_plan.scenes
            ]
        if pause is not None:
            report["pause"] = (
                pause.model_dump(mode="json") if isinstance(pause, WorkflowPause) else pause
            )
        if error is not None:
            report["error"] = error
        if timeline is not None:
            report["timeline"] = timeline
        if master is not None:
            report["master"] = master
        if sound_warning is not None:
            report["sound_warning"] = sound_warning
        _write_json(self.out / "report.json", report)
        _write_json(self.out / _WORKFLOW_FILE, state.model_dump(mode="json"))

    def load(self, project_id: str) -> WorkflowState:
        path = self.out / _WORKFLOW_FILE
        if path.is_file():
            return WorkflowState.model_validate_json(path.read_text(encoding="utf-8"))
        report = json.loads((self.out / "report.json").read_text(encoding="utf-8"))
        return _state_from_report(project_id, report)
