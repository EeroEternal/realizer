"""Film-level Context IR bridge (Issue #11 §7: realizer/context_ir/film_context.py).

Translates a Project shot + Story + FilmMemory into a canonical ShotControlPlan
and compiles it into a capability-verified ShotPlan with explicit Ref2VA routing,
L3 progressive blend controls, and zero silent asset drops.
"""

from __future__ import annotations

import math
from pathlib import Path

from ..config import Settings
from ..film_project import Project, Shot, Story
from ..h3 import clamp_plan
from ..memory import FilmMemory
from .condition_compiler import CompiledShot, compile_shot_control
from .shot_control import (
    ActorControl,
    CameraControl,
    LightingControl,
    ShotControlPlan,
    TimelineBeat,
)


def _distance_3d(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return round(math.dist(a, b), 2)


def _extract_timeline(shot: Shot) -> list[TimelineBeat]:
    beats: list[TimelineBeat] = []
    if shot.dialogue:
        ordered = sorted(shot.dialogue, key=lambda d: d.start)
        for idx, line in enumerate(ordered):
            t0 = float(line.start)
            t1 = (
                float(ordered[idx + 1].start)
                if idx + 1 < len(ordered)
                else float(shot.duration)
            )
            if t1 <= t0:
                t1 = min(float(shot.duration), t0 + 0.5)
            r0 = round(t0, 4)
            r1 = round(t1, 4)
            if r1 <= r0 and r1 > 0.0:
                r0 = max(0.0, round(r1 - 0.001, 4))
            if r1 > r0:
                beats.append(
                    TimelineBeat(
                        time=(r0, r1),
                        action=f"{line.actor} speaks ({line.emotion}): {line.text}",
                        lighting_cue=shot.lighting,
                    )
                )
    if not beats:
        beats.append(
            TimelineBeat(
                time=(0.0, float(shot.duration)),
                action=shot.prompt,
                lighting_cue=shot.lighting,
            )
        )
    return beats


def _collect_shot_references(
    project: Project,
    shot: Shot,
    memory: FilmMemory | None,
) -> tuple[list[str], list[str]]:
    """Collect deduplicated references prioritizing explicit shot assets over memory.

    Returns ``(selected_refs_up_to_9, overflow_notes)`` so nothing is ever silently dropped.
    """
    explicit_refs: list[str] = []
    for extra_ref in getattr(shot, "reference_images", []) or []:
        s = str(extra_ref)
        if s not in explicit_refs:
            explicit_refs.append(s)

    memory_refs: list[str] = []
    if memory is not None:
        # Ask for an uncapped list so we can explicitly report any overflow beyond 9.
        memory_refs = memory.collect_ref2va_bundle(shot, max_refs=64, require_exists=False)
    else:
        for actor_name in shot.cast:
            actor = project.actors[actor_name]
            for p in actor.portraits:
                s = str(p)
                if s not in memory_refs:
                    memory_refs.append(s)
            if actor.costume_reference is not None:
                s = str(actor.costume_reference.image)
                if s not in memory_refs:
                    memory_refs.append(s)
        if shot.scene and shot.scene in project.scene_references:
            s = str(project.scene_references[shot.scene].image)
            if s not in memory_refs:
                memory_refs.append(s)

    ordered: list[str] = []
    for s in [*explicit_refs, *memory_refs]:
        if s not in ordered:
            ordered.append(s)

    overflow_notes: list[str] = []
    if len(ordered) > 9:
        dropped = ordered[9:]
        overflow_notes.append(
            f"capped reference_images from {len(ordered)} to 9 "
            f"(prioritized {len(explicit_refs)} explicit reference_images; "
            f"omitted {len(dropped)} lower-priority memory references)"
        )
        ordered = ordered[:9]
    return ordered, overflow_notes


def shot_to_control_plan(
    project: Project,
    shot_index: int,
    *,
    state: Story | None = None,
    memory: FilmMemory | None = None,
    anchor_frame: Path | None = None,
    last_frame: Path | None = None,
    prefer_ref2va: bool = False,
    prefer_schedule: bool | None = None,
) -> ShotControlPlan:
    """Build a backend-agnostic ShotControlPlan from a Project shot and FilmMemory."""
    shot = project.shots[shot_index - 1]
    scene_setting = project.scenes[shot.scene].setting if shot.scene else ""
    cam = shot.camera
    d_start = _distance_3d(cam.start, cam.target)
    d_end = _distance_3d(cam.end, cam.target)
    camera_ctrl = CameraControl(
        lens_mm=cam.lens_mm,
        movement=cam.movement,
        distance_m=(d_start, d_end) if (d_start > 0 or d_end > 0) else None,
    )

    refs, _ = _collect_shot_references(project, shot, memory)

    primary_actor: ActorControl | None = None
    if shot.cast:
        lead_name = next(iter(shot.cast))
        actor = project.actors[lead_name]
        portraits = (
            memory.characters.references_for_shot([lead_name], max_refs=4, require_exists=False)
            if memory is not None
            else [str(p) for p in actor.portraits]
        )
        # Keep only portraits that were not displaced by higher-priority explicit refs
        # so compile_shot_control preserves the exact prioritized order.
        retained_portraits = [p for p in portraits if p in refs]
        primary_actor = ActorControl(
            identity=f"{lead_name} ({actor.appearance})",
            costume=actor.costume,
            axis_side=shot.axis_side,
            gaze=shot.gaze,
            portraits=retained_portraits,
        )

    lighting_ctrl = LightingControl(description=shot.lighting or "")

    has_frame = anchor_frame is not None or last_frame is not None
    if has_frame:
        preferred_mode = "i2v"
    elif prefer_ref2va:
        # Never silently downgrade an explicit Ref2VA request to t2v when refs are empty.
        preferred_mode = "r2v"
    else:
        preferred_mode = "t2v"

    use_sched = (
        bool(prefer_schedule)
        if prefer_schedule is not None
        else bool(getattr(shot, "prefer_schedule", False))
    )
    return ShotControlPlan(
        shot_id=f"S{shot_index:03d}",
        duration=shot.duration,
        fps=24,
        scene_setting=scene_setting,
        subtext=shot.subtext,
        camera=camera_ctrl,
        actor=primary_actor,
        lighting=lighting_ctrl,
        timeline=_extract_timeline(shot),
        first_frame=str(anchor_frame) if anchor_frame is not None else None,
        last_frame=str(last_frame) if last_frame is not None else None,
        reference_images=refs,
        prefer_schedule=use_sched,
        preferred_mode=preferred_mode,
    )


def compile_project_shot(
    project: Project,
    shot_index: int,
    *,
    provider: str,
    settings: Settings,
    state: Story | None = None,
    memory: FilmMemory | None = None,
    anchor_frame: Path | None = None,
    last_frame: Path | None = None,
    prefer_ref2va: bool = False,
    prefer_schedule: bool | None = None,
    preserve_prompt: bool = True,
) -> tuple[ShotControlPlan, CompiledShot]:
    """Compile a Project shot via Context IR into a capability-verified, clamped ShotPlan."""
    shot = project.shots[shot_index - 1]
    _, overflow_notes = _collect_shot_references(project, shot, memory)
    ir = shot_to_control_plan(
        project,
        shot_index,
        state=state,
        memory=memory,
        anchor_frame=anchor_frame,
        last_frame=last_frame,
        prefer_ref2va=prefer_ref2va,
        prefer_schedule=prefer_schedule,
    )
    compiled = compile_shot_control(ir, provider=provider)
    updates: dict[str, object] = {}
    if preserve_prompt:
        updates["prompt"] = project.prompt(shot, state)
    if compiled.plan.prompt_schedule:
        updates.setdefault("prompt_blend_mode", "blend")
        updates.setdefault("prompt_base_weight", 0.5)
    plan = compiled.plan.model_copy(update=updates) if updates else compiled.plan
    plan = clamp_plan(plan, settings)
    adapted = list(compiled.dropped_or_adapted)
    for note in overflow_notes:
        if note not in adapted:
            adapted.append(note)
    return ir, compiled.model_copy(update={"plan": plan, "dropped_or_adapted": adapted})
