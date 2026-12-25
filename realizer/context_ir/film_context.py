"""Film-level Context IR bridge: Project + FilmMemory + Cinematography -> CompiledShot.

Connects Realizer's declarative Project schema (`film_project.py`), persistent
cross-shot `FilmMemory`, physical camera/lighting planners, and the backend-agnostic
`ShotControlPlan` compiler into one traceable compilation path (Issue #11 §7).
"""

from __future__ import annotations

import math
from pathlib import Path
from typing import Any

from pydantic import Field

from ..cinematography import (
    CameraTrajectory,
    LightingPlan,
    infer_lighting_plan,
    plan_camera_trajectory,
)
from ..config import Settings
from ..film_project import Project, Shot, Spec, Story
from ..film_router import classify_shot
from ..h3 import _omni_dimensions, clamp_plan
from ..memory import FilmMemory
from ..world import ShotPlan
from .condition_compiler import CompiledShot, compile_shot_control
from .shot_control import (
    ActorControl,
    CameraControl,
    LightingControl,
    ShotControlPlan,
    TimelineBeat,
)


def _dist(a: tuple[float, float, float], b: tuple[float, float, float]) -> float:
    return round(math.sqrt(sum((x - y) ** 2 for x, y in zip(a, b))), 3)


def validate_shot_timing(shot: Shot, shot_index: int, effective_duration: int) -> None:
    """Reject dialogue or acoustic cues that fall outside the backend-clamped duration."""
    for line in shot.dialogue:
        if line.start >= effective_duration:
            raise ValueError(
                f"shot {shot_index}: dialogue start {line.start:g}s exceeds effective clamped duration {effective_duration}s"
            )
    if shot.acoustics.effect != "off" and shot.acoustics.offset >= effective_duration:
        raise ValueError(
            f"shot {shot_index}: acoustics effect offset {shot.acoustics.offset:g}s exceeds effective clamped duration {effective_duration}s"
        )


def _build_dialogue_timeline(shot: Shot, effective_duration: int) -> list[TimelineBeat]:
    timeline: list[TimelineBeat] = []
    for line in shot.dialogue:
        t0 = max(0.0, float(line.start))
        if t0 >= float(effective_duration):
            continue
        t1 = min(float(effective_duration), t0 + max(1.0, min(2.5, len(line.text) * 0.18)))
        if t1 > t0:
            timeline.append(
                TimelineBeat(
                    time=(round(t0, 2), round(t1, 2)),
                    action=f"{line.actor} speaks ({line.emotion})",
                )
            )
    return timeline


def shot_to_control_plan(
    project: Project,
    shot_index: int,
    *,
    state: Story | None = None,
    anchor_frame: str | Path | None = None,
    memory: FilmMemory | None = None,
    provider: str = "omni",
    enable_ref2va: bool = True,
    enable_l3_schedule: bool = False,
    flow_shift: float | None = None,
    max_per_actor: int | None = None,
    effective_duration: int | None = None,
) -> ShotControlPlan:
    """Convert a 1-based Project shot into a canonical ShotControlPlan."""
    shot: Shot = project.shots[shot_index - 1]
    shot_id = f"shot-{shot_index:03d}"
    duration = int(effective_duration if effective_duration is not None else shot.duration)
    validate_shot_timing(shot, shot_index, duration)
    category = classify_shot(shot)

    scene_setting = project.scenes[shot.scene].setting if shot.scene and shot.scene in project.scenes else ""
    d0 = _dist(shot.camera.start, shot.camera.target)
    d1 = _dist(shot.camera.end, shot.camera.target)
    cam_ctrl = CameraControl(
        lens_mm=shot.camera.lens_mm,
        movement=shot.camera.movement,
        distance_m=(d0, d1) if abs(d0 - d1) > 0.05 else None,
        aperture=2.0 if shot.camera.lens_mm >= 65 else (2.8 if shot.camera.lens_mm >= 35 else 4.0),
    )

    actor_names = list(shot.cast.keys())
    primary_actor = None
    if actor_names:
        lead = actor_names[0]
        a = project.actors[lead]
        primary_actor = ActorControl(
            identity=lead,
            costume=a.costume,
            axis_side=shot.axis_side,
            gaze=shot.gaze,
            portraits=[],  # References are explicitly bundled below via FilmMemory / Project
        )

    light_plan = infer_lighting_plan(shot_id, shot.lighting or scene_setting, duration=float(duration))
    key_src = light_plan.sources[0] if light_plan.sources else None
    key_range = (
        (key_src.intensity_curve[0][1], key_src.intensity_curve[-1][1])
        if key_src and abs(key_src.intensity_curve[-1][1] - key_src.intensity_curve[0][1]) > 0.1
        else None
    )
    light_ctrl = LightingControl(
        ambient_kelvin=light_plan.ambient_kelvin,
        key_kelvin=key_src.temperature_k if key_src else None,
        key_intensity=key_range,
        description=shot.lighting or "",
    )

    timeline = _build_dialogue_timeline(shot, duration)

    first_frame_str = str(anchor_frame) if anchor_frame is not None else None
    ref_images: list[str] = []
    eff_max_per_actor = max_per_actor if max_per_actor is not None else (2 if provider == "omni" else 3)
    if enable_ref2va and first_frame_str is None:
        if memory is not None:
            ref_images = memory.bundle_shot_references(
                actor_names,
                shot.scene,
                max_total=9,
                max_per_actor=eff_max_per_actor,
            )
        else:
            seen: set[str] = set()
            for name in actor_names:
                actor = project.actors[name]
                actor_added = 0
                for p in actor.portraits:
                    ps = str(p)
                    if ps not in seen and Path(ps).is_file() and actor_added < eff_max_per_actor:
                        seen.add(ps)
                        ref_images.append(ps)
                        actor_added += 1
                if actor.costume_reference is not None and actor_added < eff_max_per_actor:
                    cs = str(actor.costume_reference.image)
                    if cs not in seen and Path(cs).is_file():
                        seen.add(cs)
                        ref_images.append(cs)
                        actor_added += 1
            if shot.scene and shot.scene in project.scene_references:
                ss = str(project.scene_references[shot.scene].image)
                if ss not in seen and Path(ss).is_file():
                    seen.add(ss)
                    ref_images.append(ss)

    # Calibrated L3 sampling parameters (Issue #11 72-clip ablation on FastH3 4-step Turbo):
    # - Keep guidance_scale unset on 4-step Turbo omni (avoids distorting distilled trajectory)
    # - Preserve explicit flow_shift / REALIZER_OMNI_FLOW_SHIFT instead of hardcoding over user settings
    # - text_embed_scale=1.08 helps dialogue close-ups; 1.0 stays safest for dynamic motion
    # - blend(base_weight=0.5) beats replace cleanly when scheduling is enabled
    text_scale = (1.08 if category == "dialogue_closeup" else 1.0) if provider == "omni" else None
    use_schedule = bool(enable_l3_schedule and provider == "omni")

    return ShotControlPlan(
        shot_id=shot_id,
        duration=duration,
        fps=24,
        scene_setting=scene_setting,
        subtext=shot.subtext,
        raw_prompt=project.prompt(shot, state),
        camera=cam_ctrl,
        actor=primary_actor,
        lighting=light_ctrl,
        timeline=timeline,
        first_frame=first_frame_str,
        reference_images=ref_images[:9],
        prefer_schedule=use_schedule,
        preferred_mode="auto",
        flow_shift=flow_shift,
        text_embed_scale=text_scale,
        prompt_blend_mode="blend",
        prompt_base_weight=0.5,
    )


class FilmContext(Spec):
    """Compiled per-shot context bundle: IR, camera trajectory, lighting plan, and backend ShotPlan."""

    shot_id: str
    control_plan: ShotControlPlan
    compiled: CompiledShot
    camera_trajectory: CameraTrajectory
    lighting_plan: LightingPlan

    def metadata(self) -> dict[str, Any]:
        return {
            "shot_id": self.shot_id,
            "provider": self.compiled.provider,
            "mode": self.compiled.plan.mode,
            "reference_count": len(self.compiled.plan.reference_images),
            "has_first_frame": bool(self.compiled.plan.first_frame),
            "effective_duration": self.compiled.plan.duration,
            "effective_resolution": [
                self.camera_trajectory.intrinsics.width,
                self.camera_trajectory.intrinsics.height,
            ],
            "effective_flow_shift": self.compiled.plan.flow_shift,
            "prefer_schedule": self.control_plan.prefer_schedule,
            "frame_targets": self.compiled.frame_targets,
            "dropped_or_adapted": self.compiled.dropped_or_adapted,
            "fallback_reasons": self.compiled.fallback_reasons,
            "camera_terminal_check": self.camera_trajectory.terminal_check,
            "planned_lighting_transitions": self.lighting_plan.planned_transitions,
        }


def compile_project_shot(
    project: Project,
    shot_index: int,
    *,
    state: Story | None = None,
    anchor_frame: str | Path | None = None,
    memory: FilmMemory | None = None,
    provider: str = "omni",
    settings: Settings | None = None,
    width: int | None = None,
    height: int | None = None,
    enable_ref2va: bool = True,
    enable_l3_schedule: bool = False,
    flow_shift: float | None = None,
    max_per_actor: int | None = None,
) -> FilmContext:
    """Build complete FilmContext (Control IR + CameraTrajectory + LightingPlan + CompiledShot).

    When ``settings`` is provided, backend constraints (clamped duration, resolution/aspect
    ratio, and configured ``omni_flow_shift``) are applied BEFORE generating camera
    trajectories and lighting plans so exported plans match actual rendered frames.
    """
    shot = project.shots[shot_index - 1]
    shot_id = f"shot-{shot_index:03d}"
    eff_flow_shift = (
        flow_shift
        if flow_shift is not None
        else (settings.omni_flow_shift if (settings is not None and provider == "omni") else None)
    )
    pre_duration = shot.duration
    if settings is not None and not shot.sources:
        clamped_probe = clamp_plan(ShotPlan(prompt=shot.prompt, duration=shot.duration), settings)
        if clamped_probe.duration is not None:
            pre_duration = int(clamped_probe.duration)

    ir = shot_to_control_plan(
        project,
        shot_index,
        state=state,
        anchor_frame=anchor_frame,
        memory=memory,
        provider=provider,
        enable_ref2va=enable_ref2va,
        enable_l3_schedule=enable_l3_schedule,
        flow_shift=eff_flow_shift,
        max_per_actor=max_per_actor,
        effective_duration=pre_duration,
    )
    compiled = compile_shot_control(ir, provider=provider)
    eff_plan = clamp_plan(compiled.plan, settings) if (settings is not None and not shot.sources) else compiled.plan
    eff_duration = int(eff_plan.duration if eff_plan.duration is not None else ir.duration)

    if width is not None and height is not None:
        eff_w, eff_h = width, height
    elif settings is not None:
        eff_ratio = eff_plan.ratio if eff_plan.ratio and eff_plan.ratio != "adaptive" else settings.h3_ratio
        eff_w, eff_h, _ = _omni_dimensions(eff_plan.resolution or settings.h3_resolution, eff_ratio)
    else:
        eff_w, eff_h = 1344, 768

    if eff_duration != ir.duration:
        validate_shot_timing(shot, shot_index, eff_duration)
        ir = ir.model_copy(
            update={
                "duration": eff_duration,
                "timeline": _build_dialogue_timeline(shot, eff_duration),
            }
        )
        compiled = compiled.model_copy(
            update={"plan": eff_plan, "frame_targets": ir.beat_frame_ranges()}
        )
    elif eff_plan != compiled.plan:
        compiled = compiled.model_copy(update={"plan": eff_plan})

    cam_traj = plan_camera_trajectory(
        shot_id,
        shot.camera,
        duration=float(eff_duration),
        fps=ir.fps,
        width=eff_w,
        height=eff_h,
        aperture=ir.camera.aperture,
    )
    light_plan = infer_lighting_plan(
        shot_id,
        shot.lighting or ir.scene_setting,
        duration=float(eff_duration),
        fps=ir.fps,
        ambient_kelvin=ir.lighting.ambient_kelvin,
        key_kelvin=ir.lighting.key_kelvin,
        key_intensity=ir.lighting.key_intensity,
    )
    return FilmContext(
        shot_id=shot_id,
        control_plan=ir,
        compiled=compiled,
        camera_trajectory=cam_traj,
        lighting_plan=light_plan,
    )
