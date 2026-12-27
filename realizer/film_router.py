"""Shot-level multi-model routing & native Multi-Reference asset bundling."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field

from .film_project import Project, Shot, Spec
from .world import ShotPlan

ShotCategory = Literal["establishing", "action_physics", "dialogue_closeup", "long_take"]
ProviderName = Literal["fasth3", "h3", "veo", "kling", "seedance", "omni"]
GenMode = Literal["t2v", "i2v", "multi_ref"]

DEFAULT_PROVIDERS: tuple[ProviderName, ...] = (
    "fasth3",
    "h3",
    "veo",
    "kling",
    "seedance",
    "omni",
)

_PREFERENCE: dict[ShotCategory, tuple[ProviderName, ...]] = {
    "dialogue_closeup": ("veo", "kling", "h3", "fasth3", "omni", "seedance"),
    "long_take": ("seedance", "h3", "kling", "fasth3", "veo", "omni"),
    "action_physics": ("fasth3", "h3", "kling", "seedance", "veo", "omni"),
    "establishing": ("fasth3", "h3", "seedance", "veo", "kling", "omni"),
}

_MULTI_REF_PROVIDERS: set[str] = {"veo", "kling", "h3", "seedance"}


class ReferenceItem(Spec):
    role: Literal["actor", "costume", "scene", "first_frame"]
    name: str
    path: str


class ShotRoute(Spec):
    shot: int
    category: ShotCategory
    provider: ProviderName
    fallback_chain: list[ProviderName] = Field(default_factory=list)
    mode: GenMode
    references: list[ReferenceItem] = Field(default_factory=list)
    reason: str


def classify_shot(shot: Shot) -> ShotCategory:
    """Classify a shot into one of four production archetypes for optimal backend routing."""
    effective_dur = float(shot.target_duration if shot.target_duration is not None else shot.duration)
    if effective_dur >= 10.0:
        return "long_take"
    if shot.dialogue or shot.native_dialogue or (shot.cast and shot.camera.lens_mm >= 65):
        return "dialogue_closeup"
    motion_cue = f"{shot.camera.movement} {shot.prompt}"
    has_dynamic_motion = bool(
        re.search(
            r"track|orbit|crane|pan|chase|run|walk|sprint|explod|drift|跟拍|追|跑|摇镜|环绕",
            motion_cue,
            re.IGNORECASE,
        )
    )
    if (not shot.cast or shot.camera.lens_mm < 35) and not has_dynamic_motion:
        return "establishing"
    return "action_physics"


def collect_references(project: Project, shot: Shot) -> list[ReferenceItem]:
    """Bundle actor portraits, costume references, scene set image, and first_frame for multi-ref APIs."""
    refs: list[ReferenceItem] = []
    seen: set[str] = set()

    def add(role: Literal["actor", "costume", "scene", "first_frame"], name: str, path: object) -> None:
        key = str(path)
        if key in seen:
            return
        seen.add(key)
        refs.append(ReferenceItem(role=role, name=name, path=key))

    if shot.first_frame is not None:
        add("first_frame", "first_frame", shot.first_frame)
    for actor_name in shot.cast:
        actor = project.actors.get(actor_name)
        if not actor:
            continue
        for portrait in actor.portraits:
            add("actor", actor_name, portrait)
        if actor.costume_reference is not None:
            add("costume", actor_name, actor.costume_reference.image)
    if shot.scene and shot.scene in project.scene_references:
        add("scene", shot.scene, project.scene_references[shot.scene].image)
    return refs


def route_shot(
    project: Project,
    shot_index: int,
    *,
    available: tuple[ProviderName, ...] = DEFAULT_PROVIDERS,
) -> ShotRoute:
    """Select the best video backend, fallback chain, and generation mode for one shot (1-based index)."""
    if not available:
        raise ValueError("at least one available provider is required")
    shot = project.shots[shot_index - 1]
    category = classify_shot(shot)
    ordered = [p for p in _PREFERENCE[category] if p in available]
    if not ordered:
        ordered = list(available)
    provider = ordered[0]
    refs = collect_references(project, shot)

    has_anchor = bool(shot.continue_previous or shot.resume_scene or shot.first_frame is not None or shot.use_previs)
    if len(refs) >= 2 and provider in _MULTI_REF_PROVIDERS:
        mode: GenMode = "multi_ref"
    elif has_anchor or refs:
        mode = "i2v"
    else:
        mode = "t2v"

    reasons = {
        "dialogue_closeup": "Dialogue/close-up favors facial micro-expressions and identity fidelity",
        "long_take": "Extended >=10s beat favors long-horizon temporal coherence",
        "action_physics": "Dynamic motion/camera move favors physical fidelity & native stereo audio",
        "establishing": "Wide establishing shot favors spatial scale & lighting atmosphere",
    }
    return ShotRoute(
        shot=shot_index,
        category=category,
        provider=provider,
        fallback_chain=ordered[1:],
        mode=mode,
        references=refs,
        reason=reasons[category],
    )


def route_project(
    project: Project,
    *,
    available: tuple[ProviderName, ...] = DEFAULT_PROVIDERS,
) -> dict:
    """Produce a shot-by-shot multi-model routing manifest for the entire project."""
    routes = [route_shot(project, i, available=available) for i in range(1, len(project.shots) + 1)]
    counts: dict[str, int] = {}
    for r in routes:
        counts[r.provider] = counts.get(r.provider, 0) + 1
    return {
        "title": project.title,
        "available_providers": list(available),
        "provider_counts": counts,
        "multi_ref_shots": [r.shot for r in routes if r.mode == "multi_ref"],
        "shots": [r.model_dump() for r in routes],
    }


_DIFFUSION_PRESETS: dict[ShotCategory, dict[str, object]] = {
    "dialogue_closeup": {
        "guidance_scale": 6.5,
        "flow_shift": 3.5,
        "negative_prompt": "plastic skin, waxy face, morphing eyes, distorted lips, extra fingers, over-saturated neon glow",
    },
    "establishing": {
        "guidance_scale": 4.5,
        "flow_shift": 7.0,
        "negative_prompt": "over-sharpened CGI look, unnatural HDR, flickering architecture, warped perspective",
    },
    "action_physics": {
        "guidance_scale": 5.5,
        "flow_shift": 5.0,
        "negative_prompt": "warped limbs, melting objects, erratic camera jitter, duplicated subjects, frame shimmer",
    },
    "long_take": {
        "guidance_scale": 5.0,
        "flow_shift": 6.0,
        "negative_prompt": "identity drift, sudden lighting jump, background morphing, temporal flicker",
    },
}


def build_shot_plan(
    project: Project,
    shot_index: int,
    *,
    available: tuple[ProviderName, ...] = DEFAULT_PROVIDERS,
    anchor_frame: str | None = None,
) -> ShotPlan:
    """Compile a Project shot into a fine-grained ShotPlan with R2V refs & diffusion controls."""
    shot = project.shots[shot_index - 1]
    route = route_shot(project, shot_index, available=available)
    preset = _DIFFUSION_PRESETS[route.category]
    prompt = project.prompt(shot)

    first_frame = anchor_frame or (str(shot.first_frame) if shot.first_frame is not None else None)
    # H3 V2 enforces mutual exclusion between first/last_frame and reference_images.
    if first_frame:
        mode = "i2v"
        ref_images: list[str] = []
    elif route.references:
        mode = "r2v"
        ref_images = [r.path for r in route.references[:9]]
    else:
        mode = "t2v"
        ref_images = []

    return ShotPlan(
        prompt=prompt,
        mode=mode,
        first_frame=first_frame,
        reference_images=ref_images,
        duration=shot.duration,
        guidance_scale=float(preset["guidance_scale"]),
        flow_shift=float(preset["flow_shift"]),
        negative_prompt=str(preset["negative_prompt"]),
        hard_cut=not (shot.continue_previous or shot.resume_scene),
        rationale=f"[{route.provider}/{route.category}] {route.reason}",
    )


def production_route(shot: Shot, enabled: tuple[str, ...]) -> str:
    """Choose before submission. Never retry an accepted task on another provider."""
    if not enabled or set(enabled) - {"omni", "h3", "sand"}:
        raise ValueError("select at least one of omni, h3, sand")
    category = classify_shot(shot)
    priorities = {
        "dialogue_closeup": ("h3", "omni", "sand"),
        "long_take": ("sand", "h3", "omni"),
        "action_physics": ("omni", "h3", "sand"),
        "establishing": ("sand", "omni", "h3"),
    }
    # The local 24 fps engine accepts 5–14 seconds and is the only
    # implementation that consumes an explicit diffusion schedule.
    choices = [p for p in priorities[category] if p in enabled and
               (p != "omni" or 5 <= shot.duration <= 14)]
    if not choices:
        raise ValueError(f"no enabled backend supports {shot.duration}s")
    if shot.prefer_schedule and "omni" in choices:
        return "omni"
    return choices[0]
