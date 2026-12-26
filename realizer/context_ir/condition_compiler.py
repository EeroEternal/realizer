"""Compile a ShotControlPlan into a capability-verified ShotPlan + explicit drop/fallback report."""

from __future__ import annotations

from pydantic import Field

from ..film_project import Spec
from ..h3 import BACKEND_CAPABILITIES, validate_against_capabilities
from ..world import ShotPlan
from .shot_control import ShotControlPlan
from .spatiotemporal import compile_video_timeline


class CompiledShot(Spec):
    shot_id: str
    provider: str
    plan: ShotPlan
    frame_targets: list[dict] = Field(default_factory=list)
    dropped_or_adapted: list[str] = Field(default_factory=list)
    fallback_reasons: list[str] = Field(default_factory=list)


def _render_prompt(ir: ShotControlPlan) -> tuple[str, str, str]:
    """Return (full_prompt, early_structure_prompt, late_detail_prompt)."""
    cam = ir.camera
    cam_desc = f"{cam.lens_mm:g}mm cinema lens, {cam.movement}"
    if cam.aperture:
        cam_desc += f", f/{cam.aperture:g} shallow depth of field"
    if cam.focus:
        cam_desc += f", focus on {cam.focus}"

    parts = [cam_desc]
    if ir.scene_setting:
        parts.append(ir.scene_setting)
    if ir.actor:
        actor_line = f"{ir.actor.identity}"
        if ir.actor.costume:
            actor_line += f" wearing {ir.actor.costume}"
        if ir.actor.axis_side:
            actor_line += f" positioned screen {ir.actor.axis_side}"
        if ir.actor.gaze:
            actor_line += f" looking {ir.actor.gaze}"
        if ir.actor.head_rotation_deg:
            a0, a1 = ir.actor.head_rotation_deg
            actor_line += f", head turns from {a0:g} deg to {a1:g} deg"
        parts.append(actor_line)
    if ir.subtext:
        parts.append(f"subtext shown through physical behavior: {ir.subtext}")

    light = ir.lighting
    light_bits = []
    if light.description:
        light_bits.append(light.description)
    if light.ambient_kelvin:
        light_bits.append(f"ambient {light.ambient_kelvin}K")
    if light.key_kelvin:
        light_bits.append(f"key light {light.key_kelvin}K")
    if light.key_intensity:
        light_bits.append(f"key intensity rises {light.key_intensity[0]:g} to {light.key_intensity[1]:g}")
    if light_bits:
        parts.append("Lighting: " + ", ".join(light_bits))

    if ir.timeline:
        beats = "; ".join(f"{b.time[0]:g}-{b.time[1]:g}s {b.action}" for b in ir.timeline)
        parts.append(f"Action sequence: {beats}")

    full_prompt = ". ".join(parts) + "."
    early_prompt = f"{cam_desc}. {ir.scene_setting or 'balanced cinema framing'}."
    late_prompt = (
        "subtle 35mm analog film grain, natural skin and fabric texture, "
        + (", ".join(light_bits) if light_bits else "consistent motivated lighting")
    )
    return full_prompt, early_prompt, late_prompt


def compile_shot_control(ir: ShotControlPlan, provider: str = "omni") -> CompiledShot:
    """Compile backend-agnostic ShotControlPlan for a target provider without silent asset drops."""
    caps = BACKEND_CAPABILITIES.get(provider)
    if caps is None:
        raise ValueError(f"unknown provider: {provider}")

    full_prompt, early_prompt, late_prompt = _render_prompt(ir)
    adapted: list[str] = []

    # Collect all reference images (explicit + actor portraits)
    all_refs: list[str] = []
    for p in [*ir.reference_images, *(ir.actor.portraits if ir.actor else [])]:
        if p not in all_refs:
            all_refs.append(p)

    has_frames = bool(ir.first_frame or ir.last_frame)
    first_frame = ir.first_frame
    last_frame = ir.last_frame
    ref_images: list[str] = []

    if ir.preferred_mode == "t2v":
        mode = "t2v"
        if has_frames or all_refs:
            adapted.append("preferred_mode='t2v' explicitly omitted frames/references")
            first_frame = last_frame = None
    elif ir.preferred_mode == "i2v" or (ir.preferred_mode == "auto" and has_frames):
        mode = "i2v"
        if all_refs:
            adapted.append(
                f"kept first/last frame over {len(all_refs)} reference_images due to mutual exclusion"
            )
    elif ir.preferred_mode == "r2v" or (ir.preferred_mode == "auto" and all_refs):
        if "r2v" in caps["modes"] and int(caps["max_reference_images"]) > 0:
            mode = "r2v"
            max_r = int(caps["max_reference_images"])
            ref_images = all_refs[:max_r]
            if len(all_refs) > max_r:
                adapted.append(f"capped reference_images from {len(all_refs)} to {max_r}")
        else:
            # Explicit failure via validate_against_capabilities if caller forced r2v;
            # in auto mode, adapt cleanly to t2v with explicit warning instead of silent drop.
            if ir.preferred_mode == "r2v":
                mode = "r2v"
                ref_images = all_refs
            else:
                mode = "t2v"
                adapted.append(
                    f"{provider} lacks Ref2VA; adapted {len(all_refs)} reference_images to text-only prompt"
                )
    else:
        mode = "t2v"

    if ir.camera.distance_m or (ir.actor and ir.actor.head_rotation_deg):
        adapted.append(
            "geometric controls (distance_m / head_rotation_deg) compiled into text/previs cues (no native 3D matrix input)"
        )

    schedule = []
    blend_mode = None
    base_weight = None
    blend_curve = None
    num_steps = None
    guidance_scale = None
    flow_shift = None
    text_embed_scale = None
    negative_prompt = None
    layer_controls: list[dict] = []
    attention_biases: list[dict] = []
    enable_video_timeline = False
    enable_spatial_regions = False
    compiled_timeline: list[dict] = []
    compiled_regions: list[dict] = []

    if ir.diffusion is not None:
        d = ir.diffusion
        num_steps = d.num_inference_steps
        guidance_scale = d.guidance_scale
        flow_shift = d.flow_shift
        text_embed_scale = d.text_embed_scale
        blend_mode = d.prompt_blend_mode
        blend_curve = d.prompt_blend_curve
        base_weight = d.prompt_base_weight
        negative_prompt = d.negative_prompt
        if d.prompt_schedule:
            schedule = list(d.prompt_schedule)
        layer_controls = list(d.layer_controls)
        attention_biases = list(d.attention_biases)
        enable_video_timeline = bool(d.enable_video_timeline)
        enable_spatial_regions = bool(d.enable_spatial_regions)

    if ir.prefer_schedule and not schedule:
        schedule = [
            {"start": 0.0, "end": 0.45, "weight": 1.0, "prompt": early_prompt},
            {"start": 0.45, "end": 1.0, "weight": 1.0, "prompt": late_prompt},
        ]
        if blend_mode is None:
            blend_mode = "blend"
        if base_weight is None:
            base_weight = 0.5

    if ir.timeline and (enable_video_timeline or ir.diffusion is not None):
        raw_events = [
            {
                "seconds": list(b.time),
                "subject": b.subject,
                "action": b.action,
                "lighting_cue": b.lighting_cue,
                "ramp_s": b.ramp_s,
                "weight": b.weight,
            }
            for b in ir.timeline
        ]
        compiled_timeline = compile_video_timeline(raw_events, duration_s=float(ir.duration), fps=ir.fps)

    if ir.regions:
        compiled_regions = [r.model_dump(mode="json") for r in ir.regions]
        if ir.diffusion is None:
            enable_spatial_regions = bool(caps.get("supports_spatial_regions"))

    if ir.constraints:
        adapted.append(f"recorded {len(ir.constraints)} immutable shot constraints")

    plan = ShotPlan(
        prompt=full_prompt,
        mode=mode,
        first_frame=first_frame,
        last_frame=last_frame,
        reference_images=ref_images,
        duration=ir.duration,
        num_inference_steps=num_steps,
        guidance_scale=guidance_scale,
        flow_shift=flow_shift,
        text_embed_scale=text_embed_scale,
        negative_prompt=negative_prompt,
        prompt_schedule=schedule,
        prompt_blend_mode=blend_mode,
        prompt_base_weight=base_weight,
        prompt_blend_curve=blend_curve,
        layer_controls=layer_controls,
        attention_biases=attention_biases,
        video_timeline=compiled_timeline,
        spatial_regions=compiled_regions,
        enable_video_timeline=enable_video_timeline,
        enable_spatial_regions=enable_spatial_regions,
        hard_cut=first_frame is None,
        rationale=f"compiled from Context IR {ir.shot_id} for {provider}",
    )
    check = validate_against_capabilities(plan, provider)
    return CompiledShot(
        shot_id=ir.shot_id,
        provider=provider,
        plan=plan,
        frame_targets=ir.beat_frame_ranges(),
        dropped_or_adapted=adapted,
        fallback_reasons=list(check["fallback_reasons"]),
    )
