"""MiniMax H3 V2 client.

Contract, read from the official international docs on 2026-12-11
(https://platform.minimax.io/docs/api-reference/video-generation-v2-create and
.../video-generation-v2-query):

* create:  ``POST {base}/video_generation``      -> ``{"task_id": "..."}``
* query:   ``GET  {base}/query/video_generation/{task_id}``
           -> ``{"task": {"id", "status", "content": {"url"}, "error": {...}}}``
           (``response_format=flat`` returns the task at the top level)
* status:  ``queued`` / ``running`` / ``succeeded`` / ``failed`` / ``cancelled``
* ``first_frame`` / ``last_frame`` roles are mutually exclusive with
  ``reference_*`` roles.
* t2v requires a concrete ratio; i2v is always ``adaptive``; r2v defaults to
  ``adaptive`` except on Lite / NC, which do not support it yet.
* a create request whose outcome is uncertain must not be blindly resent.

Request shapes are verified against the docs and one live generation; latency,
cost and continuity quality are measured, not guaranteed, and depend on the
account, model variant and resolution.

A second provider is wired in here: Sand AI's Ark-compatible endpoint
(``SandArkClient``). It speaks the same ``content[]`` + ``role`` shape, so the
director, the continuity chain and the engine are unchanged; only paths, a few
field names and the ratio rule differ. See ``build_sand_payload``.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import shutil
import time
import uuid
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import httpx

from .config import Settings
from .media import MediaError, render_placeholder, to_media_url
from .world import ShotPlan

MODEL_LIMITS: dict[str, dict[str, object]] = {
    "MiniMax-H3": {"resolutions": {"480P", "768P", "2K"}, "min": 4, "max": 15},
    "MiniMax-H3-Highspeed": {"resolutions": {"480P", "768P"}, "min": 4, "max": 15},
    "MiniMax-H3-Lite": {"resolutions": {"480P", "768P"}, "min": 4, "max": 15},
    "MiniMax-H3-Max": {"resolutions": {"480P", "768P"}, "min": 5, "max": 15},
    "MiniMax-H3-Max-Turbo": {"resolutions": {"480P", "768P"}, "min": 5, "max": 15},
    "MiniMax-H3-MG": {"resolutions": {"768P", "2K"}, "min": 4, "max": 15},
    "MiniMax-H3-NC": {"resolutions": {"480P", "768P"}, "min": 4, "max": 15},
}
# Lite and NC do not support `adaptive` yet; they need a concrete ratio.
NO_ADAPTIVE_RATIO = {"MiniMax-H3-Lite", "MiniMax-H3-NC"}
# Only these accept `extra.prompt_expansion_mode`.
SUPPORTS_EXTRA = {"MiniMax-H3-Max", "MiniMax-H3-Max-Turbo"}
RATIOS = {"21:9", "16:9", "4:3", "1:1", "3:4", "9:16", "adaptive"}
MAX_TEXT_CHARS = 7000
MAX_REFERENCE_IMAGES = 9
MAX_REFERENCE_VIDEOS = 3
MAX_REFERENCE_AUDIOS = 3

# Declarative backend capability matrix (Issue #11 & Issue #18 Protocol v1):
# every condition and parameter range is checked before dispatch so unsupported
# assets or controls are never silently dropped.
CONTROL_PROTOCOL_VERSION = "1.0"

BACKEND_CAPABILITIES: dict[str, dict[str, object]] = {
    "h3": {
        "protocol_version": CONTROL_PROTOCOL_VERSION,
        "modes": ("t2v", "i2v", "r2v"),
        "max_reference_images": MAX_REFERENCE_IMAGES,
        "max_reference_videos": MAX_REFERENCE_VIDEOS,
        "max_reference_audios": MAX_REFERENCE_AUDIOS,
        "supports_last_frame": True,
        "supports_guidance_scale": False,
        "supports_negative_prompt": False,
        "supports_prompt_schedule": False,
        "supports_text_embed_scale": False,
        "supports_blend_curves": (),
        "supports_layer_control": False,
        "supports_attention_bias": False,
        "supports_video_timeline": False,
        "supports_spatial_regions": False,
        "supports_kv_cache": False,
        "supports_mid_preview": False,
        "mutually_exclusive_frames_and_refs": True,
        "param_ranges": {
            "duration": (4, 15),
        },
    },
    "sand": {
        "protocol_version": CONTROL_PROTOCOL_VERSION,
        "modes": ("t2v", "i2v", "r2v"),
        "max_reference_images": MAX_REFERENCE_IMAGES,
        "max_reference_videos": MAX_REFERENCE_VIDEOS,
        "max_reference_audios": MAX_REFERENCE_AUDIOS,
        "supports_last_frame": True,
        "supports_guidance_scale": False,
        "supports_negative_prompt": False,
        "supports_prompt_schedule": False,
        "supports_text_embed_scale": False,
        "supports_blend_curves": (),
        "supports_layer_control": False,
        "supports_attention_bias": False,
        "supports_video_timeline": False,
        "supports_spatial_regions": False,
        "supports_kv_cache": False,
        "supports_mid_preview": False,
        "mutually_exclusive_frames_and_refs": True,
        "param_ranges": {
            "duration": (4, 20),
        },
    },
    "omni": {
        "protocol_version": CONTROL_PROTOCOL_VERSION,
        "modes": ("t2v", "i2v", "r2v"),
        "max_reference_images": MAX_REFERENCE_IMAGES,
        "max_reference_videos": 0,
        "max_reference_audios": 0,
        "supports_last_frame": True,
        "supports_guidance_scale": True,
        "supports_negative_prompt": True,
        "supports_prompt_schedule": True,
        "supports_text_embed_scale": True,
        "supports_blend_curves": ("constant", "linear", "cosine"),
        "supports_layer_control": True,
        "supports_attention_bias": True,
        "supports_video_timeline": True,
        "supports_spatial_regions": True,
        "supports_kv_cache": True,
        "supports_mid_preview": True,
        "mutually_exclusive_frames_and_refs": True,
        "param_ranges": {
            "duration": (5, 14),
            "num_inference_steps": (1, 50),
            "guidance_scale": (1.0, 15.0),
            "flow_shift": (1.0, 16.0),
            "text_embed_scale": (0.1, 3.0),
            "prompt_base_weight": (0.0, 2.0),
            "attention_bias": (-6.0, 6.0),
            "layer_index": (0, 49),
        },
    },
    "mock": {
        "protocol_version": CONTROL_PROTOCOL_VERSION,
        "modes": ("t2v", "i2v", "r2v"),
        "max_reference_images": MAX_REFERENCE_IMAGES,
        "max_reference_videos": MAX_REFERENCE_VIDEOS,
        "max_reference_audios": MAX_REFERENCE_AUDIOS,
        "supports_last_frame": True,
        "supports_guidance_scale": True,
        "supports_negative_prompt": True,
        "supports_prompt_schedule": True,
        "supports_text_embed_scale": True,
        "supports_blend_curves": ("constant", "linear", "cosine"),
        "supports_layer_control": True,
        "supports_attention_bias": True,
        "supports_video_timeline": True,
        "supports_spatial_regions": True,
        "supports_kv_cache": True,
        "supports_mid_preview": True,
        "mutually_exclusive_frames_and_refs": True,
        "param_ranges": {
            "duration": (4, 15),
            "num_inference_steps": (1, 50),
            "guidance_scale": (1.0, 15.0),
            "flow_shift": (1.0, 16.0),
            "text_embed_scale": (0.1, 3.0),
            "prompt_base_weight": (0.0, 2.0),
            "attention_bias": (-6.0, 6.0),
            "layer_index": (0, 49),
        },
    },
}


def _asset_id(value: str) -> str:
    """Return a non-secret, deterministic asset identifier (never logs raw keys or full URLs)."""
    digest = hashlib.sha256(value.encode("utf-8", errors="replace")).hexdigest()[:12]
    name = Path(value).name if not value.startswith(("http://", "https://", "data:")) else "uri"
    return f"{name}#{digest}"


def validate_against_capabilities(
    plan: ShotPlan,
    provider: str,
    *,
    required_capabilities: list[str] | None = None,
    capability_override: dict[str, object] | None = None,
) -> dict[str, object]:
    """Check ShotPlan against backend capabilities & ranges; fail fast on required gaps."""
    base_caps = BACKEND_CAPABILITIES.get(provider)
    if base_caps is None:
        raise H3Error(f"unknown backend provider: {provider}")
    caps = {**base_caps, **(capability_override or {})}

    has_frames = bool(plan.first_frame or plan.last_frame)
    has_refs = bool(plan.reference_images or plan.reference_videos or plan.reference_audios)
    if caps["mutually_exclusive_frames_and_refs"] and has_frames and has_refs:
        raise H3Error(
            f"{provider}: first/last frame roles cannot be combined with reference roles"
        )
    if plan.mode not in caps["modes"]:
        raise H3Error(
            f"{provider} backend does not support mode={plan.mode!r} "
            f"(supported: {list(caps['modes'])}); route to a Ref2VA-capable backend or supply first_frame"
        )
    if plan.mode == "r2v" and not has_refs:
        raise H3Error(
            f"{provider} backend requires at least one reference asset for mode='r2v'"
        )
    if len(plan.reference_images) > int(caps["max_reference_images"]):
        raise H3Error(
            f"{provider} backend supports at most {caps['max_reference_images']} reference_images, "
            f"got {len(plan.reference_images)} (refusing to silently drop references)"
        )
    if len(plan.reference_videos) > int(caps["max_reference_videos"]):
        raise H3Error(
            f"{provider} backend supports at most {caps['max_reference_videos']} reference_videos, "
            f"got {len(plan.reference_videos)}"
        )
    if len(plan.reference_audios) > int(caps["max_reference_audios"]):
        raise H3Error(
            f"{provider} backend supports at most {caps['max_reference_audios']} reference_audios, "
            f"got {len(plan.reference_audios)}"
        )
    if plan.last_frame and not caps["supports_last_frame"]:
        raise H3Error(f"{provider} backend does not support last_frame")

    # Required capability check (fail before submission if explicitly requested)
    for req_cap in required_capabilities or []:
        if not caps.get(req_cap):
            raise H3Error(f"{provider} backend lacks required capability {req_cap!r}")

    # Numeric parameter range checks
    ranges = caps.get("param_ranges") if isinstance(caps.get("param_ranges"), dict) else {}
    for field_name in (
        "num_inference_steps",
        "guidance_scale",
        "flow_shift",
        "text_embed_scale",
        "prompt_base_weight",
    ):
        val = getattr(plan, field_name, None)
        if val is not None and field_name in ranges:
            lo, hi = ranges[field_name]
            if float(val) < float(lo) or float(val) > float(hi):
                raise H3Error(
                    f"{provider}: {field_name}={val} outside supported range [{lo}, {hi}]"
                )

    # Validate layer_controls and attention_biases bounds to prevent unbounded expansion
    if "layer_index" in ranges:
        l_lo, l_hi = int(ranges["layer_index"][0]), int(ranges["layer_index"][1])
    elif caps.get("num_transformer_layers"):
        l_lo, l_hi = 0, int(caps["num_transformer_layers"]) - 1
    else:
        l_lo, l_hi = 0, 127
    for idx, rule in enumerate(plan.layer_controls or []):
        if isinstance(rule, dict):
            sl = int(rule.get("start_layer", rule.get("layer", 0)))
            el = int(rule.get("end_layer", rule.get("layer", sl)))
            if sl < l_lo or el < sl or el > l_hi:
                raise H3Error(
                    f"{provider}: layer_controls[{idx}] layer range [{sl}, {el}] outside supported [{l_lo}, {l_hi}]"
                )
    # Also validate composed overlapping layer control scales before dispatch
    composed_bounds = {
        "text_scale": (0.1, 3.0),
        "attn_scale": (0.1, 2.5),
        "mlp_scale": (0.1, 2.5),
        "residual_gate": (0.0, 2.0),
    }
    raw_lc = [r for r in (plan.layer_controls or []) if isinstance(r, dict)]
    if raw_lc:
        import math

        probes = sorted(
            {
                p
                for r in raw_lc
                for p in (
                    float(r.get("start_progress", 0.0)),
                    float(r.get("end_progress", 1.0)),
                    0.5 * (float(r.get("start_progress", 0.0)) + float(r.get("end_progress", 1.0))),
                )
            }
        )
        for p in probes:
            acc: dict[int, dict[str, float]] = {}
            for r in raw_lc:
                sp = float(r.get("start_progress", 0.0))
                ep = float(r.get("end_progress", 1.0))
                if not (sp <= p <= ep):
                    continue
                sl = int(r.get("start_layer", r.get("layer", 0)))
                el = int(r.get("end_layer", r.get("layer", sl)))
                for lid in range(sl, el + 1):
                    cur = acc.setdefault(
                        lid, {"text_scale": 1.0, "attn_scale": 1.0, "mlp_scale": 1.0, "residual_gate": 1.0}
                    )
                    for key, (lo, hi) in composed_bounds.items():
                        val = float(r.get(key, 1.0))
                        prod = cur[key] * val
                        if not math.isfinite(prod) or prod < lo or prod > hi:
                            raise H3Error(
                                f"{provider}: composed {key}={prod:.4f} at layer {lid} (progress={p}) "
                                f"outside safe bounds [{lo}, {hi}]"
                            )
                        cur[key] = prod
    b_lo, b_hi = ranges.get("attention_bias", (-6.0, 6.0))
    for idx, rule in enumerate(plan.attention_biases or []):
        if isinstance(rule, dict):
            sl = int(rule.get("start_layer", rule.get("layer", 0)))
            el = int(rule.get("end_layer", rule.get("layer", sl)))
            if sl < l_lo or el < sl or el > l_hi:
                raise H3Error(
                    f"{provider}: attention_biases[{idx}] layer range [{sl}, {el}] outside supported [{l_lo}, {l_hi}]"
                )
            bval = float(rule.get("bias", 0.0))
            if bval < float(b_lo) or bval > float(b_hi):
                raise H3Error(
                    f"{provider}: attention_biases[{idx}] bias={bval} outside supported [{b_lo}, {b_hi}]"
                )

    fallback_reasons: list[str] = []
    if plan.guidance_scale is not None and not caps["supports_guidance_scale"]:
        fallback_reasons.append(f"guidance_scale={plan.guidance_scale} ignored by {provider} (fallback: backend default)")
    if plan.negative_prompt and not caps["supports_negative_prompt"]:
        fallback_reasons.append(f"negative_prompt ignored by {provider} (fallback: omit negative prompt)")
    if plan.prompt_schedule and not caps["supports_prompt_schedule"]:
        fallback_reasons.append(
            f"prompt_schedule ({len(plan.prompt_schedule)} segs) ignored by {provider} (fallback: single base prompt)"
        )
    if plan.text_embed_scale is not None and abs(plan.text_embed_scale - 1.0) > 1e-4 and not caps["supports_text_embed_scale"]:
        fallback_reasons.append(f"text_embed_scale={plan.text_embed_scale} ignored by {provider} (fallback: 1.0)")
    curves = caps.get("supports_blend_curves") or ()
    if plan.prompt_blend_curve and plan.prompt_blend_curve not in curves:
        fallback_reasons.append(
            f"prompt_blend_curve={plan.prompt_blend_curve} unsupported by {provider} (fallback: none)"
        )
    if (plan.prompt_blend_mode is not None or plan.prompt_base_weight is not None) and not caps["supports_prompt_schedule"]:
        fallback_reasons.append(
            f"prompt_blend controls unsupported by {provider} (fallback: single base prompt)"
        )
    if plan.flow_shift is not None and "flow_shift" not in ranges:
        fallback_reasons.append(
            f"flow_shift={plan.flow_shift} ignored by {provider} (fallback: backend default)"
        )
    if plan.layer_controls and not caps.get("supports_layer_control"):
        fallback_reasons.append(
            f"layer_controls ({len(plan.layer_controls)} rules) downgraded by {provider} (fallback: uniform layers)"
        )
    if plan.attention_biases and not caps.get("supports_attention_bias"):
        fallback_reasons.append(
            f"attention_biases ({len(plan.attention_biases)} rules) downgraded by {provider} (fallback: standard attention)"
        )
    if (plan.enable_video_timeline or plan.video_timeline) and not caps.get("supports_video_timeline"):
        fallback_reasons.append(
            f"video_timeline ({len(plan.video_timeline)} events) downgraded by {provider} (fallback: text prompt cues)"
        )
    if (plan.enable_spatial_regions or plan.spatial_regions) and not caps.get("supports_spatial_regions"):
        fallback_reasons.append(
            f"spatial_regions ({len(plan.spatial_regions)} regions) downgraded by {provider} (fallback: global prompt)"
        )
    if plan.consistency_cache_config and not caps.get("supports_kv_cache"):
        fallback_reasons.append(
            f"consistency_cache_config downgraded by {provider} (fallback: native Ref2VA / anchor frame)"
        )
    if plan.mid_preview_config and plan.mid_preview_config.get("enabled") and not caps.get("supports_mid_preview"):
        fallback_reasons.append(
            f"mid_preview_config downgraded by {provider} (fallback: full generation)"
        )

    assets: list[dict[str, str]] = []
    if plan.first_frame:
        assets.append({"role": "first_frame", "asset_id": _asset_id(plan.first_frame)})
    if plan.last_frame:
        assets.append({"role": "last_frame", "asset_id": _asset_id(plan.last_frame)})
    for ref in plan.reference_images:
        assets.append({"role": "reference_image", "asset_id": _asset_id(ref)})
    for ref in plan.reference_videos:
        assets.append({"role": "reference_video", "asset_id": _asset_id(ref)})
    for ref in plan.reference_audios:
        assets.append({"role": "reference_audio", "asset_id": _asset_id(ref)})

    return {
        "provider": provider,
        "protocol_version": caps.get("protocol_version", CONTROL_PROTOCOL_VERSION),
        "capabilities": caps,
        "assets": assets,
        "fallback_reasons": fallback_reasons,
    }


def build_execution_audit(
    plan: ShotPlan,
    provider: str,
    *,
    model: str,
    seed: int | None = None,
    requested_params: dict[str, object] | None = None,
    effective_params: dict[str, object] | None = None,
    denoise_trace: dict[str, object] | None = None,
) -> dict[str, object]:
    """Build a sanitized, credential-free execution audit record for one generation."""
    check = validate_against_capabilities(plan, provider)
    return {
        "provider": provider,
        "model": model,
        "mode": plan.mode,
        "seed": seed,
        "assets": check["assets"],
        "requested_params": dict(requested_params or {}),
        "effective_params": dict(effective_params or {}),
        "fallback_reasons": check["fallback_reasons"],
        "denoise_trace": denoise_trace,
    }

# --- Sand AI (Ark-compatible) ---------------------------------------------
# Verified against the live API on 2026-12-11: 1080p, 16:9, text-to-video and
# first-frame continuation at 5 s and 15 s, plus a 20 s text-to-video shot.
# 20 s is the top of the range below; whether the API accepts more is unknown.
# `h3_max_duration` (default 15) still caps a session, so 20 s needs that too.
SAND_MODEL_LIMITS: dict[str, dict[str, object]] = {
    "magi-2": {"resolutions": {"1080p"}, "default_resolution": "1080p", "min": 4, "max": 20},
    "magi-2-local": {
        "resolutions": {"480p", "540p", "720p"},
        "default_resolution": "480p",
        "min": 2,
        "max": 30,
    },
    "magi-2-nvfp4": {
        "resolutions": {"480p", "540p", "720p"},
        "default_resolution": "480p",
        "min": 2,
        "max": 30,
    },
}
SAND_LOCAL_MODELS = {"magi-2-local", "magi-2-nvfp4"}


def is_local_sand(settings: Settings) -> bool:
    """True when Sand points to a local MAGI-2 Ark server rather than cloud Sand AI."""
    base = (settings.sand_base_url or "").strip().lower()
    return (
        settings.sand_model in SAND_LOCAL_MODELS
        or base.startswith(("http://127.0.0.1", "http://localhost", "http://[::1]"))
    )
# Sand has no `adaptive` ratio: a first-frame request still needs a concrete one.
SAND_RATIOS = {"21:9", "16:9", "4:3", "1:1", "3:4", "9:16"}
SAND_DEFAULT_RESOLUTION = "1080p"

_TERMINAL = {"succeeded", "failed", "cancelled", "expired"}


class H3Error(RuntimeError):
    def __init__(
        self,
        message: str,
        *,
        code: str | None = None,
        request_id: str | None = None,
        http_status: int | None = None,
        uncertain: bool = False,
    ) -> None:
        super().__init__(message)
        self.code = code
        self.request_id = request_id
        self.http_status = http_status
        self.uncertain = uncertain

    def __str__(self) -> str:  # keep request_id visible in logs
        base = super().__str__()
        extras = [x for x in (f"code={self.code}", f"request_id={self.request_id}") if x]
        return f"{base} ({', '.join(extras)})" if extras else base


@dataclass
class TaskInfo:
    id: str
    status: str
    url: str | None = None
    error: str | None = None
    # Present when the task was created with response_format=flat.
    usage: dict | None = None
    resolution: str | None = None
    duration: int | None = None
    audit: dict | None = None

    @property
    def done(self) -> bool:
        return self.status in _TERMINAL


def clamp_plan(plan: ShotPlan, settings: Settings) -> ShotPlan:
    """Force duration / resolution / ratio into what the model accepts."""
    if settings.h3_provider == "sand":
        return clamp_sand_plan(plan, settings)
    limits = MODEL_LIMITS.get(settings.h3_model, MODEL_LIMITS["MiniMax-H3"])
    resolutions = limits["resolutions"]
    duration = plan.duration or settings.h3_duration
    lowest = int(limits["min"])
    highest = min(int(limits["max"]), max(lowest, int(settings.h3_max_duration or limits["max"])))
    if settings.h3_provider == "omni":
        # FastH3 at 24 fps aligns requests up to 17*n+5 frames. Four
        # seconds becomes 107 frames, fifteen becomes 362 (valid: 120..360).
        lowest, highest = 5, min(14, highest)
    duration = max(lowest, min(highest, int(duration)))
    resolution = plan.resolution or settings.h3_resolution
    if resolution not in resolutions:
        # Fall back to the cheapest documented output rather than the largest.
        resolution = "768P" if "768P" in resolutions else sorted(resolutions)[0]

    explicit = plan.ratio if plan.ratio in RATIOS and plan.ratio != "adaptive" else None
    if explicit is None:
        explicit = settings.h3_ratio if settings.h3_ratio in RATIOS else "16:9"
    if explicit == "adaptive":
        explicit = "16:9"
    if plan.mode == "t2v":
        ratio = explicit  # t2v requires a concrete ratio
    elif settings.h3_model in NO_ADAPTIVE_RATIO:
        ratio = explicit
    else:
        # i2v is always adaptive (driven by the input frame); r2v defaults to it.
        ratio = "adaptive"
    return plan.model_copy(
        update={"duration": duration, "resolution": resolution, "ratio": ratio}
    )


def clamp_sand_plan(plan: ShotPlan, settings: Settings) -> ShotPlan:
    """Force duration / resolution / ratio into what the Sand model accepts."""
    limits = SAND_MODEL_LIMITS.get(settings.sand_model, SAND_MODEL_LIMITS["magi-2"])
    resolutions = limits["resolutions"]
    default_res = str(limits.get("default_resolution", SAND_DEFAULT_RESOLUTION))
    duration = plan.duration or settings.h3_duration
    lowest = int(limits["min"])
    highest = min(int(limits["max"]), max(lowest, int(settings.h3_max_duration or limits["max"])))
    duration = max(lowest, min(highest, int(duration)))
    resolution = (plan.resolution or default_res).lower()
    if resolution not in resolutions:
        resolution = default_res if default_res in resolutions else sorted(resolutions)[0]
    # No `adaptive` here: even a first-frame request needs a concrete ratio.
    ratio = plan.ratio if plan.ratio in SAND_RATIOS else None
    if ratio is None:
        ratio = settings.h3_ratio if settings.h3_ratio in SAND_RATIOS else "16:9"
    return plan.model_copy(
        update={"duration": duration, "resolution": resolution, "ratio": ratio}
    )


def _media_item(kind: str, url: str, role: str) -> dict:
    key = {"image": "image_url", "video": "video_url", "audio": "audio_url"}[kind]
    return {"type": key, key: {"url": url}, "role": role}


def _validate_plan(plan: ShotPlan) -> str:
    """Shared plan checks. Returns the stripped prompt."""
    prompt = plan.prompt.strip()
    if not prompt:
        raise H3Error("prompt must not be empty")
    if len(prompt) > MAX_TEXT_CHARS:
        raise H3Error(f"prompt is {len(prompt)} chars, limit is {MAX_TEXT_CHARS}")

    has_frames = bool(plan.first_frame or plan.last_frame)
    has_refs = bool(plan.reference_images or plan.reference_videos or plan.reference_audios)
    if has_frames and has_refs:
        raise H3Error("first/last frame roles cannot be combined with reference roles")
    if plan.mode == "t2v" and (has_frames or has_refs):
        raise H3Error("t2v plan must not carry frames or references")
    if plan.mode == "i2v" and not has_frames:
        raise H3Error("i2v plan needs a first or last frame")
    if plan.mode == "r2v" and not has_refs:
        raise H3Error("r2v plan needs at least one reference")
    if plan.mode == "t2v" and plan.ratio == "adaptive":
        raise H3Error("text-to-video requires an explicit ratio")
    if len(plan.reference_images) > MAX_REFERENCE_IMAGES:
        raise H3Error(f"at most {MAX_REFERENCE_IMAGES} reference images")
    if len(plan.reference_videos) > MAX_REFERENCE_VIDEOS:
        raise H3Error(f"at most {MAX_REFERENCE_VIDEOS} reference videos")
    if len(plan.reference_audios) > MAX_REFERENCE_AUDIOS:
        raise H3Error(f"at most {MAX_REFERENCE_AUDIOS} reference audio clips")
    if plan.reference_audios and not (plan.reference_images or plan.reference_videos):
        raise H3Error("reference audio must travel with an image or video reference")
    return prompt


def build_payload(plan: ShotPlan, settings: Settings) -> dict:
    """Turn a ShotPlan into an H3 create request body, validating as we go."""
    plan = clamp_plan(plan, settings)
    prompt = _validate_plan(plan)

    try:
        content: list[dict] = [{"type": "text", "text": prompt}]
        if plan.first_frame:
            content.append(_media_item("image", to_media_url(plan.first_frame), "first_frame"))
        if plan.last_frame:
            content.append(_media_item("image", to_media_url(plan.last_frame), "last_frame"))
        for ref in plan.reference_images:
            content.append(_media_item("image", to_media_url(ref), "reference_image"))
        for ref in plan.reference_videos:
            content.append(_media_item("video", to_media_url(ref), "reference_video"))
        for ref in plan.reference_audios:
            content.append(_media_item("audio", to_media_url(ref), "reference_audio"))
    except MediaError as exc:
        raise H3Error(str(exc)) from exc

    payload: dict = {
        "model": settings.h3_model,
        "content": content,
        "resolution": plan.resolution,
        "duration": plan.duration,
        "ratio": plan.ratio,
    }
    if not settings.h3_audio:
        payload["audio"] = False
    if settings.h3_response_format and settings.h3_response_format != "task":
        payload["response_format"] = settings.h3_response_format
    if settings.h3_prompt_expansion and settings.h3_model in SUPPORTS_EXTRA:
        payload["extra"] = {"prompt_expansion_mode": settings.h3_prompt_expansion}
    if settings.h3_aigc_watermark:
        payload["aigc_watermark"] = True
    return payload


def _sand_media_url(kind: str, value: str) -> str:
    """Sand takes inline data URIs for images and audio, but not for video."""
    url = to_media_url(value)
    if kind == "video" and not url.startswith(("http://", "https://")):
        raise H3Error(
            "a Sand reference video must be a public HTTPS URL; inline data is not accepted"
        )
    return url


def build_sand_payload(
    plan: ShotPlan, settings: Settings, *, seed: int | None = None
) -> dict:
    """Turn a ShotPlan into a Sand AI Ark-compatible create request body.

    Same `content[]` + `role` shape as H3, so the continuity chain works
    unchanged. Differences that matter: no `adaptive` ratio, no `audio` /
    `response_format` / `extra` / `aigc_watermark` (the endpoint rejects
    unknown create fields), and the option is called `enhance_prompt`.
    """
    plan = clamp_sand_plan(plan, settings)
    prompt = _validate_plan(plan)

    try:
        content: list[dict] = [{"type": "text", "text": prompt}]
        if plan.first_frame:
            content.append(
                _media_item("image", _sand_media_url("image", plan.first_frame), "first_frame")
            )
        if plan.last_frame:
            content.append(
                _media_item("image", _sand_media_url("image", plan.last_frame), "last_frame")
            )
        for ref in plan.reference_images:
            content.append(
                _media_item("image", _sand_media_url("image", ref), "reference_image")
            )
        for ref in plan.reference_videos:
            content.append(
                _media_item("video", _sand_media_url("video", ref), "reference_video")
            )
        for ref in plan.reference_audios:
            content.append(
                _media_item("audio", _sand_media_url("audio", ref), "reference_audio")
            )
    except MediaError as exc:
        raise H3Error(str(exc)) from exc

    payload: dict = {
        "model": settings.sand_model,
        "content": content,
        "resolution": plan.resolution,
        "duration": plan.duration,
        "ratio": plan.ratio,
    }
    if seed is not None and is_local_sand(settings):
        payload["seed"] = int(seed)
    if settings.sand_enhance_prompt:
        payload["enhance_prompt"] = True
    return payload


def _raise_for_error(response: httpx.Response) -> None:
    if response.status_code < 400:
        body = _safe_json(response)
        base_resp = body.get("base_resp") if isinstance(body, dict) else None
        if isinstance(base_resp, dict) and base_resp.get("status_code"):
            raise H3Error(
                base_resp.get("status_msg", "H3 rejected the request"),
                code=str(base_resp.get("status_code")),
                http_status=response.status_code,
            )
        return
    body = _safe_json(response)
    err = body.get("error") if isinstance(body, dict) else None
    err = err if isinstance(err, dict) else {}
    message = err.get("message") or (response.text[:300] if response.text else "HTTP error")
    raise H3Error(
        message,
        code=err.get("type") or err.get("code"),
        request_id=body.get("request_id") if isinstance(body, dict) else None,
        http_status=response.status_code,
    )


def _safe_json(response: httpx.Response) -> dict:
    try:
        body = response.json()
    except ValueError:
        return {}
    return body if isinstance(body, dict) else {}


class H3Client:
    """Async client for the official H3 V2 endpoints."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._client = client or httpx.AsyncClient(timeout=httpx.Timeout(120.0))
        self._owns_client = client is None

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _headers(self) -> dict[str, str]:
        if not self.settings.h3_api_key:
            raise H3Error("H3 API key is not configured (REALIZER_H3_API_KEY)")
        return {
            "Authorization": f"Bearer {self.settings.h3_api_key}",
            "Content-Type": "application/json",
        }

    def _url(self, path: str) -> str:
        return self.settings.h3_base_url.rstrip("/") + path

    async def _with_retry(self, call, *, attempts: int = 3, delay: float | None = None):
        """Retry transport failures on free, idempotent calls.

        Only used for query and download. A create request is never retried:
        the task may already have been accepted and billed.
        """
        pause = self.settings.h3_retry_delay if delay is None else delay
        last: Exception | None = None
        for attempt in range(attempts):
            try:
                return await call()
            except httpx.HTTPError as exc:
                last = exc
                if attempt + 1 < attempts:
                    await asyncio.sleep(pause * (attempt + 1))
        raise H3Error(f"request failed after {attempts} attempts: {last}") from last

    async def create(self, plan: ShotPlan) -> str:
        payload = build_payload(plan, self.settings)
        try:
            response = await self._client.post(
                self._url("/video_generation"), headers=self._headers(), json=payload
            )
        except httpx.HTTPError as exc:
            # The task may or may not have been accepted; resending would risk
            # a duplicate paid generation.
            raise H3Error(f"create request failed: {exc}", uncertain=True) from exc
        _raise_for_error(response)
        task_id = _safe_json(response).get("task_id")
        if not task_id:
            raise H3Error("create response has no task_id", uncertain=True)
        return str(task_id)

    async def query(self, task_id: str) -> TaskInfo:
        async def call() -> httpx.Response:
            response = await self._client.get(
                self._url(f"/query/video_generation/{task_id}"), headers=self._headers()
            )
            _raise_for_error(response)
            return response

        response = await self._with_retry(call)
        body = _safe_json(response)
        # `response_format=task` nests the task; `flat` returns it at top level.
        task = body.get("task") if isinstance(body.get("task"), dict) else body
        status = str(task.get("status", "running"))
        content = task.get("content") or {}
        error = task.get("error") or {}
        error_text = None
        if isinstance(error, dict) and error:
            error_text = f"{error.get('code', '')}: {error.get('message', '')}".strip(": ")
        return TaskInfo(
            id=str(task.get("id", task_id)),
            status=status,
            url=content.get("url") if isinstance(content, dict) else None,
            error=error_text,
            usage=task.get("usage") if isinstance(task.get("usage"), dict) else None,
            resolution=task.get("resolution"),
            duration=task.get("duration"),
        )

    @property
    def poll_interval(self) -> float:
        """Seconds between polls; providers with stricter limits override this."""
        return self.settings.h3_poll_interval

    async def wait(self, task_id: str, on_update=None) -> TaskInfo:
        deadline = time.monotonic() + self.settings.h3_poll_timeout
        while True:
            info = await self.query(task_id)
            if on_update:
                on_update(info)
            if info.status == "succeeded":
                if not info.url:
                    raise H3Error("task succeeded without a content url")
                return info
            if info.status in _TERMINAL:
                raise H3Error(info.error or f"generation {info.status}")
            if time.monotonic() > deadline:
                raise H3Error(f"timed out after {self.settings.h3_poll_timeout:.0f}s")
            await asyncio.sleep(self.poll_interval)

    async def download(self, url: str, dest: str | Path) -> Path:
        dest = Path(dest)
        dest.parent.mkdir(parents=True, exist_ok=True)
        if url.startswith("file://"):
            shutil.copyfile(url[len("file://") :], dest)
            return dest
        if not url.startswith(("http://", "https://")):
            shutil.copyfile(url, dest)
            return dest

        async def call() -> Path:
            async with self._client.stream("GET", url) as response:
                if response.status_code >= 400:
                    raise H3Error(f"download failed with HTTP {response.status_code}")
                with dest.open("wb") as handle:
                    async for chunk in response.aiter_bytes():
                        handle.write(chunk)
            return dest

        return await self._with_retry(call)


class SandArkClient(H3Client):
    """Sand AI's Ark-compatible endpoint.

    Verified against the live API on 2026-12-11 with `magi-2`:
    ``POST {base}/contents/generations/tasks`` returns HTTP 200 and ``{"id"}``;
    ``GET {base}/contents/generations/tasks/{id}`` returns a flat task whose
    video sits at ``content.video_url``. There is no ``usage`` block, so cost
    falls back to the list-price estimate.
    """

    @property
    def poll_interval(self) -> float:
        return self.settings.sand_poll_interval

    def _headers(self) -> dict[str, str]:
        headers = {"Content-Type": "application/json"}
        if self.settings.sand_api_key:
            headers["Authorization"] = f"Bearer {self.settings.sand_api_key}"
            return headers
        if not is_local_sand(self.settings):
            raise H3Error("Sand API key is not configured (SAND_API_KEY)")
        return headers

    def _url(self, path: str) -> str:
        return self.settings.sand_base_url.rstrip("/") + path

    async def create(self, plan: ShotPlan, *, seed: int | None = None) -> str:
        payload = build_sand_payload(plan, self.settings, seed=seed)
        try:
            response = await self._client.post(
                self._url("/contents/generations/tasks"), headers=self._headers(), json=payload
            )
        except httpx.HTTPError as exc:
            # Same rule as H3: creation is not idempotent, so never resend.
            raise H3Error(f"create request failed: {exc}", uncertain=True) from exc
        _raise_for_error(response)
        task_id = _safe_json(response).get("id")
        if not task_id:
            raise H3Error("create response has no id", uncertain=True)
        return str(task_id)

    async def query(self, task_id: str) -> TaskInfo:
        async def call() -> httpx.Response:
            response = await self._client.get(
                self._url(f"/contents/generations/tasks/{task_id}"), headers=self._headers()
            )
            _raise_for_error(response)
            return response

        response = await self._with_retry(call)
        body = _safe_json(response)
        status = str(body.get("status", "running"))
        content = body.get("content") or {}
        error = body.get("error") or {}
        error_text = None
        if isinstance(error, dict) and error:
            error_text = f"{error.get('code', '')}: {error.get('message', '')}".strip(": ")
        return TaskInfo(
            id=str(body.get("id", task_id)),
            status=status,
            url=content.get("video_url") if isinstance(content, dict) else None,
            error=error_text,
            usage=body.get("usage") if isinstance(body.get("usage"), dict) else None,
            resolution=body.get("resolution"),
            duration=body.get("duration"),
        )


_OMNI_SIZES: dict[tuple[str, str], tuple[int, int]] = {
    ("768P", "16:9"): (1344, 768),
    ("768P", "9:16"): (768, 1344),
    ("768P", "4:3"): (1024, 768),
    ("768P", "3:4"): (768, 1024),
    ("768P", "1:1"): (768, 768),
    ("768P", "21:9"): (1696, 768),
    ("480P", "16:9"): (832, 480),
    ("480P", "9:16"): (480, 832),
    ("480P", "4:3"): (640, 480),
    ("480P", "3:4"): (480, 640),
    ("480P", "1:1"): (480, 480),
    ("480P", "21:9"): (1120, 480),
}


def _omni_dimensions(resolution: str | None, ratio: str | None) -> tuple[int, int, str]:
    res = resolution if resolution in {"480P", "768P"} else "768P"
    rat = ratio if ratio and ratio != "adaptive" else "16:9"
    w, h = _OMNI_SIZES.get((res, rat), _OMNI_SIZES[("768P", "16:9")])
    return w, h, rat


def _copy_local_file(url: str, dest: str | Path) -> Path:
    dest = Path(dest)
    dest.parent.mkdir(parents=True, exist_ok=True)
    source = url[len("file://") :] if url.startswith("file://") else url
    if Path(source).resolve() != dest.resolve():
        shutil.copyfile(source, dest)
    return dest


class OmniClient:
    """Async client for a self-hosted vLLM-Omni MiniMax-H3 `/v1/videos/sync` server."""

    def __init__(self, settings: Settings, client: httpx.AsyncClient | None = None) -> None:
        self.settings = settings
        self._client = client or httpx.AsyncClient(
            timeout=httpx.Timeout(settings.h3_poll_timeout),
            trust_env=False,
        )
        self._owns_client = client is None
        self._tasks: dict[str, TaskInfo] = {}

        self.expected_profile: tuple[str, str] | None = None
        self.camera_rays: dict | None = None
        self.lsp_checkpoint: dict[str, Any] | None = None

    async def require_profile(self, partition: str, quality: str) -> tuple[int, float]:
        """Fail closed before uploading media to a profiled FastH3 worker."""
        response = await self._client.get(self._url("/health"), timeout=10)
        response.raise_for_status()
        info = response.json()
        expected = (partition, quality)
        if self.camera_rays is not None and not info.get("camera_adapter"):
            raise H3Error("H3 worker has no camera adapter")
        if info.get("status") != "healthy" or (info.get("partition"), info.get("quality")) != expected:
            raise H3Error("H3 worker profile mismatch")
        steps = {"turbo4": 4, "turbo8": 8, "base": 24}[quality]
        if info.get("default_steps") != steps or not 1 <= info.get("default_shift", 0) <= 16:
            raise H3Error("unexpected H3 worker defaults")
        self.expected_profile = expected
        return steps, float(info["default_shift"])

    async def aclose(self) -> None:
        if self._owns_client:
            await self._client.aclose()

    def _url(self, path: str) -> str:
        return self.settings.omni_base_url.rstrip("/") + path

    async def fetch_capabilities(self) -> dict[str, object]:
        """Query FastH3 `/health` for live protocol version, supported controls, and ranges."""
        try:
            response = await self._client.get(self._url("/health"))
            if response.status_code < 400:
                body = _safe_json(response)
                caps = dict(BACKEND_CAPABILITIES["omni"])
                if isinstance(body.get("capabilities"), dict):
                    caps.update(body["capabilities"])
                if body.get("protocol_version"):
                    caps["protocol_version"] = body["protocol_version"]
                return {
                    "protocol_version": caps.get("protocol_version", CONTROL_PROTOCOL_VERSION),
                    "engine": body.get("engine", "fast_h3_standalone"),
                    "model": body.get("model"),
                    "lora": body.get("lora"),
                    "world_size": body.get("world_size"),
                    "capabilities": caps,
                }
        except httpx.HTTPError:
            pass
        return {
            "protocol_version": CONTROL_PROTOCOL_VERSION,
            "engine": "fast_h3_standalone",
            "capabilities": dict(BACKEND_CAPABILITIES["omni"]),
        }

    async def create(self, plan: ShotPlan, *, seed: int | None = None) -> str:
        clamped = clamp_plan(plan, self.settings)
        validate_against_capabilities(clamped, "omni")
        prompt = (clamped.prompt or "").strip()
        if not prompt:
            raise H3Error("prompt must not be empty")
        width, height, aspect_ratio = _omni_dimensions(
            clamped.resolution, plan.ratio if plan.ratio != "adaptive" else self.settings.h3_ratio
        )
        duration = float(clamped.duration or self.settings.h3_duration)
        task_name = (
            "ref2va"
            if clamped.reference_images
            else ("fl2va" if (clamped.first_frame or clamped.last_frame) else "t2va")
        )

        extra_params: dict[str, object] = {
            "task": task_name,
            "duration": duration,
            "audio_flow_shift": 3.0,
        }
        if self.camera_rays is not None:
            extra_params["camera_rays"] = self.camera_rays
        if clamped.guidance_scale is not None:
            extra_params["guidance_scale"] = clamped.guidance_scale
        if clamped.negative_prompt:
            extra_params["negative_prompt"] = clamped.negative_prompt
        if clamped.prompt_schedule:
            extra_params["prompt_schedule"] = clamped.prompt_schedule
        if clamped.text_embed_scale is not None:
            extra_params["text_embed_scale"] = clamped.text_embed_scale
        if clamped.prompt_blend_mode is not None:
            extra_params["prompt_blend_mode"] = clamped.prompt_blend_mode
        if clamped.prompt_base_weight is not None:
            extra_params["prompt_base_weight"] = clamped.prompt_base_weight
        if clamped.prompt_blend_curve is not None:
            extra_params["prompt_blend_curve"] = clamped.prompt_blend_curve
        if clamped.layer_controls:
            extra_params["layer_controls"] = clamped.layer_controls
        if clamped.attention_biases:
            extra_params["attention_biases"] = clamped.attention_biases
        if clamped.enable_video_timeline and clamped.video_timeline:
            extra_params["enable_video_timeline"] = True
            extra_params["video_timeline"] = clamped.video_timeline
        if clamped.enable_spatial_regions and clamped.spatial_regions:
            extra_params["enable_spatial_regions"] = True
            extra_params["spatial_regions"] = clamped.spatial_regions
        if clamped.consistency_cache_config:
            extra_params["consistency_cache_config"] = clamped.consistency_cache_config
        if clamped.mid_preview_config and clamped.mid_preview_config.get("enabled"):
            extra_params["mid_preview_config"] = clamped.mid_preview_config
        if self.lsp_checkpoint and self.lsp_checkpoint.get("enabled"):
            extra_params["lsp_checkpoint"] = self.lsp_checkpoint

        data: dict[str, str] = {
            "prompt": prompt,
            "width": str(width),
            "height": str(height),
            "aspect_ratio": aspect_ratio,
            "fps": "24",
            "num_inference_steps": str(clamped.num_inference_steps or self.settings.omni_steps),
            "flow_shift": str(
                clamped.flow_shift if clamped.flow_shift is not None else self.settings.omni_flow_shift
            ),
            "extra_params": json.dumps(extra_params),
        }
        if clamped.guidance_scale is not None:
            data["guidance_scale"] = str(clamped.guidance_scale)
        if clamped.negative_prompt:
            data["negative_prompt"] = clamped.negative_prompt
        if seed is not None:
            data["seed"] = str(seed)
        files: list[tuple[str, tuple[str, bytes, str]]] = []
        if clamped.first_frame:
            frame_path = Path(clamped.first_frame)
            if not frame_path.exists():
                raise H3Error(f"first_frame file not found: {frame_path}")
            mime = "image/jpeg" if frame_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
            files.append(("input_reference", (frame_path.name, frame_path.read_bytes(), mime)))
        if clamped.last_frame:
            last_path = Path(clamped.last_frame)
            if not last_path.exists():
                raise H3Error(f"last_frame file not found: {last_path}")
            mime = "image/jpeg" if last_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
            files.append(("last_reference", (last_path.name, last_path.read_bytes(), mime)))
        for ref_str in clamped.reference_images:
            ref_path = Path(ref_str)
            if not ref_path.exists():
                raise H3Error(f"reference_image file not found: {ref_path}")
            mime = "image/jpeg" if ref_path.suffix.lower() in {".jpg", ".jpeg"} else "image/png"
            files.append(("reference_images", (ref_path.name, ref_path.read_bytes(), mime)))

        try:
            response = await self._client.post(
                self._url("/v1/videos/sync"), data=data, files=files or None
            )
        except httpx.HTTPError as exc:
            raise H3Error(f"omni request failed: {exc}", uncertain=True) from exc
        if response.status_code >= 400:
            raise H3Error(
                f"HTTP {response.status_code}: {response.text[:300]}",
                http_status=response.status_code,
            )

        if self.expected_profile is not None:
            actual = (response.headers.get("x-h3-partition"), response.headers.get("x-h3-quality"))
            if self.camera_rays is not None and response.headers.get("x-h3-camera") != "rays":
                raise H3Error("worker omitted camera conditioning", uncertain=True)
            if actual != self.expected_profile:
                raise H3Error("worker returned a different H3 profile", uncertain=True)
        task_id = f"omni-{uuid.uuid4().hex[:10]}"
        out_path = self.settings.clips_dir / f"{task_id}.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp_mp4 = out_path.with_suffix(".mp4.tmp")
        tmp_mp4.write_bytes(response.content)
        tmp_mp4.replace(out_path)

        raw_trace = response.headers.get("X-Denoise-Trace")
        denoise_trace = None
        if raw_trace:
            try:
                denoise_trace = json.loads(raw_trace)
            except ValueError:
                denoise_trace = {"raw": raw_trace[:400]}

        audit = build_execution_audit(
            clamped,
            "omni",
            model=response.headers.get("X-Model", "MiniMax-H3-FastH3"),
            seed=seed,
            requested_params={
                "width": width,
                "height": height,
                "duration": duration,
                "num_inference_steps": clamped.num_inference_steps or self.settings.omni_steps,
                "flow_shift": clamped.flow_shift if clamped.flow_shift is not None else self.settings.omni_flow_shift,
                "guidance_scale": clamped.guidance_scale,
                "text_embed_scale": clamped.text_embed_scale,
                "prompt_blend_mode": clamped.prompt_blend_mode,
                "prompt_base_weight": clamped.prompt_base_weight,
                "prompt_blend_curve": clamped.prompt_blend_curve,
                "has_negative_prompt": bool(clamped.negative_prompt),
                "prompt_schedule_segments": len(clamped.prompt_schedule),
                "layer_controls_count": len(clamped.layer_controls),
                "attention_biases_count": len(clamped.attention_biases),
                "enable_video_timeline": bool(clamped.enable_video_timeline),
                "enable_spatial_regions": bool(clamped.enable_spatial_regions),
                "strategy_source": clamped.strategy_source,
                "policy_version": clamped.policy_version,
            },
            effective_params={
                "protocol_version": response.headers.get("X-Protocol-Version", CONTROL_PROTOCOL_VERSION),
                "task": response.headers.get("X-Task-Mode", task_name),
                "reference_count": int(response.headers.get("X-Reference-Count", len(clamped.reference_images))),
                "e2e_seconds": response.headers.get("X-E2E-Seconds"),
                "diffuse_seconds": response.headers.get("X-Diffuse-Seconds"),
                "vae_seconds": response.headers.get("X-VAE-Seconds"),
                "peak_vram_gb": response.headers.get("X-Peak-VRAM-GB"),
                "fast_attn_fallback": response.headers.get("X-Fast-Attn-Fallback"),
                "text_embed_scale": response.headers.get("X-Text-Embed-Scale"),
                "blend_curve": response.headers.get("X-Blend-Curve"),
                "lora": response.headers.get("X-LoRA"),
                "partition": response.headers.get("X-H3-Partition"),
                "quality": response.headers.get("X-H3-Quality"),
                "head_adapter": response.headers.get("X-H3-Head-Adapter"),
                "camera": response.headers.get("X-H3-Camera"),
                "lsp_checkpoint_key": response.headers.get("X-LSP-Checkpoint-Key"),
            },
            denoise_trace=denoise_trace,
        )

        info = TaskInfo(
            id=task_id,
            status="succeeded",
            url=f"file://{out_path}",
            usage={
                "output_seconds": int(duration),
                "input_seconds": 0,
                "input_image_count": len(clamped.reference_images) or (int(bool(clamped.first_frame)) + int(bool(clamped.last_frame))),
            },
            resolution=clamped.resolution,
            duration=int(duration),
            audit=audit,
        )
        self._tasks[task_id] = info
        self._persist_task(info)
        return task_id

    def _task_meta_path(self, task_id: str) -> Path:
        return self.settings.clips_dir / f"{task_id}.json"

    def _persist_task(self, info: TaskInfo) -> None:
        meta_path = self._task_meta_path(info.id)
        meta_path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "id": info.id,
            "status": info.status,
            "url": info.url,
            "error": info.error,
            "usage": info.usage,
            "resolution": info.resolution,
            "duration": info.duration,
            "audit": info.audit,
        }
        tmp = meta_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(meta_path)

    def _load_persisted_task(self, task_id: str) -> TaskInfo | None:
        """Recover a completed task from durable clips_dir metadata or cached MP4 after restart."""
        # Reject path traversal in task_id.
        if "/" in task_id or "\\" in task_id or ".." in task_id:
            return None
        meta_path = self._task_meta_path(task_id)
        if meta_path.is_file():
            try:
                raw = json.loads(meta_path.read_text(encoding="utf-8"))
                url = raw.get("url")
                if url and isinstance(url, str):
                    src = Path(url[len("file://") :] if url.startswith("file://") else url)
                    if src.is_file() and src.stat().st_size > 0:
                        info = TaskInfo(
                            id=str(raw.get("id", task_id)),
                            status=str(raw.get("status", "succeeded")),
                            url=url,
                            error=raw.get("error"),
                            usage=raw.get("usage"),
                            resolution=raw.get("resolution"),
                            duration=raw.get("duration"),
                            audit=raw.get("audit"),
                        )
                        self._tasks[task_id] = info
                        return info
            except (OSError, ValueError, TypeError):
                pass
        clip_path = self.settings.clips_dir / f"{task_id}.mp4"
        if clip_path.is_file() and clip_path.stat().st_size > 0:
            info = TaskInfo(
                id=task_id,
                status="succeeded",
                url=f"file://{clip_path}",
            )
            self._tasks[task_id] = info
            return info
        return None

    async def query(self, task_id: str) -> TaskInfo:
        info = self._tasks.get(task_id)
        if info is None:
            info = self._load_persisted_task(task_id)
        if info is None:
            raise H3Error(f"unknown task {task_id}")
        return info

    async def wait(self, task_id: str, on_update=None) -> TaskInfo:
        info = await self.query(task_id)
        if on_update:
            on_update(info)
        return info

    async def download(self, url: str, dest: str | Path) -> Path:
        return _copy_local_file(url, dest)

    async def list_lsp_checkpoints(self) -> dict[str, Any]:
        try:
            response = await self._client.get(self._url("/v1/lsp/checkpoints"), timeout=15)
        except httpx.HTTPError as exc:
            raise H3Error(f"failed to list LSP checkpoints: {exc}") from exc
        if response.status_code >= 400:
            raise H3Error(f"HTTP {response.status_code}: {response.text[:300]}", http_status=response.status_code)
        return _safe_json(response)

    async def delete_lsp_checkpoint(self, key: str) -> dict[str, Any]:
        if not key or "/" in key or ".." in key:
            raise H3Error("invalid checkpoint key")
        try:
            response = await self._client.delete(self._url(f"/v1/lsp/checkpoints/{key}"), timeout=15)
        except httpx.HTTPError as exc:
            raise H3Error(f"failed to delete LSP checkpoint: {exc}") from exc
        if response.status_code >= 400:
            raise H3Error(f"HTTP {response.status_code}: {response.text[:300]}", http_status=response.status_code)
        return _safe_json(response)

    async def lsp_repair(
        self,
        *,
        checkpoint_key: str,
        start_frame: int,
        stop_frame: int,
        box: list[float] | None = None,
        box_keyframes: list[dict[str, Any]] | None = None,
        labels_path: Path | None = None,
        protected_boxes: list[list[float]] | None = None,
        occluded_boxes: list[list[float]] | None = None,
        edit_prompt: str | None = None,
        prompt_scale: float = 1.0,
        person_guide: dict[str, Any] | None = None,
        optimize: dict[str, Any] | None = None,
        unlock_audio: bool = False,
        audio_window: list[int] | tuple[int, int] | None = None,
        include_retake: bool = False,
    ) -> tuple[Path, dict[str, Any]]:
        data: dict[str, str] = {
            "checkpoint_key": checkpoint_key,
            "start_frame": str(int(start_frame)),
            "stop_frame": str(int(stop_frame)),
            "prompt_scale": str(float(prompt_scale)),
            "unlock_audio": "true" if unlock_audio else "false",
            "include_retake": "true" if include_retake else "false",
        }
        if box is not None:
            data["box"] = json.dumps(box)
        if box_keyframes is not None:
            data["box_keyframes"] = json.dumps(box_keyframes)
        if audio_window is not None:
            data["audio_window"] = json.dumps(list(audio_window))
        if protected_boxes:
            data["protected_boxes"] = json.dumps(protected_boxes)
        if occluded_boxes:
            data["occluded_boxes"] = json.dumps(occluded_boxes)
        if edit_prompt:
            data["edit_prompt"] = edit_prompt
        if person_guide:
            data["person_guide"] = json.dumps(person_guide)
        if optimize:
            data["optimize"] = json.dumps(optimize)

        files = None
        if labels_path is not None:
            p = Path(labels_path)
            if not p.is_file():
                raise H3Error(f"labels_npy file not found: {p}")
            files = [("labels_npy", (p.name, p.read_bytes(), "application/octet-stream"))]

        try:
            response = await self._client.post(
                self._url("/v1/videos/lsp-repair"), data=data, files=files
            )
        except httpx.HTTPError as exc:
            raise H3Error(f"LSP repair request failed: {exc}", uncertain=True) from exc
        if response.status_code >= 400:
            raise H3Error(f"HTTP {response.status_code}: {response.text[:300]}", http_status=response.status_code)

        clip_id = f"lsp-{uuid.uuid4().hex[:10]}"
        out_path = self.settings.clips_dir / f"{clip_id}.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".mp4.tmp")
        tmp.write_bytes(response.content)
        tmp.replace(out_path)

        audit: dict[str, Any] = {}
        raw_audit = response.headers.get("X-LSP-Audit")
        if raw_audit:
            try:
                audit = json.loads(raw_audit)
            except ValueError:
                audit = {"raw": raw_audit[:400]}
        audit["clip_id"] = clip_id
        return out_path, audit


class MockH3:
    """Offline stand-in that renders a synthetic clip with ffmpeg.

    It keeps the whole loop (plan -> task -> clip -> last frame -> next plan)
    runnable without an API key, so continuity logic can be tested for free.
    """

    def __init__(self, settings: Settings, delay: float = 1.0) -> None:
        self.settings = settings
        self.delay = delay
        self._tasks: dict[str, dict] = {}

    async def aclose(self) -> None:
        return None

    async def create(self, plan: ShotPlan, *, seed: int | None = None) -> str:
        build_payload(plan, self.settings)  # validate exactly like the real client
        task_id = f"mock-{uuid.uuid4().hex[:10]}"
        self._tasks[task_id] = {"plan": plan, "seed": seed, "created": time.monotonic(), "path": None}
        return task_id

    async def query(self, task_id: str) -> TaskInfo:
        task = self._tasks.get(task_id)
        if task is None:
            raise H3Error(f"unknown task {task_id}")
        if time.monotonic() - task["created"] < self.delay:
            return TaskInfo(id=task_id, status="running")
        if task["path"] is None:
            plan = clamp_plan(task["plan"], self.settings)
            out = self.settings.clips_dir / f"{task_id}.mp4"
            try:
                render_placeholder(out, duration=int(plan.duration or 6), seed=task["seed"])
            except MediaError as exc:
                return TaskInfo(id=task_id, status="failed", error=str(exc))
            task["path"] = out
        plan = clamp_plan(task["plan"], self.settings)
        return TaskInfo(
            id=task_id,
            status="succeeded",
            url=f"file://{task['path']}",
            usage={
                "output_seconds": int(plan.duration or 6),
                "input_seconds": 0,
                "input_image_count": 1 if plan.first_frame else 0,
            },
            resolution=plan.resolution,
            duration=plan.duration,
        )

    async def wait(self, task_id: str, on_update=None) -> TaskInfo:
        deadline = time.monotonic() + self.settings.h3_poll_timeout
        while True:
            info = await self.query(task_id)
            if on_update:
                on_update(info)
            if info.status == "succeeded":
                return info
            if info.status in {"failed", "cancelled"}:
                raise H3Error(info.error or f"generation {info.status}")
            if time.monotonic() > deadline:
                raise H3Error("mock generation timed out")
            await asyncio.sleep(min(self.settings.h3_poll_interval, 0.5))

    async def download(self, url: str, dest: str | Path) -> Path:
        return _copy_local_file(url, dest)

    async def list_lsp_checkpoints(self) -> dict[str, Any]:
        try:
            response = await self._client.get(self._url("/v1/lsp/checkpoints"), timeout=15)
        except httpx.HTTPError as exc:
            raise H3Error(f"failed to list LSP checkpoints: {exc}") from exc
        if response.status_code >= 400:
            raise H3Error(f"HTTP {response.status_code}: {response.text[:300]}", http_status=response.status_code)
        return _safe_json(response)

    async def delete_lsp_checkpoint(self, key: str) -> dict[str, Any]:
        if not key or "/" in key or ".." in key:
            raise H3Error("invalid checkpoint key")
        try:
            response = await self._client.delete(self._url(f"/v1/lsp/checkpoints/{key}"), timeout=15)
        except httpx.HTTPError as exc:
            raise H3Error(f"failed to delete LSP checkpoint: {exc}") from exc
        if response.status_code >= 400:
            raise H3Error(f"HTTP {response.status_code}: {response.text[:300]}", http_status=response.status_code)
        return _safe_json(response)

    async def lsp_repair(
        self,
        *,
        checkpoint_key: str,
        start_frame: int,
        stop_frame: int,
        box: list[float] | None = None,
        box_keyframes: list[dict[str, Any]] | None = None,
        labels_path: Path | None = None,
        protected_boxes: list[list[float]] | None = None,
        occluded_boxes: list[list[float]] | None = None,
        edit_prompt: str | None = None,
        prompt_scale: float = 1.0,
        person_guide: dict[str, Any] | None = None,
        optimize: dict[str, Any] | None = None,
        unlock_audio: bool = False,
        audio_window: list[int] | tuple[int, int] | None = None,
        include_retake: bool = False,
    ) -> tuple[Path, dict[str, Any]]:
        data: dict[str, str] = {
            "checkpoint_key": checkpoint_key,
            "start_frame": str(int(start_frame)),
            "stop_frame": str(int(stop_frame)),
            "prompt_scale": str(float(prompt_scale)),
            "unlock_audio": "true" if unlock_audio else "false",
            "include_retake": "true" if include_retake else "false",
        }
        if box is not None:
            data["box"] = json.dumps(box)
        if box_keyframes is not None:
            data["box_keyframes"] = json.dumps(box_keyframes)
        if audio_window is not None:
            data["audio_window"] = json.dumps(list(audio_window))
        if protected_boxes:
            data["protected_boxes"] = json.dumps(protected_boxes)
        if occluded_boxes:
            data["occluded_boxes"] = json.dumps(occluded_boxes)
        if edit_prompt:
            data["edit_prompt"] = edit_prompt
        if person_guide:
            data["person_guide"] = json.dumps(person_guide)
        if optimize:
            data["optimize"] = json.dumps(optimize)

        files = None
        if labels_path is not None:
            p = Path(labels_path)
            if not p.is_file():
                raise H3Error(f"labels_npy file not found: {p}")
            files = [("labels_npy", (p.name, p.read_bytes(), "application/octet-stream"))]

        try:
            response = await self._client.post(
                self._url("/v1/videos/lsp-repair"), data=data, files=files
            )
        except httpx.HTTPError as exc:
            raise H3Error(f"LSP repair request failed: {exc}", uncertain=True) from exc
        if response.status_code >= 400:
            raise H3Error(f"HTTP {response.status_code}: {response.text[:300]}", http_status=response.status_code)

        clip_id = f"lsp-{uuid.uuid4().hex[:10]}"
        out_path = self.settings.clips_dir / f"{clip_id}.mp4"
        out_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = out_path.with_suffix(".mp4.tmp")
        tmp.write_bytes(response.content)
        tmp.replace(out_path)

        audit: dict[str, Any] = {}
        raw_audit = response.headers.get("X-LSP-Audit")
        if raw_audit:
            try:
                audit = json.loads(raw_audit)
            except ValueError:
                audit = {"raw": raw_audit[:400]}
        audit["clip_id"] = clip_id
        return out_path, audit


def build_h3(settings: Settings):
    if settings.h3_provider == "mock":
        return MockH3(settings)
    if settings.h3_provider == "sand":
        return SandArkClient(settings)
    if settings.h3_provider == "omni":
        return OmniClient(settings)
    return H3Client(settings)
