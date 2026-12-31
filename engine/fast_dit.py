from __future__ import annotations

import copy
import hashlib
import json
import math
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import dataclass, field
from typing import Any

import torch
import torch.distributed as dist
import torch.nn as nn
import torch.nn.functional as F

try:
    from diffusers.models.transformers.transformer_minimax_h3 import (
        MINIMAX_H3_MODALITY_NUM,
        MiniMaxH3TransformerOutput,
        _apply_rotary_emb,
    )
except ImportError:  # Allows CPU unit testing of control helpers without diffusers
    MINIMAX_H3_MODALITY_NUM = 3
    MiniMaxH3TransformerOutput = None  # type: ignore[assignment]
    _apply_rotary_emb = None  # type: ignore[assignment]
from safetensors import safe_open
from torch.nn.attention import SDPBackend, sdpa_kernel

CONTROL_PROTOCOL_VERSION = "1.0"
MAX_TRANSFORMER_LAYERS = 128
COMPOSED_LAYER_SCALE_BOUNDS: dict[str, tuple[float, float]] = {
    "text_scale": (0.1, 3.0),
    "attn_scale": (0.1, 2.5),
    "mlp_scale": (0.1, 2.5),
    "residual_gate": (0.0, 2.0),
}


@dataclass
class ScheduledPromptSegment:
    """One normalized [start, end] denoising-progress window with its pre-encoded embedding."""

    start: float
    end: float
    prompt: str
    weight: float = 1.0
    embed: torch.Tensor | None = None
    encode_failed: bool = False


@dataclass
class LayerControlRule:
    """Phase 4: Per-layer or layer-group modulation active over a denoising progress window."""

    start_layer: int
    end_layer: int  # inclusive
    start_progress: float = 0.0
    end_progress: float = 1.0
    text_scale: float = 1.0
    attn_scale: float = 1.0
    mlp_scale: float = 1.0
    residual_gate: float = 1.0

    def matches(self, layer_idx: int, progress: float) -> bool:
        return (
            self.start_layer <= layer_idx <= self.end_layer
            and self.start_progress <= progress <= self.end_progress
        )

    def is_noop(self) -> bool:
        return (
            abs(self.text_scale - 1.0) <= 1e-5
            and abs(self.attn_scale - 1.0) <= 1e-5
            and abs(self.mlp_scale - 1.0) <= 1e-5
            and abs(self.residual_gate - 1.0) <= 1e-5
        )


@dataclass
class AttentionBiasRule:
    """Phase 4: Targeted additive attention bias on a text-token span for chosen layers/steps."""

    start_layer: int
    end_layer: int  # inclusive
    token_start: int = 0
    token_end: int = 64  # exclusive
    bias: float = 0.0
    start_progress: float = 0.0
    end_progress: float = 1.0

    def matches(self, layer_idx: int, progress: float) -> bool:
        return (
            abs(self.bias) > 1e-5
            and self.start_layer <= layer_idx <= self.end_layer
            and self.start_progress <= progress <= self.end_progress
        )


@dataclass
class VideoTimelineRule:
    """Phase 5: Video playback-time event conditioning mapped to video token RoPE time."""

    start_s: float
    end_s: float
    duration_s: float
    action: str
    subject: str | None = None
    weight: float = 0.25
    ramp_s: float = 0.25
    rope_t_range: tuple[float, float] | None = None
    embed: torch.Tensor | None = None
    encode_failed: bool = False


@dataclass
class SpatialRegionRule:
    """Phase 5: Spatial region mask with optional exclude boxes and temporal bounds."""

    mask_id: str
    condition: str
    box: tuple[float, float, float, float] = (0.0, 0.0, 1.0, 1.0)
    exclude_boxes: list[tuple[float, float, float, float]] = field(default_factory=list)
    keyframes: list[dict[str, Any]] = field(default_factory=list)
    feather: float = 0.08
    strength: float = 0.25
    start_frac: float = 0.0
    end_frac: float = 1.0
    duration_s: float = 0.0
    embed: torch.Tensor | None = None
    encode_failed: bool = False


def parse_prompt_schedule(raw: Any) -> list[ScheduledPromptSegment]:
    """Validate and normalize a JSON prompt_schedule list into ordered [0.0, 1.0] segments."""
    if not isinstance(raw, list):
        return []
    segments: list[ScheduledPromptSegment] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        prompt = str(item.get("prompt", "")).strip()
        if not prompt:
            continue
        start = max(0.0, min(1.0, float(item.get("start", 0.0))))
        end = max(start, min(1.0, float(item.get("end", 1.0))))
        weight = max(0.0, min(2.0, float(item.get("weight", 1.0))))
        segments.append(ScheduledPromptSegment(start=start, end=end, prompt=prompt, weight=weight))
    segments.sort(key=lambda s: (s.start, s.end))
    return segments


def parse_layer_controls(
    raw: Any,
    *,
    num_layers: int | None = None,
    strict: bool = True,
) -> list[LayerControlRule]:
    """Validate and normalize Phase 4 layer_controls JSON list with strict layer bounds."""
    if not isinstance(raw, list):
        return []
    limit = min(MAX_TRANSFORMER_LAYERS, int(num_layers)) if num_layers is not None else MAX_TRANSFORMER_LAYERS
    if limit < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    rules: list[LayerControlRule] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        raw_sl = int(item.get("start_layer", item.get("layer", 0)))
        raw_el = int(item.get("end_layer", item.get("layer", raw_sl)))
        if raw_sl < 0 or raw_el < raw_sl or raw_el >= limit:
            if strict:
                raise ValueError(
                    f"layer_controls[{idx}] layer range [{raw_sl}, {raw_el}] out of bounds [0, {limit - 1}]"
                )
            continue
        sp = max(0.0, min(1.0, float(item.get("start_progress", 0.0))))
        ep = max(sp, min(1.0, float(item.get("end_progress", 1.0))))
        rule = LayerControlRule(
            start_layer=raw_sl,
            end_layer=raw_el,
            start_progress=sp,
            end_progress=ep,
            text_scale=max(0.1, min(3.0, float(item.get("text_scale", 1.0)))),
            attn_scale=max(0.1, min(2.5, float(item.get("attn_scale", 1.0)))),
            mlp_scale=max(0.1, min(2.5, float(item.get("mlp_scale", 1.0)))),
            residual_gate=max(0.0, min(2.0, float(item.get("residual_gate", 1.0)))),
        )
        if not rule.is_noop():
            rules.append(rule)
    return rules


def parse_attention_biases(
    raw: Any,
    *,
    num_layers: int | None = None,
    strict: bool = True,
) -> list[AttentionBiasRule]:
    """Validate and normalize Phase 4 attention_biases JSON list with strict layer bounds."""
    if not isinstance(raw, list):
        return []
    limit = min(MAX_TRANSFORMER_LAYERS, int(num_layers)) if num_layers is not None else MAX_TRANSFORMER_LAYERS
    if limit < 1:
        raise ValueError(f"num_layers must be >= 1, got {num_layers}")
    rules: list[AttentionBiasRule] = []
    for idx, item in enumerate(raw):
        if not isinstance(item, dict):
            continue
        raw_sl = int(item.get("start_layer", item.get("layer", 0)))
        raw_el = int(item.get("end_layer", item.get("layer", raw_sl)))
        if raw_sl < 0 or raw_el < raw_sl or raw_el >= limit:
            if strict:
                raise ValueError(
                    f"attention_biases[{idx}] layer range [{raw_sl}, {raw_el}] out of bounds [0, {limit - 1}]"
                )
            continue
        ts = max(0, int(item.get("token_start", 0)))
        te = max(ts, int(item.get("token_end", ts + 16)))
        bias = max(-6.0, min(6.0, float(item.get("bias", 0.0))))
        sp = max(0.0, min(1.0, float(item.get("start_progress", 0.0))))
        ep = max(sp, min(1.0, float(item.get("end_progress", 1.0))))
        if abs(bias) > 1e-5 and te > ts:
            rules.append(
                AttentionBiasRule(
                    start_layer=raw_sl,
                    end_layer=raw_el,
                    token_start=ts,
                    token_end=te,
                    bias=bias,
                    start_progress=sp,
                    end_progress=ep,
                )
            )
    return rules


def parse_video_timeline_rules(raw: Any, duration_s: float) -> list[VideoTimelineRule]:
    """Validate and normalize Phase 5 video_timeline JSON list."""
    if not isinstance(raw, list) or duration_s <= 0:
        return []
    rules: list[VideoTimelineRule] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        sec = item.get("seconds") or item.get("time")
        if not sec or len(sec) != 2:
            continue
        s0, s1 = float(sec[0]), float(sec[1])
        if s1 <= s0:
            continue
        action = str(item.get("action") or "").strip()
        if not action:
            continue
        rope_rng = item.get("rope_t_range")
        rope_tuple = (float(rope_rng[0]), float(rope_rng[1])) if isinstance(rope_rng, (list, tuple)) and len(rope_rng) == 2 else None
        rules.append(
            VideoTimelineRule(
                start_s=max(0.0, s0),
                end_s=min(duration_s, s1),
                duration_s=duration_s,
                action=action,
                subject=str(item["subject"]) if item.get("subject") else None,
                weight=max(0.0, min(1.5, float(item.get("weight", 0.25)))),
                ramp_s=max(0.0, min(5.0, float(item.get("ramp_s", 0.25)))),
                rope_t_range=rope_tuple,
            )
        )
    return rules


def parse_spatial_region_rules(raw: Any, duration_s: float) -> list[SpatialRegionRule]:
    """Validate and normalize Phase 5 spatial_regions JSON list."""
    if not isinstance(raw, list):
        return []
    rules: list[SpatialRegionRule] = []
    for item in raw:
        if not isinstance(item, dict):
            continue
        cond = str(item.get("condition") or "").strip()
        mask_id = str(item.get("mask_id") or "").strip()
        if not cond or not mask_id:
            continue
        raw_box = item.get("box")
        if isinstance(raw_box, (list, tuple)) and len(raw_box) == 4:
            x1, y1, x2, y2 = (max(0.0, min(1.0, float(v))) for v in raw_box)
            box = (x1, y1, max(x1 + 1e-3, x2), max(y1 + 1e-3, y2))
        else:
            box = (0.0, 0.0, 1.0, 1.0)
        ex_boxes: list[tuple[float, float, float, float]] = []
        for eb in item.get("exclude_boxes") or []:
            if isinstance(eb, (list, tuple)) and len(eb) == 4:
                ex1, ey1, ex2, ey2 = (max(0.0, min(1.0, float(v))) for v in eb)
                if ex2 > ex1 and ey2 > ey1:
                    ex_boxes.append((ex1, ey1, ex2, ey2))
        sec = item.get("seconds")
        sf, ef = 0.0, 1.0
        if isinstance(sec, (list, tuple)) and len(sec) == 2 and duration_s > 0:
            sf = max(0.0, min(1.0, float(sec[0]) / duration_s))
            ef = max(sf, min(1.0, float(sec[1]) / duration_s))
        rules.append(
            SpatialRegionRule(
                mask_id=mask_id,
                condition=cond,
                box=box,
                exclude_boxes=ex_boxes,
                keyframes=list(item.get("keyframes") or []),
                feather=max(0.0, min(0.5, float(item.get("feather", 0.08)))),
                strength=max(0.0, min(1.5, float(item.get("strength", 0.25)))),
                start_frac=sf,
                end_frac=ef,
                duration_s=max(0.0, float(duration_s)),
            )
        )
    return rules


def align_text_embed(embed: torch.Tensor, target_len: int, dtype: torch.dtype, device: torch.device) -> torch.Tensor:
    """Pad or truncate (B, L, D) text embeddings to match base encoder_hidden_states length."""
    e = embed.to(device=device, dtype=dtype)
    cur_len = e.shape[1]
    if cur_len == target_len:
        return e
    if cur_len > target_len:
        return e[:, :target_len, :].contiguous()
    pad_shape = (e.shape[0], target_len - cur_len, e.shape[2])
    return torch.cat([e, e.new_zeros(pad_shape)], dim=1).contiguous()


def compute_plan_digest(plan_payload: dict[str, Any]) -> str:
    """Deterministic digest of a per-step control plan to verify SP rank synchronization."""
    blob = json.dumps(plan_payload, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def verify_worker_plan_digest(expected_digest: str | None, canonical_plan: dict[str, Any]) -> str:
    """Recompute step-plan digest on a worker rank and raise immediately if it disagrees with rank 0."""
    local_digest = compute_plan_digest(canonical_plan)
    if expected_digest is not None and local_digest != expected_digest:
        raise RuntimeError(
            f"SP plan digest mismatch across ranks: expected={expected_digest}, local={local_digest}"
        )
    return local_digest


@dataclass
class DiffusionControlState:
    """Per-request L3 + Phase 4/5/6 inference-time control state with full per-step trace."""

    requested_steps: int = 4
    total_steps: int = 4
    step_index: int = 0
    num_layers: int = 50
    text_embed_scale: float = 1.0
    blend_mode: str = "blend"  # "blend" (default per 72-clip ablation) or "replace"
    base_weight: float = 0.5
    blend_curve: str = "constant"  # "constant" | "linear" | "cosine"
    schedule: list[ScheduledPromptSegment] = field(default_factory=list)
    layer_controls: list[LayerControlRule] = field(default_factory=list)
    attention_biases: list[AttentionBiasRule] = field(default_factory=list)
    enable_video_timeline: bool = False
    video_timeline: list[VideoTimelineRule] = field(default_factory=list)
    enable_spatial_regions: bool = False
    spatial_regions: list[SpatialRegionRule] = field(default_factory=list)
    consistency_cache_config: dict[str, Any] | None = None
    step_trace: list[dict[str, Any]] = field(default_factory=list)
    fast_attn_fallback_count: int = 0
    peak_vram_gb: float = 0.0

    def reset(
        self,
        total_steps: int,
        text_embed_scale: float = 1.0,
        schedule: list[ScheduledPromptSegment] | None = None,
        *,
        requested_steps: int | None = None,
        num_layers: int = 50,
        blend_mode: str = "blend",
        base_weight: float = 0.5,
        blend_curve: str = "constant",
        layer_controls: list[LayerControlRule] | None = None,
        attention_biases: list[AttentionBiasRule] | None = None,
        enable_video_timeline: bool = False,
        video_timeline: list[VideoTimelineRule] | None = None,
        enable_spatial_regions: bool = False,
        spatial_regions: list[SpatialRegionRule] | None = None,
        consistency_cache_config: dict[str, Any] | None = None,
    ) -> None:
        self.total_steps = max(1, int(total_steps))
        self.requested_steps = max(1, int(requested_steps if requested_steps is not None else total_steps))
        self.num_layers = max(1, min(MAX_TRANSFORMER_LAYERS, int(num_layers)))
        self.step_index = 0
        self.text_embed_scale = max(0.1, min(3.0, float(text_embed_scale)))
        self.blend_mode = blend_mode if blend_mode in ("replace", "blend") else "blend"
        self.base_weight = max(0.0, min(2.0, float(base_weight))) if self.blend_mode == "blend" else 0.0
        self.blend_curve = blend_curve if blend_curve in ("constant", "linear", "cosine") else "constant"
        self.schedule = list(schedule or [])
        self.layer_controls = list(layer_controls or [])
        self.attention_biases = list(attention_biases or [])
        self._validate_layer_rule_bounds()
        self.enable_video_timeline = bool(enable_video_timeline)
        self.video_timeline = list(video_timeline or [])
        self.enable_spatial_regions = bool(enable_spatial_regions)
        self.spatial_regions = list(spatial_regions or [])
        self.consistency_cache_config = dict(consistency_cache_config) if consistency_cache_config else None
        self.step_trace = []
        self.fast_attn_fallback_count = 0
        self.peak_vram_gb = 0.0

    def _validate_layer_rule_bounds(self) -> None:
        limit = min(MAX_TRANSFORMER_LAYERS, max(1, int(self.num_layers)))
        for idx, rule in enumerate(self.layer_controls):
            if rule.start_layer < 0 or rule.end_layer < rule.start_layer or rule.end_layer >= limit:
                raise ValueError(
                    f"layer_controls[{idx}] range [{rule.start_layer}, {rule.end_layer}] out of bounds [0, {limit - 1}]"
                )
            for key, (lo, hi) in COMPOSED_LAYER_SCALE_BOUNDS.items():
                val = float(getattr(rule, key))
                if not math.isfinite(val) or val < lo or val > hi:
                    raise ValueError(
                        f"layer_controls[{idx}] {key}={val} outside safe bounds [{lo}, {hi}]"
                    )
        for idx, rule in enumerate(self.attention_biases):
            if rule.start_layer < 0 or rule.end_layer < rule.start_layer or rule.end_layer >= limit:
                raise ValueError(
                    f"attention_biases[{idx}] range [{rule.start_layer}, {rule.end_layer}] out of bounds [0, {limit - 1}]"
                )
            if not math.isfinite(float(rule.bias)) or abs(float(rule.bias)) > 6.0:
                raise ValueError(f"attention_biases[{idx}] bias={rule.bias} outside [-6.0, 6.0]")

        # Pre-validate composed products across all candidate boundary progress points before inference
        if len(self.layer_controls) > 1:
            probe_points = sorted(
                {
                    p
                    for r in self.layer_controls
                    for p in (float(r.start_progress), float(r.end_progress), 0.5 * (float(r.start_progress) + float(r.end_progress)))
                }
            )
            for p in probe_points:
                self._compose_layer_mods_at(p)

    def _compose_layer_mods_at(self, progress: float) -> dict[int, dict[str, float]]:
        layer_mods: dict[int, dict[str, float]] = {}
        for rule in self.layer_controls:
            if not (rule.start_progress <= progress <= rule.end_progress):
                continue
            for lid in range(rule.start_layer, rule.end_layer + 1):
                cur = layer_mods.setdefault(
                    lid, {"text_scale": 1.0, "attn_scale": 1.0, "mlp_scale": 1.0, "residual_gate": 1.0}
                )
                for key, (lo, hi) in COMPOSED_LAYER_SCALE_BOUNDS.items():
                    prod = float(cur[key]) * float(getattr(rule, key))
                    if not math.isfinite(prod) or prod < lo or prod > hi:
                        raise ValueError(
                            f"composed {key}={prod:.4f} at layer {lid} (progress={progress}) "
                            f"exceeds safe bounds [{lo}, {hi}]"
                        )
                    cur[key] = prod
        return layer_mods

    def active_layer_plan(self, progress: float) -> dict[str, Any]:
        """Resolve bounded per-layer control rules and attention biases active at `progress`."""
        self._validate_layer_rule_bounds()
        layer_mods = self._compose_layer_mods_at(progress)

        attn_biases: dict[int, list[dict[str, Any]]] = {}
        for rule in self.attention_biases:
            if not (rule.start_progress <= progress <= rule.end_progress):
                continue
            for lid in range(rule.start_layer, rule.end_layer + 1):
                attn_biases.setdefault(lid, []).append(
                    {"token_start": rule.token_start, "token_end": rule.token_end, "bias": rule.bias}
                )

        return {
            "layer_mods": layer_mods,
            "attn_biases": attn_biases,
            "has_controls": bool(layer_mods or attn_biases),
        }

    def canonical_step_plan(self, call_idx: int, progress: float, layer_plan: dict[str, Any]) -> dict[str, Any]:
        """Exact canonical representation of ALL effective controls for SP rank digest agreement.

        Preserves full floating-point precision on schedule/timeline/region boundaries and includes
        dynamic `keyframes` verbatim so any conditioning change alters the digest.
        """
        sched_spec = [
            {
                "start": float(seg.start),
                "end": float(seg.end),
                "weight": float(seg.weight),
                "prompt": seg.prompt,
                "active_at_step": bool(seg.start <= progress <= seg.end),
                "has_embed": seg.embed is not None,
                "encode_failed": bool(seg.encode_failed),
            }
            for seg in self.schedule
        ]
        tl_spec = (
            [
                {
                    "start_s": float(ev.start_s),
                    "end_s": float(ev.end_s),
                    "duration_s": float(ev.duration_s),
                    "subject": ev.subject,
                    "action": ev.action,
                    "weight": float(ev.weight),
                    "ramp_s": float(ev.ramp_s),
                    "rope_t_range": [float(x) for x in ev.rope_t_range] if ev.rope_t_range else None,
                    "has_embed": ev.embed is not None,
                }
                for ev in self.video_timeline
            ]
            if self.enable_video_timeline
            else []
        )
        rg_spec = (
            [
                {
                    "mask_id": rg.mask_id,
                    "condition": rg.condition,
                    "box": [float(x) for x in rg.box],
                    "exclude_boxes": [[float(x) for x in b] for b in rg.exclude_boxes],
                    "keyframes": rg.keyframes,
                    "feather": float(rg.feather),
                    "strength": float(rg.strength),
                    "start_frac": float(rg.start_frac),
                    "end_frac": float(rg.end_frac),
                    "has_embed": rg.embed is not None,
                }
                for rg in self.spatial_regions
            ]
            if self.enable_spatial_regions
            else []
        )
        kv_spec = None
        if self.consistency_cache_config:
            kv_spec = {
                k: v
                for k, v in self.consistency_cache_config.items()
                if k != "reuse_banks"
            }
        return {
            "call": int(call_idx),
            "progress": float(progress),
            "text_embed_scale": float(self.text_embed_scale),
            "blend_mode": self.blend_mode,
            "blend_curve": self.blend_curve,
            "base_weight": float(self.base_weight),
            "schedule": sched_spec,
            "layer_mods": {str(k): v for k, v in sorted(layer_plan["layer_mods"].items())},
            "attn_biases": {str(k): v for k, v in sorted(layer_plan["attn_biases"].items())},
            "enable_video_timeline": self.enable_video_timeline,
            "video_timeline": tl_spec,
            "enable_spatial_regions": self.enable_spatial_regions,
            "spatial_regions": rg_spec,
            "consistency_cache": kv_spec,
        }

    def resolve_encoder_hidden_states(
        self,
        base_states: torch.Tensor,
        *,
        actual_timestep: float | None = None,
        condition_branch: str = "cond",
    ) -> tuple[torch.Tensor, float]:
        """Return (effective_encoder_hidden_states, text_embed_scale), recording full step telemetry."""
        call_idx = self.step_index
        progress = 0.0 if self.total_steps <= 1 else min(1.0, call_idx / (self.total_steps - 1))
        self.step_index += 1
        target_len = int(base_states.shape[1])

        layer_plan = self.active_layer_plan(progress)
        canon_plan = self.canonical_step_plan(call_idx, progress, layer_plan)
        step_digest = compute_plan_digest(canon_plan)
        uses_attn_bias = bool(layer_plan["attn_biases"])
        if uses_attn_bias:
            self.fast_attn_fallback_count += 1

        if not self.schedule:
            self.step_trace.append(
                {
                    "call": call_idx,
                    "progress": round(progress, 4),
                    "actual_timestep": round(float(actual_timestep), 4) if actual_timestep is not None else None,
                    "condition_branch": condition_branch,
                    "matched": [],
                    "fallback_reason": "schedule_empty",
                    "base_len": target_len,
                    "text_embed_scale": self.text_embed_scale,
                    "active_layers": sorted(layer_plan["layer_mods"].keys()),
                    "attn_bias_layers": sorted(layer_plan["attn_biases"].keys()),
                    "fast_attn_fallback": uses_attn_bias,
                    "sp_plan_digest": step_digest,
                }
            )
            return base_states, self.text_embed_scale

        in_window = [
            (idx, seg) for idx, seg in enumerate(self.schedule) if seg.start <= progress <= seg.end
        ]
        active = [(idx, seg) for idx, seg in in_window if seg.embed is not None]
        if not active:
            if any(seg.encode_failed for _, seg in in_window):
                reason = "encode_failed"
            elif in_window:
                reason = "missing_embed"
            else:
                reason = "no_active_segment"
            self.step_trace.append(
                {
                    "call": call_idx,
                    "progress": round(progress, 4),
                    "actual_timestep": round(float(actual_timestep), 4) if actual_timestep is not None else None,
                    "condition_branch": condition_branch,
                    "matched": [],
                    "fallback_reason": reason,
                    "base_len": target_len,
                    "text_embed_scale": self.text_embed_scale,
                    "active_layers": sorted(layer_plan["layer_mods"].keys()),
                    "attn_bias_layers": sorted(layer_plan["attn_biases"].keys()),
                    "fast_attn_fallback": uses_attn_bias,
                    "sp_plan_digest": step_digest,
                }
            )
            return base_states, self.text_embed_scale

        detail_sum = torch.zeros_like(base_states)
        detail_w = 0.0
        align_info: list[dict[str, int]] = []
        for idx, seg in active:
            w = seg.weight if seg.weight > 0 else 1.0
            src_len = int(seg.embed.shape[1])
            detail_sum = detail_sum + align_text_embed(seg.embed, target_len, base_states.dtype, base_states.device) * w
            detail_w += w
            align_info.append({"segment": idx, "src_len": src_len, "target_len": target_len})

        effective_alpha = 1.0
        if self.blend_mode == "blend" and self.blend_curve in ("linear", "cosine") and detail_w > 0:
            detail_avg = detail_sum / detail_w
            curve_t = progress if self.blend_curve == "linear" else 0.5 * (1.0 - math.cos(math.pi * progress))
            base_floor = min(0.95, max(0.0, self.base_weight))
            effective_alpha = (1.0 - base_floor) * curve_t
            blended = (1.0 - effective_alpha) * base_states + effective_alpha * detail_avg
        else:
            blended = detail_sum
            total_w = detail_w
            if self.blend_mode == "blend" and self.base_weight > 0.0:
                blended = blended + base_states * self.base_weight
                total_w += self.base_weight
            if total_w > 0:
                blended = blended / total_w
                effective_alpha = detail_w / total_w

        self.step_trace.append(
            {
                "call": call_idx,
                "progress": round(progress, 4),
                "actual_timestep": round(float(actual_timestep), 4) if actual_timestep is not None else None,
                "condition_branch": condition_branch,
                "matched": [idx for idx, _ in active],
                "overlap": len(active) > 1,
                "fallback_reason": None,
                "blend_mode": self.blend_mode,
                "blend_curve": self.blend_curve,
                "base_weight": self.base_weight,
                "effective_alpha": round(float(effective_alpha), 4),
                "alignments": align_info,
                "text_embed_scale": self.text_embed_scale,
                "active_layers": sorted(layer_plan["layer_mods"].keys()),
                "attn_bias_layers": sorted(layer_plan["attn_biases"].keys()),
                "fast_attn_fallback": uses_attn_bias,
                "sp_plan_digest": step_digest,
            }
        )
        return blended, self.text_embed_scale

    def trace_summary(self) -> dict[str, Any]:
        return {
            "protocol_version": CONTROL_PROTOCOL_VERSION,
            "requested_steps": self.requested_steps,
            "effective_steps": self.total_steps,
            "transformer_calls": len(self.step_trace),
            "blend_mode": self.blend_mode,
            "blend_curve": self.blend_curve,
            "base_weight": self.base_weight,
            "text_embed_scale": self.text_embed_scale,
            "layer_controls_count": len(self.layer_controls),
            "attention_biases_count": len(self.attention_biases),
            "enable_video_timeline": self.enable_video_timeline,
            "video_timeline_events": len(self.video_timeline),
            "enable_spatial_regions": self.enable_spatial_regions,
            "spatial_region_count": len(self.spatial_regions),
            "fast_attn_fallback_steps": self.fast_attn_fallback_count,
            "peak_vram_gb": round(self.peak_vram_gb, 3),
            "fallback_count": sum(1 for s in self.step_trace if s.get("fallback_reason") is not None),
            "overlap_count": sum(1 for s in self.step_trace if s.get("overlap")),
            "steps": self.step_trace,
        }


def compute_h3_x0_pred(
    sample: torch.Tensor,
    model_output: torch.Tensor,
    timestep: float | torch.Tensor,
) -> torch.Tensor:
    """MiniMax-H3 exact data-ward velocity x0 estimate: `x0 = x_t + (1 - t) * v`."""
    t_tensor = (
        timestep.to(device=sample.device, dtype=sample.dtype)
        if isinstance(timestep, torch.Tensor)
        else torch.tensor(float(timestep), device=sample.device, dtype=sample.dtype)
    )
    sigma = 1.0 - t_tensor
    while sigma.ndim < sample.ndim:
        sigma = sigma.unsqueeze(-1)
    return sample + sigma * model_output.to(device=sample.device, dtype=sample.dtype)


@dataclass
class DenoiseCheckpoint:
    """Phase 7: Full resumable denoising state (latents, scheduler, RNG, control & sync)."""

    checkpoint_id: str
    step_index: int
    latents: torch.Tensor
    audio_latents: torch.Tensor | None
    scheduler_step_index: int | None
    timesteps: list[float]
    sigmas: list[float]
    cpu_rng_state: torch.Tensor
    cuda_rng_state: torch.Tensor | None
    control_snapshot: dict[str, Any]
    world_size: int = 1
    sync_digest: str = ""
    generator_state: torch.Tensor | None = None
    generator_device: torch.device | None = None


@dataclass
class DenoiseBranch:
    """Private working state for one sequential FastH3 replay."""

    checkpoint: DenoiseCheckpoint
    control: DiffusionControlState
    generator: torch.Generator | None


class DenoiseCheckpointManager:
    """Saves/restores exact denoising checkpoints for Phase 7 preview, rollback, or resume."""

    def __init__(self, max_checkpoints: int = 8) -> None:
        self.max_checkpoints = max(1, int(max_checkpoints))
        self._store: dict[str, DenoiseCheckpoint] = {}
        self._order: list[str] = []

    def capture(
        self,
        *,
        checkpoint_id: str,
        step_index: int,
        latents: torch.Tensor,
        audio_latents: torch.Tensor | None = None,
        scheduler_step_index: int | None = None,
        timesteps: list[float] | None = None,
        sigmas: list[float] | None = None,
        control_state: DiffusionControlState | None = None,
        generator: torch.Generator | None = None,
        world_size: int = 1,
    ) -> DenoiseCheckpoint:
        cpu_rng = torch.get_rng_state().clone()
        cuda_rng = (
            torch.cuda.get_rng_state(latents.device).clone()
            if latents.is_cuda and torch.cuda.is_available()
            else None
        )
        ctrl_snap = {}
        if control_state is not None:
            def _clone_seg(seg: ScheduledPromptSegment) -> ScheduledPromptSegment:
                return ScheduledPromptSegment(
                    start=seg.start,
                    end=seg.end,
                    prompt=seg.prompt,
                    weight=seg.weight,
                    embed=seg.embed.detach().cpu().clone() if seg.embed is not None else None,
                    encode_failed=seg.encode_failed,
                )

            def _clone_tl(ev: VideoTimelineRule) -> VideoTimelineRule:
                return VideoTimelineRule(
                    start_s=ev.start_s,
                    end_s=ev.end_s,
                    duration_s=ev.duration_s,
                    action=ev.action,
                    subject=ev.subject,
                    weight=ev.weight,
                    ramp_s=ev.ramp_s,
                    rope_t_range=ev.rope_t_range,
                    embed=ev.embed.detach().cpu().clone() if ev.embed is not None else None,
                    encode_failed=ev.encode_failed,
                )

            def _clone_rg(rg: SpatialRegionRule) -> SpatialRegionRule:
                return SpatialRegionRule(
                    mask_id=rg.mask_id,
                    condition=rg.condition,
                    box=rg.box,
                    exclude_boxes=list(rg.exclude_boxes),
                    keyframes=copy.deepcopy(rg.keyframes),
                    feather=rg.feather,
                    strength=rg.strength,
                    start_frac=rg.start_frac,
                    end_frac=rg.end_frac,
                    duration_s=rg.duration_s,
                    embed=rg.embed.detach().cpu().clone() if rg.embed is not None else None,
                    encode_failed=rg.encode_failed,
                )

            ctrl_snap = {
                "requested_steps": control_state.requested_steps,
                "total_steps": control_state.total_steps,
                "step_index": control_state.step_index,
                "num_layers": control_state.num_layers,
                "text_embed_scale": control_state.text_embed_scale,
                "blend_mode": control_state.blend_mode,
                "base_weight": control_state.base_weight,
                "blend_curve": control_state.blend_curve,
                "schedule": [_clone_seg(s) for s in control_state.schedule],
                "layer_controls": copy.deepcopy(control_state.layer_controls),
                "attention_biases": copy.deepcopy(control_state.attention_biases),
                "enable_video_timeline": control_state.enable_video_timeline,
                "video_timeline": [_clone_tl(ev) for ev in control_state.video_timeline],
                "enable_spatial_regions": control_state.enable_spatial_regions,
                "spatial_regions": [_clone_rg(rg) for rg in control_state.spatial_regions],
                "consistency_cache_config": copy.deepcopy(control_state.consistency_cache_config),
                "step_trace": copy.deepcopy(control_state.step_trace),
                "fast_attn_fallback_count": control_state.fast_attn_fallback_count,
                "peak_vram_gb": control_state.peak_vram_gb,
            }
        lat_cpu = latents.detach().cpu().clone()
        aud_cpu = audio_latents.detach().cpu().clone() if audio_latents is not None else None
        digest = hashlib.sha256(
            f"{step_index}:{tuple(lat_cpu.shape)}:{float(lat_cpu.float().sum()):.6f}:{world_size}".encode("utf-8")
        ).hexdigest()[:16]
        ckpt = DenoiseCheckpoint(
            checkpoint_id=checkpoint_id,
            step_index=step_index,
            latents=lat_cpu,
            audio_latents=aud_cpu,
            scheduler_step_index=scheduler_step_index,
            timesteps=list(timesteps or []),
            sigmas=list(sigmas or []),
            cpu_rng_state=cpu_rng,
            generator_state=generator.get_state().clone() if generator is not None else None,
            generator_device=generator.device if generator is not None else None,
            cuda_rng_state=cuda_rng,
            control_snapshot=ctrl_snap,
            world_size=world_size,
            sync_digest=digest,
        )
        if checkpoint_id not in self._store:
            self._order.append(checkpoint_id)
        self._store[checkpoint_id] = ckpt
        while len(self._order) > self.max_checkpoints:
            evict_id = self._order.pop(0)
            self._store.pop(evict_id, None)
        return copy.deepcopy(ckpt)

    def _lookup(self, checkpoint_id: str) -> DenoiseCheckpoint:
        if checkpoint_id not in self._store:
            raise KeyError(f"unknown denoise checkpoint: {checkpoint_id}")
        return self._store[checkpoint_id]

    @contextmanager
    def branch(self, checkpoint_id: str, *, device: torch.device) -> Iterator[DenoiseBranch]:
        """Replay sequentially on the capture backend, isolating process RNG even on error.

        Use a fresh scheduler with the returned step, timesteps and sigmas.
        The manager retains only CPU snapshots. Drop branch references after use.
        """
        source = self._lookup(checkpoint_id)
        backend = "cuda" if source.cuda_rng_state is not None else "cpu"
        if device.type != backend:
            raise ValueError("branch device must match checkpoint backend")
        devices = [device] if device.type == "cuda" else []
        with torch.random.fork_rng(devices=devices):
            generator = None
            if source.generator_device is not None:
                rng_device = device if source.generator_device.type == "cuda" else source.generator_device
                generator = torch.Generator(device=rng_device)
                torch.set_rng_state(source.cpu_rng_state)
            control = DiffusionControlState()
            state = self.restore(checkpoint_id, device=device, control_state=control, generator=generator)
            state.latents = state.latents.to(device)
            if state.audio_latents is not None:
                state.audio_latents = state.audio_latents.to(device)
            yield DenoiseBranch(state, control, generator)

    def restore(
        self,
        checkpoint_id: str,
        *,
        device: torch.device,
        control_state: DiffusionControlState | None = None,
        generator: torch.Generator | None = None,
    ) -> DenoiseCheckpoint:
        ckpt = copy.deepcopy(self._lookup(checkpoint_id))
        if generator is not None:
            rng = ckpt.generator_state if ckpt.generator_state is not None else ckpt.cpu_rng_state
            generator.set_state(rng.clone())
        else:
            # Preserve legacy restore into the default CPU stream for CPU generators.
            if ckpt.generator_device is not None and ckpt.generator_device.type == "cpu":
                torch.set_rng_state(ckpt.generator_state.clone())
            else:
                torch.set_rng_state(ckpt.cpu_rng_state.clone())
        if ckpt.cuda_rng_state is not None and device.type == "cuda" and torch.cuda.is_available():
            torch.cuda.set_rng_state(ckpt.cuda_rng_state.clone(), device=device)
        if control_state is not None and ckpt.control_snapshot:
            snap = ckpt.control_snapshot
            control_state.requested_steps = int(snap["requested_steps"])
            control_state.total_steps = int(snap["total_steps"])
            control_state.step_index = int(snap["step_index"])
            control_state.num_layers = int(snap["num_layers"])
            control_state.text_embed_scale = float(snap["text_embed_scale"])
            control_state.blend_mode = str(snap["blend_mode"])
            control_state.base_weight = float(snap["base_weight"])
            control_state.blend_curve = str(snap["blend_curve"])
            control_state.schedule = [
                ScheduledPromptSegment(
                    start=s.start,
                    end=s.end,
                    prompt=s.prompt,
                    weight=s.weight,
                    embed=s.embed.to(device=device).clone() if s.embed is not None else None,
                    encode_failed=s.encode_failed,
                )
                for s in snap["schedule"]
            ]
            control_state.layer_controls = copy.deepcopy(snap["layer_controls"])
            control_state.attention_biases = copy.deepcopy(snap["attention_biases"])
            control_state.enable_video_timeline = bool(snap["enable_video_timeline"])
            control_state.video_timeline = [
                VideoTimelineRule(
                    start_s=ev.start_s,
                    end_s=ev.end_s,
                    duration_s=ev.duration_s,
                    action=ev.action,
                    subject=ev.subject,
                    weight=ev.weight,
                    ramp_s=ev.ramp_s,
                    rope_t_range=ev.rope_t_range,
                    embed=ev.embed.to(device=device).clone() if ev.embed is not None else None,
                    encode_failed=ev.encode_failed,
                )
                for ev in snap["video_timeline"]
            ]
            control_state.enable_spatial_regions = bool(snap["enable_spatial_regions"])
            control_state.spatial_regions = [
                SpatialRegionRule(
                    mask_id=rg.mask_id,
                    condition=rg.condition,
                    box=rg.box,
                    exclude_boxes=list(rg.exclude_boxes),
                    keyframes=copy.deepcopy(rg.keyframes),
                    feather=rg.feather,
                    strength=rg.strength,
                    start_frac=rg.start_frac,
                    end_frac=rg.end_frac,
                    duration_s=rg.duration_s,
                    embed=rg.embed.to(device=device).clone() if rg.embed is not None else None,
                    encode_failed=rg.encode_failed,
                )
                for rg in snap["spatial_regions"]
            ]
            control_state.consistency_cache_config = copy.deepcopy(snap["consistency_cache_config"])
            control_state.step_trace = copy.deepcopy(snap["step_trace"])
            control_state.fast_attn_fallback_count = int(snap["fast_attn_fallback_count"])
            control_state.peak_vram_gb = float(snap["peak_vram_gb"])
        return ckpt

    def list_ids(self) -> list[str]:
        return list(self._order)


def _chunked_text_biased_sdpa(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    text_indices: torch.Tensor,
    bias_rules: list[dict[str, Any]],
    chunk_size: int = 1024,
) -> torch.Tensor:
    """Memory-bounded SDPA applying additive bias ONLY to targeted text-token key columns.

    Avoids materializing a full (S_full x S_full) attention bias tensor by tiling queries
    in chunks of `chunk_size` and constructing a lightweight (1, 1, 1, S_full) key bias vector.
    """
    _, _, S_full, D = q.shape
    scale = 1.0 / math.sqrt(D)
    key_bias = q.new_zeros((1, 1, 1, S_full), dtype=torch.float32)
    text_len = int(text_indices.shape[0])
    for rule in bias_rules:
        ts = max(0, min(text_len, int(rule.get("token_start", 0))))
        te = max(ts, min(text_len, int(rule.get("token_end", text_len))))
        bval = max(-6.0, min(6.0, float(rule.get("bias", 0.0))))
        if te > ts and abs(bval) > 1e-5:
            target_cols = text_indices[ts:te]
            key_bias[:, :, :, target_cols] += bval

    if float(key_bias.abs().max()) <= 1e-6:
        return F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

    # Query-tiled exact attention with additive key bias: O(chunk_size * S_full) memory!
    out_chunks: list[torch.Tensor] = []
    k_t = k.transpose(-2, -1)
    for start in range(0, S_full, chunk_size):
        end = min(S_full, start + chunk_size)
        q_chunk = q[:, :, start:end, :]
        scores = torch.matmul(q_chunk.float(), k_t.float()) * scale
        scores = scores + key_bias
        probs = torch.softmax(scores, dim=-1).to(v.dtype)
        out_chunks.append(torch.matmul(probs, v))
    return torch.cat(out_chunks, dim=2)


def _compute_video_spatiotemporal_delta(
    video_embeds: torch.Tensor,
    base_text_embeds: torch.Tensor,
    position_ids: torch.Tensor,
    video_indices: torch.Tensor,
    *,
    timeline_rules: list[dict[str, Any]] | None = None,
    region_rules: list[dict[str, Any]] | None = None,
) -> tuple[torch.Tensor, dict[str, Any]]:
    """Apply Phase 5 video-time and spatial-region modulation directly onto video_embeds.

    Operates strictly on video tokens (leaving audio_embeds 100% untouched) with O(S_video) memory.
    """
    if not timeline_rules and not region_rules:
        return video_embeds, {"timeline_tokens": 0, "region_tokens": 0, "excluded_tokens": 0, "audio_untouched": True}

    v_pos = position_ids.index_select(0, video_indices).float()  # (S_v, 3) -> (t, h, w)
    t_raw = v_pos[:, 0]
    h_raw = v_pos[:, 1]
    w_raw = v_pos[:, 2]

    t_min, t_max = t_raw.min(), t_raw.max()
    h_min, h_max = h_raw.min(), h_raw.max()
    w_min, w_max = w_raw.min(), w_raw.max()
    t_norm = (t_raw - t_min) / (t_max - t_min).clamp(min=1e-6)
    h_norm = (h_raw - h_min) / (h_max - h_min).clamp(min=1e-6)
    w_norm = (w_raw - w_min) / (w_max - w_min).clamp(min=1e-6)

    base_pooled = base_text_embeds.mean(dim=1, keepdim=True)  # (B, 1, D)
    delta_accum = torch.zeros_like(video_embeds)
    timeline_active = 0
    region_active = 0
    excluded_count = 0

    for rule in timeline_rules or []:
        dur = max(1e-4, float(rule.get("duration_s", 5.0)))
        s0 = max(0.0, min(1.0, float(rule.get("start_s", 0.0)) / dur))
        s1 = max(s0, min(1.0, float(rule.get("end_s", dur)) / dur))
        ramp = max(0.0, min(0.5 * (s1 - s0), float(rule.get("ramp_s", 0.25)) / dur))
        weight = max(0.0, min(1.5, float(rule.get("weight", 0.25))))
        if s1 <= s0 or weight <= 1e-6:
            continue

        # Smooth cosine temporal envelope in [0, 1] over video playback time
        inside = (t_norm >= s0) & (t_norm <= s1)
        w_t = torch.zeros_like(t_norm)
        if ramp > 1e-5:
            in_left = (t_norm >= s0) & (t_norm < s0 + ramp)
            in_right = (t_norm > s1 - ramp) & (t_norm <= s1)
            in_flat = (t_norm >= s0 + ramp) & (t_norm <= s1 - ramp)
            w_t = torch.where(in_flat, torch.ones_like(w_t), w_t)
            u_l = ((t_norm - s0) / ramp).clamp(0.0, 1.0)
            w_t = torch.where(in_left, 0.5 * (1.0 - torch.cos(math.pi * u_l)), w_t)
            u_r = ((s1 - t_norm) / ramp).clamp(0.0, 1.0)
            w_t = torch.where(in_right, 0.5 * (1.0 - torch.cos(math.pi * u_r)), w_t)
        else:
            w_t = inside.float()

        timeline_active += int((w_t > 1e-4).sum().item())
        ev_pooled = rule.get("pooled_embed")
        if isinstance(ev_pooled, torch.Tensor):
            ev_p = ev_pooled.to(device=video_embeds.device, dtype=video_embeds.dtype)
            cond_delta = ev_p - base_pooled
            delta_accum = delta_accum + (w_t.to(video_embeds.dtype)[None, :, None] * weight) * cond_delta

    for rule in region_rules or []:
        strength = max(0.0, min(1.5, float(rule.get("strength", 0.25))))
        if strength <= 1e-6:
            continue
        raw_box = rule.get("box", (0.0, 0.0, 1.0, 1.0))
        keyframes = rule.get("keyframes") or []
        valid_kfs = [
            kf
            for kf in keyframes
            if isinstance(kf, dict)
            and isinstance(kf.get("box"), (list, tuple))
            and len(kf["box"]) == 4
            and "time_s" in kf
        ]
        if valid_kfs:
            valid_kfs.sort(key=lambda kf: float(kf["time_s"]))
            dur = float(rule.get("duration_s") or 0.0)
            if dur <= 1e-6:
                dur = max(float(valid_kfs[-1]["time_s"]), 1.0)
            t_sec = t_norm * dur
            x1_t = torch.full_like(t_norm, float(valid_kfs[0]["box"][0]))
            y1_t = torch.full_like(t_norm, float(valid_kfs[0]["box"][1]))
            x2_t = torch.full_like(t_norm, float(valid_kfs[0]["box"][2]))
            y2_t = torch.full_like(t_norm, float(valid_kfs[0]["box"][3]))
            for k_idx in range(len(valid_kfs) - 1):
                t0 = float(valid_kfs[k_idx]["time_s"])
                t1 = float(valid_kfs[k_idx + 1]["time_s"])
                b0 = [float(v) for v in valid_kfs[k_idx]["box"]]
                b1 = [float(v) for v in valid_kfs[k_idx + 1]["box"]]
                if t1 > t0:
                    in_seg = (t_sec >= t0) & (t_sec <= t1)
                    alpha = ((t_sec - t0) / (t1 - t0)).clamp(0.0, 1.0)
                    x1_t = torch.where(in_seg, b0[0] + alpha * (b1[0] - b0[0]), x1_t)
                    y1_t = torch.where(in_seg, b0[1] + alpha * (b1[1] - b0[1]), y1_t)
                    x2_t = torch.where(in_seg, b0[2] + alpha * (b1[2] - b0[2]), x2_t)
                    y2_t = torch.where(in_seg, b0[3] + alpha * (b1[3] - b0[3]), y2_t)
            last_t = float(valid_kfs[-1]["time_s"])
            last_b = [float(v) for v in valid_kfs[-1]["box"]]
            after_last = t_sec > last_t
            x1_t = torch.where(after_last, torch.full_like(t_norm, last_b[0]), x1_t)
            y1_t = torch.where(after_last, torch.full_like(t_norm, last_b[1]), y1_t)
            x2_t = torch.where(after_last, torch.full_like(t_norm, last_b[2]), x2_t)
            y2_t = torch.where(after_last, torch.full_like(t_norm, last_b[3]), y2_t)
            dx = torch.maximum(torch.clamp(x1_t - w_norm, min=0.0), torch.clamp(w_norm - x2_t, min=0.0))
            dy = torch.maximum(torch.clamp(y1_t - h_norm, min=0.0), torch.clamp(h_norm - y2_t, min=0.0))
        else:
            x1, y1, x2, y2 = raw_box
            dx = torch.maximum(torch.clamp(x1 - w_norm, min=0.0), torch.clamp(w_norm - x2, min=0.0))
            dy = torch.maximum(torch.clamp(y1 - h_norm, min=0.0), torch.clamp(h_norm - y2, min=0.0))
        feather = max(0.0, float(rule.get("feather", 0.08)))
        sf = float(rule.get("start_frac", 0.0))
        ef = float(rule.get("end_frac", 1.0))

        dist_box = torch.sqrt(dx * dx + dy * dy)
        if feather > 1e-5:
            u = (1.0 - dist_box / feather).clamp(0.0, 1.0)
            m = 0.5 * (1.0 - torch.cos(math.pi * u))
        else:
            m = (dist_box <= 1e-6).float()

        # Apply temporal gate for region
        t_gate = ((t_norm >= sf) & (t_norm <= ef)).float()
        m = m * t_gate

        # Subtract excluded subject boxes to prevent crosstalk
        for ex_box in rule.get("exclude_boxes") or []:
            ex1, ey1, ex2, ey2 = ex_box
            edx = torch.maximum(torch.clamp(ex1 - w_norm, min=0.0), torch.clamp(w_norm - ex2, min=0.0))
            edy = torch.maximum(torch.clamp(ey1 - h_norm, min=0.0), torch.clamp(h_norm - ey2, min=0.0))
            edist = torch.sqrt(edx * edx + edy * edy)
            ex_feather = max(0.02, feather * 0.5)
            eu = (1.0 - edist / ex_feather).clamp(0.0, 1.0)
            ex_m = 0.5 * (1.0 - torch.cos(math.pi * eu))
            excluded_count += int(((m > 1e-3) & (ex_m > 0.5)).sum().item())
            m = m * (1.0 - ex_m)

        region_active += int((m > 1e-4).sum().item())
        reg_pooled = rule.get("pooled_embed")
        if isinstance(reg_pooled, torch.Tensor):
            reg_p = reg_pooled.to(device=video_embeds.device, dtype=video_embeds.dtype)
            cond_delta = reg_p - base_pooled
            delta_accum = delta_accum + (m.to(video_embeds.dtype)[None, :, None] * strength) * cond_delta

    return video_embeds + delta_accum, {
        "timeline_tokens": timeline_active,
        "region_tokens": region_active,
        "excluded_tokens": excluded_count,
        "audio_untouched": True,
    }


def fuse_minimax_h3_lora(model: nn.Module, lora_path: str) -> int:
    """Fuse a minimax-h3-diffusers LoRA safetensors checkpoint in-place."""
    with safe_open(lora_path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        alpha = float(meta.get("alpha", 128.0))
        keys = list(f.keys())
        pairs: dict[str, tuple[str, str]] = {}
        for k in keys:
            if ".lora_A." in k:
                prefix = k.split(".lora_A.")[0]
                b_key = k.replace(".lora_A.", ".lora_B.")
                if b_key in keys:
                    pairs[prefix] = (k, b_key)

        modules = dict(model.named_modules())
        fused = 0
        for prefix, (ak, bk) in pairs.items():
            mod = modules.get(prefix)
            if mod is None or not hasattr(mod, "weight"):
                continue
            dev = mod.weight.device if mod.weight.device.type == "cuda" else torch.device(f"cuda:{dist.get_rank() if dist.is_initialized() else 0}")
            a = f.get_tensor(ak).to(device=dev, dtype=torch.bfloat16)
            b = f.get_tensor(bk).to(device=dev, dtype=torch.bfloat16)
            rank = a.shape[0]
            scale = alpha / rank
            delta = ((b @ a) * scale).to(device=mod.weight.device, dtype=mod.weight.dtype)
            with torch.no_grad():
                mod.weight.data.add_(delta)
            fused += 1
    return fused


class FP8Linear(nn.Module):
    """Row-wise (per-token x per-channel) FP8 W8A8 Linear using Blackwell native torch._scaled_mm."""

    def __init__(self, weight: torch.Tensor, bias: torch.Tensor | None = None) -> None:
        super().__init__()
        with torch.no_grad():
            w_f32 = weight.detach().to(torch.float32)
            w_max = w_f32.abs().amax(dim=-1, keepdim=True).clamp(min=1e-12)
            w_scale_col = (w_max / 448.0).to(torch.float32)
            w_fp8 = (w_f32 / w_scale_col).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
            self.register_buffer("weight_col", w_fp8.contiguous())
            self.register_buffer("weight_scale", w_scale_col.t().contiguous())
            if bias is not None:
                self.register_buffer("bias", bias.detach().to(torch.bfloat16).contiguous())
            else:
                self.bias = None

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        orig_shape = x.shape
        x2d = x.reshape(-1, orig_shape[-1])
        x_max = x2d.abs().amax(dim=-1, keepdim=True).to(torch.float32).clamp(min=1e-12)
        x_scale = (x_max / 448.0).contiguous()
        x_fp8 = (x2d.to(torch.float32) / x_scale).clamp(-448.0, 448.0).to(torch.float8_e4m3fn)
        out = torch._scaled_mm(
            x_fp8,
            self.weight_col.t(),
            scale_a=x_scale,
            scale_b=self.weight_scale,
            out_dtype=torch.bfloat16,
            bias=self.bias,
        )
        return out.reshape(*orig_shape[:-1], out.shape[-1])


@dataclass(frozen=True)
class VideoReference:
    queries: torch.Tensor
    keys: torch.Tensor
    strength: float


def _mix_video_references(output, q, k, v, references):
    """Mix disjoint packed query rows without allocating a full attention mask."""
    for ref in references:
        guided = F.scaled_dot_product_attention(
            q.index_select(2, ref.queries),
            k.index_select(2, ref.keys),
            v.index_select(2, ref.keys),
        )
        original = output.index_select(2, ref.queries)
        output.index_copy_(2, ref.queries, original.lerp(guided, ref.strength))
    return output


class FusedQKVAttention(nn.Module):
    """Ulysses sequence-parallel self-attention with fused FP8 QKV, cuDNN SDPA & optional Phase 4/6 hooks."""

    def __init__(self, attn: nn.Module, sp_group: dist.ProcessGroup | None, use_fp8: bool = True) -> None:
        super().__init__()
        self.heads = attn.heads
        self.head_dim = attn.head_dim
        self.sp_size = dist.get_world_size() if dist.is_initialized() else 1
        self.local_heads = self.heads // self.sp_size

        w_qkv = torch.cat([attn.to_q.weight.data, attn.to_k.weight.data, attn.to_v.weight.data], dim=0)
        if use_fp8:
            self.qkv_proj: nn.Module = FP8Linear(w_qkv)
            self.o_proj: nn.Module = FP8Linear(attn.to_out[0].weight.data, attn.to_out[0].bias)
        else:
            qkv = nn.Linear(w_qkv.shape[1], w_qkv.shape[0], bias=False, dtype=w_qkv.dtype, device=w_qkv.device)
            qkv.weight.data.copy_(w_qkv)
            self.qkv_proj = qkv
            self.o_proj = attn.to_out[0]

        self.norm_q = attn.norm_q
        self.norm_k = attn.norm_k

    @torch.compiler.disable
    def _all_to_all_s2h(self, x: torch.Tensor) -> torch.Tensor:
        if self.sp_size == 1:
            return x
        B, S_local, H, D = x.shape
        x_p = x.view(B, S_local, self.sp_size, self.local_heads, D).permute(2, 1, 0, 3, 4).contiguous()
        scale = (x_p.abs().amax(dim=(1, 2, 3, 4), keepdim=True).to(torch.float32) / 448.0).clamp(min=1e-12)
        x_q = (x_p / scale.to(x_p.dtype)).to(torch.float8_e4m3fn).view(torch.uint8)
        out_q = torch.empty_like(x_q)
        dist.all_to_all_single(out_q, x_q)
        scales_in = torch.empty_like(scale)
        dist.all_to_all_single(scales_in, scale)
        out = out_q.view(torch.float8_e4m3fn).to(torch.bfloat16) * scales_in.to(torch.bfloat16)
        return out.permute(2, 0, 1, 3, 4).reshape(B, self.sp_size * S_local, self.local_heads, D)

    @torch.compiler.disable
    def _all_to_all_h2s(self, x: torch.Tensor) -> torch.Tensor:
        if self.sp_size == 1:
            return x
        B, S_full, H_local, D = x.shape
        S_local = S_full // self.sp_size
        x_p = x.view(B, self.sp_size, S_local, H_local, D).permute(1, 2, 0, 3, 4).contiguous()
        scale = (x_p.abs().amax(dim=(1, 2, 3, 4), keepdim=True).to(torch.float32) / 448.0).clamp(min=1e-12)
        x_q = (x_p / scale.to(x_p.dtype)).to(torch.float8_e4m3fn).view(torch.uint8)
        out_q = torch.empty_like(x_q)
        dist.all_to_all_single(out_q, x_q)
        scales_in = torch.empty_like(scale)
        dist.all_to_all_single(scales_in, scale)
        out = out_q.view(torch.float8_e4m3fn).to(torch.bfloat16) * scales_in.to(torch.bfloat16)
        return out.permute(2, 1, 0, 3, 4).reshape(B, S_local, self.heads, D)

    def forward(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Exact baseline fast path (zero overhead when Phase 4/6 controls are disabled)."""
        B, S_local, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)
        q = self.norm_q(q.view(B, S_local, self.heads, self.head_dim))
        k = self.norm_k(k.view(B, S_local, self.heads, self.head_dim))
        v = v.view(B, S_local, self.heads, self.head_dim)

        if _apply_rotary_emb is not None and rotary_emb is not None:
            q = _apply_rotary_emb(q, *rotary_emb)
            k = _apply_rotary_emb(k, *rotary_emb)

        q = self._all_to_all_s2h(q).transpose(1, 2)  # (B, H_local, S_full, D)
        k = self._all_to_all_s2h(k).transpose(1, 2)
        v = self._all_to_all_s2h(v).transpose(1, 2)

        if q.is_cuda:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

        attn_out = attn_out.transpose(1, 2).contiguous()  # (B, S_full, H_local, D)
        attn_out = self._all_to_all_h2s(attn_out).reshape(B, S_local, self.heads * self.head_dim)
        return self.o_proj(attn_out)

    @torch.compiler.disable
    def forward_controlled(
        self,
        hidden_states: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor] | None,
        *,
        text_indices: torch.Tensor | None = None,
        attn_bias_rules: list[dict[str, Any]] | None = None,
        video_refs: tuple[VideoReference, ...] = (),
        kv_reuse_bank: dict[str, torch.Tensor] | None = None,
        kv_reuse_strength: float = 0.0,
        capture_kv_out: dict[str, torch.Tensor] | None = None,
    ) -> torch.Tensor:
        """Controlled attention path for Phase 4 text-token bias & Phase 6 selective KV reuse."""
        if not video_refs and not attn_bias_rules and not kv_reuse_bank and capture_kv_out is None:
            return self.forward(hidden_states, rotary_emb)

        B, S_local, _ = hidden_states.shape
        qkv = self.qkv_proj(hidden_states)
        q, k, v = qkv.chunk(3, dim=-1)
        q = self.norm_q(q.view(B, S_local, self.heads, self.head_dim))
        k = self.norm_k(k.view(B, S_local, self.heads, self.head_dim))
        v = v.view(B, S_local, self.heads, self.head_dim)

        if _apply_rotary_emb is not None and rotary_emb is not None:
            q = _apply_rotary_emb(q, *rotary_emb)
            k = _apply_rotary_emb(k, *rotary_emb)

        q = self._all_to_all_s2h(q).transpose(1, 2)  # (B, H_local, S_full, D)
        k = self._all_to_all_s2h(k).transpose(1, 2)
        v = self._all_to_all_s2h(v).transpose(1, 2)

        if capture_kv_out is not None:
            capture_kv_out["k_mean"] = k.detach().mean(dim=2, keepdim=True).cpu()
            capture_kv_out["v_mean"] = v.detach().mean(dim=2, keepdim=True).cpu()

        if kv_reuse_bank is not None and kv_reuse_strength > 1e-5:
            alpha = max(0.0, min(0.5, float(kv_reuse_strength)))  # cap to prevent pose-lock/ghosting
            if "k_mean" in kv_reuse_bank and "v_mean" in kv_reuse_bank:
                rk = kv_reuse_bank["k_mean"].to(device=k.device, dtype=k.dtype)
                rv = kv_reuse_bank["v_mean"].to(device=v.device, dtype=v.dtype)
                k = (1.0 - alpha) * k + alpha * rk
                v = (1.0 - alpha) * v + alpha * rv

        if attn_bias_rules and text_indices is not None:
            attn_out = _chunked_text_biased_sdpa(q, k, v, text_indices, attn_bias_rules)
        elif q.is_cuda:
            with sdpa_kernel(SDPBackend.CUDNN_ATTENTION):
                attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)
        else:
            attn_out = F.scaled_dot_product_attention(q, k, v, dropout_p=0.0, is_causal=False)

        if video_refs:
            attn_out = _mix_video_references(attn_out, q, k, v, video_refs)
        attn_out = attn_out.transpose(1, 2).contiguous()
        attn_out = self._all_to_all_h2s(attn_out).reshape(B, S_local, self.heads * self.head_dim)
        return self.o_proj(attn_out)


class FastSwiGLU(nn.Module):
    def __init__(self, ff: nn.Module, use_fp8: bool = True) -> None:
        super().__init__()
        up_proj = ff.net[0].proj
        dn_proj = ff.net[2]
        if use_fp8:
            self.up_proj: nn.Module = FP8Linear(up_proj.weight.data, up_proj.bias)
            self.dn_proj: nn.Module = FP8Linear(dn_proj.weight.data, dn_proj.bias)
        else:
            self.up_proj = up_proj
            self.dn_proj = dn_proj

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        hidden, gate = self.up_proj(x).chunk(2, dim=-1)
        return self.dn_proj(hidden * F.silu(gate))


class FastH3Block(nn.Module):
    """Optimized MiniMax-H3 block with AdaLN caching, FP8 GEMMs, Ulysses attention & optional Phase 4/6 controls."""

    def __init__(self, block: nn.Module, sp_group: dist.ProcessGroup | None, use_fp8: bool = True) -> None:
        super().__init__()
        self.norm1 = block.norm1
        self.norm2 = block.norm2
        self.attn = FusedQKVAttention(block.attn, sp_group=sp_group, use_fp8=use_fp8)
        self.ff = FastSwiGLU(block.ff, use_fp8=use_fp8)
        self.adaln_proj = block.adaln_proj.cpu()
        self._adaln_cache: dict[tuple[float, ...], tuple[torch.Tensor, ...]] = {}

    def get_adaln(self, temb: torch.Tensor, cache_key: tuple[float, ...]) -> tuple[torch.Tensor, ...]:
        cached = self._adaln_cache.get(cache_key)
        if cached is not None:
            return cached
        with torch.no_grad():
            dev = temb.device
            vals = self.adaln_proj(temb.to(self.adaln_proj.linear.weight.device))
            vals = tuple(v.to(device=dev, dtype=temb.dtype).contiguous() for v in vals)
        if len(self._adaln_cache) < 64:
            self._adaln_cache[cache_key] = vals
        return vals

    def forward(
        self,
        hidden_states: torch.Tensor,
        mod: tuple[torch.Tensor, ...],
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
    ) -> torch.Tensor:
        """Exact baseline forward path (compiled when compile_blocks=True)."""
        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod

        residual = hidden_states
        h = self.norm1(hidden_states)
        h = h * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
        h = self.attn(h, rotary_emb)
        hidden_states = residual + gate_msa.index_select(0, adaln_indices) * h

        residual = hidden_states
        h = self.norm2(hidden_states)
        h = h * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
        h = self.ff(h)
        hidden_states = residual + gate_mlp.index_select(0, adaln_indices) * h
        return hidden_states

    @torch.compiler.disable
    def forward_controlled(
        self,
        hidden_states: torch.Tensor,
        mod: tuple[torch.Tensor, ...],
        adaln_indices: torch.Tensor,
        rotary_emb: tuple[torch.Tensor, torch.Tensor],
        *,
        layer_mod: dict[str, float] | None = None,
        text_indices: torch.Tensor | None = None,
        attn_bias_rules: list[dict[str, Any]] | None = None,
        video_refs: tuple[VideoReference, ...] = (),
        kv_reuse_bank: dict[str, torch.Tensor] | None = None,
        kv_reuse_strength: float = 0.0,
        capture_kv_out: dict[str, torch.Tensor] | None = None,
        local_text_mask: torch.Tensor | None = None,
    ) -> torch.Tensor:
        """Controlled block forward with disableable per-layer scaling, attention bias & KV hooks."""
        lm = layer_mod or {}
        text_scale = float(lm.get("text_scale", 1.0))
        attn_scale = float(lm.get("attn_scale", 1.0))
        mlp_scale = float(lm.get("mlp_scale", 1.0))
        res_gate = float(lm.get("residual_gate", 1.0))

        is_identity = (
            abs(text_scale - 1.0) <= 1e-5
            and abs(attn_scale - 1.0) <= 1e-5
            and abs(mlp_scale - 1.0) <= 1e-5
            and abs(res_gate - 1.0) <= 1e-5
            and not attn_bias_rules
            and not video_refs
            and not kv_reuse_bank
            and capture_kv_out is None
        )
        if is_identity:
            return self.forward(hidden_states, mod, adaln_indices, rotary_emb)

        if abs(text_scale - 1.0) > 1e-5 and local_text_mask is not None:
            scale_vec = torch.where(
                local_text_mask,
                torch.full_like(local_text_mask, text_scale, dtype=hidden_states.dtype),
                torch.ones_like(local_text_mask, dtype=hidden_states.dtype),
            )[None, :, None]
            hidden_states = hidden_states * scale_vec

        shift_msa, scale_msa, gate_msa, shift_mlp, scale_mlp, gate_mlp = mod

        residual = hidden_states
        h = self.norm1(hidden_states)
        h = h * (1.0 + scale_msa.index_select(0, adaln_indices)) + shift_msa.index_select(0, adaln_indices)
        h = self.attn.forward_controlled(
            h,
            rotary_emb,
            text_indices=text_indices,
            attn_bias_rules=attn_bias_rules,
            video_refs=video_refs,
            kv_reuse_bank=kv_reuse_bank,
            kv_reuse_strength=kv_reuse_strength,
            capture_kv_out=capture_kv_out,
        )
        if abs(attn_scale - 1.0) > 1e-5:
            h = h * attn_scale
        hidden_states = residual + (gate_msa.index_select(0, adaln_indices) * res_gate) * h

        residual = hidden_states
        h = self.norm2(hidden_states)
        h = h * (1.0 + scale_mlp.index_select(0, adaln_indices)) + shift_mlp.index_select(0, adaln_indices)
        h = self.ff(h)
        if abs(mlp_scale - 1.0) > 1e-5:
            h = h * mlp_scale
        hidden_states = residual + (gate_mlp.index_select(0, adaln_indices) * res_gate) * h
        return hidden_states


class FastH3Transformer(nn.Module):
    """Drop-in Ulysses-8 + FP8 + AdaLN-cached replacement for MiniMaxH3Transformer3DModel."""

    def __init__(
        self,
        base: nn.Module,
        sp_group: dist.ProcessGroup | None,
        use_fp8: bool = True,
        compile_blocks: bool = True,
        device: torch.device | None = None,
    ) -> None:
        super().__init__()
        self.config = base.config
        self.dtype = base.dtype
        target_dev = device or base.device
        self.device = target_dev
        self.sp_size = dist.get_world_size() if dist.is_initialized() else 1
        self.sp_rank = dist.get_rank() if dist.is_initialized() else 0

        self.proj_in = base.proj_in
        self.audio_proj_in = base.audio_proj_in
        self.context_embedder = base.context_embedder
        self.time_proj = base.time_proj
        self.time_embedder = base.time_embedder
        self.rope = base.rope
        self.token_refiner = base.token_refiner
        self.norm_out = base.norm_out
        self.proj_out = base.proj_out
        self.audio_proj_out = base.audio_proj_out

        blocks = []
        for idx in range(len(base.transformer_blocks)):
            b = base.transformer_blocks[idx]
            b.norm1.to(target_dev)
            b.norm2.to(target_dev)
            b.attn.to(target_dev)
            b.ff.to(target_dev)
            fb = FastH3Block(b, sp_group=sp_group, use_fp8=use_fp8)
            blocks.append(fb)
            base.transformer_blocks[idx] = None
            if torch.cuda.is_available():
                torch.cuda.empty_cache()
        if compile_blocks:
            for b in blocks:
                b.forward = torch.compile(b.forward, mode="default", dynamic=True)
        self.transformer_blocks = nn.ModuleList(blocks)
        self.last_spatiotemporal_stats: dict[str, Any] = {}
        self.last_captured_kv: dict[int, dict[str, torch.Tensor]] = {}

    def _project_condition_pool(self, raw_embed: torch.Tensor) -> torch.Tensor:
        e = self.context_embedder(raw_embed.to(device=self.context_embedder.weight.device, dtype=self.context_embedder.weight.dtype))
        e = self.token_refiner(e)
        return e.mean(dim=1, keepdim=True)

    def forward(
        self,
        hidden_states: torch.Tensor,
        audio_hidden_states: torch.Tensor,
        encoder_hidden_states: torch.Tensor,
        timestep: torch.Tensor,
        timestep_indices: torch.Tensor,
        token_tags: torch.Tensor,
        position_ids: torch.Tensor,
        video_indices: torch.Tensor,
        audio_indices: torch.Tensor,
        text_indices: torch.Tensor,
        attention_kwargs: dict[str, Any] | None = None,
        return_dict: bool = True,
    ) -> MiniMaxH3TransformerOutput | tuple[torch.Tensor, torch.Tensor]:
        seq_len = position_ids.shape[0]
        pad = (self.sp_size - (seq_len % self.sp_size)) % self.sp_size
        kw = attention_kwargs or {}

        video_embeds = self.proj_in(hidden_states.to(self.proj_in.weight.dtype))
        audio_embeds = self.audio_proj_in(audio_hidden_states.to(self.audio_proj_in.weight.dtype))
        text_embeds = self.context_embedder(encoder_hidden_states.to(self.context_embedder.weight.dtype))
        text_embeds = self.token_refiner(text_embeds)
        text_scale = float(kw.get("text_embed_scale", 1.0))
        if abs(text_scale - 1.0) > 1e-4:
            text_embeds = text_embeds * text_scale

        # Phase 5: Optional spatiotemporal video-time & region conditioning (audio_embeds untouched)
        timeline_specs = kw.get("timeline_rules") or []
        region_specs = kw.get("region_rules") or []
        if timeline_specs or region_specs:
            proj_tl = []
            for r in timeline_specs:
                rc = dict(r)
                if isinstance(rc.get("embed"), torch.Tensor):
                    rc["pooled_embed"] = self._project_condition_pool(rc["embed"])
                proj_tl.append(rc)
            proj_rg = []
            for r in region_specs:
                rc = dict(r)
                if isinstance(rc.get("embed"), torch.Tensor):
                    rc["pooled_embed"] = self._project_condition_pool(rc["embed"])
                proj_rg.append(rc)
            video_embeds, st_stats = _compute_video_spatiotemporal_delta(
                video_embeds.to(text_embeds.dtype),
                text_embeds,
                position_ids,
                video_indices,
                timeline_rules=proj_tl,
                region_rules=proj_rg,
            )
            self.last_spatiotemporal_stats = st_stats
        else:
            self.last_spatiotemporal_stats = {}

        packed = text_embeds.new_zeros((text_embeds.shape[0], seq_len + pad, text_embeds.shape[-1]))
        packed = packed.index_copy(1, text_indices, text_embeds)
        packed = packed.index_copy(1, video_indices, video_embeds.to(text_embeds.dtype))
        packed = packed.index_copy(1, audio_indices, audio_embeds.to(text_embeds.dtype))

        temb = self.time_proj(timestep)
        temb = self.time_embedder(temb.to(self.time_embedder.linear_1.weight.dtype))
        cache_key = tuple(round(float(x), 6) for x in timestep.detach().cpu().tolist())

        adaln_indices = timestep_indices * MINIMAX_H3_MODALITY_NUM + token_tags
        if pad:
            adaln_indices = F.pad(adaln_indices, (0, pad), value=0)
            pos_pad = F.pad(position_ids, (0, 0, 0, pad), value=0)
        else:
            pos_pad = position_ids

        cos, sin = self.rope(pos_pad)
        s_pad = seq_len + pad
        s_local = s_pad // self.sp_size
        start = self.sp_rank * s_local
        end = start + s_local

        h_local = packed[:, start:end, :].contiguous()
        adaln_local = adaln_indices[start:end].contiguous()
        rot_local = (cos[start:end].contiguous(), sin[start:end].contiguous())

        layer_mods: dict[int, dict[str, float]] = kw.get("layer_mods") or {}
        attn_biases: dict[int, list[dict[str, Any]]] = kw.get("attn_biases") or {}
        video_references = kw.get("video_references") or {}
        kv_cfg: dict[str, Any] = kw.get("kv_cache_spec") or {}
        kv_capture_layers = set(int(x) for x in (kv_cfg.get("capture_layers") or []))
        kv_reuse_banks: dict[int, dict[str, torch.Tensor]] = kv_cfg.get("reuse_banks") or {}
        kv_reuse_strength = float(kv_cfg.get("reuse_strength", 0.0))
        self.last_captured_kv = {}

        local_text_mask = None
        if any(abs(float(m.get("text_scale", 1.0)) - 1.0) > 1e-5 for m in layer_mods.values()):
            full_text_mask = torch.zeros(s_pad, dtype=torch.bool, device=packed.device)
            full_text_mask[text_indices] = True
            local_text_mask = full_text_mask[start:end]

        actor_weights = kw.get("actor_weights")
        if actor_weights is not None:
            from h3_layers import GatedReferenceMemory, add_actor, local_actor
            actor_time = None
            if kw.get("actor_adaptive") or any(isinstance(head, GatedReferenceMemory) for head in self.actor_layers.values()):
                # Conditioning rows and audio use separate schedules.
                actor_time = timestep.index_select(0, timestep_indices[video_indices[-1:]].long())
            actor_selection = local_actor(
                video_indices[-len(actor_weights):], actor_weights, start, s_local
            )
        rays = kw.get("layer_rays")
        if rays is not None:
            from h3_layers import add_camera
            target_rows = video_indices[-len(rays):]
        for lid, block in enumerate(self.transformer_blocks):
            if actor_weights is not None and str(lid) in self.actor_layers:
                h_local = add_actor(
                    h_local, actor_selection, self.actor_layers[str(lid)],
                    timestep=actor_time,
                )
            if rays is not None and str(lid) in self.camera_layers:
                h_local = add_camera(h_local, target_rows, rays, self.camera_layers[str(lid)], start)
            mod = block.get_adaln(temb, cache_key)
            lm = layer_mods.get(lid)
            ab = attn_biases.get(lid)
            rb = kv_reuse_banks.get(lid)
            cap = {} if lid in kv_capture_layers else None
            refs = video_references.get(lid, ())
            if lm is None and ab is None and rb is None and cap is None and not refs:
                h_local = block(h_local, mod, adaln_local, rot_local)
            else:
                h_local = block.forward_controlled(
                    h_local,
                    mod,
                    adaln_local,
                    rot_local,
                    layer_mod=lm,
                    text_indices=text_indices,
                    attn_bias_rules=ab,
                    video_refs=refs,
                    kv_reuse_bank=rb,
                    kv_reuse_strength=kv_reuse_strength,
                    capture_kv_out=cap,
                    local_text_mask=local_text_mask,
                )
                if cap is not None:
                    self.last_captured_kv[lid] = cap

        if self.sp_size > 1:
            gathered = [torch.empty_like(h_local) for _ in range(self.sp_size)]
            dist.all_gather(gathered, h_local)
            packed_out = torch.cat(gathered, dim=1)[:, :seq_len, :]
        else:
            packed_out = h_local[:, :seq_len, :]

        out_norm = self.norm_out(packed_out, temb, timestep_indices).to(self.proj_out.weight.dtype)
        video_output = self.proj_out(out_norm).index_select(1, video_indices)
        if kw.get("camera_residual") is not None:
            head, rays = kw["camera_residual"]
            # Chunk the projection to bound FP32 workspace at high resolutions.
            for start in range(0, len(rays), 2048):
                stop = min(start + 2048, len(rays))
                offset = len(video_indices) - len(rays)
                rows = slice(offset + start, offset + stop)
                features = out_norm.index_select(1, video_indices[rows]).float()
                delta = head(features, rays[start:stop])
                video_output[:, rows] += delta.to(video_output.dtype)
        if kw.get("refiner") is not None:
            from h3_refiner import refine_video
            refine_video(video_output, out_norm, video_indices, *kw["refiner"])
        audio_output = self.audio_proj_out(out_norm).index_select(1, audio_indices)

        if not return_dict:
            return (video_output, audio_output)
        return MiniMaxH3TransformerOutput(sample=video_output, audio_sample=audio_output)


def gather_vae_tiles(crop, rank, heights, widths):
    """Use equal collective sizes even when the VAE grid splits unevenly."""
    rows, cols = len(heights), len(widths)
    row, col = divmod(rank, cols)
    if crop.shape[-2:] != (heights[row], widths[col]):
        raise ValueError("unexpected decoded tile size")
    dh, dw = max(heights) - heights[row], max(widths) - widths[col]
    if dh or dw:
        crop = F.pad(crop, (0, dw, 0, dh))
    gathered = [torch.empty_like(crop) for _ in range(rows * cols)] if rank == 0 else None
    dist.gather(crop, gathered, dst=0)
    if gathered is None:
        return None
    strips = []
    for r, h in enumerate(heights):
        tiles = [gathered[r * cols + c][..., :h, :w] for c, w in enumerate(widths)]
        strips.append(torch.cat(tiles, dim=-1))
    return torch.cat(strips, dim=-2)
