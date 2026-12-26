"""Phase 6: Cross-Shot Character & Scene Consistency Feature/KV Cache + Evaluator.

Provides selective per-character/scene/layer feature or K/V reuse bound strictly to
(model_id, lora_id, shot_version, entity_id, asset_fingerprint, layer_indices) with
capacity eviction, invalidation rules, ghosting/pose-lock guardrails, and automatic
fallback to native Ref2VA / first-last-frame routing.
"""

from __future__ import annotations

import hashlib
import time
from collections import OrderedDict
from typing import Any, Literal

import numpy as np
from pydantic import Field

from ..film_project import Spec

EntityKind = Literal["character", "scene"]


class CacheBindingKey(Spec):
    """Strict provenance key; any mismatch invalidates reuse automatically."""

    model_id: str = Field(min_length=1)
    lora_id: str = Field(default="none")
    shot_version: str = Field(min_length=1)
    entity_kind: EntityKind
    entity_id: str = Field(min_length=1)
    asset_fingerprint: str = Field(min_length=1)
    layer_indices: tuple[int, ...] = Field(default_factory=tuple)

    def digest(self) -> str:
        raw = (
            f"{self.model_id}|{self.lora_id}|{self.shot_version}|"
            f"{self.entity_kind}|{self.entity_id}|{self.asset_fingerprint}|"
            f"{','.join(str(i) for i in sorted(self.layer_indices))}"
        )
        return hashlib.sha256(raw.encode("utf-8")).hexdigest()[:20]


class CachedEntityFeature:
    """In-memory feature / K-V bank entry with size accounting and provenance."""

    def __init__(
        self,
        key: CacheBindingKey,
        layer_tensors: dict[int, dict[str, np.ndarray]],
        *,
        source_shot_index: int,
        quality_score: float | None = None,
    ) -> None:
        self.key = key
        self.digest = key.digest()
        self.layer_tensors = layer_tensors
        self.source_shot_index = source_shot_index
        self.quality_score = quality_score
        self.created_at = time.time()
        self.last_used_at = self.created_at
        self.size_bytes = sum(
            arr.nbytes
            for kv in layer_tensors.values()
            for arr in kv.values()
            if isinstance(arr, np.ndarray)
        )


class ConsistencyFeatureCache:
    """LRU + memory-bounded selective KV/feature cache with strict invalidation & fallback."""

    def __init__(
        self,
        *,
        max_entries: int = 32,
        max_mb: float = 256.0,
        max_reuse_strength: float = 0.45,
        min_source_quality: float = 65.0,
    ) -> None:
        self.max_entries = max(1, int(max_entries))
        self.max_bytes = max(1024, int(max_mb * 1024 * 1024))
        self.max_reuse_strength = max(0.0, min(0.5, float(max_reuse_strength)))
        self.min_source_quality = float(min_source_quality)
        self._entries: OrderedDict[str, CachedEntityFeature] = OrderedDict()
        self._total_bytes = 0
        self.stats: dict[str, int] = {
            "hits": 0,
            "misses": 0,
            "evictions": 0,
            "invalidations": 0,
            "rejected_low_quality": 0,
            "fallbacks_to_ref2va": 0,
        }

    @property
    def total_bytes(self) -> int:
        return self._total_bytes

    def put(
        self,
        key: CacheBindingKey,
        layer_tensors: dict[int, dict[str, np.ndarray]],
        *,
        source_shot_index: int,
        quality_score: float | None = None,
        approved: bool = True,
    ) -> bool:
        """Store approved entity features; rejects unapproved/low-quality takes to prevent error inheritance."""
        if not approved:
            self.stats["rejected_low_quality"] += 1
            return False
        if quality_score is not None and quality_score < self.min_source_quality:
            self.stats["rejected_low_quality"] += 1
            return False

        entry = CachedEntityFeature(
            key,
            layer_tensors,
            source_shot_index=source_shot_index,
            quality_score=quality_score,
        )
        if entry.size_bytes > self.max_bytes:
            return False

        if entry.digest in self._entries:
            old = self._entries.pop(entry.digest)
            self._total_bytes -= old.size_bytes

        self._entries[entry.digest] = entry
        self._total_bytes += entry.size_bytes
        self._evict_if_needed()
        return True

    def _evict_if_needed(self) -> None:
        while len(self._entries) > self.max_entries or self._total_bytes > self.max_bytes:
            if not self._entries:
                break
            _, evicted = self._entries.popitem(last=False)
            self._total_bytes -= evicted.size_bytes
            self.stats["evictions"] += 1

    def get(
        self,
        *,
        model_id: str,
        lora_id: str,
        shot_version: str,
        entity_kind: EntityKind,
        entity_id: str,
        asset_fingerprint: str,
        layer_indices: tuple[int, ...],
    ) -> CachedEntityFeature | None:
        key = CacheBindingKey(
            model_id=model_id,
            lora_id=lora_id,
            shot_version=shot_version,
            entity_kind=entity_kind,
            entity_id=entity_id,
            asset_fingerprint=asset_fingerprint,
            layer_indices=layer_indices,
        )
        digest = key.digest()
        entry = self._entries.get(digest)
        if entry is None:
            self.stats["misses"] += 1
            return None
        self._entries.move_to_end(digest)
        entry.last_used_at = time.time()
        self.stats["hits"] += 1
        return entry

    def invalidate(
        self,
        *,
        model_id: str | None = None,
        lora_id: str | None = None,
        entity_id: str | None = None,
        asset_fingerprint: str | None = None,
    ) -> int:
        """Invalidate entries matching any specified provenance filter."""
        to_remove: list[str] = []
        for digest, entry in self._entries.items():
            k = entry.key
            if model_id is not None and k.model_id != model_id:
                continue
            if lora_id is not None and k.lora_id != lora_id:
                continue
            if entity_id is not None and k.entity_id != entity_id:
                continue
            if asset_fingerprint is not None and k.asset_fingerprint != asset_fingerprint:
                continue
            to_remove.append(digest)
        for digest in to_remove:
            removed = self._entries.pop(digest)
            self._total_bytes -= removed.size_bytes
            self.stats["invalidations"] += 1
        return len(to_remove)

    def resolve_or_fallback(
        self,
        *,
        model_id: str,
        lora_id: str,
        shot_version: str,
        entity_kind: EntityKind,
        entity_id: str,
        asset_fingerprint: str,
        layer_indices: tuple[int, ...],
        requested_strength: float = 0.25,
        native_ref_images: list[str] | None = None,
        fallback_first_frame: str | None = None,
    ) -> dict[str, Any]:
        """Resolve selective KV reuse config or cleanly fall back to native Ref2VA / first-frame."""
        entry = self.get(
            model_id=model_id,
            lora_id=lora_id,
            shot_version=shot_version,
            entity_kind=entity_kind,
            entity_id=entity_id,
            asset_fingerprint=asset_fingerprint,
            layer_indices=layer_indices,
        )
        if entry is not None:
            eff_strength = max(0.0, min(self.max_reuse_strength, float(requested_strength)))
            return {
                "mode": "selective_kv_reuse",
                "cache_hit": True,
                "digest": entry.digest,
                "source_shot_index": entry.source_shot_index,
                "layer_indices": list(layer_indices),
                "reuse_strength": eff_strength,
                "fallback_reason": None,
                "native_ref_images": list(native_ref_images or []),
                "fallback_first_frame": fallback_first_frame,
            }

        self.stats["fallbacks_to_ref2va"] += 1
        fb_mode = "ref2va" if native_ref_images else ("fl2va" if fallback_first_frame else "t2va")
        return {
            "mode": fb_mode,
            "cache_hit": False,
            "digest": None,
            "source_shot_index": None,
            "layer_indices": [],
            "reuse_strength": 0.0,
            "fallback_reason": "cache_miss_or_invalidated_fallback_to_native_reference",
            "native_ref_images": list(native_ref_images or []),
            "fallback_first_frame": fallback_first_frame,
        }


def evaluate_cross_shot_consistency(
    scenario: Literal["shot_reverse_shot", "scene_return", "multi_person_occlusion"],
    reference_frames: list[np.ndarray],
    generated_frames: list[np.ndarray],
    *,
    expected_motion_min: float = 2.0,
    ghosting_high_freq_limit: float = 22.0,
) -> dict[str, Any]:
    """Measure cross-shot identity/wardrobe/lighting stability plus ghosting, pose-lock & error inheritance."""
    if not reference_frames or not generated_frames:
        raise ValueError("reference_frames and generated_frames must be non-empty")

    ref_arr = np.stack([f.astype(np.float32) for f in reference_frames], axis=0)
    gen_arr = np.stack([f.astype(np.float32) for f in generated_frames], axis=0)

    # Color & lighting consistency (mean RGB & luma similarity across cuts)
    ref_mean = ref_arr.mean(axis=(0, 1, 2))
    gen_mean = gen_arr.mean(axis=(0, 1, 2))
    color_l1 = float(np.abs(ref_mean - gen_mean).mean())
    lighting_consistency = round(max(0.0, 100.0 - color_l1 * 1.5), 2)

    # Identity / wardrobe histogram cosine similarity (32-bin RGB histogram)
    def _rgb_hist(frames: np.ndarray) -> np.ndarray:
        hists = [np.histogram(frames[..., c], bins=32, range=(0, 256))[0].astype(np.float32) for c in range(3)]
        vec = np.concatenate(hists)
        norm = float(np.linalg.norm(vec)) + 1e-6
        return vec / norm

    hist_sim = float(np.dot(_rgb_hist(ref_arr), _rgb_hist(gen_arr)))
    identity_wardrobe_score = round(max(0.0, min(100.0, hist_sim * 100.0)), 2)

    # Pose-lock detection: if generated sequence is almost frozen while motion is expected
    if len(gen_arr) >= 2:
        temporal_motion = float(np.abs(np.diff(gen_arr, axis=0)).mean())
    else:
        temporal_motion = 0.0
    pose_locked = temporal_motion < expected_motion_min

    # Ghosting / double-exposure proxy: residual edge energy against mean temporal frame
    if len(gen_arr) >= 2:
        mean_frame = gen_arr.mean(axis=0)
        residual_energy = float(np.abs(gen_arr - mean_frame[None, ...]).mean())
    else:
        residual_energy = 0.0
    ghosting_detected = residual_energy > ghosting_high_freq_limit

    # Error inheritance proxy: check if extreme clipping/artifact pixels in ref were copied into gen
    ref_clipped = float(((ref_arr <= 2.0) | (ref_arr >= 253.0)).mean())
    gen_clipped = float(((gen_arr <= 2.0) | (gen_arr >= 253.0)).mean())
    error_inherited = ref_clipped > 0.25 and gen_clipped > 0.25

    risks: list[str] = []
    if pose_locked:
        risks.append(f"pose_lock_detected (temporal_motion={temporal_motion:.2f} < {expected_motion_min})")
    if ghosting_detected:
        risks.append(f"ghosting_detected (residual_energy={residual_energy:.2f} > {ghosting_high_freq_limit})")
    if error_inherited:
        risks.append("error_inheritance_detected (clipped artifact ratio persisted from reference)")

    recommend_fallback = bool(pose_locked or ghosting_detected or error_inherited)
    return {
        "scenario": scenario,
        "identity_wardrobe_score": identity_wardrobe_score,
        "lighting_consistency": lighting_consistency,
        "temporal_motion": round(temporal_motion, 3),
        "residual_energy": round(residual_energy, 3),
        "pose_locked": pose_locked,
        "ghosting_detected": ghosting_detected,
        "error_inherited": error_inherited,
        "risks": risks,
        "recommend_native_ref2va_fallback": recommend_fallback,
    }
