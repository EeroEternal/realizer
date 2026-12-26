"""Phase 8: Versioned Experiment Ledger & Long-Term Experience Store.

Indexes historical repair attempts by (scene_type, failure_cause, model, lora, provider),
explicitly preserves BOTH winning and negative/failed/regressed cases to avoid survivorship
bias, gates retrieved recommendations through current backend capability + budget checks,
and supports policy version rollback & deterministic experiment reproduction.
"""

from __future__ import annotations

import hashlib
import json
import time
import uuid
from pathlib import Path
from typing import TYPE_CHECKING, Any, Literal

from pydantic import Field

from ..film_project import Spec
from ..h3 import BACKEND_CAPABILITIES, H3Error, validate_against_capabilities
from ..world import ShotPlan

if TYPE_CHECKING:
    from ..feedback.director_policy import BudgetGuard

OutcomeKind = Literal["improved", "no_change", "regressed", "failed"]


def sanitize_asset_ids(values: list[str] | None) -> list[str]:
    """Ensure logs store ONLY sanitized asset IDs (never raw paths, URLs, or credentials)."""
    out: list[str] = []
    for v in values or []:
        if not v:
            continue
        if "#" in v and "/" not in v and "\\" not in v and "://" not in v:
            out.append(v)
        else:
            digest = hashlib.sha256(str(v).encode("utf-8", errors="replace")).hexdigest()[:12]
            name = Path(str(v)).name if "://" not in str(v) else "uri"
            out.append(f"{name}#{digest}")
    return out


class ExperimentRecord(Spec):
    """One versioned, credential-free attempt record in the long-term experience store."""

    schema_version: int = 1
    record_id: str = Field(default_factory=lambda: f"exp-{uuid.uuid4().hex[:12]}")
    timestamp: float = Field(default_factory=time.time)
    policy_version: str = Field(min_length=1)
    scene_type: str = Field(min_length=1)
    failure_cause: str = Field(min_length=1)
    provider: str = Field(min_length=1)
    model: str = Field(min_length=1)
    lora: str = "none"
    hardware: str = "unknown"
    engine_version: str = "unknown"
    seed: int | None = None
    asset_ids: list[str] = Field(default_factory=list)
    param_adjustments: dict[str, Any] = Field(default_factory=dict)
    outcome: OutcomeKind
    score_delta: float | None = None
    warp_error_delta: float | None = None
    seam_psnr_delta: float | None = None
    gpu_seconds: float = Field(default=0.0, ge=0.0)
    llm_cost_usd: float = Field(default=0.0, ge=0.0)
    notes: str = ""


class PolicyVersionEntry(Spec):
    version: str = Field(min_length=1)
    created_at: float = Field(default_factory=time.time)
    description: str = ""
    defaults: dict[str, Any] = Field(default_factory=dict)
    active: bool = True


class ExperienceStore:
    """Versioned experience repository with positive + negative retrieval & rollback."""

    def __init__(self, path: Path | None = None) -> None:
        self.path = path
        self.records: list[ExperimentRecord] = []
        self.policy_versions: dict[str, PolicyVersionEntry] = {
            "v1": PolicyVersionEntry(version="v1", description="initial baseline policy", active=True)
        }
        self.active_policy_version: str = "v1"
        self.rollback_history: list[dict[str, Any]] = []
        if self.path is not None and self.path.is_file():
            self.load(self.path)

    def register_policy_version(
        self,
        version: str,
        *,
        description: str = "",
        defaults: dict[str, Any] | None = None,
        activate: bool = True,
    ) -> PolicyVersionEntry:
        entry = PolicyVersionEntry(
            version=version,
            description=description,
            defaults=dict(defaults or {}),
            active=activate,
        )
        if activate:
            for existing in self.policy_versions.values():
                existing.active = False
            self.active_policy_version = version
        self.policy_versions[version] = entry
        if self.path is not None:
            self.save(self.path)
        return entry

    def rollback_policy_version(self, target_version: str, *, reason: str = "") -> PolicyVersionEntry:
        if target_version not in self.policy_versions:
            raise KeyError(f"unknown policy version: {target_version}")
        prev = self.active_policy_version
        for existing in self.policy_versions.values():
            existing.active = False
        self.policy_versions[target_version].active = True
        self.active_policy_version = target_version
        self.rollback_history.append(
            {
                "timestamp": time.time(),
                "from_version": prev,
                "to_version": target_version,
                "reason": reason,
            }
        )
        if self.path is not None:
            self.save(self.path)
        return self.policy_versions[target_version]

    def record(
        self,
        *,
        scene_type: str,
        failure_cause: str,
        provider: str,
        model: str,
        lora: str = "none",
        param_adjustments: dict[str, Any],
        outcome: OutcomeKind,
        policy_version: str | None = None,
        score_delta: float | None = None,
        warp_error_delta: float | None = None,
        seam_psnr_delta: float | None = None,
        gpu_seconds: float = 0.0,
        llm_cost_usd: float = 0.0,
        hardware: str = "unknown",
        engine_version: str = "unknown",
        seed: int | None = None,
        asset_ids: list[str] | None = None,
        notes: str = "",
    ) -> ExperimentRecord:
        rec = ExperimentRecord(
            policy_version=policy_version or self.active_policy_version,
            scene_type=scene_type,
            failure_cause=failure_cause,
            provider=provider,
            model=model,
            lora=lora,
            hardware=hardware,
            engine_version=engine_version,
            seed=seed,
            asset_ids=sanitize_asset_ids(asset_ids),
            param_adjustments=dict(param_adjustments),
            outcome=outcome,
            score_delta=score_delta,
            warp_error_delta=warp_error_delta,
            seam_psnr_delta=seam_psnr_delta,
            gpu_seconds=gpu_seconds,
            llm_cost_usd=llm_cost_usd,
            notes=notes,
        )
        self.records.append(rec)
        if self.path is not None:
            self.save(self.path)
        return rec

    def _is_suggestion_valid_for_backend(
        self,
        adjustments: dict[str, Any],
        *,
        provider: str,
        base_plan: ShotPlan | None = None,
        capabilities: dict[str, Any] | None = None,
    ) -> tuple[bool, str | None]:
        caps = {**(BACKEND_CAPABILITIES.get(provider, {})), **(capabilities or {})}
        probe = (base_plan or ShotPlan(prompt="capability probe", mode="t2v", duration=5)).model_copy(
            update={k: v for k, v in adjustments.items() if k in ShotPlan.model_fields}
        )
        try:
            check = validate_against_capabilities(probe, provider, capability_override=caps)
        except (H3Error, ValueError) as exc:
            return False, str(exc)
        if check["fallback_reasons"]:
            return False, "; ".join(check["fallback_reasons"])
        return True, None

    def retrieve(
        self,
        *,
        scene_type: str,
        failure_cause: str,
        provider: str,
        model: str,
        lora: str = "none",
        budget: BudgetGuard | None = None,
        base_plan: ShotPlan | None = None,
        capabilities: dict[str, Any] | None = None,
        top_k: int = 3,
    ) -> dict[str, Any]:
        """Retrieve capability- & budget-verified positive fixes AND negative anti-patterns."""
        if budget is not None:
            ok, reason = budget.check_next_generation(is_retake=True)
            if not ok:
                return {
                    "active_policy_version": self.active_policy_version,
                    "budget_blocked": True,
                    "budget_reason": reason,
                    "recommended_fixes": [],
                    "negative_warnings": [],
                    "filtered_incompatible": [],
                }

        def _match_score(r: ExperimentRecord) -> float:
            s = 0.0
            if r.scene_type == scene_type:
                s += 3.0
            if r.failure_cause == failure_cause:
                s += 4.0
            if r.model == model:
                s += 2.0
            if r.lora == lora:
                s += 1.5
            if r.provider == provider:
                s += 1.0
            if r.policy_version == self.active_policy_version:
                s += 0.5
            return s

        candidates = [
            r
            for r in self.records
            if r.failure_cause == failure_cause or r.scene_type == scene_type
        ]
        positives: list[tuple[float, ExperimentRecord]] = []
        negatives: list[tuple[float, ExperimentRecord]] = []
        for r in candidates:
            ms = _match_score(r)
            if r.outcome == "improved":
                gain = float(r.score_delta or 0.0)
                positives.append((ms + 0.05 * gain, r))
            else:
                negatives.append((ms, r))

        positives.sort(key=lambda x: x[0], reverse=True)
        negatives.sort(key=lambda x: x[0], reverse=True)

        recommended: list[dict[str, Any]] = []
        filtered_incompatible: list[dict[str, Any]] = []
        for rank_score, rec in positives:
            valid, reason = self._is_suggestion_valid_for_backend(
                rec.param_adjustments,
                provider=provider,
                base_plan=base_plan,
                capabilities=capabilities,
            )
            if not valid:
                filtered_incompatible.append(
                    {
                        "record_id": rec.record_id,
                        "param_adjustments": rec.param_adjustments,
                        "reason": reason,
                    }
                )
                continue
            if budget is not None and rec.gpu_seconds > 0:
                ok_gpu, gpu_reason = budget.check_next_generation(is_retake=True, est_gpu_s=rec.gpu_seconds)
                if not ok_gpu:
                    filtered_incompatible.append(
                        {
                            "record_id": rec.record_id,
                            "param_adjustments": rec.param_adjustments,
                            "reason": gpu_reason,
                        }
                    )
                    continue
            recommended.append(
                {
                    "record_id": rec.record_id,
                    "policy_version": rec.policy_version,
                    "rank_score": round(rank_score, 3),
                    "param_adjustments": rec.param_adjustments,
                    "score_delta": rec.score_delta,
                    "warp_error_delta": rec.warp_error_delta,
                    "gpu_seconds": rec.gpu_seconds,
                    "notes": rec.notes,
                }
            )
            if len(recommended) >= top_k:
                break

        warnings = [
            {
                "record_id": rec.record_id,
                "outcome": rec.outcome,
                "param_adjustments": rec.param_adjustments,
                "score_delta": rec.score_delta,
                "notes": rec.notes,
            }
            for _, rec in negatives[:top_k]
        ]

        return {
            "active_policy_version": self.active_policy_version,
            "budget_blocked": False,
            "recommended_fixes": recommended,
            "negative_warnings": warnings,
            "filtered_incompatible": filtered_incompatible,
        }

    def export_repro_manifest(self, policy_version: str | None = None) -> dict[str, Any]:
        target_v = policy_version or self.active_policy_version
        matching = [r.model_dump(mode="json") for r in self.records if r.policy_version == target_v]
        return {
            "policy_version": target_v,
            "policy_entry": (
                self.policy_versions[target_v].model_dump(mode="json")
                if target_v in self.policy_versions
                else None
            ),
            "record_count": len(matching),
            "outcome_breakdown": {
                k: sum(1 for r in matching if r["outcome"] == k)
                for k in ("improved", "no_change", "regressed", "failed")
            },
            "rollback_history": list(self.rollback_history),
            "records": matching,
        }

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        payload = {
            "active_policy_version": self.active_policy_version,
            "policy_versions": {k: v.model_dump(mode="json") for k, v in self.policy_versions.items()},
            "rollback_history": self.rollback_history,
            "records": [r.model_dump(mode="json") for r in self.records],
        }
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2), encoding="utf-8")
        tmp.replace(path)

    def load(self, path: Path) -> None:
        raw = json.loads(path.read_text(encoding="utf-8"))
        self.active_policy_version = str(raw.get("active_policy_version", "v1"))
        self.policy_versions = {
            k: PolicyVersionEntry.model_validate(v)
            for k, v in (raw.get("policy_versions") or {}).items()
        }
        if not self.policy_versions:
            self.policy_versions["v1"] = PolicyVersionEntry(version="v1", active=True)
        self.rollback_history = list(raw.get("rollback_history") or [])
        self.records = [ExperimentRecord.model_validate(r) for r in (raw.get("records") or [])]


def evaluate_experience_uplift(
    without_exp_runs: list[dict[str, Any]],
    with_exp_runs: list[dict[str, Any]],
) -> dict[str, Any]:
    """Compare holdout unseen shots/seeds with vs without long-term experience memory."""
    def _summarize(runs: list[dict[str, Any]]) -> dict[str, float]:
        n = max(1, len(runs))
        first_pass = sum(1 for r in runs if r.get("first_take_passed")) / n
        any_pass = sum(1 for r in runs if r.get("approved"))
        avg_retakes = sum(float(r.get("retakes_used", 0)) for r in runs) / n
        total_cost = sum(float(r.get("total_cost_usd", 0.0)) for r in runs)
        total_gpu_s = sum(float(r.get("total_gpu_seconds", 0.0)) for r in runs)
        cost_per_approved = total_cost / max(1, any_pass)
        gpu_s_per_approved = total_gpu_s / max(1, any_pass)
        return {
            "count": len(runs),
            "first_take_pass_rate": round(first_pass, 4),
            "final_pass_rate": round(any_pass / n, 4),
            "avg_retakes": round(avg_retakes, 3),
            "cost_per_approved_usd": round(cost_per_approved, 4),
            "gpu_seconds_per_approved": round(gpu_s_per_approved, 3),
        }

    base = _summarize(without_exp_runs)
    exp = _summarize(with_exp_runs)
    return {
        "without_experience": base,
        "with_experience": exp,
        "deltas": {
            "first_take_pass_rate_delta": round(exp["first_take_pass_rate"] - base["first_take_pass_rate"], 4),
            "avg_retakes_delta": round(exp["avg_retakes"] - base["avg_retakes"], 3),
            "cost_per_approved_usd_delta": round(exp["cost_per_approved_usd"] - base["cost_per_approved_usd"], 4),
            "gpu_seconds_per_approved_delta": round(exp["gpu_seconds_per_approved"] - base["gpu_seconds_per_approved"], 3),
        },
    }
