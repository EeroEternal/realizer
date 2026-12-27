"""Phase 3: Switchable Diffusion Director Policies (Default / Fixed-Rule / LLM Autonomous)
with capability validation, budget enforcement, duplicate/stall detection, fallback & dry-run.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
from collections.abc import Awaitable, Callable
from typing import Any, Literal

from pydantic import Field

from ..config import Settings
from ..context_ir.shot_control import ShotControlPlan
from ..director import complete_chat_with_usage, loads_json_object
from ..film_project import Spec
from ..h3 import BACKEND_CAPABILITIES, H3Error, validate_against_capabilities
from ..world import ShotPlan
from .failure_analyzer import FailureDiagnosis
from .repair_planner import apply_repair_to_plan, build_repair_plan, summarize_before_after

StrategyMode = Literal["default", "rule", "llm"]
RetakeAttribution = Literal["initial", "seed_only", "strategy_only", "strategy_and_seed"]
FailureAction = Literal["fallback_rule", "stop"]

LLMCallable = Callable[[list[dict[str, Any]]], Awaitable[str]]


class BudgetGuard(Spec):
    """Hard runtime budget limits across retakes, requests, GPU seconds, and LLM cost."""

    max_retakes: int = Field(default=2, ge=0, le=50)
    max_total_requests: int = Field(default=6, ge=1, le=200)
    max_gpu_seconds: float = Field(default=600.0, gt=0.0)
    max_llm_cost_usd: float = Field(default=1.0, ge=0.0)
    retakes_used: int = Field(default=0, ge=0)
    requests_used: int = Field(default=0, ge=0)
    gpu_seconds_used: float = Field(default=0.0, ge=0.0)
    llm_cost_usd_used: float = Field(default=0.0, ge=0.0)
    llm_prompt_tokens_used: int = Field(default=0, ge=0)
    llm_completion_tokens_used: int = Field(default=0, ge=0)
    llm_reasoning_tokens_used: int = Field(default=0, ge=0)
    llm_total_tokens_used: int = Field(default=0, ge=0)

    def check_next_generation(self, *, is_retake: bool, est_gpu_s: float = 0.0) -> tuple[bool, str | None]:
        if self.requests_used >= self.max_total_requests:
            return False, f"max_total_requests reached ({self.requests_used}/{self.max_total_requests})"
        if is_retake and self.retakes_used >= self.max_retakes:
            return False, f"max_retakes reached ({self.retakes_used}/{self.max_retakes})"
        if self.gpu_seconds_used + est_gpu_s > self.max_gpu_seconds:
            return False, f"max_gpu_seconds exceeded ({self.gpu_seconds_used:.1f}/{self.max_gpu_seconds:.1f}s)"
        return True, None

    def check_llm_budget(self, est_cost_usd: float = 0.0) -> tuple[bool, str | None]:
        if self.max_llm_cost_usd > 0.0 and self.llm_cost_usd_used + est_cost_usd > self.max_llm_cost_usd:
            return False, f"max_llm_cost_usd exceeded (${self.llm_cost_usd_used:.4f}/${self.max_llm_cost_usd:.4f})"
        return True, None

    def record_generation(self, *, is_retake: bool, gpu_seconds: float) -> None:
        self.requests_used += 1
        if is_retake:
            self.retakes_used += 1
        self.gpu_seconds_used = round(self.gpu_seconds_used + max(0.0, float(gpu_seconds)), 3)

    def record_llm_cost(self, cost_usd: float) -> None:
        self.llm_cost_usd_used = round(self.llm_cost_usd_used + max(0.0, float(cost_usd)), 6)

    def record_llm_usage(self, usage: dict[str, int] | None, cost_usd: float) -> None:
        self.record_llm_cost(cost_usd)
        if usage:
            self.llm_prompt_tokens_used += max(0, int(usage.get("prompt_tokens", 0)))
            self.llm_completion_tokens_used += max(0, int(usage.get("completion_tokens", 0)))
            self.llm_reasoning_tokens_used += max(0, int(usage.get("reasoning_tokens", 0)))
            self.llm_total_tokens_used += max(0, int(usage.get("total_tokens", 0)))

    def remaining(self) -> dict[str, float | int]:
        return {
            "retakes_remaining": max(0, self.max_retakes - self.retakes_used),
            "requests_remaining": max(0, self.max_total_requests - self.requests_used),
            "gpu_seconds_remaining": round(max(0.0, self.max_gpu_seconds - self.gpu_seconds_used), 3),
            "llm_cost_usd_remaining": round(max(0.0, self.max_llm_cost_usd - self.llm_cost_usd_used), 6),
        }


class StrategyDiff(Spec):
    """Explicit diff between previous and revised ShotPlan + causal attribution."""

    changed_params: dict[str, dict[str, Any]] = Field(default_factory=dict)
    seed_changed: bool = False
    strategy_changed: bool = False
    retake_attribution: RetakeAttribution = "initial"
    expected_improvement: str = ""
    stop_conditions: list[str] = Field(default_factory=list)
    preserve_constraints: list[str] = Field(default_factory=list)


class StrategyProposal(Spec):
    """Validated output of any strategy policy (Default / Fixed-Rule / LLM)."""

    source: Literal["default", "rule", "llm", "llm_fallback_rule"]
    policy_version: str = "v1"
    plan: ShotPlan
    seed: int | None = None
    diff: StrategyDiff | None = None
    rationale: str = ""
    signature: str = ""
    warnings: list[str] = Field(default_factory=list)
    fallback_reasons: list[str] = Field(default_factory=list)
    fallback_triggered: bool = False
    stop_recommended: bool = False
    stop_reason: str | None = None
    llm_cost_usd: float = 0.0
    llm_usage: dict[str, int] = Field(default_factory=dict)
    dry_run: bool = False


def estimate_llm_cost_usd(
    model: str,
    usage: dict[str, int] | None,
    *,
    fallback_cost_usd: float = 0.004,
) -> float:
    """Compute transparent USD cost from OpenAI-compatible token usage (including thinking tokens)."""
    if not usage or int(usage.get("total_tokens", 0)) <= 0:
        return round(max(0.0, float(fallback_cost_usd)), 6)
    prompt_t = max(0, int(usage.get("prompt_tokens", 0)))
    comp_t = max(0, int(usage.get("completion_tokens", 0)))
    total_t = max(prompt_t + comp_t, int(usage.get("total_tokens", 0)))
    # Gemini thinking models bill output + thinking tokens at output rate
    billable_out = max(comp_t, total_t - prompt_t)
    m = (model or "").lower()
    if "flash" in m:
        in_per_m, out_per_m = 0.15, 0.60
    elif "gemini" in m:
        in_per_m, out_per_m = 1.25, 10.00
    else:
        in_per_m, out_per_m = 1.00, 4.00
    cost = (prompt_t * in_per_m + billable_out * out_per_m) / 1_000_000.0
    return round(cost, 6)


_TRACKED_DIFF_FIELDS = (
    "mode",
    "prompt",
    "first_frame",
    "last_frame",
    "reference_images",
    "num_inference_steps",
    "guidance_scale",
    "flow_shift",
    "text_embed_scale",
    "prompt_blend_mode",
    "prompt_base_weight",
    "prompt_blend_curve",
    "negative_prompt",
    "prompt_schedule",
    "layer_controls",
    "attention_biases",
    "enable_video_timeline",
    "enable_spatial_regions",
)

_DIFFUSION_ONLY_FIELDS = {
    "num_inference_steps",
    "guidance_scale",
    "flow_shift",
    "text_embed_scale",
    "prompt_blend_mode",
    "prompt_base_weight",
    "prompt_blend_curve",
    "negative_prompt",
    "prompt_schedule",
    "layer_controls",
    "attention_biases",
    "enable_video_timeline",
    "enable_spatial_regions",
}


def strategy_signature(plan: ShotPlan) -> str:
    """Canonical SHA-256 prefix over the effective generation strategy (excluding seed)."""
    canonical = {k: getattr(plan, k, None) for k in _TRACKED_DIFF_FIELDS}
    blob = json.dumps(canonical, sort_keys=True, ensure_ascii=False, default=str)
    return hashlib.sha256(blob.encode("utf-8")).hexdigest()[:16]


def compute_strategy_diff(
    before: ShotPlan | None,
    after: ShotPlan,
    *,
    before_seed: int | None = None,
    after_seed: int | None = None,
    expected_improvement: str = "",
    stop_conditions: list[str] | None = None,
    preserve_constraints: list[str] | None = None,
) -> StrategyDiff:
    if before is None:
        return StrategyDiff(
            changed_params={},
            seed_changed=False,
            strategy_changed=False,
            retake_attribution="initial",
            expected_improvement=expected_improvement or "initial generation",
            stop_conditions=list(stop_conditions or []),
            preserve_constraints=list(preserve_constraints or []),
        )
    changed: dict[str, dict[str, Any]] = {}
    for k in _TRACKED_DIFF_FIELDS:
        bv = getattr(before, k, None)
        av = getattr(after, k, None)
        if bv != av:
            changed[k] = {"before": bv, "after": av}
    seed_changed = before_seed is not None and after_seed is not None and before_seed != after_seed
    strat_changed = bool(changed)
    if strat_changed and seed_changed:
        attr: RetakeAttribution = "strategy_and_seed"
    elif strat_changed:
        attr = "strategy_only"
    elif seed_changed:
        attr = "seed_only"
    else:
        attr = "strategy_only"
    return StrategyDiff(
        changed_params=changed,
        seed_changed=seed_changed,
        strategy_changed=strat_changed,
        retake_attribution=attr,
        expected_improvement=expected_improvement,
        stop_conditions=list(stop_conditions or []),
        preserve_constraints=list(preserve_constraints or []),
    )


def _strip_unsupported_optional_controls(
    plan: ShotPlan,
    provider: str,
    caps: dict[str, Any],
) -> tuple[ShotPlan, list[str]]:
    """Downgrade unsupported optional controls explicitly rather than letting them leak."""
    updates: dict[str, Any] = {}
    notes: list[str] = []
    if plan.guidance_scale is not None and not caps.get("supports_guidance_scale"):
        updates["guidance_scale"] = None
        notes.append(f"downgraded guidance_scale (unsupported on {provider})")
    if plan.negative_prompt and not caps.get("supports_negative_prompt"):
        updates["negative_prompt"] = None
        notes.append(f"downgraded negative_prompt (unsupported on {provider})")
    if plan.prompt_schedule and not caps.get("supports_prompt_schedule"):
        updates["prompt_schedule"] = []
        notes.append(f"downgraded prompt_schedule (unsupported on {provider})")
    if plan.text_embed_scale is not None and abs(plan.text_embed_scale - 1.0) > 1e-4 and not caps.get("supports_text_embed_scale"):
        updates["text_embed_scale"] = None
        notes.append(f"downgraded text_embed_scale (unsupported on {provider})")
    if plan.layer_controls and not caps.get("supports_layer_control"):
        updates["layer_controls"] = []
        notes.append(f"downgraded layer_controls (unsupported on {provider})")
    if plan.attention_biases and not caps.get("supports_attention_bias"):
        updates["attention_biases"] = []
        notes.append(f"downgraded attention_biases (unsupported on {provider})")
    if plan.enable_video_timeline and not caps.get("supports_video_timeline"):
        updates["enable_video_timeline"] = False
        notes.append(f"downgraded video_timeline (unsupported on {provider})")
    if plan.enable_spatial_regions and not caps.get("supports_spatial_regions"):
        updates["enable_spatial_regions"] = False
        notes.append(f"downgraded spatial_regions (unsupported on {provider})")
    if updates:
        return plan.model_copy(update=updates), notes
    return plan, notes


class DefaultStrategyPolicy:
    """Group A baseline: raw default H3 parameters with identical assets & base prompt."""

    name = "default"
    policy_version = "group_a_default_v1"

    async def plan_initial(
        self,
        *,
        base_plan: ShotPlan,
        shot_ir: ShotControlPlan | None,
        provider: str,
        seed: int,
        budget: BudgetGuard,
        capabilities: dict[str, Any] | None = None,
        experience_hints: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> StrategyProposal:
        clean = base_plan.model_copy(
            update={
                "flow_shift": None,
                "text_embed_scale": None,
                "prompt_schedule": [],
                "prompt_blend_mode": None,
                "prompt_base_weight": None,
                "prompt_blend_curve": None,
                "layer_controls": [],
                "attention_biases": [],
                "enable_video_timeline": False,
                "enable_spatial_regions": False,
                "strategy_source": "default",
                "policy_version": self.policy_version,
            }
        )
        check = validate_against_capabilities(clean, provider, capability_override=capabilities)
        return StrategyProposal(
            source="default",
            policy_version=self.policy_version,
            plan=clean,
            seed=seed,
            diff=compute_strategy_diff(None, clean, after_seed=seed),
            rationale="Group A default H3 parameters",
            signature=strategy_signature(clean),
            fallback_reasons=list(check["fallback_reasons"]),
            dry_run=dry_run,
        )

    async def plan_retake(
        self,
        *,
        base_plan: ShotPlan,
        last_plan: ShotPlan,
        last_seed: int,
        next_seed: int,
        diagnosis: FailureDiagnosis,
        history: list[dict[str, Any]],
        provider: str,
        budget: BudgetGuard,
        shot_ir: ShotControlPlan | None = None,
        capabilities: dict[str, Any] | None = None,
        experience_hints: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> StrategyProposal:
        ok, reason = budget.check_next_generation(is_retake=True)
        if not ok:
            return StrategyProposal(
                source="default",
                policy_version=self.policy_version,
                plan=last_plan,
                seed=next_seed,
                rationale="budget exhausted",
                signature=strategy_signature(last_plan),
                stop_recommended=True,
                stop_reason=reason,
                dry_run=dry_run,
            )
        # Group A only varies seed on retake (keeps default H3 parameters fixed).
        diff = compute_strategy_diff(
            last_plan,
            last_plan,
            before_seed=last_seed,
            after_seed=next_seed,
            expected_improvement="new random seed under default parameters",
            stop_conditions=["budget_exhausted"],
            preserve_constraints=diagnosis.preserve_constraints,
        )
        return StrategyProposal(
            source="default",
            policy_version=self.policy_version,
            plan=last_plan,
            seed=next_seed,
            diff=diff,
            rationale="Group A seed-only retry with default H3 parameters",
            signature=strategy_signature(last_plan),
            dry_run=dry_run,
        )


class FixedRuleStrategyPolicy:
    """Group B baseline: PR #17 deterministic rule-based schedules & Repair Planner."""

    name = "rule"
    policy_version = "group_b_rule_v1"

    async def plan_initial(
        self,
        *,
        base_plan: ShotPlan,
        shot_ir: ShotControlPlan | None,
        provider: str,
        seed: int,
        budget: BudgetGuard,
        capabilities: dict[str, Any] | None = None,
        experience_hints: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> StrategyProposal:
        caps = {**(BACKEND_CAPABILITIES.get(provider, {})), **(capabilities or {})}
        updates: dict[str, Any] = {
            "strategy_source": "rule",
            "policy_version": self.policy_version,
        }
        if caps.get("supports_prompt_schedule") and provider != "mock":
            if base_plan.prompt_schedule:
                updates.setdefault("prompt_blend_mode", base_plan.prompt_blend_mode or "blend")
                updates.setdefault("prompt_base_weight", base_plan.prompt_base_weight if base_plan.prompt_base_weight is not None else 0.5)
                updates.setdefault("prompt_blend_curve", base_plan.prompt_blend_curve or "constant")
            if base_plan.flow_shift is None:
                updates["flow_shift"] = 5.5
            if base_plan.text_embed_scale is None:
                updates["text_embed_scale"] = 1.0
        plan = base_plan.model_copy(update=updates)
        plan, down_notes = _strip_unsupported_optional_controls(plan, provider, caps)
        check = validate_against_capabilities(plan, provider, capability_override=capabilities)
        return StrategyProposal(
            source="rule",
            policy_version=self.policy_version,
            plan=plan,
            seed=seed,
            diff=compute_strategy_diff(None, plan, after_seed=seed),
            rationale="Group B fixed-rule preset (blend=0.5, flow_shift=5.5)",
            signature=strategy_signature(plan),
            fallback_reasons=[*check["fallback_reasons"], *down_notes],
            dry_run=dry_run,
        )

    async def plan_retake(
        self,
        *,
        base_plan: ShotPlan,
        last_plan: ShotPlan,
        last_seed: int,
        next_seed: int,
        diagnosis: FailureDiagnosis,
        history: list[dict[str, Any]],
        provider: str,
        budget: BudgetGuard,
        shot_ir: ShotControlPlan | None = None,
        capabilities: dict[str, Any] | None = None,
        experience_hints: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> StrategyProposal:
        ok, reason = budget.check_next_generation(is_retake=True)
        if not ok:
            return StrategyProposal(
                source="rule",
                policy_version=self.policy_version,
                plan=last_plan,
                seed=next_seed,
                rationale="budget exhausted",
                signature=strategy_signature(last_plan),
                stop_recommended=True,
                stop_reason=reason,
                dry_run=dry_run,
            )
        repair = build_repair_plan(
            diagnosis,
            last_plan,
            provider=provider,
            max_retakes=budget.max_retakes,
            retakes_used=budget.retakes_used,
        )
        repaired = apply_repair_to_plan(base_plan, repair).model_copy(
            update={"strategy_source": "rule", "policy_version": self.policy_version}
        )
        caps = {**(BACKEND_CAPABILITIES.get(provider, {})), **(capabilities or {})}
        repaired, down_notes = _strip_unsupported_optional_controls(repaired, provider, caps)
        check = validate_against_capabilities(repaired, provider, capability_override=capabilities)
        diff = compute_strategy_diff(
            last_plan,
            repaired,
            before_seed=last_seed,
            after_seed=next_seed,
            expected_improvement=repair.rationale or "rule-based repair",
            stop_conditions=["budget_exhausted", "take_eligible"],
            preserve_constraints=diagnosis.preserve_constraints,
        )
        return StrategyProposal(
            source="rule",
            policy_version=self.policy_version,
            plan=repaired,
            seed=next_seed,
            diff=diff,
            rationale=repair.rationale,
            signature=strategy_signature(repaired),
            fallback_reasons=[*check["fallback_reasons"], *down_notes],
            dry_run=dry_run,
        )


LLM_STRATEGY_SYSTEM_PROMPT = """\
You are an autonomous Diffusion Director for MiniMax-H3 video generation.
Given the shot goal, backend capabilities and allowed parameter ranges, prior attempt diagnoses/metrics,
optional historical experience (including failed/negative cases to AVOID), and remaining budget,
choose a concrete, backend-valid diffusion parameter plan.

Return ONLY a valid JSON object (no markdown fences or commentary):
{
  "diffusion": {
    "num_inference_steps": int|null,
    "guidance_scale": float|null,
    "flow_shift": float|null,
    "text_embed_scale": float|null,
    "prompt_blend_mode": "blend"|"replace"|null,
    "prompt_blend_curve": "constant"|"linear"|"cosine"|null,
    "prompt_base_weight": float|null,
    "negative_prompt": string|null,
    "prompt_schedule": [{"start": 0.0, "end": 0.45, "weight": 1.0, "prompt": "..."}]
  },
  "prompt_override": string|null,
  "mode_override": "t2v"|"i2v"|"r2v"|null,
  "keep_seed": bool,
  "expected_improvement": "short specific measurable improvement target",
  "stop_conditions": ["list of explicit stop conditions"],
  "preserve_constraints": ["list of visual/story elements that must not change"],
  "rationale": "concise technical reasoning"
}
Strictly respect every numeric range and capability flag in the backend capability schema.
Never repeat a previously tried strategy signature when revising a failed take.
"""

_TURBO_GUIDANCE = """\
Anti-flicker discipline for 4-step Turbo distilled checkpoints (e.g. FastH3 4-step LoRA):
- Keep num_inference_steps at 4 (or null) — do NOT over-step a 4-step distilled LoRA to 8+ steps, which causes warping and luma spikes.
- Keep flow_shift within [4.5, 6.5] and text_embed_scale within [0.92, 1.08].
- Never use hard 'replace' blend mode; always use prompt_blend_mode='blend', prompt_blend_curve='cosine', prompt_base_weight >= 0.65, and at most 2 schedule segments.
- If a prior attempt had high max_luma_spike (> 6.0) or sweeping high-contrast lighting, set prompt_schedule=[] to prioritize temporal luminance stability.
"""


class LLMDirectorStrategyPolicy:
    """Group C: LLM autonomous planner & retake reviser with strict validation and guardrails."""

    name = "llm"

    def __init__(
        self,
        settings: Settings,
        *,
        policy_version: str = "group_c_llm_v2_antiflicker",
        on_failure: FailureAction = "fallback_rule",
        allow_prompt_rewrite: bool = False,
        allow_reference_change: bool = False,
        max_no_improve_streak: int = 2,
        llm_timeout_s: float | None = None,
        est_call_cost_usd: float = 0.004,
        llm_fn: LLMCallable | None = None,
        flicker_safe_turbo: bool = True,
    ) -> None:
        self.settings = settings
        self.policy_version = policy_version
        self.on_failure = on_failure
        self.allow_prompt_rewrite = allow_prompt_rewrite
        self.allow_reference_change = allow_reference_change
        self.max_no_improve_streak = max(1, int(max_no_improve_streak))
        self.llm_timeout_s = llm_timeout_s or settings.llm_timeout
        self.est_call_cost_usd = max(0.0, float(est_call_cost_usd))
        self._llm_fn = llm_fn
        self.flicker_safe_turbo = bool(flicker_safe_turbo)
        self._fallback = FixedRuleStrategyPolicy()

    def _turbo_enabled(self, provider: str) -> bool:
        return self.flicker_safe_turbo and provider == "omni" and self.settings.omni_steps == 4

    def _system_prompt(self, provider: str) -> str:
        return LLM_STRATEGY_SYSTEM_PROMPT + (_TURBO_GUIDANCE if self._turbo_enabled(provider) else "")

    async def _invoke_llm_with_usage(self, messages: list[dict[str, Any]]) -> tuple[str, dict[str, int]]:
        if self._llm_fn is not None:
            raw = await asyncio.wait_for(self._llm_fn(messages), timeout=self.llm_timeout_s)
            return raw, {}
        return await asyncio.wait_for(
            complete_chat_with_usage(self.settings, messages, max_tokens=4096),
            timeout=self.llm_timeout_s,
        )

    def _parse_json_response(self, raw: str | None) -> dict[str, Any]:
        if not isinstance(raw, str) or not raw.strip():
            raise ValueError("LLM response was empty")
        text = raw.strip()
        if "</think>" in text:
            text = text.rsplit("</think>", 1)[-1].strip()
        if text.startswith("```"):
            parts = text.split("```")
            if len(parts) >= 2:
                text = parts[1]
                if text.startswith("json"):
                    text = text[4:]
                text = text.strip()
        if "{" not in text or "}" not in text:
            raise ValueError("LLM response did not contain a JSON object")
        return loads_json_object(text[text.index("{") : text.rindex("}") + 1])

    def _apply_llm_output(
        self,
        base_plan: ShotPlan,
        parsed: dict[str, Any],
        *,
        provider: str,
        capabilities: dict[str, Any] | None,
    ) -> tuple[ShotPlan, list[str]]:
        caps = {**(BACKEND_CAPABILITIES.get(provider, {})), **(capabilities or {})}
        diff_block = parsed.get("diffusion")
        if diff_block is None:
            diff_block = {}
        if not isinstance(diff_block, dict):
            raise ValueError("LLM 'diffusion' field must be an object")

        updates: dict[str, Any] = {
            "strategy_source": "llm",
            "policy_version": self.policy_version,
        }
        warnings: list[str] = []

        for key in _DIFFUSION_ONLY_FIELDS:
            if key in diff_block and diff_block[key] is not None:
                updates[key] = diff_block[key]

        prompt_override = parsed.get("prompt_override")
        if prompt_override:
            if self.allow_prompt_rewrite:
                updates["prompt"] = str(prompt_override).strip()
            else:
                warnings.append("ignored prompt_override because allow_prompt_rewrite=False (diffusion-only mode)")

        mode_override = parsed.get("mode_override")
        if mode_override:
            if self.allow_reference_change:
                updates["mode"] = str(mode_override)
            else:
                warnings.append("ignored mode_override because allow_reference_change=False")

        candidate = base_plan.model_copy(update=updates)
        # Validate strictly against capability ranges & constraints (raises H3Error on out-of-range/invalid combo)
        validate_against_capabilities(candidate, provider, capability_override=caps)
        candidate, down_notes = _strip_unsupported_optional_controls(candidate, provider, caps)
        warnings.extend(down_notes)

        if self._turbo_enabled(provider):
            candidate = self._stabilize_turbo(candidate, caps, warnings)
        return candidate, warnings

    @staticmethod
    def _stabilize_turbo(plan: ShotPlan, caps: dict[str, Any], warnings: list[str]) -> ShotPlan:
        """Keep four-step distilled inference within the tested control ranges."""
        updates: dict[str, Any] = {}

        def set_control(name: str, value: Any) -> None:
            old = getattr(plan, name)
            if old != value:
                updates[name] = value
                warnings.append(f"anti-flicker: {name} {old} -> {value}")

        if plan.num_inference_steps is not None:
            set_control("num_inference_steps", 4)
        if plan.flow_shift is not None:
            set_control("flow_shift", max(4.5, min(6.5, float(plan.flow_shift))))
        if plan.text_embed_scale is not None:
            set_control("text_embed_scale", max(0.92, min(1.08, float(plan.text_embed_scale))))
        if plan.prompt_schedule:
            set_control("prompt_blend_mode", "blend")
            if "cosine" in (caps.get("supports_blend_curves") or ()):
                set_control("prompt_blend_curve", "cosine")
            set_control("prompt_base_weight", max(0.65, plan.prompt_base_weight or 0.0))
            if len(plan.prompt_schedule) > 2:
                # Preserve both endpoint prompts without leaving the middle steps uncovered.
                first, last = plan.prompt_schedule[0], plan.prompt_schedule[-1]
                split = (float(first["end"]) + float(last["start"])) / 2
                updates["prompt_schedule"] = [dict(first, end=split), dict(last, start=split)]
                warnings.append("anti-flicker: reduced prompt schedule to two segments")
        return plan.model_copy(update=updates) if updates else plan

    def _no_improve_streak(self, history: list[dict[str, Any]]) -> int:
        if len(history) < 2:
            return 0
        streak = 0
        scores = [h.get("score") for h in history if h.get("score") is not None]
        for idx in range(len(scores) - 1, 0, -1):
            if float(scores[idx]) <= float(scores[idx - 1]) + 1e-6:
                streak += 1
            else:
                break
        return streak

    async def _handle_failure(
        self,
        *,
        reason: str,
        is_retake: bool,
        base_plan: ShotPlan,
        last_plan: ShotPlan | None,
        last_seed: int | None,
        next_seed: int,
        diagnosis: FailureDiagnosis | None,
        history: list[dict[str, Any]],
        provider: str,
        budget: BudgetGuard,
        shot_ir: ShotControlPlan | None,
        capabilities: dict[str, Any] | None,
        dry_run: bool,
    ) -> StrategyProposal:
        if self.on_failure == "stop":
            ref_plan = last_plan or base_plan
            return StrategyProposal(
                source="llm",
                policy_version=self.policy_version,
                plan=ref_plan,
                seed=next_seed,
                rationale=f"stopped on LLM policy failure: {reason}",
                signature=strategy_signature(ref_plan),
                warnings=[reason],
                fallback_triggered=False,
                stop_recommended=True,
                stop_reason=reason,
                dry_run=dry_run,
            )
        if is_retake and last_plan is not None and diagnosis is not None:
            fb = await self._fallback.plan_retake(
                base_plan=base_plan,
                last_plan=last_plan,
                last_seed=last_seed if last_seed is not None else next_seed,
                next_seed=next_seed,
                diagnosis=diagnosis,
                history=history,
                provider=provider,
                budget=budget,
                shot_ir=shot_ir,
                capabilities=capabilities,
                dry_run=dry_run,
            )
        else:
            fb = await self._fallback.plan_initial(
                base_plan=base_plan,
                shot_ir=shot_ir,
                provider=provider,
                seed=next_seed,
                budget=budget,
                capabilities=capabilities,
                dry_run=dry_run,
            )
        return fb.model_copy(
            update={
                "source": "llm_fallback_rule",
                "policy_version": self.policy_version,
                "fallback_triggered": True,
                "warnings": [*fb.warnings, f"fallback_to_rule: {reason}"],
            }
        )

    async def plan_initial(
        self,
        *,
        base_plan: ShotPlan,
        shot_ir: ShotControlPlan | None,
        provider: str,
        seed: int,
        budget: BudgetGuard,
        capabilities: dict[str, Any] | None = None,
        experience_hints: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> StrategyProposal:
        ok_llm, llm_reason = budget.check_llm_budget(self.est_call_cost_usd)
        if not ok_llm:
            return await self._handle_failure(
                reason=llm_reason or "llm budget exhausted",
                is_retake=False,
                base_plan=base_plan,
                last_plan=None,
                last_seed=None,
                next_seed=seed,
                diagnosis=None,
                history=[],
                provider=provider,
                budget=budget,
                shot_ir=shot_ir,
                capabilities=capabilities,
                dry_run=dry_run,
            )

        caps = {**(BACKEND_CAPABILITIES.get(provider, {})), **(capabilities or {})}
        payload = {
            "stage": "initial_plan",
            "provider": provider,
            "capabilities": caps,
            "allow_prompt_rewrite": self.allow_prompt_rewrite,
            "allow_reference_change": self.allow_reference_change,
            "shot_goal": shot_ir.model_dump(mode="json") if shot_ir else {"prompt": base_plan.prompt},
            "base_plan": base_plan.model_dump(mode="json"),
            "budget_remaining": budget.remaining(),
            "experience_hints": experience_hints or {},
        }
        messages = [
            {"role": "system", "content": self._system_prompt(provider)},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        llm_usage: dict[str, int] = {}
        call_cost = 0.0
        try:
            raw, llm_usage = await self._invoke_llm_with_usage(messages)
            call_cost = estimate_llm_cost_usd(
                self.settings.llm_model, llm_usage, fallback_cost_usd=self.est_call_cost_usd
            )
            budget.record_llm_usage(llm_usage, call_cost)
            parsed = self._parse_json_response(raw)
            candidate, warnings = self._apply_llm_output(
                base_plan, parsed, provider=provider, capabilities=caps
            )
            check = validate_against_capabilities(candidate, provider, capability_override=caps)
            diff = compute_strategy_diff(
                None,
                candidate,
                after_seed=seed,
                expected_improvement=str(parsed.get("expected_improvement") or "initial autonomous plan"),
                stop_conditions=[str(x) for x in (parsed.get("stop_conditions") or [])],
                preserve_constraints=[str(x) for x in (parsed.get("preserve_constraints") or (shot_ir.constraints if shot_ir else []))],
            )
            return StrategyProposal(
                source="llm",
                policy_version=self.policy_version,
                plan=candidate,
                seed=seed,
                diff=diff,
                rationale=str(parsed.get("rationale") or "LLM autonomous initial strategy"),
                signature=strategy_signature(candidate),
                warnings=warnings,
                fallback_reasons=list(check["fallback_reasons"]),
                llm_cost_usd=call_cost,
                llm_usage=llm_usage,
                dry_run=dry_run,
            )
        except (asyncio.TimeoutError, TimeoutError, ValueError, KeyError, TypeError, H3Error, RuntimeError) as exc:
            fb = await self._handle_failure(
                reason=f"{type(exc).__name__}: {exc}",
                is_retake=False,
                base_plan=base_plan,
                last_plan=None,
                last_seed=None,
                next_seed=seed,
                diagnosis=None,
                history=[],
                provider=provider,
                budget=budget,
                shot_ir=shot_ir,
                capabilities=capabilities,
                dry_run=dry_run,
            )
            return fb.model_copy(update={"llm_cost_usd": call_cost, "llm_usage": llm_usage})

    async def plan_retake(
        self,
        *,
        base_plan: ShotPlan,
        last_plan: ShotPlan,
        last_seed: int,
        next_seed: int,
        diagnosis: FailureDiagnosis,
        history: list[dict[str, Any]],
        provider: str,
        budget: BudgetGuard,
        shot_ir: ShotControlPlan | None = None,
        capabilities: dict[str, Any] | None = None,
        experience_hints: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> StrategyProposal:
        ok_gen, gen_reason = budget.check_next_generation(is_retake=True)
        if not ok_gen:
            return StrategyProposal(
                source="llm",
                policy_version=self.policy_version,
                plan=last_plan,
                seed=next_seed,
                rationale="budget exhausted",
                signature=strategy_signature(last_plan),
                stop_recommended=True,
                stop_reason=gen_reason,
                dry_run=dry_run,
            )

        streak = self._no_improve_streak(history)
        if streak >= self.max_no_improve_streak:
            return StrategyProposal(
                source="llm",
                policy_version=self.policy_version,
                plan=last_plan,
                seed=next_seed,
                rationale=f"stopped after {streak} consecutive non-improving attempts",
                signature=strategy_signature(last_plan),
                stop_recommended=True,
                stop_reason=f"no_improvement_streak({streak})",
                dry_run=dry_run,
            )

        ok_llm, llm_reason = budget.check_llm_budget(self.est_call_cost_usd)
        if not ok_llm:
            return await self._handle_failure(
                reason=llm_reason or "llm budget exhausted",
                is_retake=True,
                base_plan=base_plan,
                last_plan=last_plan,
                last_seed=last_seed,
                next_seed=next_seed,
                diagnosis=diagnosis,
                history=history,
                provider=provider,
                budget=budget,
                shot_ir=shot_ir,
                capabilities=capabilities,
                dry_run=dry_run,
            )

        tried_signatures = {h.get("signature") for h in history if h.get("signature")}
        tried_signatures.add(strategy_signature(last_plan))

        caps = {**(BACKEND_CAPABILITIES.get(provider, {})), **(capabilities or {})}
        payload = {
            "stage": "retake_revision",
            "provider": provider,
            "capabilities": caps,
            "allow_prompt_rewrite": self.allow_prompt_rewrite,
            "allow_reference_change": self.allow_reference_change,
            "shot_goal": shot_ir.model_dump(mode="json") if shot_ir else {"prompt": base_plan.prompt},
            "last_plan": last_plan.model_dump(mode="json"),
            "diagnosis": diagnosis.model_dump(mode="json"),
            "tried_signatures": sorted(tried_signatures),
            "history_summary": [
                {
                    "attempt": h.get("attempt"),
                    "score": h.get("score"),
                    "eligible": h.get("eligible"),
                    "signature": h.get("signature"),
                    "primary_cause": (h.get("diagnosis") or {}).get("primary_cause"),
                }
                for h in history
            ],
            "budget_remaining": budget.remaining(),
            "experience_hints": experience_hints or {},
        }
        messages = [
            {"role": "system", "content": self._system_prompt(provider)},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        llm_usage: dict[str, int] = {}
        call_cost = 0.0
        try:
            raw, llm_usage = await self._invoke_llm_with_usage(messages)
            call_cost = estimate_llm_cost_usd(
                self.settings.llm_model, llm_usage, fallback_cost_usd=self.est_call_cost_usd
            )
            budget.record_llm_usage(llm_usage, call_cost)
            parsed = self._parse_json_response(raw)
            candidate, warnings = self._apply_llm_output(
                base_plan, parsed, provider=provider, capabilities=caps
            )
            prev_spike = (diagnosis.metrics or {}).get("max_luma_spike")
            if (
                self._turbo_enabled(provider)
                and prev_spike is not None
                and float(prev_spike) > 6.0
                and (candidate.prompt_schedule or (candidate.text_embed_scale or 1.0) > 1.0)
            ):
                candidate = candidate.model_copy(
                    update={
                        "prompt_schedule": [],
                        "text_embed_scale": min(1.0, candidate.text_embed_scale) if candidate.text_embed_scale is not None else None,
                    }
                )
                warnings.append(
                    f"cleared prompt_schedule after luma_spike={float(prev_spike):.2f} > 6.0 (anti-flicker retake guard)"
                )
            sig = strategy_signature(candidate)
            keep_seed = bool(parsed.get("keep_seed", False))
            # Repeating the same noise after motion artifacts can reproduce the same bad frames.
            if self._turbo_enabled(provider) and keep_seed and diagnosis.primary_cause == "physics":
                keep_seed = False
                warnings.append("advanced seed after physics failure")
            chosen_seed = last_seed if keep_seed else next_seed
            if sig in tried_signatures and chosen_seed == last_seed:
                raise ValueError(f"duplicate strategy signature {sig} with identical seed {chosen_seed}")
            if sig in tried_signatures and not keep_seed:
                # Reject duplicate strategy so LLM doesn't silently devolve into random seed spam
                raise ValueError(f"duplicate strategy signature {sig} already tried")

            check = validate_against_capabilities(candidate, provider, capability_override=caps)
            diff = compute_strategy_diff(
                last_plan,
                candidate,
                before_seed=last_seed,
                after_seed=chosen_seed,
                expected_improvement=str(parsed.get("expected_improvement") or "targeted parameter revision"),
                stop_conditions=[str(x) for x in (parsed.get("stop_conditions") or ["budget_exhausted", "no_improvement_streak"])],
                preserve_constraints=[
                    str(x)
                    for x in (
                        parsed.get("preserve_constraints")
                        or diagnosis.preserve_constraints
                        or (shot_ir.constraints if shot_ir else [])
                    )
                ],
            )
            return StrategyProposal(
                source="llm",
                policy_version=self.policy_version,
                plan=candidate,
                seed=chosen_seed,
                diff=diff,
                rationale=str(parsed.get("rationale") or "LLM autonomous retake revision"),
                signature=sig,
                warnings=warnings,
                fallback_reasons=list(check["fallback_reasons"]),
                llm_cost_usd=call_cost,
                llm_usage=llm_usage,
                dry_run=dry_run,
            )
        except (asyncio.TimeoutError, TimeoutError, ValueError, KeyError, TypeError, H3Error, RuntimeError) as exc:
            fb = await self._handle_failure(
                reason=f"{type(exc).__name__}: {exc}",
                is_retake=True,
                base_plan=base_plan,
                last_plan=last_plan,
                last_seed=last_seed,
                next_seed=next_seed,
                diagnosis=diagnosis,
                history=history,
                provider=provider,
                budget=budget,
                shot_ir=shot_ir,
                capabilities=capabilities,
                dry_run=dry_run,
            )
            return fb.model_copy(update={"llm_cost_usd": call_cost, "llm_usage": llm_usage})


def build_strategy_policy(
    mode: StrategyMode,
    settings: Settings,
    *,
    on_failure: FailureAction = "fallback_rule",
    allow_prompt_rewrite: bool = False,
    allow_reference_change: bool = False,
    max_no_improve_streak: int = 2,
    llm_fn: LLMCallable | None = None,
) -> DefaultStrategyPolicy | FixedRuleStrategyPolicy | LLMDirectorStrategyPolicy:
    if mode == "default":
        return DefaultStrategyPolicy()
    if mode == "rule":
        return FixedRuleStrategyPolicy()
    return LLMDirectorStrategyPolicy(
        settings,
        on_failure=on_failure,
        allow_prompt_rewrite=allow_prompt_rewrite,
        allow_reference_change=allow_reference_change,
        max_no_improve_streak=max_no_improve_streak,
        llm_fn=llm_fn,
    )


class RetakeLoopController:
    """End-to-end Phase 3 closed loop: initial plan -> generate -> review -> revise -> approve/stop.

    Separates approved winners from failed samples, tracks seed-vs-strategy attribution,
    enforces budget/duplicate/stall guardrails, and supports dry-run planning without GPU calls.
    """

    def __init__(
        self,
        policy: DefaultStrategyPolicy | FixedRuleStrategyPolicy | LLMDirectorStrategyPolicy,
        *,
        provider: str,
        budget: BudgetGuard,
        capabilities: dict[str, Any] | None = None,
    ) -> None:
        self.policy = policy
        self.provider = provider
        self.budget = budget
        self.capabilities = capabilities

    async def run_shot(
        self,
        *,
        shot_index: int,
        base_plan: ShotPlan,
        seed_base: int,
        generate_and_review: Callable[[int, ShotPlan, int], Awaitable[dict[str, Any]]] | None = None,
        shot_ir: ShotControlPlan | None = None,
        experience_hints: dict[str, Any] | None = None,
        dry_run: bool = False,
    ) -> dict[str, Any]:
        """Run one shot through planning, optional execution, review, and budgeted retakes."""
        attempts: list[dict[str, Any]] = []
        failed_samples: list[dict[str, Any]] = []
        approved: dict[str, Any] | None = None
        stop_reason: str | None = None

        proposal = await self.policy.plan_initial(
            base_plan=base_plan,
            shot_ir=shot_ir,
            provider=self.provider,
            seed=seed_base,
            budget=self.budget,
            capabilities=self.capabilities,
            experience_hints=experience_hints,
            dry_run=dry_run,
        )
        if dry_run or generate_and_review is None:
            return {
                "shot_index": shot_index,
                "dry_run": True,
                "status": "dry_run_planned",
                "initial_proposal": proposal.model_dump(mode="json"),
                "budget": self.budget.model_dump(mode="json"),
                "attempts": [],
                "failed_samples": [],
            }

        attempt_num = 0
        while True:
            attempt_num += 1
            if proposal.stop_recommended:
                stop_reason = proposal.stop_reason or "policy_stopped"
                break
            is_retake = attempt_num > 1
            ok_gen, gen_reason = self.budget.check_next_generation(is_retake=is_retake)
            if not ok_gen:
                stop_reason = gen_reason
                break

            seed = proposal.seed if proposal.seed is not None else (seed_base + attempt_num - 1)
            res = await generate_and_review(attempt_num, proposal.plan, seed)
            gpu_s = float(res.get("gpu_seconds", 0.0))
            self.budget.record_generation(is_retake=is_retake, gpu_seconds=gpu_s)

            raw_diag = res.get("diagnosis")
            diag = (
                raw_diag
                if isinstance(raw_diag, FailureDiagnosis)
                else FailureDiagnosis.model_validate(raw_diag)
            )
            eligible = bool(res.get("eligible", diag.passed))
            score = res.get("score")
            before_after = None
            if attempts:
                before_after = summarize_before_after(
                    attempts[-1],
                    {
                        "name": f"take-{attempt_num:02d}",
                        "eligible": eligible,
                        "score": score,
                        "diagnosis": diag.model_dump(mode="json"),
                    },
                    cause=diag.primary_cause,
                )

            attempt_record = {
                "attempt": attempt_num,
                "name": f"take-{attempt_num:02d}",
                "seed": seed,
                "source": proposal.source,
                "policy_version": proposal.policy_version,
                "signature": proposal.signature,
                "plan": proposal.plan.model_dump(mode="json"),
                "diff": proposal.diff.model_dump(mode="json") if proposal.diff else None,
                "rationale": proposal.rationale,
                "warnings": list(proposal.warnings),
                "fallback_triggered": proposal.fallback_triggered,
                "eligible": eligible,
                "score": score,
                "gpu_seconds": gpu_s,
                "llm_cost_usd": proposal.llm_cost_usd,
                "llm_usage": dict(proposal.llm_usage),
                "diagnosis": diag.model_dump(mode="json"),
                "audit": res.get("audit"),
                "clip_path": res.get("clip_path"),
                "before_after": before_after,
            }
            attempts.append(attempt_record)

            if eligible:
                approved = attempt_record
                stop_reason = "approved"
                break

            failed_samples.append(attempt_record)
            proposal = await self.policy.plan_retake(
                base_plan=base_plan,
                last_plan=proposal.plan,
                last_seed=seed,
                next_seed=seed_base + attempt_num,
                diagnosis=diag,
                history=attempts,
                provider=self.provider,
                budget=self.budget,
                shot_ir=shot_ir,
                capabilities=self.capabilities,
                experience_hints=experience_hints,
                dry_run=False,
            )

        best_candidate = approved or (
            max(attempts, key=lambda a: float(a.get("score") or -1.0)) if attempts else None
        )
        return {
            "shot_index": shot_index,
            "dry_run": False,
            "status": "approved" if approved is not None else "human_review_required",
            "stop_reason": stop_reason,
            "approved_take": approved["name"] if approved else None,
            "best_candidate": best_candidate["name"] if best_candidate else None,
            "attempts": attempts,
            "failed_samples": failed_samples,
            "budget": self.budget.model_dump(mode="json"),
        }
