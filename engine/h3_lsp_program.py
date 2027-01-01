"""Opt-in execution of a single untrusted JSON proposal on a trusted H3 replay."""

import json
from dataclasses import asdict, dataclass

import torch
from h3_latent_opt import _edges, optimize_local
from h3_local_repair import project_labels
from h3_packed_replay import replay_packed_prompt


@dataclass(frozen=True)
class Limits:
    max_predictions: int
    max_strength: float = 1.0
    max_steps: int = 0
    max_delta: float = 0.0

    def __post_init__(self):
        if (
            type(self.max_predictions) is not int
            or self.max_predictions < 1
            or type(self.max_steps) is not int
            or not 0 <= self.max_steps <= 5
            or type(self.max_strength) not in (float, int)
            or not 0 < self.max_strength <= 1
            or type(self.max_delta) not in (float, int)
            or not 0 <= self.max_delta <= 1
        ):
            raise ValueError("invalid host limits")


def _unique(pairs):
    result = {}
    for key, value in pairs:
        if key in result:
            raise ValueError("duplicate program field")
        result[key] = value
    return result


_COMMON = {"op", "region", "start", "stop", "strength", "predictions"}
_OPERATIONS = {
    "local_prompt": _COMMON,
    "local_prompt_smooth": _COMMON | {"steps", "max_delta"},
}


def _parse(source, limits):
    if type(source) is not str or len(source) > 2048:
        raise ValueError("expected at most 2048 characters of JSON")
    try:
        plan = json.loads(source, object_pairs_hook=_unique)
    except RecursionError as exc:
        raise ValueError("program nested too deeply") from exc
    if (
        type(plan) is not dict
        or type(plan.get("op")) is not str
        or plan["op"] not in _OPERATIONS
        or plan.keys() != _OPERATIONS[plan["op"]]
    ):
        raise ValueError("unknown operation or invalid program fields")
    if (
        type(plan["region"]) is not str
        or not plan["region"]
        or type(plan["strength"]) not in (int, float)
        or not 0 < plan["strength"] <= limits.max_strength
        or type(plan["predictions"]) is not int
        or not 0 < plan["predictions"] <= limits.max_predictions
    ):
        raise ValueError("invalid region, strength or prediction budget")
    if "steps" in plan and (
        type(plan["steps"]) is not int
        or not 1 <= plan["steps"] <= limits.max_steps
        or type(plan["max_delta"]) not in (int, float)
        or not 0 < plan["max_delta"] <= limits.max_delta
    ):
        raise ValueError("invalid smoothing budget")
    return plan


def replay_cost(scheduler, index):
    if type(index) is not int or not 0 <= index < len(scheduler.timesteps):
        raise ValueError("invalid replay index")
    return 2 * (len(scheduler.timesteps) - index)


@torch.no_grad()
def execute_program(
    source: str,
    *,
    limits: Limits,
    regions: dict[str, torch.Tensor],
    start: int,
    stop: int,
    video_shape: tuple[int, int, int],
    transformer,
    block_state,
    scheduler,
    audio_scheduler,
    index: int,
    edit_prompt_embeds: torch.Tensor,
):
    """Return (reference, local, optional smoothed sample, audit) without publishing.

    Only source comes from the proposer. The caller binds each approved region
    to a complete label volume and supplies both prompts and the live checkpoint.
    """
    plan = _parse(source, limits)
    if plan["region"] not in regions:
        raise ValueError("unapproved region")
    labels = regions[plan["region"]]
    first, last = plan["start"], plan["stop"]
    if (
        labels.shape != video_shape
        or any(type(i) is not int for i in (start, stop, first, last))
        or not 0 <= start <= first < last <= stop <= video_shape[0]
    ):
        raise ValueError("invalid label shape or edit window")
    predictions = replay_cost(scheduler, index)
    if predictions > plan["predictions"]:
        raise ValueError("insufficient budget for both replay branches")

    scope = {"labels": labels, "video_shape": video_shape, "start": first, "stop": last}
    grid, _ = project_labels(labels, start=first, stop=last)
    count = (grid == 1).sum().item()
    if not count:
        raise ValueError("no editable tokens")
    smooth = plan["op"] == "local_prompt_smooth"
    if smooth:
        _edges(grid)  # Reject invisible boundaries before either model pass.

    prompt = block_state.prompt_embeds
    if (
        prompt.shape != edit_prompt_embeds.shape
        or prompt.dtype != edit_prompt_embeds.dtype
        or prompt.device != edit_prompt_embeds.device
    ):
        raise ValueError("edit prompt must preserve shape, dtype and device")
    strength = plan["strength"]
    embeds = (
        edit_prompt_embeds
        if strength == 1
        else torch.lerp(prompt, edit_prompt_embeds, strength)
    )
    if not embeds.isfinite().all():
        raise ValueError("non-finite prompt")
    reference, local = replay_packed_prompt(
        transformer,
        block_state,
        scheduler=scheduler,
        audio_scheduler=audio_scheduler,
        index=index,
        edit_prompt_embeds=embeds,
        **scope,
    )
    audit = {
        "program": plan,
        "limits": asdict(limits),
        "index": index,
        "predictions": predictions,
        "editable_tokens": count,
    }
    optimized = None
    if smooth:
        optimized, audit["optimization"] = optimize_local(
            reference, local, steps=plan["steps"], max_delta=plan["max_delta"], **scope
        )
    return reference, local, optimized, audit
