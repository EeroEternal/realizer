"""Account for shared and branch-specific costs after local FastH3 review."""

import hashlib
import json
import math
from typing import Literal

from pydantic import Field

from .film_lsp_baseline import Shot, StrictModel


class Attempt(StrictModel):
    gpu_seconds: float = Field(ge=0)
    peak_gpu_bytes: int = Field(ge=0)
    checkpoint_bytes: int = Field(ge=0)
    failure: str | None = Field(default=None, pattern=r"\S")


class SeedCost(StrictModel):
    seed: int = Field(ge=0)
    shared: list[Attempt] = Field(min_length=1)
    local: list[Attempt] = Field(min_length=1)
    retake: list[Attempt] = Field(min_length=1)
    keep: Literal["reference", "local", "retake"]
    reason: str = Field(pattern=r"\S")


class Ledger(StrictModel):
    comparison_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    runs: list[SeedCost]


def _total(groups):
    attempts = [attempt for group in groups for attempt in group]
    seconds = math.fsum(a.gpu_seconds for a in attempts)
    return {
        "gpu_seconds": seconds,
        "peak_gpu_bytes": max(a.peak_gpu_bytes for a in attempts),
        "checkpoint_bytes": sum(a.checkpoint_bytes for a in attempts),
        "retries": len(attempts) - len(groups),
    }


def summarize_costs(comparison, ledger_path):
    data = comparison.read_bytes()
    raw = ledger_path.read_bytes()
    ledger = Ledger.model_validate_json(raw)
    if hashlib.sha256(data).hexdigest() != ledger.comparison_sha256:
        raise ValueError("comparison digest changed")
    report = json.loads(data)
    shot = Shot.model_validate(report["shot"])
    runs = {run.seed: run for run in ledger.runs}
    if len(runs) != len(ledger.runs) or set(runs) != set(shot.seeds):
        raise ValueError("expected exactly one cost record per planned seed")

    seeds = {}
    by_stage = {name: [] for name in ("shared", "local", "retake")}
    accepted = 0
    for seed in shot.seeds:
        run = runs[seed]
        candidates = report["results"][str(seed)]
        stages = {"shared": run.shared, "local": run.local, "retake": run.retake}
        for stage, attempts in stages.items():
            if attempts[-1].failure is not None or any(a.failure is None for a in attempts[:-1]):
                raise ValueError(f"{seed}/{stage}: expected failed attempts followed by one success")
            by_stage[stage].append(attempts)
        accepted += run.keep != "reference"
        seeds[str(seed)] = {
            **run.model_dump(exclude={"seed"}),
            "total": _total(stages.values()),
            "drift": {mode: candidates[mode]["drift"] for mode in ("local", "retake")},
        }

    total = _total([group for groups in by_stage.values() for group in groups])
    return {
        "comparison_sha256": ledger.comparison_sha256,
        "ledger_sha256": hashlib.sha256(raw).hexdigest(),
        "registration_sha256": report["registration_sha256"],
        "shot": shot.model_dump(), "seeds": seeds, "total": total,
        "by_stage": {name: _total(groups) for name, groups in by_stage.items()},
        "accepted_edits": accepted,
        "gpu_seconds_per_accepted_edit": total["gpu_seconds"] / accepted if accepted else None,
    }
