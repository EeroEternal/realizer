"""Opt-in, offline selection among independent FastH3 replays of one shot."""

from collections.abc import Callable, Iterable
from dataclasses import asdict, dataclass

import torch
from h3_local_repair import Sample
from h3_lsp_program import execute_program, replay_cost


def _check_score(value):
    if type(value) not in (int, float) or not 0 <= value <= 1:
        raise ValueError("expected a score in [0, 1]")


@dataclass(frozen=True)
class Review:
    score: float
    quality: float
    votes: tuple[bool, ...]

    def __post_init__(self):
        _check_score(self.score)
        _check_score(self.quality)
        if (
            type(self.votes) is not tuple
            or not self.votes
            or any(type(v) is not bool for v in self.votes)
        ):
            raise ValueError("expected one or more boolean votes")


@dataclass(frozen=True)
class ShotResult:
    original: Sample
    best: Sample
    disputed: Sample | None
    audit: dict


def _copy(sample):
    video, audio = sample
    return video.detach().clone(), None if audio is None else audio.detach().clone()


def _matches(original, reference):
    return all(
        a is b if a is None or b is None else a.dtype == b.dtype and torch.equal(a, b)
        for a, b in zip(original, reference, strict=True)
    )


def iterate_shot(
    original: Sample,
    proposals: Iterable[str],
    *,
    baseline_score: float,
    baseline_quality: float,
    target: float,
    prediction_budget: int,
    review: Callable[[Sample], Review],
    max_rounds: int = 5,
    **run,
) -> ShotResult:
    """Review each local (or optimized) candidate against a fixed scoring rubric.

    The caller supplies a trusted CPU reference and review function. Only the
    proposal strings are untrusted. Round zero denotes the unedited shot.
    """
    for value in (baseline_score, baseline_quality, target):
        _check_score(value)
    if type(max_rounds) is not int or not 1 <= max_rounds <= 5:
        raise ValueError("expected 1 to 5 rounds")
    if type(prediction_budget) is not int or prediction_budget < 0:
        raise ValueError("invalid prediction budget")
    cost = replay_cost(run["scheduler"], run["index"])
    original = _copy(original)
    best = original
    score, quality = baseline_score, baseline_quality
    rounds = []
    audit = {
        "baseline_score": score,
        "baseline_quality": quality,
        "target": target,
        "max_rounds": max_rounds,
        "prediction_budget": prediction_budget,
        "predictions": 0,
        "rounds": rounds,
        "best_round": 0,
    }

    def finish(reason, disputed=None):
        audit.update(stop_reason=reason, manual_review=disputed is not None)
        return ShotResult(
            original, _copy(best) if best is original else best, disputed, audit
        )

    if score >= target:
        return finish("target")
    sources = iter(proposals)
    for number in range(1, max_rounds + 1):
        if audit["predictions"] + cost > prediction_budget:
            return finish("prediction_budget")
        try:
            source = next(sources)
        except StopIteration:
            return finish("no_proposals")
        reference, local, optimized, record = execute_program(source, **run)
        audit["predictions"] += record["predictions"]
        rounds.append(record)
        record.update(round=number, accepted=False)
        if not _matches(original, reference):
            return finish("reference_mismatch")
        candidate = local if optimized is None else optimized
        verdict = review(_copy(candidate))
        if type(verdict) is not Review:
            raise ValueError("expected a Review")
        record["review"] = asdict(verdict)
        if any(verdict.votes) and not all(verdict.votes):
            return finish("conflict", candidate)
        if verdict.quality < quality or verdict.score < score:
            return finish("regression")
        if not all(verdict.votes):
            return finish("rejected")
        if verdict.score > score:
            best = candidate
            score, quality = verdict.score, verdict.quality
            audit["best_round"] = number
            record["accepted"] = True
            if score >= target:
                return finish("target")
    return finish("round_budget")
