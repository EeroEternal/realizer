"""Offline full-speed human dialogue reviews of audio-preserving LSP edits."""

import hashlib
import json
import unicodedata
from typing import Literal

from pydantic import Field, model_validator

from .film_lsp_baseline import Shot, StrictModel, _verify_media

LipRating = Literal["natural", "mismatch", "uncertain"]


class Listening(StrictModel):
    seed: int
    heard: str | None
    reference: LipRating
    local: LipRating
    retake: LipRating
    note: str = ""


class Reviewer(StrictModel):
    reviewer: str = Field(pattern=r"\S")
    playback_rate: float = Field(ge=1, le=1)
    runs: list[Listening]


class Dialogue(StrictModel):
    comparison_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    expected: str
    reviews: list[Reviewer] = Field(min_length=1)

    @model_validator(mode="after")
    def distinct_reviewers(self):
        if len({r.reviewer.strip() for r in self.reviews}) != len(self.reviews):
            raise ValueError("duplicate reviewer")
        return self


def _normalize(text):
    return "".join(
        c for c in unicodedata.normalize("NFKC", text).casefold()
        if not c.isspace() and not unicodedata.category(c).startswith("P")
    )


def _distance(expected, heard):
    previous = list(range(len(heard) + 1))
    for i, target in enumerate(expected, 1):
        row = [i]
        for j, char in enumerate(heard, 1):
            row.append(min(previous[j] + 1, row[-1] + 1, previous[j - 1] + (target != char)))
        previous = row
    return previous[-1]


def _score(expected, reviews):
    entries = {}
    readings = set()
    reasons = []
    for reviewer, run in reviews.items():
        heard = None if run.heard is None else _normalize(run.heard)
        if heard == "" and run.heard != "":
            raise ValueError(f"{reviewer}: use empty string for missing speech or null for unclear")
        readings.add(heard)
        errors = None if heard is None else _distance(expected, heard)
        entries[reviewer] = {
            **run.model_dump(exclude={"seed"}), "normalized": heard, "errors": errors,
            "cer": None if errors is None else errors / len(expected),
        }
    if None in readings:
        reasons.append("unclear")
    if readings - {expected, None}:
        reasons.append("line_mismatch")
    if len(readings) > 1:
        reasons.append("transcript_disagreement")
    for mode in ("reference", "local", "retake"):
        ratings = {getattr(run, mode) for run in reviews.values()}
        if len(ratings) > 1:
            reasons.append(f"{mode}.disagreement")
        for rating in sorted(ratings - {"natural"}):
            reasons.append(f"{mode}.{rating}")
    return {"reviews": entries, "manual_review": reasons}


def summarize_dialogue(comparison, root, ledger):
    raw = comparison.read_bytes()
    data = ledger.read_bytes()
    dialogue = Dialogue.model_validate_json(data)
    if hashlib.sha256(raw).hexdigest() != dialogue.comparison_sha256:
        raise ValueError("comparison digest changed")
    report = json.loads(raw)
    shot = Shot.model_validate(report["shot"])
    expected = _normalize(dialogue.expected)
    if not expected:
        raise ValueError("expected a nonempty script line")
    runs = {seed: {} for seed in shot.seeds}
    for review in dialogue.reviews:
        if sorted(run.seed for run in review.runs) != sorted(shot.seeds):
            raise ValueError(f"{review.reviewer}: review every seed exactly once")
        for run in review.runs:
            runs[run.seed][review.reviewer] = run

    seeds = {}
    for seed, reviews in runs.items():
        key = str(seed)
        media = _verify_media(root / key, report["results"][key], report["sha256"][f"{key}/reference.mkv"])
        if media["audio_tracks"] != 1:
            raise ValueError(f"{seed}: expected exactly one dialogue track")
        seeds[key] = {"media": media, **_score(expected, reviews)}
    return {
        "comparison_sha256": dialogue.comparison_sha256,
        "registration_sha256": report["registration_sha256"],
        "ledger_sha256": hashlib.sha256(data).hexdigest(),
        "shot": shot.model_dump(), "expected": dialogue.expected, "normalized": expected,
        "playback_rate": 1, "seeds": seeds,
        "manual_review_seeds": [seed for seed in shot.seeds if seeds[str(seed)]["manual_review"]],
    }
