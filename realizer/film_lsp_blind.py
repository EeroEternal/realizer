"""Local randomized, silent A/B review of registered FastH3 candidates."""

import hashlib
import json
import random
import shutil
from contextlib import ExitStack
from typing import Literal

import cv2
from pydantic import Field

from .film_lsp_baseline import Shot, StrictModel
from .film_lsp_eval import _sha256
from .film_lsp_media import encode_video, probe_video
from .film_lsp_screening import _panel

# Report wins from the perspective of the first mode in each comparison.
PAIRS = (("local", "reference"), ("local", "retake"), ("retake", "reference"))


class Vote(StrictModel):
    file: str
    sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    choice: Literal["A", "B", "tie", "unusable"]
    reason: str = Field(pattern=r"\S")


class Ballot(StrictModel):
    comparison_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    reviewer: str = Field(pattern=r"\S")
    votes: list[Vote]


def _render(paths, output, run):
    frames, fps = run["frames"], run["fps"]
    width, height = run["width"], run["height"]
    with ExitStack() as stack:
        readers = []
        for path in paths:
            info = probe_video(path, frames, fps, size=(width, height))
            reader = cv2.VideoCapture(str(path.absolute()))
            stack.callback(reader.release)
            readers.append(reader)
        with encode_video(None, output, info.rate, 2 * width, height + 24) as stream:
            for index in range(frames):
                panels = []
                for reader, title in zip(readers, "AB"):
                    ok, image = reader.read()
                    if not ok or image.shape != (height, width, 3):
                        raise ValueError(f"invalid blind review frame {index}")
                    panels.append(_panel(image, title))
                stream.write(memoryview(cv2.hconcat(panels)).cast("B"))
    if probe_video(output, frames, fps, size=(2 * width, height + 24)).tracks:
        raise ValueError("unexpected audio in blind review")


def _write(path, data):
    path.write_text(json.dumps(data, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf-8")


def export_blind(root, destination, report):
    rng = random.SystemRandom()
    jobs = [(seed, list(pair)) for seed in report["results"] for pair in PAIRS]
    rng.shuffle(jobs)
    destination.mkdir()
    try:
        public = destination / "review"
        public.mkdir()
        entries, votes = {}, []
        for index, (seed, order) in enumerate(jobs, 1):
            rng.shuffle(order)
            name = f"pair-{index:04d}.mkv"
            paths = [root / seed / f"{mode}.mkv" for mode in order]
            runs = report["results"][seed]
            _render(paths, public / name, runs["local"])
            for mode, path in zip(order, paths):
                expected = (report["sha256"][f"{seed}/reference.mkv"] if mode == "reference"
                            else runs[mode]["candidate_sha256"])
                if _sha256(path) != expected:
                    raise ValueError(f"blind review input changed: {path}")
            digest = _sha256(public / name)
            entries[name] = {"seed": seed, "order": order, "sha256": digest}
            votes.append({"file": name, "sha256": digest, "choice": "", "reason": ""})
        result = {**report, "blind": entries}
        manifest = destination / "comparison.json"
        _write(manifest, result)
        _write(public / "ballot.json", {
            "comparison_sha256": _sha256(manifest), "reviewer": "", "votes": votes,
        })
        return result
    except BaseException:
        shutil.rmtree(destination)
        raise


def tally(directory, ballot_path):
    ballot = Ballot.model_validate_json(ballot_path.read_bytes())
    data = (directory / "comparison.json").read_bytes()
    if hashlib.sha256(data).hexdigest() != ballot.comparison_sha256:
        raise ValueError("comparison digest changed")
    report = json.loads(data)
    shot = Shot.model_validate(report["shot"])
    pending = {(str(seed), pair) for seed in shot.seeds for pair in PAIRS}
    entries = report["blind"]
    expected = {f"pair-{i:04d}.mkv" for i in range(1, len(pending) + 1)}
    if (set(entries) != expected or len(ballot.votes) != len(expected)
            or {v.file for v in ballot.votes} != expected):
        raise ValueError("expected exactly one vote per pair")
    counts = {"_vs_".join(pair): dict(win=0, tie=0, loss=0, unusable=0) for pair in PAIRS}
    results = []
    for vote in ballot.votes:
        entry = entries[vote.file]
        if entry["sha256"] != vote.sha256 or _sha256(directory / "review" / vote.file) != vote.sha256:
            raise ValueError(f"review video digest changed: {vote.file}")
        seed, order = entry["seed"], tuple(entry["order"])
        pair = order if order in PAIRS else order[::-1]
        if (seed, pair) not in pending:
            raise ValueError("invalid or repeated comparison")
        pending.remove((seed, pair))
        outcome = vote.choice
        if outcome in ("A", "B"):
            outcome = "win" if order["AB".index(outcome)] == pair[0] else "loss"
        key = "_vs_".join(pair)
        counts[key][outcome] += 1
        results.append({**vote.model_dump(), "seed": seed, "order": order,
                        "comparison": key, "outcome": outcome})
    return {"comparison_sha256": ballot.comparison_sha256, "reviewer": ballot.reviewer,
            "shot": shot.shot, "counts": counts, "results": results}
