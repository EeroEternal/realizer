"""Measure a fixed FastH3 shot and compare candidates against registered drift limits."""

import argparse
import hashlib
import json
import math
import subprocess
from pathlib import Path

import cv2
import numpy as np
from pydantic import BaseModel, ConfigDict, Field, model_validator

from .film_lsp_eval import _local_file, _sha256, evaluate


class StrictModel(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True, allow_inf_nan=False)


class Shot(StrictModel):
    shot: str = Field(pattern=r"\S")
    model_revision: str = Field(pattern=r"\S")
    generation_input: str = Field(pattern=r"\S")
    prompt: str = Field(pattern=r"\S")
    scheduler: str = Field(pattern=r"\S")
    precision: str = Field(pattern=r"\S")
    steps: int = Field(gt=0)
    fps: float = Field(gt=0)
    seeds: list[int] = Field(min_length=3)
    start: int = Field(ge=0)
    stop: int
    radius: int = Field(default=2, gt=0)

    @model_validator(mode="after")
    def check_plan(self):
        if len(set(self.seeds)) != len(self.seeds) or min(self.seeds) < 0:
            raise ValueError("expected distinct nonnegative seeds")
        if self.stop <= self.start:
            raise ValueError("invalid edit window")
        return self


class Limit(StrictModel):
    mae: float = Field(ge=0, le=255)
    max_abs: int = Field(ge=0, le=255)


class FlickerLimit(StrictModel):
    mae: float = Field(ge=0, le=510)
    max_abs: int = Field(ge=0, le=510)


class Registration(StrictModel):
    baseline_sha256: str = Field(pattern=r"^[0-9a-f]{64}$")
    background: Limit
    boundary: Limit
    protected: Limit
    occluded: Limit
    outside_window: Limit
    boundary_flicker: FlickerLimit


def _inventory(root, shot):
    paths = {"generation_input": root / shot.generation_input}
    for seed in shot.seeds:
        for name in ("reference.mkv", "labels.npy", "replay.mkv", "vae.mkv"):
            key = f"{seed}/{name}"
            paths[key] = root / key
    return {key: _sha256(_local_file(path, key)) for key, path in paths.items()}


def _measure(root, shot, modes):
    results = {}
    shape = None
    for seed in shot.seeds:
        folder = root / str(seed)
        labels = np.load(folder / "labels.npy", mmap_mode="r", allow_pickle=False)
        if shape is not None and labels.shape != shape:
            raise ValueError(f"{seed}: inconsistent clip dimensions or frame count")
        shape = labels.shape
        results[str(seed)] = runs = {}
        for mode in modes:
            candidate = folder / f"{mode}.mkv"
            report = evaluate(
                folder / "reference.mkv", candidate, labels,
                start=shot.start, stop=shot.stop, radius=shot.radius,
            )
            if not math.isclose(report["fps"], shot.fps, abs_tol=1e-6):
                raise ValueError(f"{seed}: unexpected frame rate")
            if not report["regions"]["target"]["pixels"]:
                raise ValueError(f"{seed}: no visible target in window")
            report["candidate_sha256"] = _sha256(candidate)
            runs[mode] = report
    return results


def baseline(plan):
    shot = Shot.model_validate_json(plan.read_bytes())
    return {
        "shot": shot.model_dump(),
        "opencv": cv2.__version__,
        "sha256": _inventory(plan.parent, shot),
        "results": _measure(plan.parent, shot, ("replay", "vae")),
    }


def _check(report, limits):
    errors = {**report["regions"], "boundary_flicker": report["boundary_flicker"]}
    exceeded, missing = [], []
    for name, thresholds in limits.items():
        if not errors[name]["pixels"]:
            missing.append(name)
            continue
        for metric, limit in thresholds.items():
            if errors[name][metric] > limit:
                exceeded.append(f"{name}.{metric}")
    return {
        "exceeded": exceeded,
        "unmeasured": missing,
        "status": "exceeded" if exceeded else "incomplete" if missing else "within_limits",
    }


def _verify_media(folder, runs, reference_digest):
    from .film_lsp_candidate import verify_candidate_media
    from .film_lsp_media import probe_video

    reference = folder / "reference.mkv"
    clip = runs["local"]
    size = clip["width"], clip["height"]
    info = probe_video(reference, clip["frames"], clip["fps"], size=size)
    for mode in ("local", "retake"):
        candidate = folder / f"{mode}.mkv"
        try:
            verify_candidate_media(reference, candidate, info, size=size)
            if _sha256(candidate) != runs[mode]["candidate_sha256"]:
                raise ValueError("candidate changed during verification")
        except (ValueError, subprocess.CalledProcessError) as exc:
            raise ValueError(f"{folder.name}/{mode}: {exc}") from exc
    if _sha256(reference) != reference_digest:
        raise ValueError(f"{folder.name}/reference changed during verification")
    return {
        "verified_modes": ["local", "retake"], "frames": clip["frames"],
        "frame_rate": info.rate, "audio_tracks": info.tracks,
    }


def compare(plan, measured, registration, registration_sha256, *, verify_media=False):
    registered = registration.read_bytes()
    if hashlib.sha256(registered).hexdigest() != registration_sha256:
        raise ValueError("registration digest changed")
    rules = Registration.model_validate_json(registered)
    data = measured.read_bytes()
    if hashlib.sha256(data).hexdigest() != rules.baseline_sha256:
        raise ValueError("baseline digest differs from registration")
    saved = json.loads(data)
    shot = Shot.model_validate_json(plan.read_bytes())
    if saved["shot"] != shot.model_dump() or saved["opencv"] != cv2.__version__:
        raise ValueError("shot configuration or OpenCV version changed")
    if saved["sha256"] != _inventory(plan.parent, shot):
        raise ValueError("baseline files changed")
    candidates = _measure(plan.parent, shot, ("retake", "local"))
    limits = rules.model_dump(exclude={"baseline_sha256"})
    for seed, runs in candidates.items():
        for mode in ("replay", "vae"):
            runs[mode] = saved["results"][seed][mode]
        for report in runs.values():
            report["drift"] = _check(report, limits)
    report = {
        "shot": saved["shot"], "opencv": saved["opencv"], "sha256": saved["sha256"],
        "registration_sha256": registration_sha256, "registration": rules.model_dump(),
        "results": candidates,
    }
    if verify_media:
        report["media_verification"] = {
            seed: _verify_media(plan.parent / seed, runs, saved["sha256"][f"{seed}/reference.mkv"])
            for seed, runs in candidates.items()
        }
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    measure = commands.add_parser("measure")
    measure.add_argument("plan", type=Path)
    check = commands.add_parser("compare")
    check.add_argument("plan", type=Path)
    check.add_argument("baseline", type=Path)
    check.add_argument("registration", type=Path)
    check.add_argument("--registration-sha256", required=True)
    check.add_argument("--verify-media", action="store_true",
                       help="require original frame timestamps and audio in local and retake")
    outputs = check.add_mutually_exclusive_group()
    outputs.add_argument("--review-dir", type=Path, help="new directory for full-speed review sheets")
    outputs.add_argument("--blind-dir", type=Path, help="new directory for blind visual review")
    tally = commands.add_parser("tally")
    tally.add_argument("directory", type=Path)
    tally.add_argument("ballot", type=Path)
    summary = commands.add_parser("summarize", help="compare independent ballots and drift per seed")
    summary.add_argument("directory", type=Path)
    summary.add_argument("ballots", type=Path, nargs="+")
    dialogue = commands.add_parser("dialogue", help="check full-speed transcripts and lip ratings")
    dialogue.add_argument("comparison", type=Path)
    dialogue.add_argument("root", type=Path)
    dialogue.add_argument("ledger", type=Path)
    sync = commands.add_parser("syncnet", help="compare dialogue timing on shared visible windows")
    sync.add_argument("comparison", type=Path)
    sync.add_argument("root", type=Path)
    identity = commands.add_parser("identity", help="compare solo-face drift against same-frame replay")
    identity.add_argument("comparison", type=Path)
    identity.add_argument("root", type=Path)
    defects = commands.add_parser("defects", help="compare human defect masks and localization per seed")
    defects.add_argument("comparison", type=Path)
    defects.add_argument("root", type=Path, help="directory containing the original seed folders")
    defects.add_argument("--min-confidence", type=float, default=0.8)
    costs = commands.add_parser("costs", help="account for retries and shared GPU work after review")
    costs.add_argument("comparison", type=Path)
    costs.add_argument("ledger", type=Path)
    args = parser.parse_args()
    try:
        if args.command == "measure":
            report = baseline(args.plan)
        elif args.command == "dialogue":
            from .film_lsp_dialogue import summarize_dialogue

            report = summarize_dialogue(args.comparison, args.root, args.ledger)
        elif args.command == "syncnet":
            try:
                from .film_lsp_syncnet import summarize_syncnet

                report = summarize_syncnet(args.comparison, args.root)
            except (ImportError, RuntimeError) as exc:
                raise ValueError(f"SyncNet analysis failed: {exc}") from exc
        elif args.command == "identity":
            try:
                from .film_lsp_identity import summarize_identity

                report = summarize_identity(args.comparison, args.root)
            except (ImportError, RuntimeError) as exc:
                raise ValueError(f"identity analysis failed: {exc}") from exc
        elif args.command == "defects":
            from .film_lsp_defects import summarize_defects

            report = summarize_defects(args.comparison, args.root, args.min_confidence)
        elif args.command == "costs":
            from .film_lsp_cost import summarize_costs

            report = summarize_costs(args.comparison, args.ledger)
        elif args.command == "tally":
            from .film_lsp_blind import tally

            report = tally(args.directory, args.ballot)
        elif args.command == "summarize":
            from .film_lsp_blind import summarize

            report = summarize(args.directory, args.ballots)
        else:
            report = compare(
                args.plan, args.baseline, args.registration, args.registration_sha256,
                verify_media=args.verify_media,
            )
            if args.blind_dir is not None:
                from .film_lsp_blind import export_blind

                report = export_blind(args.plan.parent, args.blind_dir, report)
            elif args.review_dir is not None:
                from .film_lsp_screening import export_screening

                report = export_screening(args.plan.parent, args.review_dir, report)
        print(json.dumps(report, indent=2, ensure_ascii=False, allow_nan=False))
    except (EOFError, OSError, OverflowError, subprocess.CalledProcessError, ValueError, KeyError, TypeError, cv2.error) as exc:
        parser.error(str(exc))


if __name__ == "__main__":
    main()
