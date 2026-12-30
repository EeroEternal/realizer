"""Offline sequence review for completed realizer-film reports. Never change approvals."""

from __future__ import annotations

import argparse
import json
from collections import Counter
from contextlib import ExitStack
from dataclasses import dataclass
from pathlib import Path
from typing import Annotated, Literal

import numpy as np
from pydantic import Field

from .film_project import Asset, Project, Spec
from .studio import ShotQualityReport

Label = Annotated[str, Field(min_length=1)]
Frame = Annotated[int, Field(ge=0)]


class Closure(Spec):
    phone: Literal["b", "p", "m", "B", "P", "M"]
    frame: Frame


class Notes(Spec):
    reject: Label | None = None
    requires: dict[Label, Label] = Field(default_factory=dict)
    updates: dict[Label, Label] = Field(default_factory=dict)
    once: list[Label] = Field(default_factory=list)
    closures: list[Closure] = Field(default_factory=list)
    visible: tuple[Frame, Frame] | None = None
    english: Label | None = None
    roi: tuple[Frame, Frame, int, int] | None = None


class Rules(Spec):
    locked: bool = False
    actor: Label | None = None
    require_closure: bool = False
    takes: dict[Label, Notes] = Field(default_factory=dict)


class Policy(Spec):
    width: int = Field(default=32, ge=1, le=512)
    initial: dict[Label, Label] = Field(default_factory=dict)
    portraits: dict[Label, list[Asset]] = Field(default_factory=dict)
    portrait_mode: Literal["best", "view_centers"] = "best"
    minimum_similarity: float | None = Field(default=None, ge=-1, le=1)
    max_gap: float = Field(default=0.05, gt=0, lt=1)
    shots: dict[Annotated[int, Field(ge=1)], Rules] = Field(default_factory=dict)


@dataclass
class Option:
    name: str
    score: float
    notes: Notes
    actor: str | None = None
    vector: np.ndarray | None = None


@dataclass
class PathState:
    names: tuple[str, ...]
    score: float
    facts: dict[str, str]
    events: frozenset[str]
    actors: dict[str, np.ndarray]


def select(layers, policy):
    """Search across cuts, remembering each actor across intervening shots."""
    states = [PathState((), 0.0, policy.initial, frozenset(), {})]
    pruned = False
    for index, options in enumerate(layers, 1):
        candidates = []
        for state in states:
            for opt in options:
                notes = opt.notes
                if state.events.intersection(notes.once) or any(
                    state.facts.get(k) != v for k, v in notes.requires.items()
                ):
                    continue
                score = state.score + opt.score
                actors = state.actors
                if opt.actor and opt.vector is not None:
                    if opt.actor in actors:
                        score -= 15 * (
                            1 - float(np.clip(actors[opt.actor] @ opt.vector, -1, 1))
                        )
                    actors = {**actors, opt.actor: opt.vector}
                candidates.append(
                    PathState(
                        (*state.names, opt.name),
                        score,
                        state.facts | notes.updates,
                        state.events.union(notes.once),
                        actors,
                    )
                )
        if not candidates:
            return {"blocked_at": index, "pruned": pruned, "selection": []}
        pruned |= len(candidates) > policy.width
        states = sorted(candidates, key=lambda s: -s.score)[: policy.width]
    best = states[0]
    return {
        "selection": list(best.names),
        "score": round(best.score, 4),
        "facts": best.facts,
        "events": sorted(best.events),
        "pruned": pruned,
    }


def lip_gap(points, *, min_width=32):
    axis = points[291] - points[61]
    width2 = float(axis @ axis)
    if width2 < min_width**2:
        return None
    return (
        abs(float((points[14] - points[13]) @ np.array([-axis[1], axis[0]]))) / width2
    )


def check_closures(gaps, events, fps, threshold):
    """Check a short interval near each annotated bilabial onset."""
    result = []
    radius = max(1, round(0.045 * fps))
    for event in events:
        if event.frame >= len(gaps):
            raise ValueError("phone frame outside take")
        a = max(0, event.frame - radius)
        b = min(len(gaps), event.frame + radius + 1)
        values = [(v, i) for i, v in enumerate(gaps[a:b], a) if v is not None]
        value, frame = min(values, default=(None, None))
        status = (
            "unknown" if value is None else "closed" if value <= threshold else "open"
        )
        # An unmoving shut mouth cannot establish a bilabial release.
        release = None
        if frame is not None:
            later = [
                g
                for g in gaps[frame + 1 : frame + 1 + max(2, round(0.25 * fps))]
                if g is not None
            ]
            if later:
                release = max(later) - value
            if status == "closed" and (release is None or release < 0.025):
                status = "unverified_release"
        result.append(
            {
                "phone": event.phone,
                "frame": event.frame,
                "closest_frame": frame,
                "gap": value,
                "release": release,
                "status": status,
            }
        )
    return result


def view_centers(vectors, views):
    """One unit SFace prototype per observed view, ignoring exact repeats."""
    groups = {}
    for vector, view in zip(vectors, views, strict=True):
        groups.setdefault(view, []).append(vector)
    if not groups:
        raise ValueError("empty portrait gallery")
    centers = []
    for view in sorted(groups):
        unique = np.unique(np.stack(groups[view]), axis=0)
        center = unique.mean(axis=0)
        norm = np.linalg.norm(center)
        if not np.isfinite(norm) or norm < 1e-6:
            raise ValueError(f"inconsistent portrait embeddings for {view}")
        centers.append(center / norm)
    return np.stack(centers)


def analyze(path, notes, reader, encoder, refs, policy):
    import cv2

    from .film_identity import sface_vector, solo_landmarks

    cap = cv2.VideoCapture(str(path))
    vectors = []
    gaps = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))
        if count < 1 or fps <= 0:
            raise ValueError(f"unreadable clip: {path}")
        start, stop = notes.visible or (0, count)
        if not 0 <= start < stop <= count:
            raise ValueError("invalid visible frame range")
        for i in range(count):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"truncated clip: {path}")
            if not start <= i < stop:
                gaps.append(None)
                continue
            if notes.roi:
                x, y, w, h = notes.roi
                if min(w, h) <= 0 or x + w > bgr.shape[1] or y + h > bgr.shape[0]:
                    raise ValueError("face region outside source")
                bgr = bgr[y : y + h, x : x + w]
            rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
            face = solo_landmarks(rgb, reader)
            gap = None if face is None else lip_gap(face)
            gaps.append(gap)
            if gap is not None and (i - start) % 3 == 0:
                vectors.append(sface_vector(encoder, rgb, face))
    finally:
        cap.release()
    phones = notes.closures
    if notes.english:
        from .film_visemes import align_phones

        if phones:
            raise ValueError("choose explicit timings or English forced alignment")
        aligned = align_phones(path, notes.english, count / fps)
        phones = [
            Closure(phone=p["phone"], frame=int(p["start"] * fps))
            for p in aligned
            if p["phone"] in {"P", "B", "M"}
        ]
    if any(not start <= p.frame < stop for p in phones):
        raise ValueError("phone outside visible range")
    events = check_closures(gaps, phones, fps, policy.max_gap)
    evidence = {
        "closures": events,
        "samples": len(vectors),
        "expected_samples": (stop - start + 2) // 3,
    }
    if len(vectors) < 0.7 * evidence["expected_samples"]:
        return None, evidence
    scores = np.max(np.stack(vectors) @ refs.T, axis=1)
    evidence.update(
        median=float(np.median(scores)), p10=float(np.percentile(scores, 10))
    )
    center = np.mean(vectors, axis=0)
    return center / max(np.linalg.norm(center), 1e-6), evidence


def review(report, policy):
    from .film_identity import detector, extract, images, sface_encoder

    shots = report["shots"]
    if not shots or max(policy.shots, default=0) > len(shots):
        raise ValueError("policy and shot count disagree")
    anchors = {s["anchor_shot"] for s in shots if s.get("anchor_shot")}
    layers = []
    audit = []
    profiles = {}
    view_counts = {}
    with ExitStack() as stack:
        for i, shot in enumerate(shots, 1):
            rules = policy.shots.get(i, Rules())
            locked = rules.locked or i in anchors or shot.get("reused", False)
            current = shot["selected"]
            takes = shot["takes"]
            names = {t["name"] for t in takes}
            if (
                len(names) != len(takes)
                or current not in names
                or rules.takes.keys() - names
            ):
                raise ValueError(f"shot {i}: inconsistent take names")
            actor = rules.actor
            if not actor and (
                rules.require_closure
                or any(
                    n.closures or n.english or n.visible or n.roi
                    for n in rules.takes.values()
                )
            ):
                raise ValueError(f"shot {i}: specify an actor for face analysis")
            if actor and actor not in profiles:
                if not profiles:
                    reader = stack.enter_context(detector())
                    encoder = sface_encoder()
                pics = policy.portraits.get(actor) or report.get("project", {}).get(
                    "actors", {}
                ).get(actor, {}).get("portraits", [])
                if not pics:
                    raise ValueError(f"no reference for {actor}")
                refs = []
                views = []
                for pic in pics:
                    ref = extract(next(images([Path(pic)])), reader, encoder)
                    if ref is None:
                        raise ValueError(f"unclear reference for {actor}")
                    refs.append(ref[0])
                    views.append(ref[1])
                view_counts[actor] = dict(Counter(views))
                profiles[actor] = (
                    view_centers(refs, views)
                    if policy.portrait_mode == "view_centers"
                    else np.stack(refs)
                )
            options = []
            details = {}
            for take in sorted(takes, key=lambda t: t["name"] != current):
                name = take["name"]
                evidence = details[name] = {}
                inspection = take.get("inspection") or {}
                if locked and name != current:
                    evidence["excluded"] = "locked"
                    continue
                if (
                    take.get("status") not in ("alternate", "selected")
                    or take.get("eligible") is not True
                    or not inspection.get("passed")
                    or not Path(inspection.get("clip_path") or "").is_file()
                ):
                    evidence["excluded"] = "unavailable or rejected"
                    continue
                if rules.takes and name not in rules.takes:
                    evidence["excluded"] = "not annotated"
                    continue
                if name in rules.takes and rules.takes[name].reject:
                    evidence["excluded"] = rules.takes[name].reject
                    continue
                score = float(take["score"])
                if not 0 <= score <= 100:
                    raise ValueError("invalid take score")
                notes = rules.takes.get(name, Notes())
                vector = None
                if actor:
                    vector, metrics = analyze(
                        Path(inspection["clip_path"]),
                        notes,
                        reader,
                        encoder,
                        profiles[actor],
                        policy,
                    )
                    evidence.update(metrics)
                    evidence["portrait_mode"] = policy.portrait_mode
                    evidence["portrait_views"] = view_counts[actor]
                    if vector is None or (
                        policy.minimum_similarity is not None
                        and metrics["p10"] < policy.minimum_similarity
                    ):
                        evidence["excluded"] = "identity unverified"
                        continue
                    if rules.require_closure and not metrics["closures"]:
                        evidence["excluded"] = "missing phone timing"
                        continue
                    if any(e["status"] != "closed" for e in metrics["closures"]):
                        evidence["excluded"] = "closure unverified"
                        continue
                    if metrics["closures"]:
                        score -= 5 * float(
                            np.mean(
                                [e["gap"] / policy.max_gap for e in metrics["closures"]]
                            )
                        )
                    score -= 20 * (1 - metrics["median"])
                evidence["local_score"] = round(score, 4)
                options.append(Option(name, score, notes, actor, vector))
            audit.append(
                {"previous": current, "locked": bool(locked), "takes": details}
            )
            layers.append(options)
    plan = select(layers, policy)
    for selected, shot in zip(plan["selection"], audit):
        shot["proposed"] = selected
    return {**plan, "shots": audit}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("report", type=Path)
    parser.add_argument("policy", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--render", action="store_true")
    args = parser.parse_args()
    import cv2

    cv2.setNumThreads(3)
    policy = Policy.model_validate_json(
        args.policy.read_bytes(), context={"base": args.policy.resolve().parent}
    )
    report = json.loads(args.report.read_bytes())
    args.out.mkdir(parents=True, exist_ok=False)
    result = review(report, policy)
    (args.out / "review.json").write_text(
        json.dumps(result, indent=2, ensure_ascii=False)
    )
    if not result["selection"]:
        raise SystemExit(f"No valid sequence at shot {result['blocked_at']}")
    if args.render:
        from .film_mix import mix

        project = Project.model_validate(report["project"])
        picks = [
            ShotQualityReport(
                **next(t["inspection"] for t in s["takes"] if t["name"] == name)
            )
            for s, name in zip(report["shots"], result["selection"], strict=True)
        ]
        timeline = mix(project, picks, args.out / "preview.mp4")
        (args.out / "timeline.json").write_text(
            json.dumps(timeline, indent=2, ensure_ascii=False)
        )


if __name__ == "__main__":
    main()
