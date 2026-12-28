"""Select an experimental refiner on decoded validation takes, baseline first."""

import argparse
import json
from pathlib import Path

from .film_face_eval import compare_many


def identity_loss(take):
    """Cosine distance including the lower tail and the worst half second."""
    return 1 - (
        0.5 * take["appearance_median"]
        + 0.25 * take["appearance_p10"]
        + 0.25 * take["weakest_run"]["mean"]
    )


def select(reports):
    """Optimize the worst reference-relative loss. Insufficient evidence keeps baseline."""
    if not reports:
        raise ValueError("reference reports required")
    paths = [t["path"] for t in reports[0]["takes"]]
    if len(paths) < 2 or len(set(paths)) != len(paths):
        raise ValueError("need a baseline and distinct candidates")
    for r in reports:
        if r["encoder"] != "sface-2021dec" or [t["path"] for t in r["takes"]] != paths:
            raise ValueError("expected aligned SFace reports")
        if r["matched"] < max(12, 0.5 * r["sampled"]) or any(
            not t.get("weakest_run") for t in r["takes"]
        ):
            return {"selected": paths[0], "reason": "insufficient matched faces"}
    ranking = []
    for i, path in enumerate(paths):
        pairs = [(r["takes"][0], r["takes"][i]) for r in reports]
        worst = max(identity_loss(t) - identity_loss(b) for b, t in pairs)
        eligible = all(
            t["detected"] >= b["detected"]
            and t["paired_delta_median"] >= 0
            and t["appearance_p10"] >= b["appearance_p10"]
            and t["sharpness_median"] >= b["sharpness_median"]
            for b, t in pairs
        )
        ranking.append(
            {"path": path, "eligible": eligible, "worst_loss_delta": round(worst, 6)}
        )
    best = min(
        (r for r in ranking if r["eligible"]), key=lambda r: r["worst_loss_delta"]
    )
    return {"selected": best["path"], "ranking": ranking}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, action="append", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    args = parser.parse_args()
    reports = [
        {"reference": str(ref), **report}
        for ref, report in zip(
            args.reference,
            compare_many(args.reference, args.videos, stride=1, sface=True),
            strict=True,
        )
    ]
    print(json.dumps({**select(reports), "reports": reports}, indent=2))


if __name__ == "__main__":
    main()
