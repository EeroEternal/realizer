"""Select a face refiner across seeds using named, paired video takes."""

import argparse
import json
from pathlib import Path

from .film_face_eval import compare_many
from .film_identity_loss import select


def evaluate(references, trials, baseline):
    """Keep the baseline first for paired deltas, independent of JSON key order."""
    if (
        not references
        or len(trials) < 2
        or not all(isinstance(t, dict) for t in trials)
    ):
        raise ValueError("need references and at least two trial mappings")
    names = set(trials[0])
    if len(names) < 2 or baseline not in names or any(set(t) != names for t in trials):
        raise ValueError("each trial must have the same baseline and candidates")
    labels = [baseline, *sorted(names - {baseline})]
    batches = [[Path(t[name]).resolve() for name in labels] for t in trials]
    if len({p for batch in batches for p in batch}) != len(labels) * len(trials):
        raise ValueError("each take must use a distinct video path")

    reports = []
    for trial, paths in enumerate(batches):
        scores = compare_many(references, paths, stride=1, sface=True)
        for ref, report in zip(references, scores, strict=True):
            takes = []
            for label, path, take in zip(labels, paths, report["takes"], strict=True):
                if take["path"] != str(path):
                    raise ValueError("unexpected take order")
                takes.append({**take, "video": str(path), "path": label})
            reports.append(
                {**report, "trial": trial, "reference": str(ref), "takes": takes}
            )
    return {**select(reports), "reports": reports}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", required=True, action="append", type=Path)
    parser.add_argument("--baseline", required=True)
    parser.add_argument(
        "trials", nargs="+", type=Path, help="JSON mapping of candidate names to videos"
    )
    args = parser.parse_args()
    trials = []
    for path in args.trials:
        mapping = json.loads(path.read_text())
        if not isinstance(mapping, dict) or any(
            not name.strip() or not isinstance(video, str) or not video.strip()
            for name, video in mapping.items()
        ):
            parser.error(f"expected a mapping of names to video paths in {path}")
        trials.append({name: path.parent / video for name, video in mapping.items()})
    print(json.dumps(evaluate(args.reference, trials, args.baseline), indent=2))


if __name__ == "__main__":
    main()
