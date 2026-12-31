"""Inspect FastH3 editable-token coverage before running a multi-seed replay."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np
import torch
from h3_local_repair import project_labels

from realizer.film_lsp_baseline import Shot
from realizer.film_lsp_eval import _local_file, _sha256
from realizer.film_lsp_review import _check_video


def coverage(labels, *, start, stop):
    grid, indices = project_labels(labels, start=start, stop=stop)
    _, rows, cols = grid.shape
    counts = torch.zeros(5, dtype=torch.long)
    frames = []
    background = 0
    for i in range(start, stop):
        # Count in source pixels, without expanding the packed grid to video size.
        target = (labels[i] == 1).reshape(rows, 32, cols, 32).sum((1, 3))
        winners = grid[indices[i]]
        by_label = torch.zeros_like(counts)
        by_label.scatter_add_(0, winners.long().flatten(), target.flatten())
        counts += by_label
        editable = int(by_label[1])
        # Editable tiles contain only target and background by construction.
        exposed = int((winners == 1).sum()) * 32 * 32 - editable
        background += exposed
        frames.append({
            "frame": i, "bin": int(indices[i]), "target_pixels": int(by_label.sum()),
            "editable_target_pixels": editable, "editable_background_pixels": exposed,
        })

    total, editable = int(counts.sum()), int(counts[1])
    if not total:
        status = "empty"
    elif not editable:
        status = "blocked"
    else:
        status = "full" if editable == total else "partial"
    return {
        "status": status,
        "grid_shape": list(grid.shape),
        "editable_tokens": int((grid == 1).sum()),
        "target_pixels": total,
        "editable_target_pixels": editable,
        "target_coverage": editable / total if total else None,
        "blocked_target_pixels": {
            "protected": int(counts[2]), "occluded": int(counts[3]),
            "outside_window": int(counts[4]),
        },
        "editable_background_pixels": background,
        "frames": frames,
    }


def preflight(plan):
    shot = Shot.model_validate_json(plan.read_bytes())
    seeds = {}
    shape = None
    for seed in shot.seeds:
        folder = plan.parent / str(seed)
        path = _local_file(folder / "labels.npy", "labels")
        reference = _local_file(folder / "reference.mkv", "reference")
        try:
            labels = np.load(path, mmap_mode="c", allow_pickle=False)
            if not isinstance(labels, np.ndarray) or labels.dtype != np.uint8:
                raise ValueError("expected uint8 labels.npy")
            if shape is not None and labels.shape != shape:
                raise ValueError("inconsistent clip dimensions or frame count")
            shape = labels.shape
            report = coverage(torch.from_numpy(labels), start=shot.start, stop=shot.stop)
            fps = _check_video(reference, shape)
            if not math.isclose(fps, shot.fps, abs_tol=1e-6):
                raise ValueError("unexpected frame rate")
        except (ValueError, EOFError, cv2.error) as exc:
            raise ValueError(f"{seed}: {exc}") from exc
        seeds[str(seed)] = {
            "reference_sha256": _sha256(reference), "labels_sha256": _sha256(path),
            **report,
        }
    return {"shot": shot.model_dump(), "shape": shape, "seeds": seeds}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("plan", type=Path)
    args = parser.parse_args()
    try:
        report = preflight(args.plan)
    except (ValueError, OSError) as exc:
        parser.error(str(exc))
    print(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
