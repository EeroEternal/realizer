"""Local, full-speed review sheets for registered FastH3 comparisons."""

import json
from contextlib import ExitStack

import cv2
import numpy as np

from .film_lsp_media import encode_video, probe_video
from .film_lsp_eval import _regions, _sha256


def _panel(frame, title):
    panel = cv2.copyMakeBorder(frame, 24, 0, 0, 0, cv2.BORDER_CONSTANT)
    cv2.putText(panel, title if frame.shape[1] >= 160 else title[0],
                (6, 17), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (255, 255, 255), 1, cv2.LINE_AA)
    return panel


def _sheet(original, retake, local, mask, radius):
    overlay = original.copy()
    if mask is not None:
        regions = _regions(mask, radius)
        for name, color in (("target", (0, 0, 255)), ("boundary", (0, 255, 255)),
                            ("protected", (0, 255, 0)), ("occluded", (255, 0, 0))):
            overlay[regions[name]] = color
        overlay = cv2.addWeighted(original, 0.5, overlay, 0.5, 0)
    return cv2.vconcat([
        cv2.hconcat([_panel(original, "A Reference"), _panel(retake, "B Retake")]),
        cv2.hconcat([_panel(local, "C Local"), _panel(overlay, "D Mask")]),
    ])


def _render(folder, output, shot, runs, hashes):
    paths = [folder / f"{name}.mkv" for name in ("reference", "retake", "local")]
    labels = np.load(folder / "labels.npy", mmap_mode="r", allow_pickle=False)
    frames, height, width = labels.shape
    info = probe_video(paths[0], frames, shot["fps"])
    for path in paths[1:]:
        probe_video(path, frames, shot["fps"])
    with ExitStack() as stack:
        readers = [cv2.VideoCapture(str(path.absolute())) for path in paths]
        for reader in readers:
            stack.callback(reader.release)
        with encode_video(paths[0], output, info.rate, 2 * width, 2 * (height + 24)) as stream:
            for i, mask in enumerate(labels):
                images = [reader.read()[1] for reader in readers]
                if any(im is None or im.shape != (height, width, 3) for im in images):
                    raise ValueError(f"invalid screening frame {i}")
                active = shot["start"] <= i < shot["stop"]
                sheet = _sheet(*images, mask if active else None, shot["radius"])
                stream.write(memoryview(sheet).cast("B"))
    if probe_video(output, frames, shot["fps"]).tracks != info.tracks:
        raise ValueError("reference audio track count changed")
    for path in [*paths, folder / "labels.npy"]:
        expected = (runs[path.stem]["candidate_sha256"] if path.stem in ("retake", "local")
                    else hashes[f"{folder.name}/{path.name}"])
        if _sha256(path) != expected:
            raise ValueError(f"screening input changed: {path}")
    return {"file": output.name, "sha256": _sha256(output), "audio_tracks": info.tracks}


def export_screening(root, destination, report):
    """Create a new directory only. Publish its manifest after all seeds pass."""
    destination.mkdir()
    created = []
    try:
        entries = {}
        for seed, runs in report["results"].items():
            path = destination / f"{seed}.mkv"
            created.append(path)
            entries[seed] = _render(root / seed, path, report["shot"], runs, report["sha256"])
        manifest = destination / "comparison.json"
        created.append(manifest)
        result = {**report, "screening": entries}
        manifest.write_text(json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False),
                            encoding="utf-8")
        return result
    except BaseException:
        for path in created:
            path.unlink(missing_ok=True)
        destination.rmdir()
        raise
