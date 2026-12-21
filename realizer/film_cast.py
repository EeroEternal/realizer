"""Build a portable actor profile from the selected solo shots in a Film Studio master."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
from PIL import Image

from .film_project import ActorProfile, View
from .media import MediaError


def sample_frames(report: dict, actor: str):
    if report["status"] != "complete" or actor not in report["project"]["actors"]:
        raise ValueError("a completed project and known actor are required")
    timeline = report["timeline"]
    start = 0
    for number, (shot, result, cut) in enumerate(
        zip(report["project"]["shots"], report["shots"], timeline["cuts"], strict=True), 1
    ):
        count = cut["frames"]
        if cut["start_frame"] != start or count <= 0:
            raise ValueError("invalid cut timeline")
        if list(shot["cast"]) == [actor]:
            selected = [t["name"] for t in result["takes"] if t["status"] == "selected"]
            if len(selected) != 1 or selected[0] != result.get("selected"):
                raise ValueError(f"shot {number} has no unique selected take")
            # Stay inside each cut even for very short imported clips.
            n = min(6, count)
            for i in range(n):
                yield number, selected[0], start + (2 * i + 1) * count // (2 * n)
        start += count
    if timeline["frames"] != start:
        raise ValueError("timeline duration mismatch")


def face_view(face: np.ndarray, width: int, height: int) -> View | None:
    """Estimate the screen direction from nose offset relative to the eye line."""
    x, y, w, h = face[:4]
    if w < 0.15 * width or min(x, y) < 0 or x + w > width or y + h > height:
        return None
    left, right, nose = face[4:10].reshape(3, 2)
    axis = right - left
    if axis[0] < 30 or abs(axis[1]) > axis[0] * 0.4:
        return None
    offset = float((nose - (left + right) / 2) @ axis / (axis @ axis))
    if abs(offset) <= 0.11:
        return "front"
    if abs(offset) < 0.16:
        return None
    return "screen_left" if offset < 0 else "screen_right"


def build_profile(report_path: Path, actor: str, model: Path, out: Path) -> Path:
    try:
        import cv2
    except ImportError as exc:
        raise MediaError("install the cast extra to use realizer-cast") from exc
    if not model.is_file():
        raise FileNotFoundError(model)

    report = json.loads(report_path.read_bytes())
    samples = list(sample_frames(report, actor))
    if not samples:
        raise MediaError("no selected solo shots for this actor")
    if out.exists():
        raise FileExistsError(out)
    video = report_path.with_name("master.mp4")
    capture = cv2.VideoCapture(str(video))
    best = {}
    try:
        timeline = report["timeline"]
        if (
            not capture.isOpened()
            or capture.get(cv2.CAP_PROP_FRAME_COUNT) != timeline["frames"]
            or abs(capture.get(cv2.CAP_PROP_FPS) - timeline["fps"]) > 0.01
        ):
            raise MediaError("master.mp4 missing or incompatible with report timeline")
        width = int(capture.get(cv2.CAP_PROP_FRAME_WIDTH))
        height = int(capture.get(cv2.CAP_PROP_FRAME_HEIGHT))
        if (width, height) != (report["master"]["width"], report["master"]["height"]):
            raise MediaError("master dimensions do not match report")
        scale = min(1.0, 640 / max(width, height))
        size = (round(width * scale), round(height * scale))
        detector = cv2.FaceDetectorYN.create(str(model), "", size, 0.80)
        for number, take, index in samples:
            if not capture.set(cv2.CAP_PROP_POS_FRAMES, index):
                raise MediaError(f"cannot seek frame {index}")
            ok, frame = capture.read()
            if not ok:
                raise MediaError(f"cannot decode frame {index}")
            small = cv2.resize(frame, size, interpolation=cv2.INTER_AREA)
            faces = detector.detect(small)[1]
            if faces is None or len(faces) != 1 or faces[0][-1] < 0.9:
                continue
            face = faces[0]
            view = face_view(face, *size)
            if not view:
                continue
            x, y, w, h = face[:4].astype(int)
            gray = cv2.cvtColor(small[y : y + h, x : x + w], cv2.COLOR_BGR2GRAY)
            if not 35 <= gray.mean() <= 220:
                continue
            detail = float(cv2.Laplacian(cv2.resize(gray, (128, 128)), cv2.CV_64F).var())
            if detail < 15 or (view in best and best[view][0] >= detail):
                continue
            evidence = {
                "shot": number,
                "take": take,
                "frame": index,
                "detail": round(detail, 2),
                "detection": round(float(face[-1]), 4),
            }
            best[view] = (detail, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)), evidence)
    except cv2.error as exc:
        raise MediaError(f"YuNet processing failed: {exc}") from exc
    finally:
        capture.release()
    if not best:
        raise MediaError("no usable single-face samples, choose clear solo close-ups")
    out.mkdir(parents=True)
    source = report["project"]["actors"][actor]
    views = {}
    evidence = {}
    for view, (_, image, info) in best.items():
        views[view] = f"{view}.jpg"
        image.save(out / views[view], quality=96)
        evidence[view] = info
    profile = {"appearance": source["appearance"], "costume": source.get("costume", ""), "views": views}
    ActorProfile.model_validate(profile, context={"base": out.resolve()})
    for filename, payload in (("samples.json", evidence), ("actor.json", profile)):
        (out / filename).write_text(
            json.dumps(payload, ensure_ascii=False, indent=2) + "\n", encoding="utf8"
        )
    return out / "actor.json"


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("report", type=Path)
    cli.add_argument("--actor", required=True)
    cli.add_argument("--model", required=True, type=Path, help="YuNet ONNX model")
    cli.add_argument("--out", required=True, type=Path)
    args = cli.parse_args()
    try:
        print(build_profile(args.report, args.actor, args.model, args.out))
    except (ValueError, MediaError, OSError, KeyError) as exc:
        cli.error(str(exc))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
