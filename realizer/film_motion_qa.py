"""Localize motion and framing problems in a continuous full-body profile walk."""

import argparse
import itertools
import json
from pathlib import Path

import cv2
import numpy as np

from .film_camera_eval import estimate_step
from .film_gait import analyze
from .film_sound import models


def framing(poses):
    if len(poses) != 1:
        return None, None
    body = poses[0]
    visible = [i for i, p in enumerate(body) if min(p.visibility, p.presence) >= 0.55]
    if not any(i in visible for i in (23, 24)):
        return None, None
    xs = [body[i].x for i in visible]
    feet = [body[i].y for i in (29, 30, 31, 32) if i in visible]
    return (min(xs) - 0.06, max(xs) + 0.06), 1 - max(feet) if feet else None


def camera_step(previous, current, span):
    """Estimate background displacement at the image center, excluding the walker."""
    if span is None:
        return None
    h, w = previous.shape
    mask = np.full_like(previous, 255)
    mask[:, max(0, int(span[0] * w)) : min(w, int(span[1] * w) + 1)] = 0
    try:
        matrix, fraction = estimate_step(previous, current, mask)
    except ValueError:
        return None
    if fraction < 0.5:
        return None
    center = np.array([w / 2, h / 2, 1.0])
    delta = (matrix @ center - center[:2]) / [w, h]
    return delta.tolist()


def collect(video, model):
    rows = []
    previous = span = None

    def observe(frame, poses):
        nonlocal previous, span
        h, w = frame.shape[:2]
        gray = cv2.cvtColor(
            cv2.resize(frame, (672, round(672 * h / w)), interpolation=cv2.INTER_AREA),
            cv2.COLOR_BGR2GRAY,
        )
        bounds, margin = framing(poses)
        row = {"margin": margin, "step": None, "change": None}
        if previous is not None:
            row["change"] = float(cv2.absdiff(previous, gray).mean())
            row["step"] = camera_step(previous, gray, span)
        rows.append(row)
        previous, span = gray, bounds

    return analyze(video, model, observe=observe), rows


def ranges(flags, minimum):
    start = None
    for i, flag in enumerate([*flags, False]):
        if flag and start is None:
            start = i
        if not flag and start is not None:
            if i - start >= minimum:
                yield start, i - 1
            start = None


def assess(gait, rows, expected="manual"):
    fps = gait["fps"]
    n = len(rows)
    if n != gait["frames"] or n < 2 or not 5 <= fps <= 120:
        raise ValueError("expected matching frame counts at 5–120 fps")
    issues = []

    def mark(kind, start, end):
        issues.append({"kind": kind, "start_frame": start, "end_frame": end})

    hold = max(2, round(fps * 0.25))
    margins = [r["margin"] for r in rows]
    usable = [m for m in margins if m is not None]
    for i, j in ranges([m is not None and m < 0.02 for m in margins], hold):
        mark("foot_edge", i, j)
    changes = [r["change"] for r in rows]
    for i, j in ranges([x is not None and x < 0.65 for x in changes], hold):
        mark("freeze", max(0, i - 1), j)
    crossings = gait["crossings"]
    if len(crossings) >= 4 and gait["visible_frames"] >= 0.6 * n:
        median = np.median(np.diff(crossings))
        for a, b in itertools.pairwise(crossings):
            if (
                not 0.18 * fps <= b - a <= 1.25 * fps
                or not 0.5 * median <= b - a <= 1.7 * median
            ):
                mark("stride", a, b)
    steps = [r["step"] for r in rows]
    valid = [s for s in steps if s is not None]
    reliable = len(valid) >= 0.8 * (n - 1)
    typical = np.median(valid, axis=0) if valid else None
    contrast = np.median([v for v in changes if v is not None])
    for i in range(1, n):
        if (
            reliable
            and steps[i] is not None
            and np.linalg.norm(steps[i] - typical) > 0.035
        ):
            mark("jump", i - 1, i)
        elif steps[i] is None and reliable and changes[i] > max(15, 2.5 * contrast):
            mark("lost_track", i - 1, i)
    dx = float(typical[0] * fps) if reliable else None
    if (
        dx is not None
        and expected in ("left", "right")
        and abs(dx) > 0.02
        and (dx > 0) != (expected == "left")
    ):
        mark("direction", 0, n - 1)
    missing = []
    if gait["status"] == "inconclusive":
        missing.append("gait")
    if not reliable or (expected != "manual" and abs(dx) <= 0.02):
        missing.append("camera")
    if len(usable) < 0.6 * n:
        missing.append("framing")
    return {
        "status": "review" if issues else "unverified" if missing else "clear",
        "gait": gait,
        "frames": n,
        "expected": expected,
        "missing": missing,
        "camera_frames": len(valid),
        "background_dx_per_second": dx,
        "foot_frames": len(usable),
        "median_margin": float(np.median(usable)) if usable else None,
        "issues": sorted(issues, key=lambda x: x["start_frame"]),
    }


def inspect_walk(video, expected="manual"):
    return assess(*collect(video, models() / "pose.task"), expected=expected)


def write_report(path, results):
    import os
    from html import escape
    from urllib.parse import quote

    from .film_face_shape import write_page

    labels = {"review": "需复查", "unverified": "证据不足", "clear": "未检出异常"}
    kinds = {
        "freeze": "画面停顿",
        "foot_edge": "脚部贴边",
        "jump": "画面突跳",
        "lost_track": "画面突变并失去跟踪",
        "direction": "横移方向相反",
        "stride": "步间隔异常",
    }
    names = {"camera": "运镜", "gait": "步态", "framing": "构图"}
    cards = []
    for row in results:
        source = Path(row["video"]).resolve()
        if source == path.resolve():
            raise ValueError("report cannot overwrite video")
        url = quote(os.path.relpath(source, path.resolve().parent))
        gait = row["gait"]
        fps = gait["fps"]
        status = row["status"]
        flow = row["background_dx_per_second"]
        margin = row["median_margin"]
        speed = gait.get("steps_per_minute")
        direction = "无法测量" if flow is None else f"{flow:+.1%} 画宽/秒"
        space = "无法测量" if margin is None else f"{margin:.1%}"
        buttons = []
        for item in row["issues"]:
            start, end = item["start_frame"], item["end_frame"]
            a = max(0, start / fps - 0.35)
            b = min(gait["frames"] / fps, (end + 1) / fps + 0.35)
            buttons.append(
                f'<button data-start="{a}" data-end="{b}">▶ {kinds[item["kind"]]} · {start}–{end} 帧</button>'
            )
        missing = "、".join(names[k] for k in row["missing"])
        cards.append(f"""
        <article class="{"fail" if status == "review" else status}"><header><b>{escape(source.name)}</b><span>{labels[status]}</span></header>
        <video style="aspect-ratio:16/9" controls playsinline preload="metadata" src="{url}"></video>
        <p>步频 <strong>{speed if speed is not None else "—"}</strong> 步/分</p>
        <p>背景横移 {direction} · 脚下留白 {space}</p>
        {f"<p>证据不足 · {missing}</p>" if missing else ""}
        {"".join(buttons)}</article>""")
    write_page(
        path,
        cards,
        "步态与运镜复查",
        "适用于单人侧面全身行走。背景向左为负，脚下留白取中位数。点击问题区间可半速回放。道具与场景年代需另行检查。",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("videos", type=Path, nargs="+")
    parser.add_argument(
        "--track", choices=["manual", "right", "left"], default="manual"
    )
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.html and args.html.suffix.lower() != ".html":
        parser.error("--html needs an .html file")
    results = [{"video": str(v), **inspect_walk(v, args.track)} for v in args.videos]
    if args.html:
        write_report(args.html, results)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
