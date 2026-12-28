"""Opt-in diagnostics for one visible performer with an explicit mouth cue."""

import argparse
import json
from pathlib import Path

import numpy as np

from .film_face_eval import weakest_run
from .film_performance import analyze
from .film_sound import models
from .film_visemes import lip_geometry


def closed_mouth(gaps, fps, limit=0.12):
    ids = [i for i, x in enumerate(gaps) if x is not None]
    result = {
        "mode": "closed_mouth",
        "status": "unverified",
        "frames": len(gaps),
        "visible": len(ids),
        "limit": limit,
        "frame_issues": [],
    }
    width = max(2, round(fps * 0.25))
    run = weakest_run([-gaps[i] for i in ids], ids, 1, width)
    if not run:
        return result
    start, end = run["start_frame"], run["last_sample_frame"]
    mean = float(np.mean(gaps[start : end + 1]))
    result["peak_gap"] = {
        "start_frame": start,
        "end_frame": end,
        "mean": round(mean, 5),
    }
    if mean > limit:
        result["status"] = "fail"
        result["frame_issues"].append(
            {
                "start_frame": start,
                "end_frame": end,
                "dimension": "mouth_open",
                "correction": "acting",
                "evidence": f"Mean lip gap / mouth width {mean:.1%} exceeds closed-mouth limit {limit:.1%}",
                "repair_action": "Keep lips gently closed while retaining natural gaze and facial movement.",
            }
        )
    elif len(ids) >= 0.8 * len(gaps):
        result["status"] = "pass"
    return result


def dialogue_verdict(score):
    full = score.get("full", {})
    lag = full.get("candidate_ms")
    verified = (
        full.get("status") == "candidate"
        and full.get("shift_check") == "consistent"
        and lag is not None
    )
    return {
        "mode": "dialogue",
        "status": ("review" if abs(lag) > 100 else "near_zero")
        if verified
        else "unverified",
        "audio_lag_ms": lag if verified else None,
        "shift_check": full.get("shift_check"),
        "frame_issues": [],
    }


def load_syncnet():
    import torch
    from SyncNetModel import S

    model = S().eval()
    model.load_state_dict(
        torch.load(models() / "syncnet_v2.model", map_location="cpu", weights_only=True)
    )
    return model


def inspect_acting(video, mode, *, model=None, has_audio=True):
    from .film_syncnet import MissingDialogue, score

    if mode not in ("closed_mouth", "dialogue"):
        raise ValueError("unknown performance cue")
    talking = mode == "dialogue"
    report = analyze(
        video, models() / "face.task", lips=not talking, face_boxes=talking
    )
    if talking:
        scores = {}
        if has_audio and report["frames"] / report["fps"] >= 1.6:
            try:
                scores = score(
                    video,
                    report,
                    model if model is not None else load_syncnet(),
                    controls=True,
                    radius=12,
                )
            except MissingDialogue:
                scores = {"status": "missing"}
        result = dialogue_verdict(scores)
    else:
        gaps = []
        for sample in report["samples"]:
            geometry = lip_geometry(
                sample.get("lips"),
                report["width"],
                report["height"],
                for_patch=False,
                min_width=24,
            )
            gaps.append(max(0.0, geometry[2]) if geometry is not None else None)
        result = closed_mouth(gaps, report["fps"])
    return {
        **result,
        "frames": report["frames"],
        "fps": report["fps"],
        "motion": report["motion"],
    }


def write_report(path, results):
    import os
    from html import escape
    from urllib.parse import quote

    from .film_face_shape import write_page

    labels = {
        "fail": "需重拍",
        "pass": "闭嘴通过",
        "review": "需复听",
        "near_zero": "接近同步",
        "unverified": "证据不足",
    }
    cards = []
    for row in results:
        source = Path(row["video"]).resolve()
        if source == path.resolve():
            raise ValueError("report cannot overwrite video")
        url = quote(os.path.relpath(source, path.resolve().parent))
        status = row["status"]
        color = "fail" if status in ("fail", "review") else status
        controls = ""
        if row["mode"] == "closed_mouth":
            gap = row.get("peak_gap")
            if gap:
                start = gap["start_frame"] / row["fps"]
                end = (gap["end_frame"] + 1) / row["fps"]
                controls = f"""
                <p>最大持续唇距占嘴宽 <strong>{gap["mean"]:.1%}</strong></p>
                <button data-start="{start}" data-end="{end}">▶ 口型 {start:.2f} 秒</button>"""
            else:
                controls = "<p>缺少连续可测的嘴部画面</p>"
        else:
            lag = row["audio_lag_ms"]
            controls = (
                f"<p>估计声音偏移 <strong>{lag:+d} ms</strong></p>"
                if lag is not None
                else "<p>音画偏移无法确认</p>"
            )
        smile = row["motion"].get("smile", {}).get("largest_change")
        if smile:
            a = max(0, smile["start_s"] - 0.25)
            b = min(row["frames"] / row["fps"], smile["end_s"] + 0.25)
            controls += f"""<button data-start="{a}" data-end="{b}">▶ 笑容变化 {smile["start_s"]:.2f} 秒</button>"""
        cards.append(f"""
        <article class="{color}"><header><b>{escape(source.name)}</b><span>{labels[status]}</span></header>
        <video controls playsinline preload="metadata" src="{url}"></video>
        {controls}</article>""")
    write_page(
        path,
        cards,
        "表演与口型复查",
        "按钮半速回放局部动作。原声请用播放器正常播放。正值表示声音滞后，负值表示声音提前。笑容变化只供观察。",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--closed-mouth", nargs="+", type=Path, default=[])
    parser.add_argument("--dialogue", nargs="+", type=Path, default=[])
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    if args.html and args.html.suffix.lower() != ".html":
        parser.error("--html needs an .html file")
    if not args.closed_mouth and not args.dialogue:
        parser.error("provide a closed-mouth or dialogue clip")
    model = load_syncnet() if args.dialogue else None
    results = []
    for mode, paths in [
        ("closed_mouth", args.closed_mouth),
        ("dialogue", args.dialogue),
    ]:
        for path in paths:
            results.append(
                {"video": str(path), **inspect_acting(path, mode, model=model)}
            )
    if args.html:
        write_report(args.html, results)
    print(json.dumps(results, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
