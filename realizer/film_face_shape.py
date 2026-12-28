"""Check sustained changes in frontal facial proportions against a portrait."""

import argparse
import json
import math
from pathlib import Path

import cv2
import numpy as np

from .film_face_eval import weakest_run
from .film_identity import detector, images, solo_landmarks


def frontal_ratio(points):
    if points is None:
        return None
    left, right, nose = points[[33, 263, 1]]
    axis = right - left
    span = np.linalg.norm(axis)
    height = np.linalg.norm(points[10] - points[152])
    width = np.linalg.norm(points[234] - points[454])
    if span < 32 or height < 32 or width < 32 or axis[0] < 0.82 * span:
        return None
    yaw = (nose - (left + right) / 2) @ axis / (span * span)
    if not abs(yaw) <= 0.12 or not math.isfinite(width / height):
        return None
    return float(width / height)


def assess(reference, ratios, fps, limit):
    """Score complete half-second windows. Missing detections split runs."""
    if not math.isfinite(fps) or fps <= 0 or not 0 < limit <= 1:
        raise ValueError("invalid frame rate or face ratio limit")
    ids = [i for i, v in enumerate(ratios) if v is not None]
    result = {
        "frames": len(ratios),
        "frontal_frames": len(ids),
        "fps": fps,
        "limit": limit,
        "reference_ratio": reference,
        "status": "unverified",
        "frame_issues": [],
    }
    if reference is None or not ids:
        return result
    values = np.asarray([ratios[i] for i in ids])
    result["median_ratio"] = round(float(np.median(values)), 5)
    errors = np.abs(values / reference - 1)
    width = max(2, round(fps / 2))
    run = weakest_run(-errors, ids, 1, width)
    if run is None:
        return result
    start, end = run["start_frame"], run["last_sample_frame"]
    i = ids.index(start)
    error = float(errors[i : i + width].mean())
    result["worst_window"] = {
        "start_frame": start,
        "end_frame": end,
        "start_seconds": round(start / fps, 4),
        "end_seconds": round((end + 1) / fps, 4),
        "mean_error": round(error, 6),
    }
    if len(ids) * 2 >= len(ratios):
        result["status"] = "pass"
    if error > limit:
        result["status"] = "fail"
        result["frame_issues"].append(
            {
                "start_frame": start,
                "end_frame": end,
                "dimension": "face_shape",
                "evidence": f"Frontal face aspect deviation {error:.2%} exceeds {limit:.2%}",
                "correction": "identity",
                "repair_action": "Check head pose and expression. Preserve portrait proportions with a uniform crop or padding before retaking.",
            }
        )
    return result


def check_shape(portrait, video, limit):
    with detector() as reader:
        ref = frontal_ratio(solo_landmarks(next(images([portrait])), reader))
        cap = cv2.VideoCapture(str(video))
        try:
            if not cap.isOpened():
                raise ValueError(f"cannot read {video}")
            fps = cap.get(cv2.CAP_PROP_FPS)
            count = cap.get(cv2.CAP_PROP_FRAME_COUNT)
            ratios = []
            while True:
                ok, frame = cap.read()
                if not ok:
                    break
                rgb = cv2.cvtColor(frame, cv2.COLOR_BGR2RGB)
                ratios.append(frontal_ratio(solo_landmarks(rgb, reader)))
            if not ratios or (count > 0 and len(ratios) < int(count)):
                raise ValueError(f"incomplete video {video}")
            return assess(ref, ratios, fps, limit)
        finally:
            cap.release()


def write_report(path, results):
    """Link to local clips without copying or uploading them."""
    import os
    from html import escape
    from urllib.parse import quote

    labels = {"pass": "通过", "fail": "需复查", "unverified": "证据不足"}
    cards = []
    for result in results:
        source = Path(result["video"]).resolve()
        if path.resolve() == source:
            raise ValueError("report cannot overwrite video")
        url = quote(os.path.relpath(source, path.resolve().parent))
        status = result["status"]
        window = result.get("worst_window")
        controls = "<p>没有可连续评估的正脸片段</p>"
        if window:
            start = window["start_seconds"]
            end = window["end_seconds"]
            left = 100 * window["start_frame"] / result["frames"]
            width = (
                100
                * (window["end_frame"] + 1 - window["start_frame"])
                / result["frames"]
            )
            controls = f"""
            <div class="track"><i style="left:{left}%;width:{width}%"></i></div>
            <p>最大连续偏差 <strong>{window["mean_error"]:.2%}</strong></p>
            <button data-start="{start}" data-end="{end}">▶ 半速回放 {start:.2f}–{end:.2f} 秒</button>"""
        cards.append(f"""
        <article class="{status}"><header><b>{escape(source.name)}</b><span>{labels[status]}</span></header>
        <video controls playsinline preload="metadata" src="{url}"></video>
        {controls}
        <p>可比正脸 {result["frontal_frames"]} / {result["frames"]} 帧</p></article>""")
    write_page(
        path,
        cards,
        "脸型复查",
        "色条标出正脸宽高比偏差最大的连续半秒。偏差可能受表情、俯仰和镜头透视影响。",
    )


def write_page(path, cards, title, description):
    from html import escape

    path.write_text(
        """<!doctype html><html lang="zh"><meta charset="utf-8">
<meta name="viewport" content="width=device-width,initial-scale=1">
<title>Realizer · """
        + escape(title)
        + """</title>
<style>
body{margin:4vw auto;padding:0 4vw;max-width:1400px;background:#111519;color:#eff3f5;font:16px system-ui}
main{display:grid;grid-template-columns:repeat(auto-fit,minmax(min(100%,330px),1fr));gap:18px}
article{padding:18px;border-radius:15px;background:#1d242c;--ink:#83ddbd}
.fail{--ink:#ff9886}.unverified{--ink:#f3cb83}
header{display:flex;justify-content:space-between;gap:8px;margin-bottom:15px}
b{overflow-wrap:anywhere}span{white-space:nowrap}span,strong{color:var(--ink)}
video{display:block;width:100%;aspect-ratio:4/3;object-fit:contain;background:#090c10}
.track{height:6px;background:#3b4551;position:relative;margin:10px 0}
i{position:absolute;height:100%;background:var(--ink)}
button{margin:4px 2px; background:#303e4d;color:white;font:inherit;border:0;border-radius:8px;padding:10px 14px;cursor:pointer}
p{color:#bac6d2}strong{font-size:22px}
</style><h1>Realizer · """
        + escape(title)
        + """</h1>
<p>"""
        + escape(description)
        + """</p>
<main>"""
        + "".join(cards)
        + """</main>
<script>
for(const v of document.querySelectorAll('video')){
 v.onplay=()=>{for(const other of document.querySelectorAll('video'))if(other!==v)other.pause()};
 let stop=null;
 const reset=()=>{stop=null;v.playbackRate=1};
 v.onpause=reset;
 v.ontimeupdate=()=>{if(stop!==null && v.currentTime>=stop)v.pause()};
 for(const button of v.closest('article').querySelectorAll('button'))button.onclick=async()=>{

   stop=Number(button.dataset.end);v.currentTime=Number(button.dataset.start);
   v.playbackRate=0.5;
   try{await v.play()}catch{reset();button.textContent='请检查视频路径和浏览器解码支持'}
 };
}
</script></html>""",
        encoding="utf-8",
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("portrait", type=Path)
    parser.add_argument("videos", nargs="+", type=Path)
    parser.add_argument("--limit", type=float, default=0.12)
    parser.add_argument("--html", type=Path)
    args = parser.parse_args()
    results = [
        {"video": str(v), **check_shape(args.portrait, v, args.limit)}
        for v in args.videos
    ]
    if args.html:
        if args.html.suffix.lower() != ".html":
            parser.error("--html needs an .html file")
        write_report(args.html, results)
    print(json.dumps(results, indent=2))


if __name__ == "__main__":
    main()
