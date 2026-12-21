"""Non-destructive finishing of a selected, mixed 24 fps studio master."""

from __future__ import annotations

import math
import subprocess
import textwrap
from pathlib import Path
from typing import Literal

from pydantic import Field

from .film_project import Spec
from .media import MediaError, ffmpeg_path


class Finish(Spec):
    pace: Literal["original", "calm", "brisk"] = "original"
    framing: Literal["original", "auto"] = "auto"
    transition: Literal["cut", "black", "white"] = "black"
    grade: Literal["original", "amber", "cool", "mono"] = "amber"
    titles: bool = True
    credits: str = Field(default="REALIZER", max_length=80)
    subtitles: bool = True


def plan(report, settings):
    timeline = report["timeline"]
    rate = {"original": 1, "calm": 0.94, "brisk": 1.12}[settings.pace]
    total = round(timeline["frames"] / rate)
    scale = total / timeline["frames"]
    shots = []
    previous = None
    for i, (cut, shot, record) in enumerate(
        zip(timeline["cuts"], report["project"]["shots"], report["shots"], strict=True)
    ):
        lens = shot["camera"]["lens_mm"]
        size = "wide" if lens < 35 else "medium" if lens < 80 else "close"
        closer = settings.framing == "auto" and size == previous
        zoom = (1.06 if size == "close" else 1.13) if closer else 1
        previous = None if closer else size
        take = next(t for t in record["takes"] if t["name"] == record["selected"])
        start = cut["start_frame"]
        shots.append(
            {
                "shot": i + 1,
                "take": record["selected"],
                "score": take.get("score"),
                "start": round(start * scale),
                "end": round((start + cut["frames"]) * scale),
                "zoom": zoom,
                "size": size,
            }
        )
    lines = []
    for cue in (timeline.get("sound") or {}).get("lines", []):
        lines.append({**cue, "start": cue["start"] * scale, "end": cue["end"] * scale})
    return {
        "frames": total,
        "fps": 24,
        "shots": shots,
        "lines": lines,
        "settings": settings.model_dump(),
    }


def clock(seconds):
    minutes, cs = divmod(round(seconds * 100), 6000)
    hours, minute = divmod(minutes, 60)
    return f"{hours}:{minute:02}:{cs // 100:02}.{cs % 100:02}"


def caption(text, limit):
    # No script overrides, line breaks or drawing commands from project text.
    text = " ".join(text.split()).translate(
        str.maketrans({"\\": "＼", "{": "｛", "}": "｝"})
    )
    return r"\N".join(textwrap.wrap(text, width=limit))


def lettering(folder: Path, title, edit, w, h):
    from .film_sound import stamp

    settings = edit["settings"]
    seconds = edit["frames"] / 24
    width = round(720 * w / h)
    ass = [
        "[Script Info]",
        "ScriptType: v4.00+",
        f"PlayResX: {width}",
        "PlayResY: 720",
        "ScaledBorderAndShadow: yes",
        "WrapStyle: 2",
        "[V4+ Styles]",
        (
            "Format: Name, Fontname, Fontsize, PrimaryColour, SecondaryColour, OutlineColour, BackColour, "
            "Bold, Italic, Underline, StrikeOut, ScaleX, ScaleY, Spacing, Angle, BorderStyle, Outline, "
            "Shadow, Alignment, MarginL, MarginR, MarginV, Encoding"
        ),
        "[Events]",
        "Format: Layer, Start, End, Style, Name, MarginL, MarginR, MarginV, Effect, Text",
    ]

    def event(start, end, name, text, size, align, color, spacing, fade, margin):
        ass.insert(
            ass.index("[Events]"),
            f"Style: {name},Noto Sans CJK SC,{size},&H00{color},&H00FFFFFF,"
            f"&H70100D09,&H80100D09,0,0,0,0,100,100,{spacing},0,1,1.6,2,{align},"
            f"{round(width * 0.07)},{round(width * 0.07)},{margin},1",
        )
        limit = max(4, int(width * 0.86 / (size + spacing)))
        content = caption(text, limit)
        ass.append(
            f"Dialogue: 0,{clock(start)},{clock(end)},{name},,0,0,0,,"
            + rf"{{\fad({fade},{fade})}}"
            + content
        )

    if settings["titles"]:
        event(
            0,
            min(seconds * 0.44, 2.55),
            "Opening",
            title[:100],
            54,
            7,
            "D6EAF9",
            6,
            370,
            96,
        )
        if settings["credits"]:
            event(
                max(seconds * 0.56, seconds - 2.15),
                seconds,
                "End",
                settings["credits"],
                33,
                9,
                "D6EAF9",
                3,
                340,
                100,
            )
    srt = []
    for i, line in enumerate(edit["lines"], 1):
        start, end = line["start"], line["end"]
        words = " ".join(line["text"].split())
        srt.append(
            f"{i}\n{stamp(start)} --> {stamp(end)}\n{line['actor']}：{words}\n\n"
        )
        if settings["subtitles"]:
            event(start, end, f"Line{i}", words, 42, 2, "F4F8FC", 1, 65, 52)
    if srt:
        (folder / "dialogue.srt").write_text("".join(srt), encoding="utf8")
    (folder / "titles.ass").write_text("\n".join(ass) + "\n", encoding="utf8")


def finish(source, output, report, settings):
    from .studio import inspect_clip

    edit = plan(report, settings)
    w, h = report["master"]["width"], report["master"]["height"]
    lettering(output, report["project"]["title"], edit, w, h)
    total = edit["frames"]
    original = report["timeline"]["frames"]
    vf = []
    if total != original:
        vf += [
            f"setpts=(PTS-STARTPTS)*{total}/{original}",
            "fps=24",
            "tpad=stop_mode=clone:stop=2",
            f"trim=end_frame={total}",
        ]
    zooms = [
        f"{s['zoom'] - 1:.2f}*between(in,{s['start']},{s['end'] - 1})"
        for s in edit["shots"]
        if s["zoom"] > 1
    ]
    if zooms:
        vf.append(
            "zoompan=z='1+"
            + "+".join(zooms)
            + f"':x='iw/2-iw/zoom/2':y='ih/2-ih/zoom/2':d=1:s={w}x{h}:fps=24"
        )
    if settings.grade != "original":
        vf.append(
            {
                "amber": "eq=contrast=1.035:saturation=0.95:gamma=1.04,colorbalance=rs=-0.022:bs=0.037:rh=0.055:bh=-0.055",
                "cool": "eq=contrast=1.05:saturation=0.85,colorbalance=rm=-0.04:bm=0.065",
                "mono": "hue=s=0,eq=contrast=1.08",
            }[settings.grade]
        )
    if settings.transition != "cut":
        color = settings.transition
        for shot in edit["shots"][1:]:
            n = shot["start"]
            vf += [
                f"fade=t=out:s={n - 7}:n=6:c={color}:enable='between(n,{n - 7},{n - 1})'",
                f"fade=t=in:s={n}:n=6:c={color}:enable='between(n,{n},{n + 6})'",
            ]
    if settings.titles:
        vf += ["fade=in:s=0:n=9", f"fade=out:s={total - 14}:n=13"]
    if settings.titles or (settings.subtitles and edit["lines"]):
        vf.append("ass=titles.ass")
    af = [] if original == total else [f"atempo={original / total:.9f}"]
    af += ["aresample=48000", "apad", f"atrim=end_sample={total * 2000}"]
    if settings.titles:
        af += [
            "afade=t=in:d=0.12",
            f"afade=t=out:st={max(0, total / 24 - 0.45)}:d=0.45",
        ]
    path = output / "film.mp4"
    cmd = [
        ffmpeg_path(),
        "-nostdin",
        "-v",
        "error",
        "-y",
        "-filter_threads",
        "4",
        "-i",
        str(source.resolve()),
        "-map",
        "0:v:0",
        "-map",
        "0:a:0",
        "-map_chapters",
        "-1",
        "-vf",
        ",".join(vf) or "null",
        "-af",
        ",".join(af),
        "-c:v",
        "libx264",
        "-threads",
        "6",
        "-preset",
        "fast",
        "-crf",
        "17",
        "-pix_fmt",
        "yuv420p",
        "-c:a",
        "aac",
        "-b:a",
        "224k",
        "-movflags",
        "+faststart",
        path.name,
    ]
    result = subprocess.run(
        cmd, check=False, cwd=output, capture_output=True, text=True
    )
    if result.returncode:
        raise MediaError(result.stderr[-900:])
    check = inspect_clip(path, name="edited", allow_static=True)
    if not check.passed or not math.isclose(
        check.video_duration_s, total / 24, abs_tol=0.025
    ):
        raise MediaError("剪辑版音画或时长检查失败")
    return edit
