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
    smart_trim: bool = False
    trim_head_frames: int = Field(default=6, ge=0, le=24)
    trim_tail_frames: int = Field(default=6, ge=0, le=24)
    j_l_cut_s: float = Field(default=0.0, ge=-1.5, le=1.5)
    film_grain: float = Field(default=0.0, ge=0.0, le=20.0)
    halation: bool = False


def plan(report, settings):
    timeline = report["timeline"]
    rate = {"original": 1, "calm": 0.94, "brisk": 1.12}[settings.pace]
    raw_shots = []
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
        src_start = cut["start_frame"]
        src_frames = cut["frames"]
        src_end = src_start + src_frames
        if settings.smart_trim and src_frames > 24:
            max_trim = max(0, src_frames - 18)
            head = min(settings.trim_head_frames, max_trim // 2)
            tail = min(settings.trim_tail_frames, max_trim - head)
            trim_start = src_start + head
            trim_end = src_end - tail
            target_dur = shot.get("target_duration")
            if target_dur is not None:
                desired = max(18, round(float(target_dur) * 24))
                if desired < (trim_end - trim_start):
                    trim_end = trim_start + desired
        else:
            trim_start, trim_end = src_start, src_end
        lead = shot.get("audio_lead_s")
        if lead is None or lead == 0:
            lead = settings.j_l_cut_s if i > 0 else 0.0
        raw_shots.append(
            {
                "shot": i + 1,
                "take": record["selected"],
                "score": take.get("score"),
                "source_start": trim_start,
                "source_end": trim_end,
                "orig_start": src_start,
                "orig_end": src_end,
                "audio_lead_s": round(float(lead), 3) if i > 0 else 0.0,
                "zoom": zoom,
                "size": size,
            }
        )

    trimmed_total = sum(s["source_end"] - s["source_start"] for s in raw_shots)
    total = max(1, round(trimmed_total / rate))
    scale = total / trimmed_total
    shots = []
    cursor = 0
    for s in raw_shots:
        seg_len = s["source_end"] - s["source_start"]
        start = round(cursor * scale)
        end = round((cursor + seg_len) * scale)
        cursor += seg_len
        entry = {
            "shot": s["shot"],
            "take": s["take"],
            "score": s["score"],
            "start": start,
            "end": end,
            "zoom": s["zoom"],
            "size": s["size"],
        }
        if settings.smart_trim or s["audio_lead_s"] != 0.0:
            entry["source_start"] = s["source_start"]
            entry["source_end"] = s["source_end"]
            entry["audio_lead_s"] = s["audio_lead_s"]
        shots.append(entry)

    lines = []
    for cue in (timeline.get("sound") or {}).get("lines", []):
        if settings.smart_trim:
            cue_frame = cue["start"] * 24
            mapped_start = cue["start"] * scale
            mapped_end = cue["end"] * scale
            for raw, out_s in zip(raw_shots, shots, strict=True):
                if raw["orig_start"] <= cue_frame < raw["orig_end"]:
                    offset_in_trimmed = max(0.0, cue_frame - raw["source_start"])
                    dur_s = (cue["end"] - cue["start"]) * scale
                    mapped_start = (out_s["start"] + offset_in_trimmed * scale) / 24
                    mapped_end = min(out_s["end"] / 24, mapped_start + dur_s)
                    break
            lines.append({**cue, "start": mapped_start, "end": max(mapped_start, mapped_end)})
        else:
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
    if settings.film_grain > 0:
        vf.append(f"noise=alls={settings.film_grain:g}:allf=t+u")
    if settings.halation:
        vf.append("vignette=angle=PI/7,eq=gamma=1.02")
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

    use_segmented = settings.smart_trim or any(
        s.get("audio_lead_s", 0.0) != 0.0 for s in edit["shots"]
    )
    trimmed_frames = sum(
        (s.get("source_end", s["end"]) - s.get("source_start", s["start"]))
        for s in edit["shots"]
    ) if use_segmented else original

    af = [] if trimmed_frames == total else [f"atempo={trimmed_frames / total:.9f}"]
    af += ["aresample=48000", "apad", f"atrim=end_sample={total * 2000}"]
    if settings.titles:
        af += [
            "afade=t=in:d=0.12",
            f"afade=t=out:st={max(0, total / 24 - 0.45)}:d=0.45",
        ]
    path = output / "film.mp4"
    if use_segmented:
        # Rebuild trimmed video & J/L-cut staggered audio in a single filter_complex graph.
        fc = []
        v_labels, a_labels = [], []
        out_cursor = 0
        for idx, s in enumerate(edit["shots"]):
            ss = s.get("source_start", s["start"])
            se = s.get("source_end", s["end"])
            seg_len = max(1, se - ss)
            lead = float(s.get("audio_lead_s", 0.0))
            fc.append(
                f"[0:v]trim=start_frame={ss}:end_frame={se},setpts=PTS-STARTPTS[sv{idx}]"
            )
            v_labels.append(f"[sv{idx}]")
            a_start_s = max(0.0, ss / 24 + (lead if lead < 0 else 0.0))
            a_end_s = min(original / 24, se / 24 + (lead if lead > 0 else 0.0))
            if a_end_s <= a_start_s:
                a_start_s, a_end_s = ss / 24, se / 24
            place_s = max(0.0, out_cursor / 24 + (lead if lead < 0 else 0.0))
            seg_dur_s = a_end_s - a_start_s
            fade_d = min(0.06, seg_dur_s / 4)
            delay_samples = round(place_s * 48000)
            fc.append(
                f"[0:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"atrim=start={a_start_s:.6f}:end={a_end_s:.6f},asetpts=PTS-STARTPTS,"
                f"afade=t=in:d={fade_d:.4f},afade=t=out:st={max(0.0, seg_dur_s - fade_d):.4f}:d={fade_d:.4f},"
                f"adelay={delay_samples}S:all=1[sa{idx}]"
            )
            a_labels.append(f"[sa{idx}]")
            out_cursor += seg_len
        fc.append(f"{''.join(v_labels)}concat=n={len(v_labels)}:v=1:a=0[vcat]")
        fc.append(
            f"{''.join(a_labels)}amix=inputs={len(a_labels)}:normalize=0,apad,"
            f"atrim=end_sample={trimmed_frames * 2000}[acat]"
        )
        # Recompute setpts ratio against trimmed_frames when pace != original
        seg_vf = []
        if total != trimmed_frames:
            seg_vf += [
                f"setpts=(PTS-STARTPTS)*{total}/{trimmed_frames}",
                "fps=24",
                "tpad=stop_mode=clone:stop=2",
                f"trim=end_frame={total}",
            ]
        # Skip the original-based setpts prefix from vf if present
        tail_vf = vf[4:] if (total != original and vf[:1] == [f"setpts=(PTS-STARTPTS)*{total}/{original}"]) else vf
        seg_vf += tail_vf
        fc.append(f"[vcat]{','.join(seg_vf) or 'null'}[vout]")
        fc.append(f"[acat]{','.join(af)}[aout]")
        cmd = [
            ffmpeg_path(),
            "-nostdin",
            "-v",
            "error",
            "-y",
            "-filter_complex_threads",
            "4",
            "-i",
            str(source.resolve()),
            "-filter_complex",
            ";".join(fc),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-map_chapters",
            "-1",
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
    else:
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
