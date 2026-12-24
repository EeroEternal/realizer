"""Export a completed Studio project as an NLE-ready ZIP bundle (clips + CMX 3600 EDL + SRT)."""

from __future__ import annotations

import io
import json
import zipfile
from typing import Any

from .project_store import ProjectStore
from .projects import Project, ProjectConflict


def _smpte(seconds: float, fps: int = 24) -> str:
    total_frames = max(0, round(seconds * fps))
    frames = total_frames % fps
    total_seconds = total_frames // fps
    secs = total_seconds % 60
    total_minutes = total_seconds // 60
    mins = total_minutes % 60
    hours = total_minutes // 60
    return f"{hours:02d}:{mins:02d}:{secs:02d}:{frames:02d}"


def _srt_time(seconds: float) -> str:
    ms = max(0, round(seconds * 1000))
    hours, rem = divmod(ms, 3_600_000)
    minutes, rem = divmod(rem, 60_000)
    secs, millis = divmod(rem, 1000)
    return f"{hours:02d}:{minutes:02d}:{secs:02d},{millis:03d}"


def build_edl(title: str, entries: list[dict[str, Any]], fps: int = 24) -> str:
    """Build a standard CMX 3600 EDL readable by Premiere Pro, DaVinci Resolve, and FCP."""
    lines = [f"TITLE: {title}", "FCM: NON-DROP FRAME", ""]
    rec_cursor = 0.0
    for idx, entry in enumerate(entries, 1):
        dur = max(0.04, float(entry["duration_s"]))
        src_in = _smpte(0.0, fps)
        src_out = _smpte(dur, fps)
        rec_in = _smpte(rec_cursor, fps)
        rec_out = _smpte(rec_cursor + dur, fps)
        reel = f"SH{idx:03d}"
        lines.append(f"{idx:03d}  {reel:<8s} V     C        {src_in} {src_out} {rec_in} {rec_out}")
        lines.append(f"* FROM CLIP NAME: {entry['clip_name']}")
        if entry.get("beat"):
            lines.append(f"* COMMENT: {entry['beat']}")
        lines.append("")
        rec_cursor += dur
    return "\n".join(lines)


def build_srt(entries: list[dict[str, Any]]) -> str:
    """Build an SRT subtitle file from shot dialogues aligned to the timeline."""
    blocks: list[str] = []
    cue = 1
    cursor = 0.0
    for entry in entries:
        dur = max(0.04, float(entry["duration_s"]))
        dialogues = [d.strip() for d in (entry.get("dialogue") or []) if d and d.strip()]
        if dialogues:
            slice_dur = dur / len(dialogues)
            for i, text in enumerate(dialogues):
                start = cursor + i * slice_dur
                end = min(cursor + dur, start + max(0.8, slice_dur - 0.05))
                blocks.append(f"{cue}\n{_srt_time(start)} --> {_srt_time(end)}\n{text}\n")
                cue += 1
        cursor += dur
    return "\n".join(blocks)


def build_nle_zip(project: Project, store: ProjectStore) -> bytes:
    """Package accepted clips, CMX 3600 EDL, SRT subtitles, and project manifest into a ZIP."""
    entries: list[dict[str, Any]] = []
    clip_files: list[tuple[str, bytes]] = []

    for idx, shot in enumerate(project.shots, 1):
        accepted = next(
            (a for a in shot.attempts if a.attempt == shot.selected_attempt),
            None,
        )
        if accepted is None or not accepted.clip:
            raise ProjectConflict(f"shot {shot.id} has no accepted attempt for NLE export")
        clip_path = store.media_path(project.id, accepted.clip)
        if not clip_path.is_file():
            raise ProjectConflict(f"shot {shot.id} clip file is missing")
        clip_name = f"{idx:02d}_{shot.id}.mp4"
        dur_s = float(
            (accepted.technical or {}).get("video_duration_s")
            or (shot.plan.duration if shot.plan else shot.duration)
            or 5.0
        )
        entries.append(
            {
                "shot_id": shot.id,
                "clip_name": clip_name,
                "duration_s": dur_s,
                "beat": shot.beat,
                "dialogue": list(shot.dialogue),
                "prompt": shot.plan.prompt if shot.plan else "",
            }
        )
        clip_files.append((f"clips/{clip_name}", clip_path.read_bytes()))

    if not entries:
        raise ProjectConflict("project has no accepted shots to export")

    edl_text = build_edl(project.title, entries)
    srt_text = build_srt(entries)
    manifest = {
        "project_id": project.id,
        "title": project.title,
        "color_grade": project.color_grade.model_dump(mode="json") if project.color_grade else None,
        "sound": project.sound.model_dump(mode="json"),
        "shots": entries,
    }

    buf = io.BytesIO()
    with zipfile.ZipFile(buf, "w", compression=zipfile.ZIP_STORED) as zf:
        zf.writestr("timeline.edl", edl_text.encode("utf-8"))
        if srt_text.strip():
            zf.writestr("dialogue.srt", srt_text.encode("utf-8"))
        zf.writestr(
            "project_manifest.json",
            json.dumps(manifest, ensure_ascii=False, indent=2).encode("utf-8"),
        )
        for arcname, data in clip_files:
            zf.writestr(arcname, data)
    return buf.getvalue()
