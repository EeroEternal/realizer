"""Pre-shoot storyboard grid & 24 fps Animatic preview engine (zero-GPU pacing gate)."""

from __future__ import annotations

import json
import re
import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image, ImageDraw

from .film_board import Layout, draw_board
from .film_project import Project, Shot
from .media import MediaError, ffmpeg_path


def infer_layout(project: Project, shot: Shot) -> Layout:
    """Derive a deterministic storyboard layout from shot metadata without LLM calls."""
    setting = project.scenes[shot.scene].setting if shot.scene and shot.scene in project.scenes else ""
    text = f"{setting} {shot.prompt} {shot.lighting or ''}"

    if re.search(r"阁楼|室内|房间|工作室|店内|车厢|attic|indoors|room|cabin|shop|interior", text, re.IGNORECASE):
        location = "room"
    elif re.search(r"海岸|海边|海|shore|beach|ocean|sea", text, re.IGNORECASE):
        location = "shore"
    elif re.search(r"山|峰|mountain|ridge|forest", text, re.IGNORECASE):
        location = "mountains"
    else:
        location = "street"

    if re.search(r"雨|rain|storm|wet", text, re.IGNORECASE):
        light = "rain"
    elif re.search(r"夜|午夜|霓虹|night|midnight|neon|dark", text, re.IGNORECASE):
        light = "night"
    elif re.search(r"夕阳|傍晚|黄昏|dusk|sunset|dawn", text, re.IGNORECASE):
        light = "dusk"
    else:
        light = "day"

    lens = shot.camera.lens_mm
    framing = "close" if lens >= 65 else ("medium" if lens >= 35 else "wide")
    focus = shot.axis_side if shot.axis_side in ("left", "center", "right") else "center"

    if re.search(r"走|跑|穿行|跟拍|walk|run|stride|move", shot.prompt, re.IGNORECASE):
        pose = "walking"
    elif re.search(r"伸手|拿|推|开|reach|open|grab|hold", shot.prompt, re.IGNORECASE):
        pose = "reaching"
    else:
        pose = "still"

    if re.search(r"伞|umbrella", shot.prompt, re.IGNORECASE):
        prop = "umbrella"
    elif re.search(r"信|纸|图|letter|paper|map", shot.prompt, re.IGNORECASE):
        prop = "letter"
    elif re.search(r"灯|lamp|lantern", shot.prompt, re.IGNORECASE):
        prop = "lamp"
    else:
        prop = "none"

    return Layout(
        location=location,
        light=light,
        framing=framing,
        focus=focus,
        pose=pose,
        prop=prop,
    )


def _stamp_slate(image_path: Path, out_path: Path, shot_num: int, shot: Shot, duration_s: float) -> Path:
    """Render a clean cinema storyboard slate bar at the bottom of a preview frame."""
    img = Image.open(image_path).convert("RGB").resize((1280, 720))
    draw = ImageDraw.Draw(img, "RGBA")
    draw.rectangle((0, 628, 1280, 720), fill=(11, 15, 23, 215))
    draw.rectangle((0, 628, 1280, 631), fill=(56, 189, 248, 255))

    meta_parts = [
        f"SHOT {shot_num:02d}",
        f"{shot.camera.lens_mm:g}mm",
        f"{duration_s:.1f}s",
        shot.camera.movement,
    ]
    if shot.axis_side:
        meta_parts.append(f"axis:{shot.axis_side}")
    if shot.gaze:
        meta_parts.append(f"gaze:{shot.gaze}")
    if shot.audio_lead_s:
        tag = "J-cut" if shot.audio_lead_s < 0 else "L-cut"
        meta_parts.append(f"{tag} {shot.audio_lead_s:+.2f}s")

    header = "  |  ".join(meta_parts)
    summary = " ".join(shot.prompt.splitlines())[0:110]
    if shot.subtext:
        summary = f"[{shot.subtext[:48]}]  {summary}"

    draw.text((24, 642), header, fill=(56, 189, 248, 255))
    draw.text((24, 672), summary[:120], fill=(241, 245, 249, 255))
    img.save(out_path, "PNG")
    return out_path


def build_storyboard_frames(
    project: Project,
    out_dir: Path,
    *,
    overrides: dict[int, Path] | None = None,
) -> list[dict]:
    """Generate clean keyframe PNGs + slated animatic frames for every shot."""
    out_dir.mkdir(parents=True, exist_ok=True)
    frames_dir = out_dir / "keyframes"
    slates_dir = out_dir / "slates"
    frames_dir.mkdir(parents=True, exist_ok=True)
    slates_dir.mkdir(parents=True, exist_ok=True)

    entries = []
    for idx, shot in enumerate(project.shots, 1):
        duration_s = float(shot.target_duration if shot.target_duration is not None else shot.duration)
        clean_path = frames_dir / f"shot-{idx:03d}.png"
        src = (overrides or {}).get(idx) or shot.first_frame
        if src and Path(src).is_file():
            Image.open(src).convert("RGB").resize((1280, 720)).save(clean_path, "PNG")
            source_kind = "override" if (overrides and idx in overrides) else "first_frame"
        else:
            layout = infer_layout(project, shot)
            clean_path.write_bytes(draw_board(layout, len(shot.cast)))
            source_kind = "storyboard"
        slate_path = _stamp_slate(clean_path, slates_dir / f"slate-{idx:03d}.png", idx, shot, duration_s)
        entries.append(
            {
                "shot": idx,
                "scene": shot.scene,
                "duration_s": round(duration_s, 3),
                "frames": max(1, round(duration_s * 24)),
                "source": source_kind,
                "keyframe": str(clean_path),
                "slate": str(slate_path),
            }
        )
    return entries


def build_contact_sheet(frames: list[Path], out_path: Path, cols: int = 3) -> Path:
    """Assemble storyboard frames into a classic N×3 contact sheet PNG."""
    if not frames:
        raise ValueError("at least one storyboard frame is required")
    cols = max(1, min(cols, len(frames)))
    rows = (len(frames) + cols - 1) // cols
    tw, th, pad = 426, 240, 12
    sheet = Image.new("RGB", (cols * tw + (cols + 1) * pad, rows * th + (rows + 1) * pad), (11, 15, 23))
    for i, fp in enumerate(frames):
        r, c = divmod(i, cols)
        tile = Image.open(fp).convert("RGB").resize((tw, th))
        sheet.paste(tile, (pad + c * (tw + pad), pad + r * (th + pad)))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    sheet.save(out_path, "PNG")
    return out_path


def render_animatic(
    project: Project,
    out_dir: Path,
    *,
    overrides: dict[int, Path] | None = None,
    include_audio: bool = True,
) -> dict:
    """Render a 24 fps Animatic MP4 + 3x3 storyboard grid before burning GPU video compute."""
    out_dir.mkdir(parents=True, exist_ok=True)
    entries = build_storyboard_frames(project, out_dir, overrides=overrides)
    sheet_path = build_contact_sheet([Path(e["slate"]) for e in entries], out_dir / "storyboard_grid.png")
    total_frames = sum(e["frames"] for e in entries)
    total_s = total_frames / 24

    with TemporaryDirectory(dir=out_dir) as tmp:
        temp = Path(tmp)
        cmd = [ffmpeg_path(), "-nostdin", "-v", "error", "-y"]
        fc = []
        v_labels = []
        for i, entry in enumerate(entries):
            cmd += ["-loop", "1", "-t", f"{entry['frames'] / 24:.6f}", "-i", entry["slate"]]
            fc.append(
                f"[{i}:v]fps=24,format=yuv420p,trim=end_frame={entry['frames']},setpts=PTS-STARTPTS[v{i}]"
            )
            v_labels.append(f"[v{i}]")
        fc.append(f"{''.join(v_labels)}concat=n={len(entries)}:v=1:a=0[vout]")

        audio_idx = len(entries)
        audio_tracks = []
        if include_audio:
            from .film_foley import render_room_tone
            from .film_sound import compose_score, write_wave

            if project.sound.music != "off":
                score_path = temp / "animatic_score.wav"
                compose_score(score_path, project.sound.music, total_frames, project.title)
                audio_tracks.append((score_path, 0.0, project.sound.music_db))
            # Add continuous scene room tones
            cursor = 0
            spans = []
            for shot, entry in zip(project.shots, entries, strict=True):
                sc = project.scenes.get(shot.scene) if shot.scene else None
                if sc and sc.room_tone != "off":
                    if spans and spans[-1]["scene"] == shot.scene and spans[-1]["end"] == cursor:
                        spans[-1]["end"] = cursor + entry["frames"]
                    else:
                        spans.append({"scene": shot.scene, "kind": sc.room_tone, "start": cursor, "end": cursor + entry["frames"]})
                cursor += entry["frames"]
            for j, sp in enumerate(spans, 1):
                rt_path = temp / f"animatic_rt_{j}.wav"
                rt = render_room_tone(sp["kind"], sp["end"] - sp["start"], project.seed + 700 + j, project.sound.room_tone_db)
                write_wave(rt_path, rt, 24000)
                audio_tracks.append((rt_path, sp["start"] / 24, 0.0))

        if audio_tracks:
            a_labels = []
            for k, (path, start_s, gain_db) in enumerate(audio_tracks):
                cmd += ["-i", str(path)]
                fc.append(
                    f"[{audio_idx + k}:a]aresample=48000,aformat=channel_layouts=stereo,"
                    f"volume={gain_db}dB,adelay={round(start_s * 48000)}S:all=1[at{k}]"
                )
                a_labels.append(f"[at{k}]")
            fc.append(
                f"{''.join(a_labels)}amix=inputs={len(a_labels)}:normalize=0,apad,"
                f"atrim=end_sample={total_frames * 2000}[aout]"
            )
        else:
            fc.append(f"anullsrc=r=48000:cl=stereo,atrim=end_sample={total_frames * 2000}[aout]")

        video_path = out_dir / "animatic.mp4"
        cmd += [
            "-filter_complex",
            ";".join(fc),
            "-map",
            "[vout]",
            "-map",
            "[aout]",
            "-c:v",
            "libx264",
            "-preset",
            "fast",
            "-crf",
            "20",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-b:a",
            "160k",
            "-movflags",
            "+faststart",
            str(video_path),
        ]
        result = subprocess.run(cmd, check=False, capture_output=True, text=True)
        if result.returncode:
            raise MediaError(result.stderr[-900:])

    plan_data = {
        "title": project.title,
        "fps": 24,
        "frames": total_frames,
        "duration_s": round(total_s, 3),
        "video_path": str(video_path),
        "storyboard_grid": str(sheet_path),
        "shots": entries,
    }
    (out_dir / "animatic_plan.json").write_text(
        json.dumps(plan_data, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    return plan_data
