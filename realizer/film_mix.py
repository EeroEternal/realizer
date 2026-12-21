"""Cut on the 24 fps grid and place audio cues on a 48 kHz stereo timeline."""

from __future__ import annotations

import subprocess
from pathlib import Path
from tempfile import TemporaryDirectory

from .film_project import Project, Track
from .media import MediaError, ffmpeg_path
from .studio import ShotQualityReport


def mix(project: Project, picks: list[ShotQualityReport], out: Path) -> dict:
    with TemporaryDirectory(dir=out.parent) as temp:
        return _mix(project, picks, out, Path(temp))


def _mix(project, picks, out, temp):
    if len(project.shots) != len(picks):
        raise ValueError("one selected take required per shot")
    w, h = picks[0].width // 2 * 2, picks[0].height // 2 * 2
    cmd = [ffmpeg_path(), "-nostdin", "-v", "error", "-y", "-filter_complex_threads", "4"]
    fx, tracks, cuts = [], list(project.tracks), []
    sound = None
    if project.sound.music != "off" or any(
        s.dialogue or s.acoustics.ambience != "off" or s.acoustics.effect != "off"
        for s in project.shots
    ):
        from .film_sound import soundtrack
        extra, sound = soundtrack(project, picks, out.parent, temp)
        tracks.extend(extra)
    export_voice = project.export_dialogue or bool(sound and sound["lines"])
    chapters = []
    frames = 0
    next_input = 0
    for i, (shot, clip) in enumerate(zip(project.shots, picks)):
        start = frames / 24
        count = max(1, round(clip.video_duration_s * 24))
        frames += count
        duration = count / 24
        original_db = project.sound.original_db if shot.dialogue else shot.original_db
        cuts.append({"start_frame": frames - count, "frames": count, "original_db": original_db})
        if shot.scene:
            cuts[-1]["scene"] = shot.scene
            if not chapters or chapters[-1]["scene"] != shot.scene:
                chapters.append(
                    {
                        "scene": shot.scene,
                        "title": project.scenes[shot.scene].title,
                        "start_frame": frames - count,
                    }
                )
            chapters[-1]["end_frame"] = frames
        cmd += ["-threads", "2", "-i", clip.clip_path]
        video = original = next_input
        next_input += 1
        if sound and sound["lip_frames"].get(str(i+1)):
            cmd += ["-threads", "2", "-i", str(temp / f"{i+1}.mkv")]
            video = next_input
            next_input += 1
        fx.append(
            f"[{video}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,format=yuv420p,"
            f"tpad=stop_mode=clone:stop=1,trim=end_frame={count},setpts=PTS-STARTPTS[v{i}]"
        )
        if clip.audio_duration_s and original_db is not None:
            fx.append(
                f"[{original}:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"volume={original_db}dB,apad,atrim=end_sample={count * 2000},"
                f"asetpts=PTS-STARTPTS[a{i}]"
            )
        else:
            fx.append(f"anullsrc=r=48000:cl=stereo,atrim=end_sample={count * 2000}[a{i}]")
        for name, role in shot.cast.items():
            if role.line is not None:
                if role.delay_s >= duration:
                    raise ValueError(f"{name}: line starts after shot {i + 1}")
                tracks.append(
                    Track(
                        kind="dialogue",
                        file=project.actors[name].lines[role.line],
                        gain_db=role.gain_db,
                        start_s=start + role.delay_s,
                    )
                )
    inputs = "".join(f"[v{i}][a{i}]" for i in range(len(picks)))
    fx.append(f"{inputs}concat=n={len(picks)}:v=1:a=1[picture][original]")
    picture = "[picture]"
    look = project.color_grade
    if look:
        filters = []
        if (look.contrast, look.saturation, look.gamma) != (1, 1, 1):
            filters.append(
                f"eq=contrast={look.contrast}:saturation={look.saturation}:gamma={look.gamma}"
            )
        if look.split_tone:
            t = look.split_tone
            filters.append(f"colorbalance=rs={-t}:bs={t}:rh={t}:bh={-t}:pl=1")
        if filters:
            fx.append(picture + ",".join(filters) + "[graded]")
            picture = "[graded]"
    labels = ["[original]"]
    dialogue, music = [], []
    duck = (
        (project.duck_music or bool(sound))
        and any(t.kind == "dialogue" for t in tracks)
        and any(t.kind in ("music", "ambience") for t in tracks)
    )
    for j, cue in enumerate(tracks):
        if cue.start_s >= frames / 24:
            raise ValueError(f"{cue.kind}: track starts after end of film")
        cmd += ["-i", str(cue.file)]
        label = f"[cue{j}]"
        # Keep the stereo image intact at center and attenuate the opposite channel.
        pan = ""
        if cue.pan:
            left = min(1, 1 - cue.pan)
            right = min(1, 1 + cue.pan)
            pan = f"pan=stereo|c0={left}*c0|c1={right}*c1,"
        fx.append(
            f"[{next_input + j}:a]aresample=48000,aformat=channel_layouts=stereo,"
            f"asetpts=PTS-STARTPTS,volume={cue.gain_db}dB,"
            f"{pan}adelay={round(cue.start_s * 48000)}S:all=1{label}"
        )
        if (duck or export_voice) and cue.kind == "dialogue":
            dialogue.append(label)
        elif duck and cue.kind in ("music", "ambience"):
            music.append(label)
        else:
            labels.append(label)

    def bus(group: list[str], name: str) -> None:
        fx.append(
            "".join(group) + f"amix=inputs={len(group)}:normalize=0,apad,"
            f"atrim=end_sample={frames * 2000}[{name}]"
        )

    stem = None
    if dialogue:
        bus(dialogue, "voices")
        outputs = ["[spoken]"]
        if duck:
            outputs.append("[key]")
        if export_voice:
            stem = out.with_name("dialogue.wav")
            outputs.append("[stem]")
        fx.append(f"[voices]asplit={len(outputs)}" + "".join(outputs))
        labels.append("[spoken]")
    if duck:
        bus(music, "bed")
        fx.append("[bed][key]sidechaincompress=threshold=0.025:ratio=5:attack=15:release=350[ducked]")
        labels.append("[ducked]")
    fx.append(
        "".join(labels) + f"amix=inputs={len(labels)}:duration=first:normalize=0,"
        f"alimiter=limit=0.86:level=0:latency=1,apad,atrim=end_sample={frames * 2000}[audio]"
    )
    if chapters:
        lines = [";FFMETADATA1"]
        for chapter in chapters:
            title = " ".join(chapter["title"].splitlines())
            for char in ("\\", "=", ";", "#"):
                title = title.replace(char, "\\" + char)
            lines.extend(
                [
                    "[CHAPTER]",
                    "TIMEBASE=1/24",
                    f"START={chapter['start_frame']}",
                    f"END={chapter['end_frame']}",
                    f"title={title}",
                ]
            )
        metadata = out.with_name("chapters.ffmetadata")
        metadata.write_text("\n".join(lines) + "\n", encoding="utf8")
        cmd += ["-f", "ffmetadata", "-i", str(metadata), "-map_chapters", str(next_input + len(tracks))]
    else:
        cmd += ["-map_chapters", "-1"]
    cmd += [
        "-filter_complex",
        ";".join(fx),
        "-map",
        picture,
        "-map",
        "[audio]",
        "-c:v",
        "libx264",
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
        "-metadata",
        f"title={project.title}",
        str(out),
    ]
    if stem:
        cmd += ["-map", "[stem]", "-c:a", "pcm_f32le", str(stem)]
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode:
        raise MediaError(result.stderr[-1500:])
    return {
        "sound": sound,
        "duck_music_applied": duck,
        "dialogue_stem": stem.name if stem else None,
        "fps": 24,
        "frames": frames,
        "cuts": cuts,
        "chapters": chapters,
        "tracks": [t.model_dump(mode="json") for t in tracks],
    }
