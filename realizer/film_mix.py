"""Cut on the 24 fps grid and place audio cues on a 48 kHz stereo timeline."""

from __future__ import annotations

import subprocess
from pathlib import Path

from .film_project import Project, Track
from .media import MediaError, ffmpeg_path
from .studio import ShotQualityReport


def mix(project: Project, picks: list[ShotQualityReport], out: Path) -> dict:
    if len(project.shots) != len(picks):
        raise ValueError("one selected take required per shot")
    w, h = picks[0].width // 2 * 2, picks[0].height // 2 * 2
    cmd = [ffmpeg_path(), "-nostdin", "-v", "error", "-y", "-filter_complex_threads", "4"]
    fx, tracks, cuts = [], list(project.tracks), []
    frames = 0
    for i, (shot, clip) in enumerate(zip(project.shots, picks)):
        start = frames / 24
        count = max(1, round(clip.video_duration_s * 24))
        frames += count
        duration = count / 24
        cuts.append({"start_frame": frames - count, "frames": count, "original_db": shot.original_db})
        cmd += ["-threads", "2", "-i", clip.clip_path]
        fx.append(
            f"[{i}:v]scale={w}:{h}:force_original_aspect_ratio=decrease,"
            f"pad={w}:{h}:(ow-iw)/2:(oh-ih)/2,setsar=1,fps=24,format=yuv420p,"
            f"tpad=stop_mode=clone:stop=1,trim=end_frame={count},setpts=PTS-STARTPTS[v{i}]"
        )
        if clip.audio_duration_s and shot.original_db is not None:
            fx.append(
                f"[{i}:a]aresample=48000,aformat=channel_layouts=stereo,"
                f"volume={shot.original_db}dB,apad,atrim=end_sample={count * 2000},"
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
            filters.append(f"eq=contrast={look.contrast}:saturation={look.saturation}:gamma={look.gamma}")
        if look.split_tone:
            t = look.split_tone
            filters.append(f"colorbalance=rs={-t}:bs={t}:rh={t}:bh={-t}:pl=1")
        if filters:
            fx.append(picture + ",".join(filters) + "[graded]")
            picture = "[graded]"
    labels = ["[original]"]
    for j, cue in enumerate(tracks):
        if cue.start_s >= frames / 24:
            raise ValueError(f"{cue.kind}: track starts after end of film")
        cmd += ["-i", str(cue.file)]
        label = f"[cue{j}]"
        fx.append(
            f"[{len(picks) + j}:a]aresample=48000,aformat=channel_layouts=stereo,"
            f"asetpts=PTS-STARTPTS,volume={cue.gain_db}dB,"
            f"adelay={round(cue.start_s * 48000)}S:all=1{label}"
        )
        labels.append(label)
    fx.append(
        "".join(labels) + f"amix=inputs={len(labels)}:duration=first:normalize=0,"
        f"alimiter=limit=0.86:level=0:latency=1,apad,atrim=end_sample={frames * 2000}[audio]"
    )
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
    result = subprocess.run(cmd, check=False, capture_output=True, text=True)
    if result.returncode:
        raise MediaError(result.stderr[-1500:])
    return {
        "fps": 24,
        "frames": frames,
        "cuts": cuts,
        "tracks": [t.model_dump(mode="json") for t in tracks],
    }
