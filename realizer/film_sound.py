"""Mandarin speech, cue alignment and original instrumental underscore."""

import hashlib
import io
import json
import os
import re
import wave
from functools import lru_cache
from importlib.util import find_spec
from pathlib import Path
from threading import Lock

import numpy as np

from .film_project import Track

_lock = Lock()


def models():
    return Path(os.environ.get("REALIZER_MODEL_DIR", "data/models"))


@lru_cache(maxsize=1)
def synthesizer(folder):
    import sherpa_onnx as so

    files = [
        folder / name
        for name in ("vits-aishell3.int8.onnx", "tokens.txt", "lexicon.txt")
    ]
    if not all(f.is_file() for f in files):
        raise ValueError("请先安装 AISHELL-3 中文语音模型")
    model, tokens, lexicon = map(str, files)
    vits = so.OfflineTtsVitsModelConfig(model=model, tokens=tokens, lexicon=lexicon)
    config = so.OfflineTtsModelConfig(vits=vits, num_threads=4)
    return so.OfflineTts(so.OfflineTtsConfig(model=config))


def speak(text, voice, speed=1.0):
    if not re.search(r"[一-鿿]", text):
        raise ValueError("本地配音目前需要中文台词")
    with _lock:
        engine = synthesizer(models() / "aishell3")
        if not 0 <= voice < engine.num_speakers:
            raise ValueError("未知声线")
        audio = engine.generate(text, sid=voice, speed=speed)
        return normalize(audio)


def normalize(audio):
    raw = np.asarray(audio.samples, dtype=np.float32).copy()
    peak = np.abs(raw).max(initial=0)
    if not np.isfinite(peak) or peak < 0.001:
        raise ValueError("未生成有效语音，请检查台词")
    raw *= 0.78 / peak
    if audio.sample_rate == 16000:
        return raw
    return np.interp(
        np.arange(0, len(raw), audio.sample_rate / 16000), np.arange(len(raw)), raw
    )


def profiles():
    """Only explicitly authorized local recordings can be selected by a draft."""
    folder = models() / "voices"
    approved = {}
    for path in folder.glob("*.json"):
        if not re.fullmatch(r"[a-zA-Z0-9_-]{1,48}", path.stem):
            continue
        try:
            info = json.loads(path.read_text(encoding="utf8"))
            wav = path.with_suffix(".wav")
            if not wav.is_file() or wav.stat().st_size > 2_000_000:
                continue
            recording = wav.read_bytes()
            if (
                isinstance(info, dict)
                and info.get("authorized") is True
                and isinstance(info.get("text"), str)
                and 0 < len(info["text"].strip()) <= 300
                and hashlib.sha256(recording).hexdigest() == info.get("sha256")
            ):
                approved[path.stem] = (recording, info)
        except (OSError, ValueError):
            continue
    return approved


@lru_cache(maxsize=1)
def zipvoice(folder):
    import sherpa_onnx as so

    cfg = so.OfflineTtsZipvoiceModelConfig(
        tokens=str(folder / "tokens.txt"),
        lexicon=str(folder / "lexicon.txt"),
        encoder=str(folder / "encoder.int8.onnx"),
        decoder=str(folder / "decoder.int8.onnx"),
        vocoder=str(folder / "vocos_24khz.onnx"),
    )
    config = so.OfflineTtsConfig(
        model=so.OfflineTtsModelConfig(zipvoice=cfg, num_threads=4)
    )
    if not config.validate():
        raise ValueError("请检查 ZipVoice 语音模型")
    return so.OfflineTts(config)


def clone(text, profile, speed):
    if profile not in (approved := profiles()):
        raise ValueError("找不到已授权的本机参考声线")
    recording, info = approved[profile]
    try:
        with wave.open(io.BytesIO(recording), "rb") as source:
            rate = source.getframerate()
            if (
                source.getnchannels() != 1
                or source.getsampwidth() != 2
                or not 16000 <= rate <= 48000
                or not 3 <= source.getnframes() / rate <= 15
            ):
                raise ValueError("参考音频需为 3–15 秒、16–48 kHz 单声道 PCM16 WAV")
            samples = (
                np.frombuffer(source.readframes(source.getnframes()), "<i2") / 32768
            )
            if len(samples) != source.getnframes():
                raise ValueError("参考录音不完整")
    except (wave.Error, EOFError) as exc:
        raise ValueError("无法读取已授权的 WAV 录音") from exc
    if np.max(np.abs(samples)) < 0.01:
        raise ValueError("参考录音过轻")
    with _lock:
        engine = zipvoice(models() / "zipvoice")
        output = engine.generate(text, info["text"], samples.tolist(), rate, speed, 4)
        return normalize(output)


def perform(line, voice, profile=None, boost=1.0):
    # Relative pace, pitch ratio and level. The same rendering is used for previews.
    pace, pitch, level = {
        "natural": (1, 1, 1),
        "soft": (0.93, 0.99, 0.72),
        "urgent": (1.12, 1.045, 1.09),
        "joy": (1.04, 1.055, 1.02),
        "sad": (0.87, 0.955, 0.84),
    }[line.emotion]
    speed = min(1.65, line.speed * pace * boost / pitch)
    data = (
        clone(line.text, profile, speed) if profile else speak(line.text, voice, speed)
    )
    if pitch != 1:
        data = np.interp(np.arange(0, len(data), pitch), np.arange(len(data)), data)
    return data * level


def write_wave(target, audio, rate):
    with wave.open(str(target) if isinstance(target, Path) else target, "wb") as out:
        out.setnchannels(1)
        out.setsampwidth(2)
        out.setframerate(rate)
        out.writeframes((np.clip(audio, -1, 1) * 32767).astype("<i2").tobytes())


def compose_score(path, mood, frames, title, arc=()):
    """Render a repeating chord progression with changing inversions and a sparse top line."""
    rate = 24000
    bpm, roots, thirds = {
        "warm": (72, [48, 45, 41, 43], [4, 3, 4, 4]),
        "bright": (106, [50, 57, 47, 43], [4, 4, 3, 4]),
        "mystery": (60, [45, 41, 38, 40], [3, 4, 3, 4]),
    }[mood]
    beat = 60 / bpm
    seed = int.from_bytes(hashlib.sha256(title.encode()).digest()[:4], "big")
    rng = np.random.default_rng(seed)
    size = frames * 1000
    y = np.zeros(size, dtype=np.float32)

    def note(start, pitch, duration, level, attack):
        i = round(start * rate)
        n = min(size - i, round(duration * rate))
        if n <= 0:
            return
        t = np.arange(n) / rate
        phase = 2 * np.pi * (440 * 2 ** ((pitch - 69) / 12)) * t
        envelope = np.minimum(t / attack, 1) * np.exp(-3 * t / duration)
        envelope *= np.minimum((n / rate - t) / 0.12, 1)
        tone = np.sin(phase) + 0.22 * np.sin(2.001 * phase) + 0.09 * np.sin(3 * phase)
        y[i : i + n] += level * tone * envelope

    motif = rng.choice([0, 1, 2], size=3)
    for bar in range(int(size / rate / (4 * beat)) + 1):
        start = bar * 4 * beat
        root = roots[bar % 4]
        chord = (root, root + thirds[bar % 4], root + 7, root + 12)
        note(start, root - 12, 4.5 * beat, 0.14, 0.12)
        for j, pitch in enumerate(chord[:3]):
            note(start + j * 0.045, pitch, 5 * beat, 0.09, 0.25)
        for j, degree in zip((0, 1.5, 3), motif, strict=True):
            note(start + j * beat, chord[degree] + 12, 2.6 * beat, 0.19, 0.012)
    previous = 1
    for begin, count, intensity in arc:
        section = y[begin * 1000 : (begin + count) * 1000]
        target = {"quiet": 0.53, "normal": 1, "rise": 1.32}[intensity]
        transition = (
            len(section) if intensity == "rise" else min(len(section), rate // 2)
        )
        section[:transition] *= np.linspace(previous, target, transition)
        section[transition:] *= target
        previous = target
    fade = min(size // 2, rate)
    y[:fade] *= np.linspace(0, 1, fade)
    y[-fade:] *= np.linspace(1, 0, fade)
    write_wave(path, y, rate)


def align_cue(motion, samples, start, end):
    from .film_performance import lip_timing

    jaw = np.array([s.get("jaw", np.nan) for s in motion["samples"]])
    timing = lip_timing(jaw, np.pad(samples, (round(start * 16000), 0)), motion["fps"])
    if timing["status"] == "check_offset":
        offset = timing["audio_lag_ms"] / 1000
        adjusted = round((start - offset) * 24) / 24
        if 0 <= adjusted <= end - len(samples) / 16000:
            return adjusted, {**timing, "status": "adjusted"}
        timing.update(status="inconclusive", reason="shift exceeds shot")
    return start, timing


def stamp(seconds):
    hours, ms = divmod(round(seconds * 1000), 3600000)
    minutes, ms = divmod(ms, 60000)
    seconds, ms = divmod(ms, 1000)
    return f"{hours:02}:{minutes:02}:{seconds:02},{ms:03}"


def soundtrack(project, picks, folder, temp=None):
    from .film_performance import analyze

    sound = project.sound
    tracks, lines, arc = [], [], []
    effects = any(
        s.acoustics.ambience != "off" or s.acoustics.effect != "off"
        for s in project.shots
    )
    beds = []
    lip_frames = {}
    room_tones = []
    scene_spans = []
    frames = 0
    for number, (shot, clip) in enumerate(zip(project.shots, picks, strict=True), 1):
        count = max(1, round(clip.video_duration_s * 24))
        arc.append((frames, count, shot.acoustics.intensity))
        scene_obj = project.scenes.get(shot.scene) if shot.scene else None
        if scene_obj and scene_obj.room_tone != "off":
            if (
                scene_spans
                and scene_spans[-1]["scene"] == shot.scene
                and scene_spans[-1]["end_frame"] == frames
            ):
                scene_spans[-1]["end_frame"] = frames + count
            else:
                scene_spans.append(
                    {
                        "scene": shot.scene,
                        "room_tone": scene_obj.room_tone,
                        "start_frame": frames,
                        "end_frame": frames + count,
                    }
                )
        if effects:
            from .film_foley import render_scene

            beds.append(render_scene(shot.acoustics, count, project.seed + number))
        motion = None
        spoken = []
        previous = 0
        ordered = sorted(shot.dialogue, key=lambda line: line.start)
        for index, line in enumerate(ordered):
            voice = sound.voices.get(line.actor, 1)
            profile = sound.profiles.get(line.actor)
            audio = perform(line, voice, profile)
            end = ordered[index + 1].start if index + 1 < len(ordered) else count / 24
            end = min(end, count / 24)
            slot = end - line.start
            if slot <= 0:
                raise ValueError(f"第 {number} 镜台词起点重叠或越界")
            if len(audio) / 16000 > slot:
                audio = perform(
                    line, voice, profile, min(1.24, len(audio) / 16000 / slot * 1.05)
                )
            length = len(audio) / 16000
            if length > slot:
                raise ValueError(f"第 {number} 镜台词过长，请缩短台词或提前起点")
            start = line.start
            timing = {"status": "manual"}
            if line.align or sound.auto_align:
                if len(shot.cast) != 1:
                    timing = {"status": "inconclusive", "reason": "multiple actors"}
                elif find_spec("mediapipe") is None:
                    timing = {"status": "inconclusive", "reason": "mediapipe missing"}
                elif not (models() / "face.task").is_file():
                    timing = {"status": "inconclusive", "reason": "face model missing"}
                else:
                    if motion is None:
                        motion = analyze(
                            Path(clip.clip_path),
                            models() / "face.task",
                            lips=sound.animate_lips,
                        )
                    start, timing = align_cue(motion, audio, start, end)
                    if start < previous:
                        start, timing = (
                            line.start,
                            {"status": "inconclusive", "reason": "overlap"},
                        )
            previous = start + length
            if scene_obj and scene_obj.reverb != "off":
                from .film_foley import apply_reverb

                audio = apply_reverb(audio, 16000, scene_obj.reverb)
            path = folder / f"voice-{number:03}-{index + 1:02}.wav"
            write_wave(path, audio, 16000)
            spoken.append((start, path))
            absolute = frames / 24 + start
            tracks.append(Track(kind="dialogue", file=path, start_s=absolute))
            lines.append(
                {
                    "shot": number,
                    "actor": line.actor,
                    "voice": profile or voice,
                    "emotion": line.emotion,
                    "text": line.text,
                    "start": absolute,
                    "end": absolute + length,
                    "timing": timing,
                }
            )
        if sound.animate_lips and spoken:
            lip_frames[str(number)] = 0
            model = models() / "face.task"
            if (
                len(shot.cast) == 1
                and model.is_file()
                and find_spec("mediapipe")
                and temp
            ):
                from .film_lips import render

                motion = motion or analyze(Path(clip.clip_path), model, lips=True)
                lip_frames[str(number)] = render(
                    clip, spoken, motion, temp / f"{number}.mkv"
                )
        frames += count
    if lines:
        subtitles = "".join(
            f"{n}\n{stamp(c['start'])} --> {stamp(c['end'])}\n{c['actor']}：{c['text']}\n\n"
            for n, c in enumerate(lines, 1)
        )
        (folder / "dialogue.srt").write_text(subtitles, encoding="utf-8")
    if effects:
        path = folder / "effects.wav"
        write_wave(path, np.concatenate(beds), 24000)
        tracks.append(Track(kind="ambience", file=path))
    if scene_spans:
        from .film_foley import render_room_tone

        for idx, span in enumerate(scene_spans, 1):
            span_frames = span["end_frame"] - span["start_frame"]
            rt_path = folder / f"room-tone-{idx:02}-{span['scene']}.wav"
            rt_audio = render_room_tone(
                span["room_tone"],
                span_frames,
                project.seed + 500 + idx,
                level_db=sound.room_tone_db,
            )
            write_wave(rt_path, rt_audio, 24000)
            tracks.append(
                Track(
                    kind="ambience",
                    file=rt_path,
                    start_s=span["start_frame"] / 24,
                    gain_db=0,
                )
            )
            room_tones.append(
                {
                    "scene": span["scene"],
                    "room_tone": span["room_tone"],
                    "start": span["start_frame"] / 24,
                    "end": span["end_frame"] / 24,
                }
            )
    if sound.music != "off":
        score = folder / "score.wav"
        compose_score(score, sound.music, frames, project.title, arc)
        tracks.append(Track(kind="music", file=score, gain_db=sound.music_db))
    return tracks, {
        "lines": lines,
        "music": sound.music,
        "effects": effects,
        "room_tones": room_tones,
        "lip_frames": lip_frames,
    }
