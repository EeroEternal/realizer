import numpy as np
import pytest

from realizer.film_sound import align_cue, compose_score


def test_alignment_and_fallback():
    jaw = np.random.default_rng(10).uniform(0, 1, 100)
    motion = {"samples": [{"jaw": v} for v in jaw], "fps": 25}
    audio = np.repeat(jaw, 640) * np.sin(np.arange(64000) * np.pi / 10)
    start, info = align_cue(motion, audio, 0.24, 5)
    assert info["status"] == "adjusted"
    assert start == 0
    start, info = align_cue(motion, audio * 0, 0.24, 5)
    assert info["status"] == "inconclusive"
    assert start == 0.24


@pytest.mark.parametrize("mood", ["bright", "warm", "mystery"])
def test_repeatable_music(tmp_path, mood):
    first, second = tmp_path / "a.wav", tmp_path / "b.wav"
    for path in (first, second):
        compose_score(path, mood, 96, "第一束光")
    assert first.read_bytes() == second.read_bytes()
    assert any(first.read_bytes()[44:])


def test_delivery_settings(monkeypatch):
    from realizer import film_sound
    from realizer.film_project import Speech

    speeds = []

    def speech(text, voice, speed):
        speeds.append(speed)
        return np.ones(16000)

    monkeypatch.setattr(film_sound, "speak", speech)
    for emotion in ["sad", "natural", "urgent"]:
        line = Speech(actor="甲", text="你好", emotion=emotion)
        film_sound.perform(line, 1)
    assert speeds[0] < speeds[1] < speeds[2]


def test_voice_requires_authorization_and_matching_audio(tmp_path, monkeypatch):
    import hashlib
    import json

    from realizer.film_sound import clone, profiles, write_wave

    monkeypatch.setenv("REALIZER_MODEL_DIR", str(tmp_path))
    folder = tmp_path / "voices"
    folder.mkdir()
    path = folder / "test.wav"
    write_wave(path, np.zeros(48000), 16000)
    meta = {"text": "测试", "sha256": hashlib.sha256(path.read_bytes()).hexdigest()}
    manifest = path.with_suffix(".json")
    manifest.write_text(json.dumps(meta))
    assert not profiles()
    with pytest.raises(ValueError, match="授权"):
        clone("你好", "test", 1)
    manifest.write_text(json.dumps(dict(meta, authorized=True)))
    assert "test" in profiles()
    path.write_bytes(b"changed")
    assert not profiles()


@pytest.mark.parametrize("effect", ["steps", "knock", "tick", "click"])
def test_effect_onset(effect):
    from realizer.film_foley import render_scene
    from realizer.film_project import SceneAudio

    a = render_scene(SceneAudio(effect=effect, offset=1), 48, 1)
    assert len(a) == 48000 and not a[:24000].any() and a[24000:].any()


def test_lips_suppress_silence():
    from realizer.film_lips import articulation

    signal = np.sin(np.arange(16000) / 10) * 0.3
    result = articulation(np.concatenate((np.zeros(16000), signal)), 24, 48)
    assert result[:20].max() == 0
    assert result[30:40].min() > 0.8


def test_score_follows_intensity(tmp_path):
    import wave

    path = tmp_path / "music.wav"
    compose_score(path, "warm", 144, "故事", [(0, 72, "quiet"), (72, 72, "rise")])
    with wave.open(str(path)) as stream:
        audio = np.frombuffer(stream.readframes(stream.getnframes()), "<i2")
    assert len(audio) == 144000
    assert np.std(audio[100000:120000]) > np.std(audio[24000:44000])


@pytest.mark.parametrize("kind", ["room", "rain", "wind", "street", "cabin"])
def test_room_tone_continuous_bed(kind):
    from realizer.film_foley import render_room_tone

    bed = render_room_tone(kind, frames=48, seed=7, level_db=-24)
    assert len(bed) == 48000
    assert np.isfinite(bed).all()
    assert float(np.std(bed[12000:36000])) > 0.0


@pytest.mark.parametrize("space", ["small_room", "hall", "street"])
def test_apply_reverb_adds_tail(space):
    from realizer.film_foley import apply_reverb

    impulse = np.zeros(8000, dtype=np.float32)
    impulse[100] = 0.8
    wet = apply_reverb(impulse, 16000, space)
    assert len(wet) == len(impulse)
    # Tail energy after the impulse must be non-zero
    assert float(np.abs(wet[250:]).max()) > 0.01


def test_soundtrack_merges_contiguous_scene_room_tone(tmp_path):
    from types import SimpleNamespace
    from realizer.film_project import Project
    from realizer.film_sound import soundtrack

    project = Project.model_validate(
        {
            "title": "雨夜",
            "scenes": {
                "alley": {"title": "街巷", "setting": "霓虹雨夜", "room_tone": "rain", "reverb": "street"},
                "tram": {"title": "车厢", "setting": "暖黄电车", "room_tone": "cabin"},
            },
            "shots": [
                {"scene": "alley", "prompt": "shot 1"},
                {"scene": "alley", "prompt": "shot 2"},
                {"scene": "tram", "prompt": "shot 3"},
            ],
        }
    )
    picks = [SimpleNamespace(video_duration_s=2.0, clip_path="")] * 3
    tracks, meta = soundtrack(project, picks, tmp_path)
    # Two contiguous spans: alley (0..4s) merged into 1 track, tram (4..6s) as 2nd track
    assert len(meta["room_tones"]) == 2
    assert meta["room_tones"][0] == {"scene": "alley", "room_tone": "rain", "start": 0.0, "end": 4.0}
    assert meta["room_tones"][1] == {"scene": "tram", "room_tone": "cabin", "start": 4.0, "end": 6.0}
    assert len(tracks) == 2 and all(t.kind == "ambience" for t in tracks)
