import asyncio
import json
import subprocess

import numpy as np
import pytest

from realizer.config import Settings
from realizer.film import produce
from realizer.film_performance import lip_timing, summarize
from realizer.film_project import Project
from realizer.media import ffmpeg_path, render_placeholder


@pytest.mark.parametrize("delay", [-5, 0, 6])
def test_known_dialogue_offset(delay):
    fps = 25
    mouth = np.random.default_rng(10).uniform(0, 1, 125)
    volume = np.roll(mouth, delay)
    samples = np.repeat(volume, 16000 // fps)
    audio = samples * np.sin(np.arange(len(samples)) * np.pi / 10)
    result = lip_timing(mouth, audio, fps)
    assert result["audio_lag_ms"] == delay * 40
    assert result["status"] == ("check_offset" if delay else "near_zero")


def test_no_evidence_or_ambiguous_dialogue():
    jaw = np.tile([0.1, 0.3, 0.6, 0.2], 30)
    audio = np.repeat(jaw, 640)
    for motion, signal in ((jaw, audio), (jaw, audio * 0), (jaw * 0, audio), (jaw * np.nan, audio)):
        result = lip_timing(motion, signal, 25)
        assert result["status"] == "inconclusive"
        assert "audio_lag_ms" not in result


def test_motion_never_bridges_a_missing_face():
    summary = summarize([{"smile": 0.1}, {}, {"smile": 0.9}, {"smile": 0.8}, {"smile": 0.7}], 10)
    assert summary["smile"]["largest_change"] == {"start_s": 0.2, "end_s": 0.4, "delta": -0.2}
    assert summary["smile"]["peak_s"] == 0.2


def test_music_ducks_only_during_dialogue_and_recovers(tmp_path):
    ff = ffmpeg_path()
    video = tmp_path / "in.mp4"
    render_placeholder(video, duration=4, size="320x180")
    tracks = []
    for kind, freq, duration, start, pan in (("music", 400, 4, 0, 1), ("dialogue", 900, 1, 1, -1)):
        wav = tmp_path / f"{kind}.wav"
        subprocess.run(
            [ff, "-v", "error", "-f", "lavfi", "-i", f"sine=f={freq}:d={duration}", str(wav)], check=True
        )
        tracks.append({"kind": kind, "file": wav, "start_s": start, "pan": pan, "gain_db": 6})
    project = Project(
        title="duck",
        duck_music=True,
        export_dialogue=True,
        shots=[{"prompt": "test", "sources": [video], "original_db": None}],
        tracks=tracks,
    )
    out = tmp_path / "mix"
    master = asyncio.run(produce(project, out, Settings(h3_provider="mock")))
    timeline = json.loads((out / "report.json").read_text())["timeline"]
    assert timeline["duck_music_applied"]
    stem = np.frombuffer(
        subprocess.check_output(
            [
                ff,
                "-v",
                "error",
                "-i",
                str(out / timeline["dialogue_stem"]),
                "-ac",
                "1",
                "-f",
                "f32le",
                "-",
            ]
        ),
        dtype="<f4",
    )
    assert len(stem) == timeline["frames"] * 2000
    assert not stem[:48000].any() and not stem[96000:].any()
    assert np.abs(stem[48000:96000]).max() > 0.01
    data = subprocess.check_output(
        [ff, "-v", "error", "-i", str(master), "-ac", "2", "-ar", "8000", "-f", "f32le", "-"]
    )
    stereo = np.frombuffer(data, dtype="<f4").reshape(-1, 2)

    def rms(start):
        return np.sqrt(np.mean(stereo[start : start + 3200] ** 2, axis=0))

    before, during, after = rms(2000), rms(10400), rms(26000)
    assert before[0] < 0.002 and during[0] > 0.05
    assert during[1] < before[1] * 0.65 and after[1] > before[1] * 0.9


def test_track_export_preserves_endpoints_and_rejects_gaps():
    from realizer.film_performance import face_condition

    samples = [{"face_box": [i / 1000, -0.01, 0.9, 1.05]} for i in range(601)]
    spec = face_condition(samples, 0.35)
    assert len(spec["track_boxes"]) == 512
    assert spec["track_boxes"][0] == [0, 0, 0.9, 1]
    assert spec["track_boxes"][-1] == [0.6, 0, 0.9, 1]
    assert spec["temporal_share"] == 0.35
    samples[11] = {}
    with pytest.raises(ValueError, match="frame 11"):
        face_condition(samples, 0.35)
