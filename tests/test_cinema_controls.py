import math

import pytest

from realizer.film_match import scene_filter
from realizer.film_performance import export_aligned
from realizer.film_previs import trajectory
from realizer.film_project import Camera


def keys(path, **changes):
    return trajectory(Camera(path=path, **changes).model_dump(), 120)


def test_camera_paths_preserve_composition():
    orbit = keys("orbit")
    assert len(orbit) == 120
    assert all(math.dist(pos, aim) == pytest.approx(math.hypot(6, .6)) for _, pos, aim in orbit)
    assert keys("locked")[0][1] == keys("locked")[-1][1]
    assert keys("manual")[-1][1] == Camera().end
    _, pos, aim = keys("track")[-1]
    assert pos[0] == aim[0] == pytest.approx(1.2)
    assert keys("crane")[-1][1][2] == pytest.approx(2.8)
    assert keys("push")[-1][1][1] > -6 > keys("pull")[-1][1][1]
    with pytest.raises(ValueError, match="cross"):
        keys("push", travel_m=10)


def test_scene_matching_never_transfers_between_locations():
    anchors = {}
    assert not scene_filter(anchors, "a", None, 1)[0]
    assert not scene_filter(anchors, "a", [90, 120, 128], 1)[0]
    expression, info = scene_filter(anchors, "a", [150, 90, 135], 1)
    assert info["yuv_shift"] == [-16, 8, -7]
    assert expression.startswith("format=yuv420p,lutyuv=")
    assert not scene_filter(anchors, "b", [150, 90, 135], 1)[0]


@pytest.mark.parametrize("lag,expected", [(167, "atrim=start=0.167000"), (-167, "adelay=167")])
def test_align_is_non_destructive(monkeypatch, tmp_path, lag, expected):
    from types import SimpleNamespace

    cmd = []
    monkeypatch.setattr("realizer.film_performance.ffmpeg_path", lambda: "ffmpeg")
    def record(args, **kwargs):
        cmd.extend(args)
        return SimpleNamespace(returncode=0)
    monkeypatch.setattr("realizer.film_performance.subprocess.run", record)
    report = {"frames": 96, "fps": 24, "lip_timing": {"status":"inconclusive"}}
    args = ("clip.mp4", "voice.wav", tmp_path/"out.mp4", report)
    with pytest.raises(ValueError, match="reliably"):
        export_aligned(*args)
    assert not cmd
    report["lip_timing"] = {"status":"check_offset", "audio_lag_ms":lag}
    assert export_aligned(*args)["dialogue_shift_ms"] == -lag
    assert "-n" in cmd and expected in cmd[cmd.index("-af")+1]
