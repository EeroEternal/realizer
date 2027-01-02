import json
import shutil
import subprocess
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from realizer import film
from realizer.film_previs import trajectory
from realizer.film_previs_bob import build_pipe, camera_plan, find_bob
from realizer.film_previs_sets import build_set
from realizer.film_previs_world import plan_world
from realizer.film_project import Camera, PrevisSet, Project
from realizer.film_writer import Production, Screenplay


def job(path, **changes):
    return {
        "camera": Camera(path=path, **changes).model_dump(mode="json"),
        "duration": 5,
        "video": True,
        "fps": 24,
    }


def test_seven_bob_paths():
    scripts = set()
    for path in ("manual", "locked", "push", "pull", "track", "orbit", "crane"):
        payload = job(path)
        plan = camera_plan(payload)
        assert (plan["fps"], plan["frames"]) == (24, 120)
        assert plan["keys"] == [
            {"frame": frame - 1, "position": pos, "target": aim}
            for frame, pos, aim in trajectory(payload["camera"], 120)
        ]
        script = build_pipe(payload)
        scripts.add(script)
        assert "progress = frame / 119" in script
        assert script.count("keys(") == {"track": 2, "locked": 0}.get(path, 1)
    assert len(scripts) == 7
    assert "roll=-4 * progress" in build_pipe(job("orbit", roll_deg=-4))
    with pytest.raises(ValueError, match="cross"):
        build_pipe(job("push", travel_m=7))


def test_single_frame_and_invalid_fps():
    payload = dict(job("orbit"), fps=1, duration=1)
    assert "progress = 0.0" in build_pipe(payload)
    assert len(camera_plan(payload)["keys"]) == 1
    for fps in (0, -5, 1.5, 121):
        with pytest.raises(ValueError, match="fps"):
            build_pipe(dict(payload, fps=fps))


def test_previs_layout_and_overrides():
    for setting, layout in [
        ("码头", "pier"),
        ("雨夜街道", "street"),
        ("office", "room"),
        ("unknown", "studio"),
    ]:
        assert build_set(setting, PrevisSet())["layout"] == layout
    _, shots = plan_world(Project.load(Path("examples/film.json")))
    stages = [shot.stage for shot in shots]
    assert stages[0] == stages[1]
    assert stages[1]["layout"] == "pier"
    assert build_set("pier", PrevisSet(layout="studio"))["props"] == {}
    with pytest.raises(ValidationError):
        PrevisSet(props={"crate": {"size": [1, -1, 2], "center": [0, 0, 1]}})


def test_writer_passes_structured_set_and_path():
    prop = {"center": [1, 1, 1], "size": [1, 1, 2]}
    script = Screenplay(
        title="Boat",
        logline="A crossing",
        actors={},
        scenes={
            "d": {
                "title": "D",
                "setting": "harbor",
                "previs_set": {"props": {"crate": prop}},
            }
        },
        shots=[
            {
                "cast": [],
                "action": "wait",
                "scene": "d",
                "lighting": "day",
                "lens_mm": 35,
                "movement": "hold",
                "camera_path": "locked",
                "outcome": "boat",
            }
        ],
    )
    project = script.compile(Production(shots=1))
    assert project.shots[0].camera.path == "locked"
    assert plan_world(project)[1][0].stage["props"]["crate"]["size"] == [1, 1, 2]


def test_bob_video_cli(tmp_path, monkeypatch):
    try:
        find_bob()
    except FileNotFoundError:
        pytest.skip("Bob unavailable")
    if not shutil.which("ffprobe"):
        pytest.skip("ffprobe unavailable")
    out = tmp_path / "preview"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "realizer-film",
            "examples/film.json",
            "--previs-only",
            "--previs-video",
            "--previs-fast",
            "--previs-fps",
            "2",
            "--out",
            str(out),
        ],
    )
    film.main()
    for i in (1, 2):
        folder = out / f"shot-{i:03}"
        for name in (
            "stage.pipe",
            "stage.glb",
            "start.png",
            "middle.png",
            "end.png",
            "previs.mp4",
        ):
            assert (folder / name).stat().st_size > 0
        assert json.loads((folder / "camera.json").read_text())["frames"] == 10
        assert not list(folder.rglob("*.y4m"))
    data = subprocess.check_output(
        [
            "ffprobe",
            "-v",
            "error",
            "-of",
            "json",
            "-show_streams",
            str(out / "previs.mp4"),
        ]
    )
    (stream,) = json.loads(data)["streams"]
    assert (stream["nb_frames"], stream["avg_frame_rate"]) == ("20", "2/1")


def test_production_video_and_legacy_resume(tmp_path):
    import asyncio

    from realizer.config import Settings

    try:
        bob = find_bob()
    except FileNotFoundError:
        pytest.skip("Bob unavailable")
    project = Project.load(Path("examples/bob-camera.json"))
    project.shots = project.shots[:1]
    project.shots[0].takes = 1
    out = tmp_path / "run"
    settings = Settings(h3_provider="mock")
    asyncio.run(
        film.produce(
            project,
            out,
            settings,
            bob=bob,
            previs_video=True,
            previs_fps=2,
            previs_fast=True,
        )
    )
    report = json.loads((out / "report.json").read_text())
    assert Path(report["previs_video"]).is_file()
    assert Path(report["shots"][0]["previs_video"]).is_file()
    # Only a default stage may match a report from before custom sets existed.
    report["project"]["shots"][0]["camera"].pop("roll_deg")
    report["project"]["scenes"]["dock"].pop("previs_set")
    (out / "report.json").write_text(json.dumps(report))

    def reusable():
        return film._load_resumed_state(
            out,
            project,
            settings,
            vision=False,
            auto_flow_qa=False,
            previs_engine="bob",
        )[0]

    assert not reusable()
    project.scenes["dock"].previs_set = PrevisSet()
    assert 0 in reusable()
    project.shots[0].camera.roll_deg = 5
    assert not reusable()
