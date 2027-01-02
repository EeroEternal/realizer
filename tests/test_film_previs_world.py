import json
import sys
from pathlib import Path

import pytest
from pydantic import ValidationError

from realizer import film
from realizer.film_previs_bob import find_bob
from realizer.film_previs_world import plan_world, record_shot
from realizer.film_project import PrevisWorld, Project


def example():
    return Project.load(Path("examples/bob-world.json"))


def test_saved_positions_are_per_scene_and_only_completed_shots_are_published(tmp_path):
    project = example()
    original = project.model_dump_json()
    state, steps = plan_world(project)
    assert not state.scenes
    assert steps[0].after.actors["Lin"] == (0.35, 0.2, 0)
    assert steps[1].stage["props"]["parcel"]["center"] == [1.45, 1.4, 1.05]
    assert steps[2].stage["props"]["parcel"]["center"] == [0.35, -0.45, 0.32]
    assert steps[2].cast["Lin"]["start"] == [0.35, 0.2, 0]
    assert steps[2].previous == 1
    assert steps[2].after.positions["parcel"] == (1.65, -0.45, 0.32)
    assert steps[0].after.positions["parcel"] == (0.35, -0.45, 0.32)
    assert original == project.model_dump_json()
    (tmp_path / "world").mkdir()
    folder = tmp_path / "shot-001"
    folder.mkdir()
    record_shot(state, steps[0], folder, film.save)
    saved = PrevisWorld.model_validate_json((tmp_path / "world/state.json").read_text())
    assert saved.scenes == {"pier": steps[0].after}


def test_absent_actor_keeps_position_and_explicit_zero_resets_it():
    project = example()
    project.shots[1].scene = "pier"
    project.shots[-1].cast["Bo"].start = (0, 0, 0)
    project = Project.model_validate_json(
        project.model_dump_json(exclude_defaults=True)
    )
    _, steps = plan_world(project)
    assert not steps[1].cast
    assert steps[2].cast["Lin"]["start"] == [0.35, 0.2, 0]
    assert steps[2].cast["Bo"]["start"] == [0, 0, 0]


def test_unnamed_continuation_only_inherits_its_source():
    project = Project.load(Path("examples/film.json"))
    project.shots[0].cast["Lin"].end = (1, 2, 0)
    _, steps = plan_world(project)
    assert steps[1].cast["Lin"]["start"] == [1, 2, 0]
    project.shots[1].continue_previous = False
    assert plan_world(project)[1][1].cast["Lin"]["start"] == [0, 0, 0]


def test_world_validation():
    project = example()
    project.shots[0].prop_moves["not_declared"] = (0, 0, 0)
    with pytest.raises(ValueError, match="unknown prop"):
        plan_world(project)
    with pytest.raises(ValidationError):
        PrevisWorld(version=2)
    with pytest.raises(ValidationError, match="duplicate actor slot"):
        PrevisWorld(version=1, actor_slots={"a": 0, "b": 0})
    project = example()
    world, steps = plan_world(project)
    world.scenes["pier"] = steps[0].after
    project.previs_initial = world
    project.scenes["pier"].previs_set.layout = "room"
    with pytest.raises(ValueError, match="conflict"):
        plan_world(project)


def test_bob_cross_project_restore(tmp_path, monkeypatch):
    try:
        find_bob()
    except FileNotFoundError:
        pytest.skip("Bob unavailable")
    first, second = tmp_path / "a", tmp_path / "b"
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "realizer-film",
            "examples/bob-world.json",
            "--previs-only",
            "--bob",
            "--out",
            str(first),
        ],
    )
    film.main()
    manifest = json.loads((first / "world/manifest.json").read_text())
    assert manifest["shots"] == ["set-001", "set-002", "set-001"]
    for glb in (first / "world").glob("*.glb"):
        assert glb.read_bytes()[:4] == b"glTF"
    assert len(list((first / "world").glob("*.glb"))) == 6
    saved_path = first / "world/state.json"
    saved = saved_path.read_bytes()
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "realizer-film",
            "examples/bob-world-next.json",
            "--previs-only",
            "--previs-state",
            str(saved_path),
            "--out",
            str(second),
        ],
    )
    film.main()
    assert saved == saved_path.read_bytes()
    assert (first / "shot-001/end.png").read_bytes() == (
        first / "shot-003/start.png"
    ).read_bytes()
    assert (first / "shot-003/end.png").read_bytes() == (
        second / "shot-001/start.png"
    ).read_bytes()
    assert json.loads((second / "world/state.json").read_text())["scenes"]["pier"][
        "positions"
    ]["parcel"] == [0, -0.45, 0.32]
