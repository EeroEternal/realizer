import itertools
import json
import math
import struct
import subprocess
from pathlib import Path

import pytest

from realizer import film
from realizer.film_previs_bob import build_pipe, find_bob
from realizer.film_previs_motion import fall_keys
from realizer.film_previs_world import plan_world, prepare_world
from realizer.film_project import Project
from realizer.film_writer import Beat, Production, Screenplay


@pytest.fixture
def project():
    return Project.load(Path("examples/bob-courier.json"))


def test_release_and_import(project):
    state, steps = plan_world(project)
    state.scenes["quay"] = steps[0].after
    assert steps[0].after.positions["case"] == pytest.approx((1.55, -0.36, 0.51))
    assert steps[1].stage["props"]["case"]["center"] == pytest.approx(
        [1.55, -0.36, 0.51]
    )
    assert "fall" not in steps[1].stage["props"]["case"]
    project.previs_initial = state
    project.actors["Lin"].previs_rig = None
    project.shots = project.shots[1:]
    assert plan_world(project)[1][0].cast == steps[1].cast


def test_place(project):
    project.shots[0].prop_drops.clear()
    with pytest.raises(ValueError, match="matching-height"):
        plan_world(project)
    bench = project.scenes["quay"].previs_set.props["bench"]
    bench.center = (1.55, -0.36, 0.24)
    bench.size = (0.76, 0.42, 0.48)
    assert plan_world(project)[1][0].after.positions["case"] == (1.55, -0.36, 0.65)


def test_drop_without_actor(project):
    project.shots[0].cast.clear()
    project.scenes["quay"].previs_set.props["case"].center = (-1.55, -0.36, 1.4)
    step = plan_world(project)[1][0]
    assert step.after.positions["case"] == pytest.approx((-1.55, -0.36, 0.65))
    assert step.stage["props"]["case"]["fall"][0] == (0, 1.4)
    with pytest.raises(ValueError, match="settle"):
        fall_keys(1.4, 0.65, 0.1, 0.32)
    with pytest.raises(ValueError, match="inside"):
        fall_keys(0.4, 0.65, 1, 0)


def test_invalid_carry(project):
    project.actors["Lin"].previs_rig = "marker"
    with pytest.raises(ValueError, match="biped"):
        plan_world(project)
    project.actors["Lin"].previs_rig = "biped"
    role = project.shots[0].cast["Lin"]
    role.start = (0, 0, 0)
    with pytest.raises(ValueError, match="place handle"):
        plan_world(project)
    role.carry = "bench"
    with pytest.raises(ValueError, match="handle=true"):
        plan_world(project)


def test_writer(project):
    beat = Beat(
        scene="quay",
        cast=["Lin"],
        action="Carry",
        lighting="day",
        lens_mm=43,
        movement="locked",
        outcome="Delivered",
        actor_starts={"Lin": (-1.55, 0, 0)},
        actor_ends={"Lin": (1.55, 0, 0)},
        carries={"Lin": "case"},
        actor_gaits={"Lin": "run"},
        prop_drops={"case": 0.32},
    )
    script = Screenplay(
        title="Pier",
        logline="Delivery",
        actors={"Lin": {"appearance": "Courier", "previs_rig": "biped"}},
        scenes=project.scenes,
        shots=[beat],
    )
    shot = script.compile(Production(shots=1)).shots[0]
    assert shot.cast["Lin"].carry == "case"
    assert shot.cast["Lin"].gait == "run"
    assert shot.prop_drops == {"case": 0.32}


def test_native_grip_and_clips(project, tmp_path):
    try:
        bob = find_bob()
    except FileNotFoundError:
        pytest.skip("Bob unavailable")
    prepare_world(project, tmp_path, bob, film.save)
    data = (tmp_path / "world/actor-000.glb").read_bytes()
    glb = json.loads(data[20 : 20 + struct.unpack_from("<I", data, 12)[0]])
    assert len(glb["skins"]) == 1
    assert {a["name"] for a in glb["animations"]} == {"idle", "walk", "run"}
    step = plan_world(project)[1][0]
    pipe = build_pipe(
        {
            "camera": project.shots[0].camera.model_dump(mode="json"),
            "duration": 6,
            "video": True,
            "fps": 24,
            "stage": step.stage,
            "cast": step.cast,
        }
    )
    index = list(step.stage["props"]).index("case")
    pipe += f'\nprint(bone(_cast_0_lin_pose,"hand_r"))\nprint(_parcel{index})\n'
    heights = []
    for frame in range(144):
        t = frame / 143
        result = subprocess.run(
            [bob, "eval", "--set", f"progress={t}", "-"],
            input=pipe,
            text=True,
            capture_output=True,
            check=True,
            timeout=10,
        )
        hand, box = map(json.loads, result.stdout.strip().splitlines()[-2:])
        if 0.12 <= t <= 0.78:
            assert math.dist(hand, [*box[:2], box[2] + 0.265]) < 1e-6
        elif t > 0.78:
            heights.append(box[2])
    assert min(heights) >= 0.51 - 1e-6
    assert heights[-1] == pytest.approx(0.51)
    assert any(b > a for a, b in itertools.pairwise(heights))


def test_carry_prompt_follows_blocking_without_mutating_script(project):
    shot = project.shots[0]
    original = shot.prompt
    baseline = project.prompt(shot)
    shot.cast["Lin"].carry_pose = "thigh"
    rendered = project.prompt(shot)
    assert "Lin holds the case by its top handle in the right hand" in rendered
    assert "beside the thigh" in rendered
    assert shot.prompt == original
    shot.cast["Lin"].carry_pose = "hip"
    assert "handle at belt level" in project.prompt(shot)
    shot.cast["Lin"].carry_pose = None
    assert project.prompt(shot) == baseline
    from realizer.film_project import Blocking

    with pytest.raises(ValueError, match="carry_pose requires"):
        Blocking(carry_pose="hip")
