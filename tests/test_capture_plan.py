import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from realizer.film_capture import rasterize
from realizer.film_capture_camera import Survey
from realizer.film_capture_edit import Edit, camera_path
from realizer.film_capture_plan import plan_camera


def scene():
    pose = {
        "C": [0, 0, 6],
        "R": [[1, 0, 0], [0, 0, -1], [0, 1, 0]],
        "f": 320,
        "cx": 320.5,
        "cy": 192,
    }
    camera = Survey({"0": pose, "200": pose}, 640, 384, 24).path(0)
    edit = Edit(
        auto_frame=True,
        camera={"follow": ["boat"], "fixed_source": True},
        boats={"boat": {"route": [[0, 10], [1, 10], [2, 10]]}},
        water_z=0,
    )
    return camera, edit


def select(camera, edit, blocker=False, plate=False):
    xyz = np.zeros((2, 3), np.float32)

    def project(i, matrix):
        xyz[1] = [2 * i / 123, 10, 0]
        xyz[0] = [xyz[1, 0], 5, 3] if blocker else [0, 0, 0]
        depth, index = rasterize(xyz, matrix)
        return depth, index, None, None, None

    return plan_camera(
        camera, edit, {}, xyz, {"boat": (slice(1, 2), None)}, project, rasterize, plate=plate
    )


def test_auto_frame_moves_subject_off_edge_and_replays():
    camera, edit = scene()
    move, path, plan = select(camera, edit)
    assert plan["candidates"][0]["hidden"] == 25
    winner = plan["candidates"][plan["selected"]]
    assert winner["hidden"] == 0
    assert winner["min_margin_px"] > 32
    assert move.tilt_deg > 0
    assert edit.camera.tilt_deg == 0
    replay = camera_path(camera, type(move).model_validate(winner["camera"]), {}, boats=edit.boats)
    assert replay == path


def test_occlusion_selects_translation_and_keeps_requested_move_on_tie():
    camera, edit = scene()
    edit.camera.tilt_deg = 15
    move, _, plan = select(camera, edit, True)
    assert plan["candidates"][0]["hidden"] == 25
    assert move.offset != (0, 0, 0)
    assert plan["candidates"][plan["selected"]]["mean_visible"] == 1
    assert select(camera, edit)[2]["selected"] == 0


def test_auto_frame_requires_targets_and_camera_above_water():
    with pytest.raises(ValueError, match="follow"):
        Edit(auto_frame=True)
    camera, edit = scene()
    edit.camera.offset = (0, 0, -7)
    with pytest.raises(ValueError, match="above water"):
        select(camera, edit)


def test_plate_penalty_uses_uncovered_pixels():
    camera, edit = scene()
    _, _, plan = select(camera, edit, plate=True)
    original, tilted = plan["candidates"][:2]
    assert tilted["outside_plate"] > original["outside_plate"]
    assert all(0 <= c["outside_plate"] <= 1 for c in plan["candidates"])


def test_render_records_full_verification_and_resolved_edit(tmp_path):
    from realizer.film_capture import render

    camera, edit = scene()
    pose = {
        "C": camera["poses"][0][1:4],
        "R": np.array(camera["world_to_camera"][0])[:, :3].tolist(),
        "f": 320,
        "cx": 320.5,
        "cy": 192,
    }
    meta = {
        "schema": "realizer.capture.v1",
        "poses": {"0": pose, "200": pose},
        "width": 640,
        "height": 384,
        "fps": 24,
        "units": "arbitrary",
        "dense_points": 1,
    }
    (tmp_path / "world.json").write_text(json.dumps(meta))
    np.savez(
        tmp_path / "mvs_cloud.npz",
        xyz=[[0, 15, 5]],
        rgb=np.array([[1, 2, 3]], np.uint8),
        confidence=[1.0],
        support=[1],
    )
    out = tmp_path / "guide"
    row = json.loads(render(tmp_path, out, edit=edit).read_text())[0]
    plan = row["camera_plan"]
    audit = plan["verification"]["boat"]
    assert len(audit["margin_px"]) == len(audit["visible_fraction"]) == 124
    assert audit["hidden_frames"] == [
        i for i, frame in enumerate(row["visibility"]) if not frame["objects"]["boat"]
    ]
    resolved = Edit.model_validate_json((out / "edit.json").read_text())
    assert not resolved.auto_frame and edit.auto_frame
    assert resolved.camera.model_dump(mode="json") == plan["candidates"][plan["selected"]]["camera"]
