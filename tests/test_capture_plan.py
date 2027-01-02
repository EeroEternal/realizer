import json

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from realizer.film_capture import rasterize
from realizer.film_capture_camera import Survey
from realizer.film_capture_edit import Edit, MotionLimits, camera_path
from realizer.film_capture_plan import motion_peaks, plan_camera, violations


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


@pytest.mark.parametrize("refine", [False, True])
def test_render_records_full_verification_and_resolved_edit(tmp_path, refine):
    from realizer.film_capture import render

    camera, edit = scene()
    edit.refine_orbit = refine
    edit.camera.motion_limits = MotionLimits(max_speed=1)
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
    assert not resolved.refine_orbit and edit.refine_orbit == refine
    stage = plan["refinement"] if refine else plan
    winner = stage["candidates"][stage["selected"]]
    assert resolved.camera.model_dump(mode="json") == winner["camera"]
    assert row["camera_motion"] == winner["motion"] == motion_peaks(row["camera"])
    resolved.camera.motion_limits = MotionLimits(max_speed=0.01)
    with pytest.raises(ValueError, match="max_speed"):
        render(tmp_path, tmp_path / "replay", edit=resolved)
    assert not (tmp_path / "replay").exists()
    if refine:
        assert winner["hidden"] == len(audit["hidden_frames"])
        assert winner["below_half"] == sum(v < 0.5 for v in audit["visible_fraction"])


def test_bend_preserves_boundaries_and_moving_pivot_even_with_offsets():
    camera, edit = scene()
    move = edit.camera.model_copy(
        update={"orbit_deg": -10, "offset": (1, 2, 3), "end_offset": (2, 3, 1), "tilt_deg": 8}
    )
    base = camera_path(camera, move, {}, boats=edit.boats)
    bent = camera_path(camera, move.model_copy(update={"orbit_bend_deg": 2}), {}, boats=edit.boats)
    a, b = [np.array(path["world_to_camera"]) for path in (base, bent)]
    assert np.allclose(a[[0, -1]], b[[0, -1]])
    assert not np.allclose(a[60], b[60])
    assert np.allclose(np.linalg.det(b[:, :, :3]), 1)
    for i, t in enumerate(np.linspace(0, 1, len(a))):
        pivot = [*edit.boats["boat"].center_xy(t), edit.water_z, 1]
        assert np.allclose(a[i] @ pivot, b[i] @ pivot)
    delta = np.array(bent["poses"])[:, 1:4] - np.array(base["poses"])[:, 1:4]
    assert np.linalg.norm(delta[[1, -2]], axis=1).max() < 0.002


def test_refine_without_reframing_recovers_occluded_point():
    camera, edit = scene()
    edit.camera.tilt_deg = 15
    edit.auto_frame = False
    edit.refine_orbit = True
    move, path, plan = select(camera, edit, blocker=True)
    assert len(plan["candidates"]) == 1
    assert move.offset == edit.camera.offset and move.tilt_deg == 15
    report = plan["refinement"]
    original = report["candidates"][0]
    assert original["hidden"] == 124
    winner = report["candidates"][report["selected"]]
    assert 2 <= winner["hidden"] < original["hidden"]
    assert winner["camera"] == move.model_dump(mode="json")
    assert path == camera_path(camera, move, {}, boats=edit.boats)
    assert select(camera, edit)[2]["refinement"]["selected"] == 0


def test_bend_requires_follow_and_limits_search():
    with pytest.raises(ValueError, match="follow"):
        Edit(refine_orbit=True)
    with pytest.raises(ValueError, match="follow"):
        Edit(camera={"orbit_bend_deg": 2})
    camera, edit = scene()
    edit.auto_frame = False
    edit.refine_orbit = True
    edit.camera.orbit_bend_deg = 15
    _, _, plan = select(camera, edit)
    assert [s["camera"]["orbit_bend_deg"] for s in plan["refinement"]["candidates"]] == [15, 14, 13]


def test_tiny_visible_sliver_does_not_outweigh_motion_cost():
    from realizer.film_capture_plan import refine_orbit

    camera, edit = scene()

    def measure(move, path, indices):
        return {
            "clipped": 0,
            "min_margin_px": 50,
            "hidden": 0 if move.orbit_bend_deg else len(indices),
            "outside_plate": 0,
            "usable_visibility": 0,
        }

    move, _, report = refine_orbit(camera, edit.camera, {}, edit.boats, measure)
    assert move.orbit_bend_deg == 0
    assert report["selected"] == 0


def test_cross_score_aligns_visible_surfaces_by_first_pixel_and_depth():
    from examples.eval_capture_orbit import align_tracks

    first = [[0.2, 0.1, 0.3, 0.1, 7], [0.4, 0.6, 0.4, 0.6, 9], [0.5, 0.1, 0.5, 0.1, 1]]
    second = [[0.4, 0.6, 0.7, 0.6, 9], [0.2, 0.1, 0.4, 0.1, 7], [0.5, 0.1, 0.2, 0.2, 2]]
    a, b = align_tracks([first, []], [second, []])
    assert a == [first[:2], []]
    assert b == [[second[1], second[0]], []]


def test_cross_score_rejects_different_endpoints(tmp_path):
    from examples.eval_capture_orbit import compare

    a, b = tmp_path / "a", tmp_path / "b"
    for folder in (a, b):
        folder.mkdir()
        (folder / "frame001.png").write_bytes(b"start")
        (folder / "frame124.png").write_bytes(folder.name.encode())
    with pytest.raises(ValueError, match="frame124"):
        compare(a, b, None, None)


def test_motion_stats_use_centers_and_frame_rate():
    from examples.eval_capture_orbit import motion_stats

    row = {"fps": 2, "camera": {"poses": [[1, 0, 0, 0], [2, 3, 4, 0], [3, 6, 8, 1]]}}
    assert motion_stats(row) == pytest.approx(
        {"peak_speed": 2 * np.sqrt(26), "peak_acceleration": 4}
    )


@pytest.mark.parametrize(
    "limits", [{}, {"max_speed": 0}, {"max_jerk": -1}, {"max_acceleration": float("inf")}]
)
def test_invalid_motion_limits(limits):
    with pytest.raises(ValueError):
        Edit(camera={"motion_limits": limits})


def test_motion_peaks_include_jerk_and_accept_equality():
    path = {"poses": [[1, 0, 0, 0], [2, 0, 0, 0], [3, 0, 0, 0], [4, 3, 4, 0]]}
    peaks = motion_peaks(path, 2)
    assert peaks == {"peak_speed": 10, "peak_acceleration": 20, "peak_jerk": 40}
    move = Edit(
        camera={"motion_limits": {"max_speed": 10, "max_acceleration": 19, "max_jerk": 39}}
    ).camera
    assert violations(move, peaks) == ["max_acceleration", "max_jerk"]


def test_reject_infeasible_camera_before_projection():
    camera, edit = scene()
    edit.camera.motion_limits = MotionLimits(max_speed=0.1)
    with pytest.raises(ValueError, match="motion_limits"):
        plan_camera(camera, edit, {}, None, None, None, None)


def test_refinement_repairs_infeasible_bend_without_scoring_rejected_angles():
    camera, edit = scene()
    edit.camera.motion_limits = MotionLimits(max_jerk=0.01)
    edit.camera.orbit_bend_deg = 2
    edit.auto_frame = False
    edit.refine_orbit = True
    move, _, plan = select(camera, edit)
    assert plan["candidates"][0]["requires_refinement"] == ["max_jerk"]
    assert move.orbit_bend_deg == 0
    stage = plan["refinement"]
    for i, candidate in enumerate(stage["candidates"]):
        if i != stage["selected"]:
            assert candidate["rejected"] == ["max_jerk"]
            assert "mean_visible" not in candidate
