import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from examples.eval_capture_boat import score
from realizer.film_capture_boat import attach_boats, pose, position_boats
from realizer.film_capture_edit import Boat, Edit, edit_scene


def test_route_and_body_coordinates_are_independent_of_time_order():
    boat = Boat(route=[[-2, 1], [0, 3], [2, 1]])
    edit = Edit(water_z=2, boats={"launch": boat})
    assert pose(boat, 2, 0)[1] == pytest.approx(np.pi / 4)
    center, heading = pose(boat, 2, 0.5)
    assert center.tolist() == [0, 2, 2] and heading == 0
    assert pose(boat, 2, 1)[1] == pytest.approx(-np.pi / 4)
    source = {
        "xyz": np.array([[1, 2, 3]], np.float32),
        "rgb": np.zeros((1, 3), np.uint8),
        "confidence": np.ones(1),
    }
    _, cloud, changes = edit_scene({}, source, edit)
    motions = attach_boats(edit, cloud, changes)
    xyz = cloud["xyz"]
    position_boats(xyz, motions, edit, 1)
    end = xyz.copy()
    position_boats(xyz, motions, edit, 0)
    assert np.allclose(
        np.linalg.norm(xyz[1:] - [-2, 1, 2], axis=1),
        np.linalg.norm(end[1:] - [2, 1, 2], axis=1),
        atol=1e-6,
    )
    assert np.all(cloud["source_id"][1:] == -1)
    assert np.all(cloud["object_id"][1:] == 1)
    assert xyz[0].tolist() == [1, 2, 3]
    position_boats(xyz, motions, edit, 1)
    assert np.array_equal(xyz, end)


def test_invalid_routes_and_names():
    with pytest.raises(ValueError, match="progress"):
        Boat(route=[[0, 0], [0, 0], [1, 0]])
    boat = Boat(route=[[0, 0], [1, 0], [2, 1]])
    with pytest.raises(ValueError, match="water_z"):
        Edit(boats={"launch": boat})
    with pytest.raises(ValueError, match="unique"):
        Edit(boats={"launch": boat}, water_z=0, remove=["launch"])
    with pytest.raises(ValueError, match="duplicate"):
        edit_scene({"objects": {"launch": {}}}, {}, Edit(boats={"launch": boat}, water_z=0))


def test_cyan_tracker_reports_leak_and_reappearance():
    masks = np.zeros((6, 30, 40), np.uint8)
    masks[[1, 4], 8:12, 10:18] = 1
    images = np.zeros((6, 30, 40, 3), np.uint8)
    images[[1, 2, 4], 8:12, 10:18] = [241, 218, 0]
    images[:, 15:19, 23:29] = [155, 130, 10]  # Dim moored boat inside the search area.
    result = score(images, masks)
    assert result["within_8px"] == 2
    assert result["hidden"] == [2, 3]
    assert result["leaks"] == [2]
    assert result["first_match_after_occlusion"] == 4


def test_boat_depth_test_preserves_occluder_and_static_ids():
    from realizer.film_capture import merge_boats

    depth = np.array([[5, 0, 4, 6, 3]])
    static = np.array([[1, -1, 0, 0, 2]])
    moving = np.array([[0, 1, 2, 3, -1]])
    final = merge_boats(depth, static, np.array([[4, 8, 6, 6, 0]]), moving, 3)
    assert final.tolist() == [[3, 4, 0, 0, 2]]
    assert depth.tolist() == [[4, 8, 4, 6, 3]]
    assert static.tolist() == [[1, -1, 0, 0, 2]]


def test_pink_roof_ignores_cyan_crossing():
    mask = np.zeros((4, 30, 40), np.uint8)
    mask[1, 5:10, 4:9] = 1
    images = np.zeros((4, 30, 40, 3), np.uint8)
    images[1, 5:10, 4:9] = [175, 26, 255]
    images[1:3, 12:20, 3:10] = [241, 218, 0]
    result = score(images, mask, "pink", include_matches=True)
    assert result["matches"] == [1]
    assert result["hidden"] == [2]
    assert result["leaks"] == []


def test_crossing_requires_visible_overlap_not_just_aligned_boat_centers():
    from examples.eval_capture_boat import overlap_frames

    boats = {k: {"route": [[0, 0], [1, 0], [2, 0]]} for k in ("Ferry", "Launch")}
    pose = np.eye(3, 4).tolist()
    row = {
        "edit": {"boats": boats},
        "camera": {
            "K": [[80, 0, 320], [0, 80, 192], [0, 0, 1]],
            "world_to_camera": [pose] * 3,
        },
        "boat_poses_xyz_yaw_rad": [
            {"Ferry": [0, 0, 15, 0], "Launch": [x, 0, 25, 0]} for x in (0, 0, 30)
        ],
    }
    masks = {k: np.zeros((3, 384, 640), np.uint8) for k in boats}
    masks["Ferry"][[0, 2]] = 1
    assert overlap_frames(row, masks) == [0]


def test_projected_boat_colors_ignore_background_and_count_opposite_hue():
    from examples.eval_capture_sequence import boat_color_hits

    masks = np.zeros((7, 10, 12), np.uint8)
    masks[:, 1:4, 2:6] = 1
    masks[4, 1, 2] = 0
    images = np.zeros((7, 10, 12, 3), np.uint8)
    images[:, 5:] = [241, 218, 0]
    images[[0, 1, 3, 4, 6], 1:4, 2:4] = [241, 218, 0]
    images[[2, 3], 1:4, 4:6] = [175, 26, 255]
    assert boat_color_hits(images, masks, "cyan") == ({1}, {2})
    assert boat_color_hits(images, masks, "pink") == ({2}, {1})


def test_hidden_hull_rejects_distant_cyan_component():
    from examples.eval_capture_boat import projected_leaks

    row = {
        "edit": {"boats": {"Launch": {"route": [[0, 0], [1, 0], [2, 0]]}}},
        "camera": {
            "K": [[80, 0, 320], [0, 80, 192], [0, 0, 1]],
            "world_to_camera": [np.eye(3, 4).tolist()] * 2,
        },
        "boat_poses_xyz_yaw_rad": [{"Launch": [0, 0, 25, 0]}] * 2,
    }
    images = np.zeros((2, 384, 640, 3), np.uint8)
    images[:, 300:310, 100:110] = [241, 218, 0]
    images[1, 190:194, 318:322] = [241, 218, 0]
    assert projected_leaks(row, images, "Launch", "cyan", [0, 1]) == [1]
