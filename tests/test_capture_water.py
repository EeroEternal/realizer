import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from realizer.film_capture import rasterize
from realizer.film_capture_edit import Boat, Edit, Water
from realizer.film_capture_water import shade_water, wake, water_samples


def test_water_plane_uses_pixel_centers_height_and_world_bounds():
    projection = np.array([[2.0, 0, 0, 0], [0, 2.0, 0, 0], [0, 0, -1.0, 3.0]])
    mask = np.ones((3, 4), bool)
    mask[1, 1] = False
    y, x, xy = water_samples(mask, projection, 1, ((1, 0), (3, 2)))
    assert list(zip(x, y, strict=True)) == [(1, 0), (2, 0), (2, 1)]
    assert np.allclose(xy, [[1.5, 0.5], [2.5, 0.5], [2.5, 1.5]])
    assert not len(water_samples(mask, projection, 4, ((0, 0), (3, 3)))[0])


def test_foam_follows_historical_stern_and_fades():
    poses = np.array([[0, 0, 0, 0], [1, 0, 0, 0], [2, 0, 0, 0]], float)
    xy = np.array([[-1, 0], [4, 0], [0, 8]], float)

    def trail(history):
        return wake(xy, history, (2, 1, 1), 10, 0.5)

    assert not trail(poses[:1]).any()
    active = trail(poses)
    assert active[0] > 0.1 and active[1:].max() < 0.001
    assert not trail(np.repeat(poses[:1], 3, axis=0)).any()
    stopped = np.concatenate((poses, np.repeat(poses[-1:], 6, axis=0)))
    assert not trail(stopped).any()


def test_reflections_do_not_modify_geometry_or_unavailable_background():
    boat = Boat(route=[[0, 0], [1, 0], [2, 0]])
    edit = Edit(water_z=0, water=Water(bounds=((0, 0), (8, 8)), foam=0), boats={"B": boat})
    projection = np.array([[5.0, 0, 0, 0], [0, 5.0, 0, 0], [0, 0, -1.0, 5.0]])
    # Mirroring z=1 below the water moves the projected row from 6 to 4.
    points = np.array([[x, 5, 1] for x in range(1, 9)], np.float32)
    colors = np.full_like(points, 220, dtype=np.uint8)
    rgb = np.zeros((8, 8, 3), np.uint8)
    mask = np.ones((8, 8), bool)
    mask[:, 3:5] = False
    layers = shade_water(
        rgb, mask, projection, edit, [{"B": [0, 0, 0, 0]}], points, colors, rasterize, 24
    )
    assert np.array_equal(np.flatnonzero(layers[:, :, 0].any(axis=1)), [4])
    assert not layers[:, :, 1].any()
    assert not rgb[~mask].any() and not layers[~mask].any()
    assert (points[:, 2] == 1).all()


def test_water_needs_boats_and_valid_bounds():
    with pytest.raises(ValueError, match="boats"):
        Edit(water_z=0, water={"bounds": [[0, 0], [1, 1]]})
    with pytest.raises(ValueError, match="ascending"):
        Water(bounds=((1, 0), (0, 1)))
    with pytest.raises(ValueError):
        Water(bounds=((0, 0), (1, 1)), lifetime=0)


def test_water_change_gain_separates_effects_and_handles_negative_luma():
    from examples.eval_capture_water import compare

    alpha = np.array([[50, 0], [0, 100], [80, 90], [10, 0]], np.uint8)
    dry = np.array([210, 20, 0, 0], np.uint8)
    guide = np.array([90, 220, 30, 10], np.uint8)
    video = np.array([150, 70, 130, 100], np.uint8)
    result = compare(alpha, dry, guide, dry, video)
    assert result["reflection"]["gain"] == 0.5
    assert result["foam"]["gain"] == 0.25
    assert result["foam"]["pixels"] == 1
    assert compare(alpha, dry, dry, dry, video)["foam"]["gain"] is None


def test_water_evaluation_rejects_different_routes(tmp_path):
    import json

    from examples.eval_capture_water import evaluate

    dry, wet = tmp_path / "dry", tmp_path / "wet"
    dry.mkdir()
    wet.mkdir()
    (dry / "manifest.json").write_text(json.dumps([{"boat_poses_xyz_yaw_rad": [1]}]))
    (wet / "manifest.json").write_text(
        json.dumps([{"water_effects": {}, "boat_poses_xyz_yaw_rad": [2]}])
    )
    with pytest.raises(ValueError, match="matching"):
        evaluate(dry, wet, [])
