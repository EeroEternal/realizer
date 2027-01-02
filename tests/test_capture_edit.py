import json

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from realizer.film_capture import object_anchor, render
from realizer.film_capture_camera import Survey
from realizer.film_capture_edit import (
    Building,
    CameraMove,
    Edit,
    Sun,
    camera_path,
    edit_scene,
    shell,
    sunlight,
)


def pose(x):
    return {
        "C": [x, 0, 0],
        "R": cv2.Rodrigues(np.array([0.0, 0.0, 0.23]))[0].tolist(),
        "f": 320,
        "cx": 320,
        "cy": 192,
    }


def test_orbit_keeps_pivot_and_roll_with_fixed_source():
    path = Survey({"0": pose(0), "200": pose(5)}, 640, 384, 24).path(0)
    pivot = np.array([2, 3, 5])
    p = camera_path(path, CameraMove(orbit_deg=90, pivot=tuple(pivot), fixed_source=True), {})
    rt = np.array(p["world_to_camera"])
    assert np.allclose(rt @ [*pivot, 1], rt[0] @ [*pivot, 1])
    assert np.allclose(p["poses"][-1][1:4], [5, 1, 0])
    assert np.allclose(np.linalg.det(rt[:, :, :3]), 1)
    assert np.allclose(rt[0], path["world_to_camera"][0])
    assert path["poses"][-1][1] == pytest.approx(3.075)


def test_offsets_and_unknown_pivot():
    path = Survey({"0": pose(0), "200": pose(5)}, 640, 384, 24).path(0)
    p = camera_path(path, CameraMove(offset=[0, 0, -10], end_offset=[1, 2, 3]), {})
    assert np.allclose(p["poses"][0][1:4], [0, 0, -10])
    assert np.allclose(p["poses"][-1][1:4], [4.075, 2, 3])
    with pytest.raises(ValueError, match="pivot"):
        camera_path(path, CameraMove(pivot="missing", orbit_deg=20), {})


def test_rotated_selection_origin_and_new_geometry():
    obj = {"corner": [0, 0, 0], "size": [2, 1, 4], "yaw_rad": np.pi / 2}
    meta = {"objects": {"house": obj}}
    cloud = {
        "xyz": np.array([[-0.5, 1.5, 2.0], [1.5, 0.5, 2.0]]),
        "rgb": np.zeros((2, 3), np.uint8),
        "confidence": np.ones(2),
    }
    added = Building(corner=[0, 0, 1], size=[1, 1, 1], color=[255, 0, 0], spacing=1)
    objects, c, counts = edit_scene(
        meta, cloud, Edit(move={"house": [1, 0, 0]}, add={"new": added})
    )
    assert counts == {"house": 1, "new": 5}
    assert objects["house"]["corner"] == [1, 0, 0] and obj["corner"] == [0, 0, 0]
    assert np.allclose(c["xyz"][0], [0.5, 1.5, 2.0]) and cloud["xyz"][0, 0] == -0.5
    assert np.allclose(c["xyz"][1], cloud["xyz"][1])
    assert c["source_id"].tolist() == [0, 1] + [-1] * 5
    assert c["object_id"].tolist() == [1, 0] + [2] * 5
    assert np.allclose(c["confidence"][2:], 0.5)
    objects, c, _ = edit_scene(meta, cloud, Edit(remove=["house"]))
    assert not objects and c["source_id"].tolist() == [1]
    with pytest.raises(ValueError, match="selection"):
        edit_scene({"objects": {"a": obj, "b": obj}}, cloud, Edit(remove=["a", "b"]))
    with pytest.raises(ValueError, match="too large"):
        shell(added.model_copy(update={"spacing": 1e-5}))


def test_shadow_along_x_and_altitude():
    xyz = np.array([[0, 0, 0], [5, 0, 5], [0, 4, 0]], dtype=float)
    sun = Sun(azimuth_deg=0, altitude_deg=45, cell=1, bias=0.5, shadow=0.4)
    assert np.allclose(sunlight(xyz, sun), [0.4, 1, 1])


@pytest.mark.parametrize("multi", [False, True])
def test_full_render_preserves_provenance_and_leaves_background_unsupported(tmp_path, multi):
    from realizer.film_capture import encode

    world = tmp_path / "world"
    world.mkdir()
    meta = {
        "schema": "realizer.capture.v1",
        "poses": {"0": pose(0), "200": pose(0)},
        "width": 640,
        "height": 384,
        "fps": 24,
        "units": "arbitrary",
        "dense_points": 2,
    }
    (world / "world.json").write_text(json.dumps(meta))
    np.savez(
        world / "mvs_cloud.npz",
        xyz=[[0, 0, 5], [0, 0, 7]],
        rgb=np.array([[0, 255, 0], [0, 0, 255]], np.uint8),
        confidence=[0.7, 0.5],
        support=[1, 1],
    )
    ref = tmp_path / "ref"
    ref.mkdir()
    (ref / "reference.json").write_text(json.dumps({"source_frames": list(range(124))}))
    with encode(ref / "reference.mp4") as stream:
        frame = bytes([40]) * (640 * 384 * 3)
        for _ in range(124):
            stream.write(frame)
    edit = Edit(
        camera=CameraMove(fixed_source=True),
        add={
            "tower": {
                "corner": [-0.1, -0.1, 1],
                "size": [0.2, 0.2, 1],
                "color": [240, 80, 0],
                "spacing": 0.05,
            }
        },
    )
    out = tmp_path / "out"
    with pytest.raises(ValueError, match="anchor object"):
        render(world, out, edit=edit, background=ref, anchor_object="missing")
    with pytest.raises(ValueError, match="distinct"):
        render(world, out, edit=edit, anchor_object="tower", extra_anchors=("tower",))
    if multi:
        edit.add["other"] = edit.add["tower"].model_copy(update={"corner": (0.3, -0.1, 1.0)})
    path = render(
        world,
        out,
        edit=edit,
        background=ref,
        anchor_object="tower",
        extra_anchors=("other",) if multi else (),
        lock_object="tower" if multi else None,
        extra_locks=("other",) if multi else (),
        lock_static=multi,
    )
    row = json.loads(path.read_text())[0]
    anchor = row["object_anchor"]
    with np.load(out / anchor["masks"]) as data:
        visible = data["visible"]
    assert visible.shape == (124, 384, 640)
    assert visible.sum((1, 2)).tolist() == [v["objects"]["tower"] for v in row["visibility"]]
    assert np.array_equal(
        np.array(anchor["coverage"]).sum((1, 2)) * 1024,
        visible[row["sample_indices"]].sum((1, 2)),
    )
    assert row["visibility"][0]["objects"]["tower"] > 0
    if multi:
        assert row["lock_object"] == "tower"
        with np.load(out / "static-lock.npz") as saved:
            assert np.array_equal(np.diff(saved["offsets"]), visible.sum((1, 2)))
            assert np.array_equal(
                saved["pixels"][: saved["offsets"][1]], np.flatnonzero(visible[0])
            )
        assert row["object_ids"] == {"1": "tower", "2": "other"}
        (other,) = row["additional_anchors"]
        assert other["name"] == "other"
        with np.load(out / other["masks"]) as data:
            second = data["visible"]
        assert row["extra_locks"] == ["other"]
        with np.load(out / "static-lock-1.npz") as saved:
            assert np.array_equal(np.diff(saved["offsets"]), second.sum((1, 2)))
        depth = np.load(out / "static-depth.npy", mmap_mode="r")
        assert not depth[(visible | second).astype(bool)].any()
        assert second.any() and not (visible & second).any()
        union = (visible | second)[row["sample_indices"]]
        assert np.array_equal(
            np.array(row["anchor_union_coverage"]), union.reshape(37, 12, 32, 20, 32).mean((2, 4))
        )
    else:
        assert row["object_ids"] == {"1": "tower"}
        assert "anchor_union_coverage" not in row
    with np.load(out / "sample-000.npz") as sample, np.load(out / "provenance.npz") as src:
        mask = sample["background"]
        assert mask.sum() > 0 and not sample["confidence"][mask].any()
        assert (sample["point_id"][mask] == -1).all()
        assert (src["source_id"][sample["point_id"][sample["point_id"] >= 0]] == -1).any()
    assert "o tower" in (out / "buildings.obj").read_text()


def test_density_filter_keeps_user_edits_and_dense_regions():
    from realizer.film_capture_background import sparse_pixels

    index = np.full((40, 40), -1, np.int32)
    index[3, 3] = 0
    index[5, 5] = 1
    index[15:35, 15:35] = 2
    drop = sparse_pixels(index, 0.25, np.array([0, 1, 0]))
    assert drop[3, 3] and not drop[5, 5] and not drop[20, 20]
    assert not drop[index < 0].any()
    assert not sparse_pixels(index, 0).any()


def test_plate_volume_drops_only_unedited_measurements():
    obj = {"corner": [0, 0, 0], "size": [1, 1, 1], "yaw_rad": 0}
    cloud = {
        "xyz": np.array([[0.5, 0.5, 0.5], [2.0, 1.0, 1.0], [8.0, 8.0, 8.0]]),
        "rgb": np.zeros((3, 3), np.uint8),
        "confidence": np.ones(3),
    }
    edit = Edit(move={"house": [1, 0, 0]}, plate_box=([0, 0, 0], [3, 3, 3]))
    _, c, _ = edit_scene({"objects": {"house": obj}}, cloud, edit)
    assert c["source_id"].tolist() == [0, 2]
    assert c["plate_region"].tolist() == [False, True, False]
    with pytest.raises(ValueError, match="plate_box"):
        Edit(plate_box=([1, 0, 0], [1, 1, 1]))


def test_facade_alters_colors_only_and_keeps_stable_sample_ids():
    box = Building(corner=[0, 0, 0], size=[5, 6, 8], color=[210, 95, 55], spacing=0.15)
    points, flat = shell(box)
    same, detailed = shell(box.model_copy(update={"floors": 3}))
    assert np.array_equal(points, same)
    assert not np.array_equal(flat, detailed)
    assert np.any(detailed[:, 2] > detailed[:, 0])


def test_object_anchor_respects_occlusion_and_missing_pixels():
    owners = np.array([0, 1, 2])
    index = np.array([[-1, 2, 0], [1, 2, -1]])
    mask, box = object_anchor(index, owners, 2)
    assert mask.tolist() == [[0, 1, 0], [0, 1, 0]]
    assert box == [1, 0, 1, 2]
    assert object_anchor(np.full_like(index, -1), owners, 2)[1] is None


@pytest.mark.parametrize("follow", [["a"], ["a", "b"]])
def test_follow_keeps_moving_midpoint_in_camera_space(follow):
    path = Survey({"0": pose(0), "200": pose(5)}, 640, 384, 24).path(0)
    edit = Edit(
        water_z=7,
        camera={"follow": follow, "orbit_deg": -20, "fixed_source": True},
        boats={
            "a": {"route": [[1, 2], [5, 6], [8, 2]]},
            "b": {"route": [[8, 4], [6, 7], [3, 4]]},
        },
    )
    shot = camera_path(path, edit.camera, {}, boats=edit.boats)
    rt = np.asarray(shot["world_to_camera"])
    targets = []
    for t in np.linspace(0, 1, len(rt)):
        centers = [edit.boats[name].center_xy(t) for name in follow]
        targets.append([*np.mean(centers, axis=0), edit.water_z, 1])
    projected = np.einsum("nij,nj->ni", rt, targets)
    assert np.allclose(projected, projected[0])
    assert np.allclose(rt[0], path["world_to_camera"][0])
    assert np.allclose(np.linalg.det(rt[:, :, :3]), 1)
    assert not np.allclose(rt[0], rt[-1])


def test_follow_validation():
    with pytest.raises(ValueError, match="unknown follow"):
        Edit(camera={"follow": ["missing"]})
    with pytest.raises(ValueError, match="distinct"):
        CameraMove(follow=["a", "a"])
    with pytest.raises(ValueError, match="pivot"):
        CameraMove(follow=["a"], pivot="tower")
