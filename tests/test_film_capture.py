import json

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from realizer.film_capture import paint, rasterize, render, visible_pairs
from realizer.film_capture_camera import Survey, import_world, load_cloud
from realizer.film_capture_layout import buildings, export_layout


def pose(x, roll=0):
    r = cv2.Rodrigues(np.array([0.0, 0.0, roll]))[0]
    return {"C": [x, 0, 0], "R": r.tolist(), "f": 1188, "cx": 1024, "cy": 540, "k": -0.017}


def test_interpolate_actual_frame_numbers_roll_and_center_crop():
    s = Survey({"150": pose(12, 1.2), "0": pose(0), "30": pose(0)}, 2048, 1080, 25)
    center, r = s.sample(90)
    assert np.allclose(center, [6, 0, 0])
    assert np.allclose(r, pose(0, 0.6)["R"])
    assert np.allclose(s.K, [[422.4, 0, 320], [0, 422.4, 192], [0, 0, 1]])
    path = s.path(0)
    assert path["lens_mm"] == pytest.approx(23.76)
    assert path["source_frames"][-1] == 128.125
    assert len(path["world_to_camera"]) == 124
    for rt, (_, x, y, z, *aim) in zip(path["world_to_camera"], path["poses"]):
        assert np.allclose(np.array(rt) @ [x, y, z, 1], 0)
        assert np.allclose(np.array(rt) @ [*aim, 1], [0, 0, 1])
    with pytest.raises(ValueError, match="outside"):
        s.path(22)


@pytest.mark.parametrize("bad", [{"f": 350}, {"C": [0, np.nan, 0]}, {"R": np.diag([-1, 1, 1])}])
def test_bad_calibration(bad):
    with pytest.raises(ValueError):
        Survey({"0": pose(0), "50": {**pose(1), **bad}}, 2048, 1080, 25)


def test_depth_visibility_and_rgb_fill_never_invent_support():
    xyz = np.array([[0, 0, 2], [0, 0, 1], [0, 0, -1], [-1, 0, 1], [640, 0, 1]])
    depth, index = rasterize(xyz, np.eye(3, 4))
    assert depth[0, 0] == 1 and index[0, 0] == 1
    assert (index >= 0).sum() == 1
    rgb, q = paint(
        index, {"rgb": np.array([[0, 0, 0], [255, 0, 0]]), "confidence": np.array([0.5, 0.75])}
    )
    assert rgb[0, 1, 0] == 255 and q[0, 1] == 0 and depth[0, 1] == 0
    assert q[0, 0] == 0.75
    assert not visible_pairs(index, np.where(index == 1, 0, -1), depth, q)
    assert len(visible_pairs(index, index, depth, q)) == 1


def test_import_sparse_and_layout(tmp_path):
    (tmp_path / "clip.json").write_text(json.dumps({"width": 2048, "height": 1080, "fps": 25}))
    (tmp_path / "poses.json").write_text(json.dumps({"0": pose(0), "200": pose(1)}))
    np.savez(
        tmp_path / "cloud.npz",
        xyz=[[0.0, 0.0, 1.0]],
        rgb=np.zeros((1, 3), np.uint8),
        err=[0.3],
        count=[2],
    )
    world = tmp_path / "world"
    meta = json.loads(import_world(tmp_path, world).read_text())
    assert meta["units"] == "arbitrary" and meta["observations"] == 2
    with pytest.raises(ValueError, match="dense"):
        render(world, tmp_path / "guide")
    footprint = tmp_path / "buildings.json"
    footprint.write_text(
        json.dumps(
            [
                {
                    "name": "club",
                    "kind": "club",
                    "x": 1,
                    "y": 2,
                    "z": 3,
                    "w": 4,
                    "d": 5,
                    "h": 6,
                    "t": np.pi / 2,
                    "rmse": 2,
                }
            ]
        )
    )
    meta.update(objects=buildings(footprint), credit="test")
    (world / "world.json").write_text(json.dumps(meta))
    obj = export_layout(world, tmp_path / "scene.obj").read_text()
    assert "o club" in obj and "v 1.000000 6.000000 3.000000" in obj
    assert obj.count("\nf ") == 6


def test_bad_confidence(tmp_path):
    path = tmp_path / "bad.npz"
    np.savez(
        path, xyz=[[0.0, 0.0, 1.0]], rgb=np.zeros((1, 3), np.uint8), confidence=[1.1], support=[1]
    )
    with pytest.raises(ValueError, match="invalid survey"):
        load_cloud(path, True)


def test_end_to_end_dense_guide_and_real_reference(tmp_path):
    from realizer.film_capture import reference

    world = tmp_path / "scene"
    world.mkdir()
    # A locked lens makes timing, missing pixels and surviving IDs unambiguous.
    p = {"C": [0, 0, 0], "R": np.eye(3).tolist(), "f": 32, "cx": 40, "cy": 24}
    (world / "world.json").write_text(
        json.dumps(
            {
                "schema": "realizer.capture.v1",
                "poses": {"0": p, "200": p},
                "width": 80,
                "height": 48,
                "fps": 24,
                "units": "arbitrary",
                "dense_points": 2,
            }
        )
    )
    np.savez(
        world / "mvs_cloud.npz",
        xyz=[[0, 0, 1], [0, 0, 2]],
        rgb=np.array([[255, 0, 0], [0, 255, 0]], np.uint8),
        confidence=[0.7, 0.9],
        support=[1, 2],
    )
    folder = tmp_path / "out"
    row = json.loads(render(world, folder).read_text())[0]
    assert np.shape(row["geometry_confidence"]) == (37, 12, 20)
    assert len(row["trajectory_tracks"]) == 36
    assert row["trajectory_tracks"][0][0][-1] == 1
    with np.load(folder / "sample-123.npz") as data:
        assert data["point_id"][192, 320] == 0
        assert data["confidence"].sum() == pytest.approx(0.7)
    target = tmp_path / "ref"
    reference(world, folder / "guide.mp4", target)
    assert json.loads((target / "reference.json").read_text())["source_frames"] == list(range(124))
    assert cv2.imread(str(target / "frame124.png")).shape == (384, 640, 3)


def test_multiple_segments_share_one_boundary(tmp_path):
    from realizer.film_capture import encode, reference

    p = pose(0)
    meta = {"poses": {"0": p, "400": p}, "width": 640, "height": 384, "fps": 24}
    (tmp_path / "world.json").write_text(json.dumps(meta))
    path = tmp_path / "source.mp4"
    with encode(path) as stream:
        frame = bytes(640 * 384 * 3)
        for _ in range(247):
            stream.write(frame)
    folder = tmp_path / "sequence"
    reference(tmp_path, path, folder, segments=2)
    assert sorted(p.name for p in folder.glob("*.png")) == [
        "frame001.png",
        "frame124.png",
        "frame247.png",
    ]
    assert json.loads((folder / "reference.json").read_text())["boundaries"] == [0, 123, 246]
    with pytest.raises(ValueError, match="outside"):
        reference(tmp_path, path, folder, segments=4)
