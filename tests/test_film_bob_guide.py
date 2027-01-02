import subprocess
from pathlib import Path

import pytest

np = pytest.importorskip("numpy")

from realizer.film_bob_guide import camera, rasterize, read_mesh, reproject, samples
from realizer.film_previs_bob import build_pipe, find_bob
from realizer.film_previs_world import plan_world
from realizer.film_project import Project


def test_camera_roll_and_principal_point():
    k, rt = camera([0, -3, 0], [0, 0, 0], 90, 36, 640, 384)
    np.testing.assert_allclose(k @ rt @ [0, 0, 0, 1], [960, 576, 3])
    np.testing.assert_allclose(rt @ [0, 0, 1, 1], [1, 0, 3], atol=1e-8)
    with pytest.raises(ValueError, match="target"):
        camera([1, 1, 1], [1, 1, 1], 0, 36, 640, 384)


def test_mesh_quad(tmp_path):
    path = tmp_path / "stage.obj"
    path.write_text("o ground\nv 0 0 1\nv 0 1 1\nv 1 1 1\nv 1 0 1\nf 1 2 3 4\n")
    _, faces, ids, names = read_mesh(path)
    assert names == ["ground"]
    assert faces.tolist() == [[0, 1, 2], [0, 2, 3]]
    assert ids.tolist() == [1, 1]


def test_depth_flow_and_occlusion():
    tri = np.array([[[0.0, 0, 2], [16, 0, 2], [0, 16, 2]]])
    depth, index = rasterize(tri, 8, 8)
    assert depth[1, 1] == 2 and depth[7, 7] == 0
    points = samples(tri, index, 1)
    moved = tri + [2, 0, 0]
    scene = np.concatenate([moved, moved / 2, -moved])
    ids = np.array([1, 2, 3])
    depth, index = rasterize(scene, 8, 8)
    assert depth[1, 2] == 1
    assert not len(reproject(points, scene, depth, ids[index], ids))
    depth, index = rasterize(moved, 8, 8)
    tracks = reproject(points, moved, depth, np.where(index >= 0, 1, 0), ids)
    assert len(tracks) > 10
    np.testing.assert_allclose(tracks[:, 2] - tracks[:, 0], 1)
    np.testing.assert_allclose(tracks[:, 3] - tracks[:, 1], 0, atol=1e-8)


def test_eye_plane_crossing():
    tri = np.array([[[-10.0, -10.0, -1.0], [10.0, 0.0, 1.0], [0.0, 10.0, 1.0]]])
    depth, index = rasterize(tri, 6, 6)
    assert (index >= 0).any()
    assert np.isfinite(depth).all() and (depth >= 0).all()


def test_bob_case_moves_across_screen(tmp_path):
    try:
        bob = find_bob()
    except FileNotFoundError:
        pytest.skip("Bob unavailable")
    project = Project.load(Path("examples/bob-courier.json"))
    step = plan_world(project)[1][0]
    spec = project.shots[0].camera
    k, rt = camera(spec.start, spec.target, 0, spec.lens_mm, 160, 96)
    pipe = build_pipe(
        {
            "stage": step.stage,
            "cast": step.cast,
            "camera": spec.model_dump(mode="json"),
        },
        width=160,
        height=96,
    )
    path = tmp_path / "stage.obj"
    name = "prop_" + str(list(step.stage["props"]).index("case"))
    for t in (0, 1):
        subprocess.run(
            [bob, "eval", "--scene", "--set", f"progress={t}", "--out", str(path), "-"],
            input=pipe,
            text=True,
            check=True,
        )
        vertices, faces, ids, names = read_mesh(path)
        tri = (vertices @ (k @ rt[:, :3]).T + k @ rt[:, 3])[faces]
        depth, index = rasterize(tri, 160, 96)
        objects = np.where(index >= 0, ids[index], 0)
        case = names.index(name) + 1
        if not t:
            source = samples(tri, np.where(objects == case, index, -1), 1)
        else:
            tracks = reproject(source, tri, depth, objects, ids)
            assert len(tracks) > 80
            assert np.median(tracks[:, 2] - tracks[:, 0]) == pytest.approx(108, abs=3)


def test_case_evaluator_flags_two_candidates():
    pytest.importorskip("cv2")
    from examples.eval_bob_courier import static_strips, yellow_regions

    frame = np.zeros((384, 640, 3), dtype=np.uint8)
    frame[100:135, 150:200] = [0, 255, 255]
    frame[110:150, 300:360] = [0, 255, 255]
    largest, count, area = yellow_regions(frame)
    assert count == 2 and area == 4150
    assert largest.sum() == 2400
    assert not static_strips(frame).any()


def test_retime_keeps_endpoints_and_improves_delayed_walk():
    pytest.importorskip("cv2")
    from examples.retime_bob_courier import timing

    t = np.linspace(0, 1, 124)
    target = np.column_stack([400 * t, t * 0])
    observed = np.column_stack([400 * t**1.4, t * 0])
    indices = timing(target, observed)
    assert (indices[0], indices[-1]) == (0, 123)
    assert np.all((np.diff(indices) >= 0) & (np.diff(indices) <= 2))
    assert np.abs(target - observed[indices]).mean() < np.abs(target - observed).mean()
    np.testing.assert_array_equal(timing(target, target), np.arange(len(t)))
