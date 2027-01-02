import hashlib

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from realizer.film_capture_edit import Building
from realizer.film_capture_texture import bind_texture


def test_bake_subpixel_samples_rejects_occlusions_and_backfaces(tmp_path):
    # Front at y=2, rear at y=4. Camera looks along +Y.
    projection = np.array([[4, 2, 0, 0], [0, 2, -4, 0], [0, 1, 0, 0]], float)
    building = Building(corner=(-1, 2, -1), size=(2, 2, 2), color=(1, 2, 3))
    xyz = np.array(
        [[0.2, 2, 0], [0.3, 2, 0], [0.3, 4, 0], [-0.5, 2, 0], [0, 1, 0], [-0.8, 2, 0], [0.8, 2, 0]]
    )
    cloud = {
        "xyz": xyz,
        "object_id": np.array([1, 1, 1, 1, 0, 1, 1]),
        "rgb": np.zeros_like(xyz, dtype=np.uint8),
    }
    index = np.full((4, 4), -1)
    index[2] = [-1, 4, 0, 2]
    ref = tmp_path / "ref.png"
    image = np.zeros((4, 4, 3), np.uint8)
    image[2, 2] = [11, 22, 33]
    assert cv2.imwrite(str(ref), image)
    binding = bind_texture(cloud, building, 1, index, projection, ref)
    assert binding["sha256"] == hashlib.sha256(ref.read_bytes()).hexdigest()
    assert binding["point_id"].tolist() == [0, 1]
    assert binding["source_xy"].tolist() == [[2, 2], [2, 2]]
    assert binding["rgb"].tolist() == [[33, 22, 11]] * 2
    assert not cloud["rgb"][2:].any()
    with pytest.raises(ValueError, match="front-facing"):
        bind_texture(cloud, building, 1, index * 0 - 1, projection, ref)
    with pytest.raises(ValueError, match="matching"):
        bind_texture(cloud, building, 1, index[:3], projection, ref)

    saved = tmp_path / "texture.npz"
    np.savez(saved, **binding)
    # An unrelated point shifts the global IDs. Local offsets still select the same wall.
    shifted = {k: np.concatenate((np.zeros_like(v[:1]), v)) for k, v in cloud.items()}
    shifted["rgb"].fill(0)
    reused = bind_texture(shifted, building, 1, index * 0 - 1, projection, saved)
    assert reused["point_id"].tolist() == [1, 2]
    assert np.array_equal(shifted["rgb"][1:], cloud["rgb"])
    shifted["xyz"][1, 0] += 1
    with pytest.raises(ValueError, match="sampled building"):
        bind_texture(shifted, building, 1, index, projection, saved)
    np.savez(saved, **{**binding, "offsets": np.array([-1, 2], np.int32)})
    with pytest.raises(ValueError, match="invalid texture"):
        bind_texture(cloud, building, 1, index, projection, saved)


def test_extra_view_fills_only_unseen_samples_and_filters_same_face(tmp_path):
    from realizer.film_capture_texture import filter_texture

    projection = np.array([[4, 2, 0, 0], [0, 2, -4, 0], [0, 1, 0, 0]], float)
    building = Building(corner=(-1, 2, -1), size=(2, 2, 2), color=(1, 2, 3))
    cloud = {
        "xyz": np.array([[0.2, 2, 0], [-0.2, 2, 0], [0.3, 4, 0]]),
        "object_id": np.ones(3, np.int32),
        "rgb": np.zeros((3, 3), np.uint8),
    }
    index = np.full((4, 4), -1)
    index[2, 2] = 0
    extra = index.copy()
    extra[2, 1] = 1
    a, b = tmp_path / "a.png", tmp_path / "b.png"
    for file, color in ((a, 100), (b, 200)):
        assert cv2.imwrite(str(file), np.full((4, 4, 3), color, np.uint8))
    binding = bind_texture(cloud, building, 1, index, projection, a, [(extra, projection, b)])
    assert binding["source_id"].tolist() == [0, 1]
    assert binding["offsets"].tolist() == [0, 1]
    assert binding["rgb"][:, 0].tolist() == [100, 200]
    saved = tmp_path / "multi.npz"
    np.savez(saved, **binding)
    loaded = bind_texture(cloud, building, 1, index, projection, saved)
    for key in binding:
        assert np.array_equal(loaded[key], binding[key])
    # Shift the principal point so both front samples fall into pixel (2,2).
    projection[0, 1] += 0.5
    rgb = np.zeros((4, 4, 3), np.uint8)
    filter_texture(
        rgb,
        loaded,
        building,
        cloud["xyz"],
        cloud["object_id"],
        1,
        index,
        projection,
        np.array([True, True, False]),
    )
    assert rgb[2, 2].tolist() == [150] * 3
    assert rgb.sum() == 450


def test_texture_evaluation_ignores_hidden_samples():
    from examples.eval_capture_texture import metrics

    values = np.array([[1, 2], [3, np.nan], [5, 6], [9, 7]], np.float32)
    result = metrics(values)
    assert result["triples"] == 2
    assert result["temporal_second_difference"] == 1
    with pytest.raises(ValueError, match="three consecutive"):
        metrics(values[:, 1:])
