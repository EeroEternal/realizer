import pytest

torch = pytest.importorskip("torch")
from engine.h3_geometry_guide import anchor_weights, geometry_weights, manifest_weights


def test_optional_survey_confidence_only_attenuates_geometry_weights():
    shape = (2, 1, 2)
    tracks = [[[0.25, 0.5, 0.25, 0.5, 1], [0.75, 0.5, 0.75, 0.5, 1]]]
    row = {"trajectory_tracks": tracks}
    base = geometry_weights(tracks, shape)
    assert torch.equal(manifest_weights(row, shape), base)
    row["geometry_confidence"] = [[[0, 0.5]], [[0.75, 1]]]
    assert torch.equal(manifest_weights(row, shape), base * torch.tensor([[0], [0.5], [0.75], [1]]))
    uniform = manifest_weights(row, shape, uniform=True)
    assert torch.allclose(uniform.mean(), manifest_weights(row, shape).mean())
    assert torch.allclose(uniform / base, (uniform / base)[0])
    for bad in ([], [[[1, 0]], [[1, 2]]], [[[1, 1]], [[0, float("nan")]]]):
        with pytest.raises(ValueError, match="confidence"):
            manifest_weights(dict(row, geometry_confidence=bad), shape)


def test_anchor_boost_is_local_and_opt_in():
    weights = torch.tensor([[0.0], [0.5], [0.25]])
    shape = (1, 1, 3)
    assert anchor_weights(weights, {}, shape, 0) is weights
    row = {"object_anchor": {"coverage": [[[0, 0.5, 1]]]}}
    assert anchor_weights(weights, row, shape, 1).flatten().tolist() == [0, 0.75, 1]
    for bad in ([], [[[0, -1, 2]]], [[[0, float("nan"), 0]]]):
        with pytest.raises(ValueError, match="coverage"):
            anchor_weights(weights, {"object_anchor": {"coverage": bad}}, shape, 1)
    with pytest.raises(ValueError, match="strength"):
        anchor_weights(weights, row, shape, 2)


def test_anchor_sweep_keeps_vacated_cells_and_ignores_other_regions():
    weights = torch.full((6, 1), 0.25)
    row = {"object_anchor": {"coverage": [[[0.1, 0]], [[0, 0]], [[0.6, 0]]]}}
    result = anchor_weights(weights, row, (3, 1, 2), 1, sweep=True)
    assert result.flatten().tolist() == [1, 0.25] * 3
    assert torch.all(weights == 0.25)


def test_union_keeps_both_boats_in_the_sweep():
    base = torch.zeros((4, 1))
    row = {
        "object_anchor": {"coverage": [[[0.4, 0]], [[0, 0]]]},
        "anchor_union_coverage": [[[0.4, 0]], [[0, 0.15]]],
    }
    assert anchor_weights(base, row, (2, 1, 2), 1).flatten().tolist() == pytest.approx(
        [0.4, 0, 0, 0.15]
    )
    assert anchor_weights(base, row, (2, 1, 2), 1, sweep=True).eq(1).all()


def test_late_anchors_pack_visible_cells_and_sparse_facades(tmp_path):
    import numpy as np

    from engine.h3_geometry_guide import late_anchor_map

    masks = np.zeros((5, 32, 64), np.uint8)
    masks[0, 17, 1] = 1
    masks[1, :, :] = 1  # Between samples.
    np.savez(tmp_path / "boat.npz", visible=masks)
    np.savez(tmp_path / "static-lock.npz", offsets=[0, 0, 0, 0, 0, 1], pixels=[63])
    row = {
        "sample_indices": [0, 2, 4],
        "object_anchor": {"masks": "boat.npz"},
        "lock_object": "tower",
    }
    weights = late_anchor_map(tmp_path, row, (3, 1, 2), 5).reshape(3, 2, 4)
    assert weights[0, 0].tolist() == pytest.approx([0.35, 0.35, 1, 0.35])
    assert weights[0, 1].sum() == weights[2, 0].sum() == 0
    assert weights[1, 0, 2] == weights[1, 1, 1] == weights[2, 1, 1] == 1
    with pytest.raises(ValueError, match="sample indices"):
        late_anchor_map(tmp_path, dict(row, sample_indices=[0, 1, 4]), (3, 1, 2), 5)
    np.savez(tmp_path / "boat.npz", visible=masks * 2)
    with pytest.raises(ValueError, match="anchor masks"):
        late_anchor_map(tmp_path, row, (3, 1, 2), 5)


def test_boat_color_guidance_respects_area_occlusion_and_identity(tmp_path):
    import numpy as np

    from engine.h3_geometry_guide import boost_boat_colors

    masks = np.zeros((5, 16, 20), np.uint8)
    masks[1, 0, :8] = 1
    masks[2, 0, :16] = 1
    masks[3, :2, :12] = 1
    masks[4, :10] = 1
    np.savez(tmp_path / "a.npz", visible=masks)
    other = np.zeros_like(masks)
    other[3, 10:12] = 1
    np.savez(tmp_path / "b.npz", visible=other)
    row = {
        "object_anchor": {"name": "a", "masks": "a.npz"},
        "additional_anchors": [{"name": "b", "masks": "b.npz"}],
        "edit": {"boats": {"a": {"color": [0, 200, 220]}, "b": {"color": [240, 20, 180]}}},
    }
    frames = torch.full((5, 16, 20, 3), 100, dtype=torch.uint8)
    boost_boat_colors(frames, tmp_path, row, 0)
    assert (frames == 100).all()
    boost_boat_colors(frames, tmp_path, row, 1)
    assert (frames[:2] == 100).all()
    assert frames[2, 0, 0].tolist() == frames[4, 0, 0].tolist() == [50, 150, 160]
    assert frames[3, 0, 0].tolist() == [0, 200, 220]
    assert frames[3, 11, 0].tolist() == [240, 20, 180]
    assert (frames[(masks | other) == 0] == 100).all()
    with pytest.raises(ValueError, match="boat color strength"):
        boost_boat_colors(frames, tmp_path, row, float("nan"))
    with pytest.raises(ValueError, match="boat anchor"):
        boost_boat_colors(frames, tmp_path, {}, 1)
    row["edit"]["boats"]["a"]["color"][0] = 256
    with pytest.raises(ValueError, match="RGB"):
        boost_boat_colors(frames, tmp_path, row, 1)
