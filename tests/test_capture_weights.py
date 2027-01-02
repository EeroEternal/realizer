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
