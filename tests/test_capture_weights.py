import pytest

torch = pytest.importorskip("torch")
from engine.h3_geometry_guide import geometry_weights, manifest_weights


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
