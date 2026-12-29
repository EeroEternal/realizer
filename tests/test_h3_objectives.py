import pytest

torch = pytest.importorskip("torch")

from engine.h3_objectives import contrast_step, feature_loss, reverse_path


def test_reverse_nonuniform_path():
    spec = {"lens_mm": 35, "poses": [[1, 1], [4, 2], [12, 3]]}
    reverse = reverse_path(spec)
    assert reverse["poses"] == [[1, 3], [9, 2], [12, 1]]
    assert reverse_path(reverse) == spec


@pytest.mark.parametrize("wrong", [0.1, 3.0])
def test_checkpoint_safe_ranking_matches_joint_backward(wrong):
    parameter = torch.tensor(1.0, requires_grad=True)
    pos = parameter.square()
    neg = (parameter - 1 + wrong).square()
    (pos + 0.4 * (pos - neg + 0.0005).relu()).backward()
    expected = parameter.grad.clone()
    parameter.grad = None
    contrast_step(
        lambda: parameter.square(), lambda: (parameter - 1 + wrong).square(), 0.4
    )
    torch.testing.assert_close(expected, parameter.grad)


def test_feature_scope_and_gradients():
    clean = torch.eye(4)
    pred = clean.clone().requires_grad_()
    weights = torch.tensor([2.0, 0.3, 0.3, 0.3])
    with torch.no_grad():
        pred[2] = pred[0]
    assert feature_loss("actor", pred, clean, weights) == 0
    assert feature_loss("cinema", pred, clean) > 0
    assert feature_loss("cinema", clean.flip(0), clean) == 0
    with torch.no_grad():
        pred[0, 1] = 0.1
    feature_loss("actor", pred, clean, weights).backward()
    assert pred.grad[0].abs().sum() > 0
    assert not pred.grad[1:].any()


def test_occlusion_filtered_surface_pairs():
    from engine.h3_objectives import track_grid, track_loss

    positions = torch.cartesian_prod(torch.arange(2), torch.arange(2), torch.arange(2))
    tracks = [[0.25, 0.25, 0.75, 0.25, 2]]
    mapping = track_grid(positions, tracks)
    clean = torch.zeros(8, 3)
    estimate = clean.clone()
    estimate[0] = 1
    estimate[5] = 1
    estimate[6] = 10
    assert track_loss(estimate, clean, mapping) == 0
    estimate[5] = 0
    estimate.requires_grad_()
    loss = track_loss(estimate, clean, mapping)
    loss.backward()
    assert loss.item() == 1
    assert estimate.grad[5].sum() < 0
    assert estimate.grad[6].sum() == 0
    with pytest.raises(ValueError):
        track_grid(positions.flip(0), tracks)
    with pytest.raises(ValueError):
        track_grid(positions, [[0.2, 0.2, 0.2, 0.2, -1]])


def test_track_intermediate_drift():
    from engine.h3_objectives import track_grid, track_loss, trajectory_grid

    pos = torch.cartesian_prod(torch.arange(3), torch.arange(2), torch.arange(2))
    tracks = [[0.25, 0.25, 0.75, 0.25, 2]]
    target = torch.zeros(12, 1)
    changed = target.clone()
    changed[5] = 2
    changed.requires_grad_()
    assert track_loss(changed, target, track_grid(pos, tracks)) == 0
    mapping = trajectory_grid(pos, [tracks, tracks])
    loss = track_loss(changed, target, mapping)
    assert loss.item() == 2
    loss.backward()
    assert changed.grad[5].item() > 0
    with pytest.raises(ValueError):
        trajectory_grid(pos, [tracks])
