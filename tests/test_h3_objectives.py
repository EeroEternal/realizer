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
