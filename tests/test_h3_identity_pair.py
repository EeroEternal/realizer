from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")


@pytest.fixture
def trainer(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "engine"))
    import train_h3_identity

    return train_h3_identity


def test_frame_order_and_frozen_reference(trainer):
    predicted = torch.eye(4, requires_grad=True)
    target = torch.eye(4, requires_grad=True)
    distance = trainer.feature_distance
    assert distance(predicted, target).item() == 0
    loss = distance(predicted, target.roll(1, 0))
    assert loss.item() == 1
    loss.backward()
    assert predicted.grad.norm() > 0 and target.grad is None
    assert distance(predicted, target[0]) == distance(
        predicted, target[0].expand_as(target)
    )
    with pytest.raises(ValueError):
        distance(predicted, target[:-1])


@pytest.mark.parametrize("edge", [0.0, 0.2])
def test_share_reallocates_identity_weight(trainer, edge):
    vae = SimpleNamespace(
        dtype=torch.float32,
        config=SimpleNamespace(latents_std=[1] * 3, latents_mean=[0] * 3),
        decode=lambda z, **kwargs: (z,),
    )
    x = torch.zeros(3, 2, 12)
    batch = (
        (x, x, None, 2, torch.ones(2) / 2),
        torch.zeros(1, 3, 2, 2, 2),
        torch.zeros(2, 2, 2, 2),
        torch.tensor([1, 0]),
        torch.zeros(2, 3, 2, 2),
    )
    paired = torch.eye(3)[1:]

    def score(share):
        return trainer.objective(
            lambda x, *_: x,
            batch if share is None else (*batch, paired),
            vae,
            lambda crops: crops.mean((2, 3)),
            torch.eye(3)[0],
            1,
            0.5,
            edge,
            share,
        )

    original, report, mixed = score(None), score(0.0), score(0.3)
    assert report[:-1] == original
    assert mixed[1:] == report[1:]
    assert mixed[0].item() == pytest.approx(
        (original[0] + 0.15 * (report[-1] - original[1])).item()
    )
