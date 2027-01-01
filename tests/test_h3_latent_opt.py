import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from h3_latent_opt import optimize_local


@pytest.fixture
def run():
    labels = torch.zeros(5, 32, 128, dtype=torch.uint8)
    labels[:, :, :32] = 2
    labels[:, :, 32:96] = 1
    labels[:, :, 96:] = 3
    base = torch.arange(8).float()[:, None].repeat(1, 96)
    video = base.clone()
    video[1:3] += 1
    return {
        "reference": (base, None),
        "local": (video, None),
        "labels": labels,
        "video_shape": labels.shape,
        "start": 0,
        "stop": 5,
        "max_delta": 0.25,
    }


@pytest.mark.parametrize("dtype", [torch.float32, torch.bfloat16, torch.float16])
def test_projected_gradient_and_visibility(run, dtype):
    for key in ("reference", "local"):
        run[key] = (run[key][0].to(dtype).requires_grad_(), None)
    video = run["local"][0]
    (after, sound), report = optimize_local(**run, steps=1)
    expected = video.detach().clone()
    # One protected neighbour pulls row 1 towards zero residual. Row 2
    # borders an occlusion, and the next temporal bin is independent.
    expected[1] -= 0.125
    assert torch.equal(after, expected)
    assert not after.requires_grad and video.grad is None and sound is None
    assert report["losses"] == [0.25, (0.875**2 + 0.125**2) / 4]
    assert report["stop_reason"] == "budget"
    (_, _), report = optimize_local(**run, steps=5)
    assert report["actual_max_delta"] == 0.25
    assert all(a > b for a, b in zip(report["losses"], report["losses"][1:]))


def test_quantization_cannot_exceed_budget(run):
    for key in ("reference", "local"):
        run[key] = (run[key][0].bfloat16(), None)
    (after, _), report = optimize_local(**{**run, "max_delta": 0.005})
    assert torch.equal(after, run["local"][0])
    assert report["accepted_steps"] == 0
    assert report["stop_reason"] == "no_improvement"


def test_boundary_regression_rejected(run):
    run["local"][0][1] -= 1
    (after, _), report = optimize_local(**run)
    assert report["stop_reason"] == "boundary_regression"
    assert torch.equal(after, run["local"][0])


@pytest.mark.parametrize(
    "override",
    [
        {"steps": True},
        {"steps": 6},
        {"steps": 0},
        {"max_delta": float("nan")},
        {"max_delta": 0},
        {"max_delta": 2},
        {"video_shape": (5, 128, 32)},
        {"stop": 2, "start": 1},
    ],
)
def test_invalid_optimization(run, override):
    with pytest.raises(ValueError):
        optimize_local(**{**run, **override})


def test_reject_inconsistent_replay(run):
    video = run["local"][0]
    with pytest.raises(ValueError, match="audio"):
        optimize_local(**{**run, "local": (video, torch.zeros(1))})
    video[3] += 1
    with pytest.raises(ValueError, match="protected"):
        optimize_local(**run)
    video[1] = float("nan")
    with pytest.raises(ValueError, match="finite"):
        optimize_local(**run)


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_cuda_matches_cpu(run):
    (cpu, _), _ = optimize_local(**run)
    (gpu, _), report = optimize_local(**run, device=torch.device("cuda"))
    assert torch.equal(cpu, gpu)
    assert report["cuda_peak_allocated_bytes"] > 0


@pytest.fixture
def supervised(run):
    from h3_latent_losses import LatentGoals

    base = run["reference"][0]
    base[:, 0] = 1
    video = base.clone()
    video[1:3, 1] += 1
    audio = torch.ones(8)
    mask = torch.tensor([[[False, True, False, False]]] * 2)
    axis = torch.zeros(96)
    axis[1] = 1
    goals = LatentGoals(
        identity=1,
        lip_sync=1,
        motion=1,
        geometry=1,
        protection=1,
        face=mask,
        mouth=mask,
        lip_axis=axis.requires_grad_(),
        lip_target=torch.tensor([1.0, 5.0], requires_grad=True),
        geometry_pairs=torch.tensor([[1, 6]]),
    )
    return run | {
        "reference": (base.requires_grad_(), audio),
        "local": (video.requires_grad_(), audio),
        "goals": goals,
    }


def test_joint_objective_isolated_and_bounded(supervised):
    import json

    video, sound = supervised["local"]
    before = video.detach().clone()
    with torch.inference_mode():
        (after, audio), report = optimize_local(**supervised)
    json.dumps(report, allow_nan=False)
    assert report["objective"] == "weighted_latent"
    assert 0 < report["actual_max_delta"] <= supervised["max_delta"]
    assert report["accepted_steps"] > 0
    assert torch.equal(video, before)
    assert torch.equal(audio, sound) and audio.data_ptr() != sound.data_ptr()
    assert torch.equal(after[[0, 3, 4, 7]], before[[0, 3, 4, 7]])
    assert not after.requires_grad and video.grad is None
    assert supervised["reference"][0].grad is None
    assert supervised["goals"].lip_axis.grad is None
    assert supervised["goals"].lip_target.grad is None
    history = report["components"]
    assert len(history) == report["accepted_steps"] + 1
    for values, loss in zip(history, report["losses"], strict=True):
        assert sum(values.values()) == pytest.approx(loss)
    for name in report["weights"]:
        assert history[-1][name] < history[0][name]


@pytest.mark.parametrize(
    "name", ["identity", "lip_sync", "motion", "geometry", "protection"]
)
def test_independent_gradient(supervised, name):
    from dataclasses import replace

    from h3_latent_losses import prepare_losses
    from h3_latent_opt import _edges
    from h3_local_repair import project_labels

    goals = supervised["goals"]
    goals = replace(goals, **{k: int(k == name) for k in goals.weights()})
    grid, _ = project_labels(supervised["labels"], start=0, stop=5)
    rows = (grid == 1).flatten()
    target = supervised["reference"][0].detach()[rows]
    x = supervised["local"][0].detach()[rows].requires_grad_()
    terms = prepare_losses(goals, grid, _edges(grid)[0], target)
    assert list(terms) == [name]
    loss = terms[name](x)
    (grad,) = torch.autograd.grad(loss, x)
    assert terms[name](x - 0.1 * grad) < loss
    if name == "geometry":
        assert torch.equal(grad[0], -grad[3]) and not grad[1:3].any()
    if name == "motion":
        assert torch.equal(grad[:2], -grad[2:])
    if name == "lip_sync":
        assert loss.item() == 0.5 and grad.nonzero().tolist() == [[0, 1]]
    if name == "identity":
        assert grad[0, 0] < 0 and grad[0, 1] > 0
    if name == "protection":
        assert grad.nonzero().tolist() == [[0, 1]]


@pytest.mark.parametrize(
    "change",
    [
        {"motion": True},
        {"geometry": -1},
        {"identity": float("nan")},
        {"lip_sync": 1.1},
        {"protection": float("inf")},
        {"face": None},
        {"mouth": torch.ones(2, 1, 4, dtype=torch.bool)},
        {"lip_axis": torch.ones(96)},
        {"lip_target": torch.zeros(3)},
        {"lip_target": torch.tensor([0.0, float("nan")])},
        {"geometry_pairs": torch.tensor([[1, 7]])},
        {"geometry_pairs": torch.tensor([[1, 8]])},
        {"geometry_pairs": torch.tensor([[1, 2]])},
        {"geometry_pairs": torch.tensor([[5, 2]])},
    ],
)
def test_invalid_goals(supervised, change):
    from dataclasses import replace

    supervised["goals"] = replace(supervised["goals"], **change)
    with pytest.raises(ValueError):
        optimize_local(**supervised)


def test_zero_weights_preserve_exact_legacy_behavior(run):
    from h3_latent_losses import LatentGoals

    (expected, _), report = optimize_local(**run)
    (actual, _), disabled = optimize_local(**run, goals=LatentGoals(face=torch.ones(1)))
    assert torch.equal(expected, actual)
    assert report["losses"] == disabled["losses"]
    assert "components" not in disabled


def test_reject_protected_rim_regression_even_when_average_seam_improves(run):
    from h3_latent_losses import LatentGoals

    run["labels"][:, :, 96:] = 0
    run["local"][0][1] -= 1
    (after, _), report = optimize_local(**run, goals=LatentGoals(protection=1))
    assert report["stop_reason"] == "protection_regression"
    assert torch.equal(after, run["local"][0])
    assert len(report["components"]) == 1


def test_require_visible_support(run):
    from h3_latent_losses import LatentGoals

    run["labels"][:, :, :32] = 0
    with pytest.raises(ValueError, match="protected"):
        optimize_local(**run, goals=LatentGoals(protection=1))
    run["labels"][2:] = 0
    with pytest.raises(ValueError, match="consecutive"):
        optimize_local(**run, goals=LatentGoals(motion=1))
