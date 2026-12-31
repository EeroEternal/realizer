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
