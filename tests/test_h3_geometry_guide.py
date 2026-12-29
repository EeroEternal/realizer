import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file

from engine.h3_geometry_guide import (
    LatentGuide,
    configure_guide,
    geometry_weights,
    load_guide,
)


def test_near_and_moving_receive_more_support_without_filling_holes():
    pairs = [
        [0.125, 0.5, 0.125, 0.5, 4],
        [0.375, 0.5, 0.375, 0.5, 1],
        [0.125, 0.5, 0.625, 0.5, 1],
    ]
    weights = geometry_weights([pairs], (2, 1, 4)).reshape(2, -1)
    assert (weights[0] == 1).all()
    assert 0 < weights[1, 0] < weights[1, 1] < weights[1, 2] <= 1
    assert weights[1, 3] == 0
    with pytest.raises(ValueError):
        geometry_weights([pairs], (3, 1, 4))
    with pytest.raises(ValueError):
        geometry_weights([[[0, 0, 0, 0, 0]]], (2, 1, 4))


def test_guidance_uses_original_noise_and_releases():
    guide = LatentGuide(torch.ones(2, 3), torch.tensor([[1.0], [0.0]]), strength=1)

    class Scheduler:
        sigmas = (1.0, 0.75, 0.5, 0.0)
        step_index = 0

        def step(self, output, timestep, sample, return_dict=False):
            self.step_index += 1
            return (torch.full_like(sample, 3.0),)

    scheduler = Scheduler()
    x = torch.zeros(2, 3)
    with guide.attach(scheduler):
        for t, expected in [(0, 0.25), (0.25, 0.5), (0.5, 3.0)]:
            x = scheduler.step(None, t, x, return_dict=False)[0]
            assert x[0, 0] == expected and x[1, 0] == 3
    assert "step" not in vars(scheduler)
    with pytest.raises(ValueError, match="fresh"), guide.attach(scheduler):
        scheduler.step(None, 0.5, x)
    assert "step" not in vars(scheduler)
    with pytest.raises(RuntimeError), guide.attach(scheduler):
        pass


def test_opt_in_and_layout_validation(tmp_path):
    path = tmp_path / "guide.safetensors"
    save_file(
        {"guide": torch.zeros(37, 96), "weights": torch.ones(37, 1)},
        str(path),
        metadata={
            "format_version": "realizer-geometry-1",
            "frames": "124",
            "height": "32",
            "width": "32",
        },
    )
    artifact = load_guide(path)
    size = {"frames": 120, "height": 32, "width": 32}
    assert configure_guide(artifact, None, **size) is None
    assert configure_guide(artifact, {"strength": 0.4}, **size).strength == 0.4
    with pytest.raises(ValueError):
        configure_guide(artifact, {}, **dict(size, width=64))
    for bad in (
        {"path": "file"},
        {"release": 0},
        {"strength": True},
        {"strength": 1.1},
        {"strength": float("nan")},
    ):
        with pytest.raises(ValueError):
            configure_guide(artifact, bad, **size)


def test_only_structure_preserves_detail_and_weighted_frame_mean():
    torch.manual_seed(8)
    x = torch.randn(6, 96)
    noise = torch.randn_like(x)
    z = torch.randn_like(x)
    w = torch.tensor([[1], [0.25], [0], [0], [0], [0]], dtype=torch.float32)

    def apply(guide, mix):
        return LatentGuide(guide, w, structure_mix=mix, patch_grid=(1, 3)).apply(
            x, noise, 0.35
        )

    result = apply(z, 1)
    delta = (result - x).view(2, 3, 24, 4)
    torch.testing.assert_close(delta.sum((1, 3)), torch.zeros(2, 24))
    assert delta[0, 0].abs().sum() > 0
    assert torch.equal(x[2:], result[2:])
    shift = torch.randn(2, 1, 24, 1)
    detail = torch.tensor([1.0, -1.0, -1.0, 1.0])
    changed = (z.view(2, 3, 24, 4) + shift).reshape_as(z)
    torch.testing.assert_close(result, apply(changed, 1))
    torch.testing.assert_close(apply(z, 0.6), torch.lerp(apply(z, 0), result, 0.6))
    assert not torch.allclose(apply(changed, 0), apply(z, 0))
    textured = z + detail.repeat(24)
    assert (result - apply(textured, 1)).norm() < (
        apply(z, 0) - apply(textured, 0)
    ).norm()
    masked = z.clone()
    masked[2:] += 100
    torch.testing.assert_close(result, apply(masked, 1))


def test_structure_mix_validates_grid():
    guide = torch.zeros(74, 96)
    base = LatentGuide(guide, torch.ones(74, 1))
    artifact = ((124, 32, 64), base)

    def configure(value):
        return configure_guide(
            artifact, {"structure_mix": value}, frames=120, height=32, width=64
        )

    assert configure(0.5).patch_grid == (1, 2)
    for bad in (True, -1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            configure(bad)
    with pytest.raises(ValueError):
        LatentGuide(guide, base.weights, structure_mix=1, patch_grid=(1, 3))


def test_plate_control_only_affects_visible_movie_patches(tmp_path):
    path = tmp_path / "plate.safetensors"
    weights = torch.zeros(37, 1)
    weights[1] = 0.8
    mask = torch.zeros_like(weights)
    mask[1:3] = 1
    mask[3] = 0.5
    save_file(
        {"weights": weights, "guide": torch.zeros(37, 96), "plate_coverage": mask},
        str(path),
        metadata={
            "format_version": "realizer-geometry-1",
            "frames": "124",
            "height": "32",
            "width": "32",
        },
    )
    artifact = load_guide(path)
    size = {"frames": 120, "height": 32, "width": 32}
    on = configure_guide(artifact, {"plate_strength": 0.6}, **size)
    torch.testing.assert_close(
        on.weights[:5, 0], torch.tensor([0.0, 0.8, 0.6, 0.3, 0.0])
    )
    assert torch.equal(configure_guide(artifact, {}, **size).weights, weights)
    for bad in (True, -1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            configure_guide(artifact, {"plate_strength": bad}, **size)
    for invalid in (mask[:-1], mask.long(), mask + 1, mask * float("nan")):
        with pytest.raises(ValueError, match="coverage"):
            LatentGuide(torch.zeros(37, 96), weights, plate_coverage=invalid)
    with pytest.raises(ValueError, match="no movie"):
        LatentGuide(torch.zeros(37, 96), weights, plate_strength=0.5)
