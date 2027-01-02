import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file

from engine.h3_geometry_guide import (
    LatentGuide,
    configure_guide,
    geometry_weights,
    load_guide,
    transport_indices,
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


def test_transport_visibility_collisions_and_reappearance():
    pairs = [
        [0, 0, 1, 1, 8],
        [1, 0, 1, 1, 2],
        [0, 1, 1, 1, 2],
    ]
    tracks = [pairs, [], pairs[::-1]]
    shape = (4, 2, 2)
    mapping = transport_indices(tracks, shape).view(4, 16)
    assert torch.equal(mapping[0], torch.arange(16))
    assert mapping[1].tolist() == [-1] * 15 + [5]
    assert (mapping[2] == -1).all()
    assert torch.equal(mapping[3], mapping[1])
    assert not geometry_weights(tracks, shape).view(4, 4)[2].any()
    for bad in ([], [[[0, 0, 1.1, 0, 1]]], [[[0, 0, 0, 0, -1]]]):
        with pytest.raises(ValueError):
            transport_indices(bad, (2, 1, 1))


def test_transport_artifact_and_request_isolation(tmp_path):
    path = tmp_path / "transport.safetensors"
    guide = torch.arange(74 * 96).float().reshape(74, 96)
    # Bottom-left cell in the right patch moves to top-right in the left.
    tracks = [[[0.625, 0.75, 0.375, 0.25, 2]]] + [[]] * 35
    mapping = transport_indices(tracks, (37, 1, 2))
    save_file(
        {"weights": torch.ones(74, 1), "guide": guide, "transport": mapping},
        str(path),
        metadata={
            "format_version": "realizer-geometry-1",
            "frames": "124",
            "height": "32",
            "width": "64",
        },
    )
    artifact = load_guide(path)

    def configure(**request):
        return configure_guide(
            artifact, dict(strength=1, **request), frames=120, height=32, width=64
        )

    noise = torch.full_like(guide, -4)
    noise[:2] = 100
    predicted = torch.full_like(guide, -10)
    baseline = configure().apply(predicted, noise, 0.5)
    for mix in (0.25, 1):
        result = configure(transport_mix=mix).apply(predicted, noise, 0.5)
        expected = predicted.clone()
        expected[:2] = baseline[:2]
        clean = guide[2, 1::4].lerp(guide[1, 2::4], mix)
        expected[2, 1::4] = (clean - 4) / 2
        torch.testing.assert_close(result, expected)
        assert configure(transport_mix=mix).apply(predicted, noise, 0.8) is predicted
    assert torch.equal(
        configure(transport_mix=0).apply(predicted, noise, 0.5), baseline
    )
    assert torch.equal(artifact[1].guide, guide)
    for bad in (True, -1, 1.1, float("nan")):
        with pytest.raises(ValueError):
            configure(transport_mix=bad)
    with pytest.raises(ValueError, match="transport"):
        configure(transport_mix=1, structure_mix=0.1)


def test_transport_rejects_missing_or_corrupt_map():
    guide = torch.zeros(2, 96)
    weights = torch.ones(2, 1)
    mapping = torch.arange(4).repeat(2, 1)
    for bad in (None, mapping.float(), mapping[:1], mapping.flip(1)):
        with pytest.raises(ValueError, match="transport"):
            LatentGuide(
                guide, weights, patch_grid=(1, 1), transport=bad, transport_mix=1
            )
    for index in (-2, 4):
        mapping[1, 0] = index
        with pytest.raises(ValueError, match="transport"):
            LatentGuide(guide, weights, patch_grid=(1, 1), transport=mapping)
    with pytest.raises(ValueError, match="transport"):
        LatentGuide(
            guide,
            weights,
            patch_grid=(1, 1),
            transport=torch.arange(4).repeat(2, 1),
            transport_mix=1,
            plate_coverage=weights,
            plate_strength=0.1,
        )


def test_late_guidance_is_local_and_request_scoped(tmp_path):
    path = tmp_path / "local.safetensors"
    z = torch.ones(37, 96)
    anchors = torch.zeros(37, 4)
    anchors[1, 2] = 1
    save_file(
        {"guide": z, "weights": z[:, :1].contiguous(), "late_anchors": anchors},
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
    active = configure_guide(artifact, {"late_strength": 0.55}, **size)
    zero = torch.zeros_like(z)
    assert torch.equal(active.apply(zero, zero, 1), anchors.repeat(1, 24) * 0.55)
    assert configure_guide(artifact, {}, **size).apply(zero, zero, 1) is zero
    with pytest.raises(ValueError, match="late strength"):
        LatentGuide(z, z[:, :1], late_strength=1)
    with pytest.raises(ValueError, match="late anchor map"):
        LatentGuide(z, z[:, :1], late_anchors=anchors * 2)


def test_region_scales_mix_by_area_without_changing_base():
    guide = torch.zeros(4, 96)
    weights = torch.tensor([[1.0], [0.8], [0.4], [0.0]])
    regions = torch.tensor([[1.0, 0.0], [0.0, 1.0], [0.25, 0.5], [0.0, 0.0]])
    base = LatentGuide(guide, weights, regions=regions)

    def configure(**request):
        return configure_guide(
            ((124, 32, 32), base), request, frames=120, height=32, width=32
        )

    mixed = configure(actor_scale=0.5, prop_scale=1.0, background_scale=0.0)
    torch.testing.assert_close(
        mixed.weights, torch.tensor([[0.5], [0.8], [0.25], [0.0]])
    )
    torch.testing.assert_close(configure().weights, weights)
    for scale in [-0.1, 1.1, float("nan"), True]:
        with pytest.raises(ValueError):
            configure(background_scale=scale)
    with pytest.raises(ValueError, match="require"):
        LatentGuide(guide, weights, actor_scale=0)
    for bad in (
        regions[:2],
        regions.long(),
        regions * 2,
        -regions,
        regions + float("nan"),
        regions + 0.01,
    ):
        with pytest.raises(ValueError, match="coverage"):
            LatentGuide(guide, weights, regions=bad)


def test_bob_region_attachment(tmp_path):
    import json

    import numpy as np

    from realizer.film_bob_regions import attach

    folder = tmp_path / "layers"
    folder.mkdir()
    meta = {
        "objects": {"1": "cast_0_lin_boot", "2": "prop_0", "3": "floor", "4": "prop_1"},
        "props": ["case", "cart"],
        "frames": 124,
        "height": 32,
        "width": 64,
    }
    (tmp_path / "geometry.json").write_text(json.dumps(meta))
    ids = np.full((32, 64), 3, dtype=np.uint16)
    ids[:16, :32] = 1
    ids[16:, :32] = 2
    ids[:, 32:] = 4
    for frame in np.rint(np.linspace(1, 124, 37)).astype(int):
        np.savez(
            folder / f"frame{frame:03}.npz",
            object_id=ids if frame < 124 else ids[:, ::-1],
        )
    source = tmp_path / "raw.safetensors"
    output = tmp_path / "zoned.safetensors"
    save_file(
        {"guide": torch.zeros(74, 96), "weights": torch.ones(74, 1)},
        str(source),
        metadata={
            "format_version": "realizer-geometry-1",
            "height": "32",
            "width": "64",
            "frames": "124",
        },
    )
    with pytest.raises(ValueError, match="unknown"):
        attach(tmp_path, source, output, ["absent"])
    attach(tmp_path, source, output, ["case"])
    artifact = load_guide(output)
    mixed = configure_guide(
        artifact,
        {"actor_scale": 0, "background_scale": 0},
        frames=120,
        height=32,
        width=64,
    )
    assert mixed.weights[:2].tolist() == [[0.5], [0]]
    assert mixed.weights[-2:].tolist() == [[0], [0.5]]
    with pytest.raises(FileExistsError):
        attach(tmp_path, source, output, [])
    with pytest.raises(ValueError, match="distinct"):
        attach(tmp_path, source, tmp_path / "bad.safetensors", ["case", "case"])
    split = tmp_path / "split.safetensors"
    attach(tmp_path, output, split, ["cart", "case"])
    named = load_guide(split)
    assert named[1].prop_names == ("cart", "case")
    assert named[1].prop_regions[:2].tolist() == [[0, 0.5], [1, 0]]
    cart_only = configure_guide(
        named,
        {
            "actor_scale": 0,
            "background_scale": 0,
            "prop_scale": 0,
            "prop_scales": {"cart": 1},
        },
        frames=120,
        height=32,
        width=64,
    )
    assert cart_only.weights[:2].tolist() == [[0], [1]]
    assert cart_only.weights[-2:].tolist() == [[1], [0]]
    actor_only = tmp_path / "actors.safetensors"
    attach(tmp_path, split, actor_only, [])
    assert load_guide(actor_only)[1].prop_regions is None


def test_donor_offsets_move_in_space_without_temporal_leaks(tmp_path):
    rows = 37 * 2
    values = torch.arange(rows * 96, dtype=torch.float32).reshape(rows, 96)
    offsets = torch.zeros(37, 2, 4, 2)
    # Sample across a 2x2 patch boundary, then half a row down.
    offsets[1, 0, 1, 0] = 1
    offsets[2, 0, 0, 1] = 0.5
    path = tmp_path / "donor.safetensors"
    save_file(
        {"guide": values, "weights": torch.ones(rows, 1), "motion_offsets": offsets},
        str(path),
        metadata={
            "format_version": "realizer-geometry-1",
            "frames": "124",
            "height": "32",
            "width": "64",
        },
    )
    artifact = load_guide(path)

    def configured(scale):
        return configure_guide(
            artifact, {"motion_scale": scale}, frames=120, height=32, width=64
        ).guide

    expected = values.clone()
    expected[2, 1::4] = values[3, 0::4]
    expected[4, 0::4] = (values[4, 0::4] + values[4, 2::4]) / 2
    torch.testing.assert_close(configured(1), expected)
    torch.testing.assert_close(configured(0.5), values.lerp(expected, 0.5))
    assert torch.equal(configured(0), values)
    assert torch.equal(artifact[1].guide, values)
    for bad in (-0.1, 1.1, True, float("nan")):
        with pytest.raises(ValueError):
            configured(bad)


def test_donor_offsets_reject_mismatches_and_invalid_endpoints():
    fields = torch.zeros(3, 2, 2, 2)
    guide, weights = torch.zeros(3, 96), torch.ones(3, 1)
    for bad in (fields[:2], fields.long(), fields + float("nan"), fields + 1):
        with pytest.raises(ValueError, match="offsets"):
            LatentGuide(guide, weights, patch_grid=(1, 1), motion_offsets=bad)
    with pytest.raises(ValueError, match="needs offsets"):
        LatentGuide(guide, weights, motion_scale=1)
    with pytest.raises(ValueError, match="excludes"):
        LatentGuide(
            guide,
            weights,
            patch_grid=(1, 1),
            motion_offsets=fields,
            motion_scale=0.5,
            transport_mix=0.5,
            transport=torch.arange(4).repeat(3, 1),
        )


def test_courier_field_preserves_near_occluders():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from examples.guide_bob_courier import field

    mask = np.zeros((96, 128), dtype=bool)
    mask[16:48, 16:48] = True
    depth = np.full(mask.shape, 5.0)
    depth[24, 56] = 3
    result = field(mask, depth, np.array([16.0, -8.0]))
    assert result.shape == (6, 8, 2)
    np.testing.assert_allclose(result[1, 1], [1, -0.5])
    np.testing.assert_allclose(result[1, 3], 0)
    np.testing.assert_allclose(result[-1, -1], 0)
    with pytest.raises(ValueError, match="too far"):
        field(mask, depth, np.array([100.0, 0.0]))


def test_background_protection_keeps_sweep_and_excludes_far_rail():
    np = pytest.importorskip("numpy")
    pytest.importorskip("cv2")
    from examples.guide_bob_courier import field

    mask = np.zeros((192, 192), dtype=bool)
    mask[64:96, 64:96] = True
    depth = np.where(mask, 5.0, 9.0)
    shift = np.array([0.0, 48.0])
    original = field(mask, depth, shift)
    guarded = field(mask, depth, shift, protect_background=True)
    assert original[2, 4, 1] > 0 and guarded[2, 4, 1] < 1e-4
    assert guarded[4, 4, 1] == 3
    assert guarded[7, 5, 1] > 0.9 * original[7, 5, 1]
    depth[120, 88] = 3
    assert field(mask, depth, shift, protect_background=True)[7, 5, 1] == 0


def test_named_props_share_cells_without_changing_other_requests():
    guide = torch.zeros(3, 96)
    weights = torch.ones(3, 1)
    regions = torch.tensor([[0.25, 0.75], [0.0, 0.5], [0.0, 0.0]])
    parts = torch.tensor([[0.5, 0.25], [0.0, 0.5], [0.0, 0.0]])
    base = LatentGuide(
        guide, weights, regions=regions, prop_names=["cart", "case"], prop_regions=parts
    )

    def configure(settings, source=base):
        return configure_guide(
            ((124, 32, 32), source), settings, frames=120, height=32, width=32
        )

    changed = configure(
        {
            "actor_scale": 0,
            "background_scale": 0.25,
            "prop_scale": 0.5,
            "prop_scales": {"cart": 1},
        }
    )
    assert changed.weights.flatten().tolist() == [0.625, 0.375, 0.25]
    assert torch.equal(configure({}).weights, torch.ones_like(weights))
    assert torch.equal(configure({"prop_scales": {"cart": 1}}).weights, weights)
    legacy = LatentGuide(guide, weights, regions=regions)
    assert torch.equal(configure({}, legacy).weights, weights)
    with pytest.raises(ValueError, match="prop_scales"):
        configure({"prop_scales": {"cart": 0}}, legacy)
    for bad in (
        [],
        {"unknown": 1},
        {"case": True},
        {"case": -1},
        {"cart": float("nan")},
        {"cart": 1.1},
    ):
        with pytest.raises(ValueError, match="prop_scales"):
            configure({"prop_scales": bad})
    for names, data in (
        (["case", "case"], parts),
        (["cart"], parts),
        (["cart", "case"], parts * 0.5),
    ):
        with pytest.raises(ValueError, match="named prop coverage"):
            LatentGuide(
                guide, weights, regions=regions, prop_names=names, prop_regions=data
            )


def test_crossing_mix_uses_visible_distance_and_falls_back_when_hidden():
    from engine.h3_geometry_guide import crossing_mix

    # Five time slices. The second prop is 2, 4.5, 6, missing, then 3 cells away.
    parts = torch.zeros(5, 8, 2)
    parts[:, 0, 0] = 1
    parts[0, 2, 1] = 1
    parts[1, 4:6, 1] = 0.5
    parts[2, 6, 1] = 1
    parts[4, 3, 1] = 1
    schedule = crossing_mix(parts.view(-1, 2), (1, 8), 0.8, 0.2)
    expected = torch.tensor([0.2, 0.5, 0.8, 0.8, 0.2])
    torch.testing.assert_close(schedule.view(5, 8), expected[:, None].expand(5, 8))
    swapped = crossing_mix(parts.flip(-1).view(-1, 2), (1, 8), 0.8, 0.2)
    torch.testing.assert_close(swapped, schedule)


def test_crossing_mix_matches_static_endpoints_and_preserves_base():
    parts = torch.zeros(2, 8, 2)
    parts[:, 0, 0] = 1
    parts[0, 1, 1] = 1
    parts[1, 7, 1] = 1
    parts = parts.flatten(0, 1)
    regions = torch.stack((torch.zeros(16), parts.sum(-1)), dim=1)
    guide = torch.arange(16 * 96).float().reshape(16, 96) / 100
    weights = torch.ones(16, 1)
    base = LatentGuide(
        guide, weights, regions=regions, prop_names=("case", "cart"), prop_regions=parts
    )

    def apply(options, src=base):
        configured = configure_guide(
            ((124, 32, 256), src), options, frames=120, height=32, width=256
        )
        return configured.apply(guide * 0.1, torch.zeros_like(guide), 0.5)

    raw = apply({})
    coarse = apply({"structure_mix": 1})
    assert not torch.allclose(raw, coarse)
    for far, near, expected in [(1, 0, (raw, coarse)), (0, 1, (coarse, raw))]:
        dynamic = apply({"structure_mix": far, "crossing_structure_mix": near})
        torch.testing.assert_close(dynamic[:8], expected[0][:8])
        torch.testing.assert_close(dynamic[8:], expected[1][8:])
    assert base.mix_rows is None
    assert torch.equal(raw, apply({}))
    with pytest.raises(ValueError, match="two named props"):
        apply({"crossing_structure_mix": 0.1}, LatentGuide(guide, weights))
    for bad in [-0.1, 1.1, True, float("nan"), None]:
        with pytest.raises(ValueError):
            apply({"crossing_structure_mix": bad})
