from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
pytest.importorskip("safetensors")
from safetensors.torch import save_file

from engine.h3_refiner import (
    grid_shape,
    load_refiner,
    make_head,
    parse_condition,
    prepare_condition,
    refine_video,
    track_tensor,
)


@pytest.fixture
def grid(monkeypatch):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "engine"))
    return torch.cartesian_prod(torch.arange(3), torch.arange(2), torch.arange(4))


@pytest.mark.parametrize("kind", ["face", "motion", "camera"])
def test_target_only(grid, kind, tmp_path):
    spec = (
        {"box": [0, 0, 0.5, 1]}
        if kind == "face"
        else {"tracks": [[0.1, 0.2, 0.8, 0.5, 2]]}
    )
    field, frames = prepare_condition(kind, parse_condition(kind, spec), grid)
    projection = torch.nn.Linear(8, 4)
    head = make_head(kind, 8, 4, 8)
    x = torch.randn(1, 30, 8)
    indices = torch.arange(4, 30)
    out = torch.zeros(1, 26, 4)
    refine_video(out, x, indices, head, field, frames)
    assert not out.any()
    out.sum().backward()
    assert head.expand.weight.grad.abs().sum() > 0
    torch.nn.init.normal_(head.expand.weight)
    path = str(tmp_path / "head.safetensors")
    save_file(
        head.state_dict(),
        path,
        metadata={
            "kind": kind,
            "format_version": "realizer-refiner-1",
            "rank": "8",
            "partition": "transformer",
        },
    )
    name, restored = load_refiner(path, projection)
    assert name == kind
    out = torch.zeros_like(out)
    refine_video(out, x, indices, restored, field, frames)
    assert not out[:, :2].any() and out[:, 2:].any()
    if kind == "face":
        assert not out[:, 2:][:, field == 0].any()


def test_reject_bad_input(grid):
    with pytest.raises(ValueError):
        grid_shape(grid.flip(0))
    for item in (
        {"tracks": [[0, 0, 1, 1, 0]]},
        {"poses": [[[0, 0, 1]]]},
        {"tracks": [[0, 0, 1, 2, 1]]},
    ):
        with pytest.raises(ValueError):
            track_tensor(item)


def test_temporal_face_sees_other_frames(grid):
    torch.manual_seed(5)
    head = make_head("face", 8, 4, 8)
    torch.nn.init.normal_(head.expand.weight)
    x = torch.randn(1, 24, 8, requires_grad=True)
    head(x, torch.ones(24), 3)[:, 0].sum().backward()
    assert x.grad[:, 8:].abs().sum() > 0


@pytest.mark.parametrize("share", [0.0, 0.35])
def test_training_and_reload(grid, tmp_path, share):
    from train_h3_refiner import train

    torch.manual_seed(19)
    rows = []
    for split in ("train", "validation", "test"):
        path = tmp_path / (split + ".safetensors")
        save_file(
            {"x": torch.ones(2, 24, 8), "y": torch.ones(2, 24, 4), "pos": grid},
            str(path),
        )
        rows.append(
            {
                "split": split,
                "cache": str(path),
                "condition": {"box": [0, 0, 1, 1], "temporal_share": share},
            }
        )
    checkpoint = tmp_path / "result.safetensors"
    result = train(rows, "face", 8, 4, "cpu", checkpoint)
    assert result["test"] < result["test_base"]
    assert load_refiner(checkpoint, torch.nn.Linear(8, 4))[0] == "face"


def test_face_drift_separates_texture_and_flicker(grid):
    from train_h3_refiner import face_drift

    weight = torch.ones(24) / 24
    delta = torch.ones(1, 24, 2)
    assert face_drift(delta, 3, weight).item() == pytest.approx(1)
    delta[:, 8:16] *= -1
    assert face_drift(delta, 3, weight) > 1
    delta[:, ::2] *= -1
    assert face_drift(delta, 3, weight) == 0
    weight[8:16] = 0
    assert face_drift(delta, 3, weight).isfinite()


def test_identity_unpack_and_gradient(grid):
    from train_h3_identity import identity_loss, unpack

    x = torch.arange(2 * 3 * 4 * 6).reshape(1, 2, 3, 4, 6)
    tokens = x.reshape(1, 2, 3, 2, 2, 3, 2).permute(0, 2, 3, 5, 1, 4, 6).reshape(-1, 8)
    torch.testing.assert_close(unpack(tokens, x.shape), x)
    pixels = torch.full((1, 3, 4, 6, 6), 0.25, requires_grad=True)
    facegrid = torch.zeros(2, 4, 4, 2)
    ref = torch.tensor([1.0, 0.0, 0.0])
    loss = identity_loss(
        pixels, facegrid, torch.tensor([0, 2]), lambda x: x.mean((2, 3)), ref
    )
    loss.backward()
    assert pixels.grad.isfinite().all()
    assert pixels.grad[:, :, 0].abs().sum() > 0
    assert not pixels.grad[:, :, 1::2].any()
    assert pixels.grad[:, :, :, 0].abs().sum() == 0


def test_sface_export_matches_opencv(grid):
    pytest.importorskip("onnx")
    cv2 = pytest.importorskip("cv2")
    from export_h3_sface import build

    path = Path("data/models/sface.onnx")
    if not path.exists():
        pytest.skip("install SFace 2021dec")
    model = build(path)
    assert not any(p.requires_grad for p in model.parameters())
    rgb = torch.randint(0, 256, (112, 112, 3), dtype=torch.uint8)
    expected = cv2.FaceRecognizerSF.create(str(path), "").feature(
        rgb.numpy()[:, :, ::-1].copy()
    )
    image = (rgb.permute(2, 0, 1)[None].float() / 255).requires_grad_()
    vector = model(image)
    assert (
        torch.nn.functional.cosine_similarity(vector, torch.from_numpy(expected)).item()
        > 0.9999
    )
    vector[0, 1].backward()
    assert image.grad.abs().sum() > 0


def test_identity_grids_follow_manifest(grid):
    import json

    from train_h3_identity import validate_clips

    rows = [
        {"video": key + ".mp4", "cache": key, "split": key}
        for key in ["train", "validation", "test"]
    ]
    meta = {"clips": json.dumps([[r["video"], 0] for r in rows])}
    validate_clips(rows, meta)
    with pytest.raises(ValueError, match="order"):
        validate_clips(rows[::-1], meta)
    rows[1]["video"] = rows[0]["video"]
    with pytest.raises(ValueError, match="multiple splits"):
        validate_clips(rows, {"clips": json.dumps([[r["video"], 0] for r in rows])})


def test_refiner_rejects_adaptive_actor_option(grid):
    with pytest.raises(ValueError, match="actor_region"):
        parse_condition("face", {"box": [0, 0, 1, 1], "adaptive": True})


@pytest.mark.parametrize("value", [-0.1, 1.1, True, None, float("nan")])
def test_face_share_validation(grid, value):
    with pytest.raises(ValueError, match="temporal_share"):
        parse_condition("face", {"box": [0, 0, 1, 1], "temporal_share": value})


def test_face_share_is_masked_and_sample_local(grid):
    head = make_head("face", 8, 8, 8)
    with torch.no_grad():
        head.reduce.weight.copy_(torch.eye(8))
        head.expand.weight[:, :8].copy_(torch.eye(8))
        head.expand.weight[:, 8:].zero_()
    x = torch.arange(2 * 24 * 8, dtype=torch.float32).reshape(2, 24, 8)
    field = torch.ones(24)
    field[:8] = 0
    field[8:16] = 0.5
    expected = (x[:, 8:16] * 0.5 + x[:, 16:]) / 1.5
    result = head(x, field, 3, 1.0)
    assert not result[:, :8].any()
    torch.testing.assert_close(result[:, 8:16], expected * 0.5)
    torch.testing.assert_close(result[:, 16:], expected)
    torch.testing.assert_close(head(x, field, 3), x * field[None, :, None])
    assert not head(x, field * 0, 3, 1.0).any()
    spec = {"box": [0, 0, 1, 1], "temporal_share": 0.35}
    cond = prepare_condition("face", parse_condition("face", spec), grid)
    assert cond[-1] == spec["temporal_share"]
    out = torch.zeros(2, 24, 8)
    refine_video(out, x, torch.arange(24), head, *cond)
    torch.testing.assert_close(out, head(x, *cond))


def test_aligned_edge_loss_uses_only_valid_pairs(grid):
    from train_h3_identity import edge_loss

    coords = torch.zeros(1, 3, 4, 2)
    coords[:, :, 0] = -2
    target = torch.zeros(1, 3, 3, 4)
    target[:, :, :, 2:] = 1
    pred = target.clone()
    pred[:, :, :, 0] = 50
    assert edge_loss(pred, target, coords).item() == 0
    assert edge_loss(target + 0.125, target, coords).item() == 0
    # Opposite edge polarity has the same sharpness but must incur loss.
    pred = (1 - target).requires_grad_()
    loss = edge_loss(pred, target, coords)
    assert loss.item() == pytest.approx(0.5)
    loss.backward()
    assert pred.grad.isfinite().all() and pred.grad.abs().sum() > 0
    assert not pred.grad[:, :, :, 0].any()
    assert edge_loss(pred, target, coords - 3).item() == 0


def test_aligned_crop_uses_requested_frames(grid):
    from train_h3_identity import aligned_crops

    rgb = torch.arange(4, dtype=torch.float32).view(1, 1, 4, 1, 1).expand(1, 3, 4, 6, 8)
    aligned = aligned_crops(rgb, torch.zeros(2, 3, 3, 2), torch.tensor([3, 1]))
    assert aligned.shape == (2, 3, 3, 3)
    assert (aligned[0] == 3).all() and (aligned[1] == 1).all()


def test_face_track_follows_moving_tokens_and_keeps_prefix(grid):
    spec = {"track_boxes": [[0, 0, 0.5, 1], [0.5, 0, 1, 1]], "temporal_share": 1.0}
    cond = prepare_condition("face", spec, grid)
    mask = cond[0].view(3, 2, 4)
    assert mask[0, 0].tolist() == [1, 1, 0, 0]
    assert mask[2, 0].tolist() == [0, 0, 1, 1]
    head = make_head("face", 8, 8, 8)
    with torch.no_grad():
        head.reduce.weight.copy_(torch.eye(8))
        head.expand.weight.zero_()
        head.expand.weight[:, :8].copy_(torch.eye(8))
    x = torch.zeros(2, 3, 2, 4, 8)
    for t in range(3):
        x[:, t, :, t] = t + 1.0
        x[:, t, :, t + 1] = t + 6.0
    x[1] *= 10
    hidden = torch.cat([torch.zeros(2, 3, 8), x.reshape(2, -1, 8)], 1).requires_grad_()
    out = torch.zeros_like(hidden)
    refine_video(out, hidden, torch.arange(27), head, *cond)
    assert not out[:, :3].any()
    result = out[:, 3:].view_as(x)
    for t in range(3):
        torch.testing.assert_close(result[0, t, :, t], torch.full((2, 8), 2.0))
        torch.testing.assert_close(result[0, t, :, t + 1], torch.full((2, 8), 7.0))
    torch.testing.assert_close(result[1], result[0] * 10)
    assert not result[:, mask == 0].any()
    result[0, 0, 0, 0].sum().backward()
    assert hidden.grad.isfinite().all()
    assert hidden.grad[0, -6].abs().sum() > 0
    assert not hidden.grad[1].any()


def test_scale_and_occlusion_do_not_darken_constant_track(grid):
    from engine.h3_refiner import aligned_mean

    spec = {
        "track_boxes": [[0, 0, 0.5, 0.5], [0.2, 0.1, 0.9, 0.95], [0.7, 0.4, 0.99, 0.8]],
        "temporal_share": 0.3,
    }
    field, frames, _, grids = prepare_condition("face", spec, grid)
    z = torch.ones(2, frames, 8, 3)
    torch.testing.assert_close(aligned_mean(z, field.view(1, frames, 8, 1), grids), z)


@pytest.mark.parametrize(
    "invalid",
    [
        {"track_boxes": []},
        {"track_boxes": [[0, 0, 1, 1]] * 2, "box": [0, 0, 1, 1]},
        {"track_boxes": [[0, 0, 1, 1], [-0.2, 0, 0.5, 1]]},
        {"track_boxes": [[0, 0, 1, 1]] * 2, "temporal_share": 0},
    ],
)
def test_invalid_face_tracks(grid, invalid):
    with pytest.raises(ValueError):
        parse_condition("face", {"temporal_share": 0.4, **invalid})


def test_stationary_track_preserves_fractional_box_features(grid):
    spec = {"track_boxes": [[0.11, 0.04, 0.93, 0.89]] * 2, "temporal_share": 0.35}
    field, frames, share, grids = prepare_condition("face", spec, grid)
    head = make_head("face", 8, 4, 8)
    torch.nn.init.normal_(head.expand.weight)
    x = torch.randn(2, 24, 8)
    torch.testing.assert_close(
        head(x, field, frames, share, grids), head(x, field, frames, share)
    )


def test_track_from_cached_crops_checks_frame_order(grid):
    from eval_face_track import follow

    centers = torch.linspace(-0.2, 0.2, 22)[:, None, None, None].expand(22, 3, 3, 2)
    track = follow([0.25, 0.25, 0.75, 0.75], centers, torch.arange(22))
    assert track[0] == pytest.approx([0.15, 0.15, 0.65, 0.65])
    assert track[-1] == pytest.approx([0.35, 0.35, 0.85, 0.85])
    with pytest.raises(ValueError, match="22 frames"):
        follow([0.25, 0.25, 0.75, 0.75], centers, torch.arange(22).flip(0))
