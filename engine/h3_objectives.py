"""Optional auxiliary losses in H3 video latent space."""

import torch
from torch.nn import functional as F


def reverse_path(camera):
    """Traverse the same Blender path backwards, retaining increasing frame numbers."""
    poses = camera["poses"]
    end = poses[0][0] + poses[-1][0]
    return {**camera, "poses": [[end - p[0], *p[1:]] for p in reversed(poses)]}


def feature_loss(kind, estimate, clean, weights=None):
    """Token feature direction for faces, channel correlations for film texture."""
    if kind == "actor":
        if weights is None:
            raise ValueError("actor feature loss needs face weighting")
        face = weights > 1
        return (
            1 - F.cosine_similarity(estimate[face], clean[face].float(), dim=-1)
        ).mean()
    if kind == "cinema":

        def gram(features):
            unit = F.normalize(features.float(), dim=-1)
            return unit.T @ unit / len(unit)

        return (gram(estimate) - gram(clean)).square().sum()
    raise ValueError("unsupported feature objective")


def contrast_step(positive, negative, weight, margin=0.0005):
    """Backpropagate positive + weight * relu(margin + positive - negative).

    Recompute negatives after positive backward so activation checkpointing
    always sees the same camera rays as the corresponding forward pass.
    """
    with torch.no_grad():
        wrong = negative()
    right = positive()
    active = (right.detach() + margin > wrong).item()
    (right * (1 + weight if active else 1)).backward()
    if active:
        (-weight * negative()).backward()


def track_grid(positions, tracks):
    """Build sample coordinates for a regular time/height/width H3 video grid."""
    axes = [axis.unique(sorted=True) for axis in positions.T]
    if (
        len(axes) != 3
        or len(axes[0]) < 2
        or not torch.equal(torch.cartesian_prod(*axes), positions)
    ):
        raise ValueError("expected time-major rectangular video tokens")
    pairs = torch.as_tensor(tracks, dtype=torch.float32)
    if (
        pairs.ndim != 2
        or pairs.shape[1] != 5
        or len(pairs) < 1
        or not pairs.isfinite().all()
        or (pairs[:, :4] < 0).any()
        or (pairs[:, :4] > 1).any()
        or (pairs[:, 4] <= 0).any()
    ):
        raise ValueError("expected visible [x,y,u,v,depth] tracks")
    grid = pairs[:, :4].view(-1, 2, 2).transpose(0, 1).unsqueeze(1) * 2 - 1
    return tuple(map(len, axes)), grid.contiguous()


def trajectory_grid(positions, tracks):
    """Keep a separate visibility set for each first-to-current time pair."""
    times = len(positions[:, 0].unique())
    if len(tracks) != times - 1 or times < 2:
        raise ValueError("need one track set per noninitial latent time")
    return [track_grid(positions, pairs) for pairs in tracks]


def track_loss(estimate, clean, mapping):
    """Match residual change at projected surface points, allowing real shading changes."""
    if isinstance(mapping, list):
        return torch.stack(
            [
                _pair_loss(estimate, clean, pair, step)
                for step, pair in enumerate(mapping, 1)
            ]
        ).mean()
    return _pair_loss(estimate, clean, mapping, -1)


def _pair_loss(estimate, clean, mapping, step):
    shape, grid = mapping
    error = (estimate - clean.float()).reshape(*shape, -1)
    ends = error[[0, step]].permute(0, 3, 1, 2)
    samples = F.grid_sample(
        ends, grid.to(error.device), padding_mode="border", align_corners=False
    )
    return (samples[0] - samples[1]).square().mean()
