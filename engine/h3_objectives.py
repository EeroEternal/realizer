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
