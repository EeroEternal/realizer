"""Trusted, optional supervision on the packed FastH3 grid."""

from dataclasses import dataclass

import torch
from torch.nn import functional as F


@dataclass(frozen=True)
class LatentGoals:
    """Positive weights enable terms. Masks use the projected [T,H,W] grid.

    lip_axis and lip_target use the same calibrated mouth-opening units.
    geometry_pairs contains visible projected flat token indices (earlier, later).
    """

    identity: float = 0
    lip_sync: float = 0
    motion: float = 0
    geometry: float = 0
    protection: float = 0
    face: torch.Tensor | None = None
    mouth: torch.Tensor | None = None
    lip_axis: torch.Tensor | None = None
    lip_target: torch.Tensor | None = None
    geometry_pairs: torch.Tensor | None = None

    def weights(self):
        result = {}
        for name in ("identity", "lip_sync", "motion", "geometry", "protection"):
            weight = getattr(self, name)
            if type(weight) not in (int, float) or not 0 <= weight <= 1:
                raise ValueError(f"invalid {name} weight")
            if weight:
                result[name] = weight
        return result


def _tensor(value, shape, dtype, name):
    if (
        not isinstance(value, torch.Tensor)
        or value.device.type != "cpu"
        or value.layout != torch.strided
        or value.dtype != dtype
        or value.shape != shape
        or not value.isfinite().all()
    ):
        raise ValueError(f"invalid {name}")
    return value.detach().clone()


def prepare_losses(goals, grid, pairs, target):
    """Compile fixed supervision once. target contains only editable reference rows."""
    device = target.device
    editable = grid == 1
    rows = editable.flatten().long().cumsum(0)
    rows = (rows - 1).reshape_as(grid)
    terms = {}

    def select(mask, name):
        mask = _tensor(mask, grid.shape, torch.bool, name)
        if not mask.any() or (mask & ~editable).any():
            raise ValueError(f"{name} must select visible editable tokens")
        return rows[mask].to(device)

    if goals.identity:
        face = select(goals.face, "face")
        if (target[face].norm(dim=1) == 0).any():
            raise ValueError("undefined face reference direction")
        terms["identity"] = lambda x: (
            1 - F.cosine_similarity(x[face], target[face], dim=1)
        ).mean()

    if goals.lip_sync:
        mouth = select(goals.mouth, "mouth")
        axis = _tensor(goals.lip_axis, (96,), torch.float32, "lip_axis")
        if not torch.isclose(axis.norm(), torch.tensor(1.0)):
            raise ValueError("expected unit lip_axis")
        axis = axis.to(device)
        curve = _tensor(goals.lip_target, (len(grid),), torch.float32, "lip_target")
        times = goals.mouth.nonzero()[:, 0]
        bins, groups, counts = times.unique(return_inverse=True, return_counts=True)
        if len(bins) < 2:
            raise ValueError("lip sync requires at least two visible time bins")
        desired = curve[bins].to(device)
        groups, counts = groups.to(device), counts.to(device)

        def lip_sync(x):
            opening = desired.new_zeros(len(bins)).index_add(0, groups, x[mouth] @ axis)
            return (opening / counts - desired).square().mean()

        terms["lip_sync"] = lip_sync

    def residual_change(a, b):
        a, b = a.to(device), b.to(device)
        delta = target[b] - target[a]
        return lambda x: (x[b] - x[a] - delta).square().mean()

    if goals.motion:
        visible = editable[:-1] & editable[1:]
        if not visible.any():
            raise ValueError("motion requires consecutive editable bins")
        terms["motion"] = residual_change(rows[:-1][visible], rows[1:][visible])

    if goals.geometry:
        links = goals.geometry_pairs
        if not isinstance(links, torch.Tensor) or links.ndim != 2 or not len(links):
            raise ValueError("expected geometry pairs")
        links = _tensor(links, (len(links), 2), torch.long, "geometry pairs")
        if (links < 0).any() or (links >= grid.numel()).any():
            raise ValueError("geometry pair out of range")
        times = links // grid[0].numel()
        if not editable.flatten()[links].all() or (times[:, 0] >= times[:, 1]).any():
            raise ValueError("expected visible forward geometry pairs")
        terms["geometry"] = residual_change(*rows.flatten()[links].unbind(1))

    if goals.protection:
        # Protected rows themselves are immutable. Penalize spill on their
        # editable neighbours, counting each neighbour only once.
        edges = pairs[(grid.flatten()[pairs] == 2).any(1)]
        halo = edges[editable.flatten()[edges]].unique()
        if not len(halo):
            raise ValueError("protection requires an adjacent protected token")
        rim = rows.flatten()[halo].to(device)
        terms["protection"] = lambda x: (x[rim] - target[rim]).square().mean()

    return terms
