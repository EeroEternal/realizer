"""Small flow residual heads on gathered H3 video features, before the scheduler."""

import torch
from safetensors import safe_open
from torch import nn
from torch.nn import functional as F


def track_tensor(spec):
    """Normalized [x,y,depth] points at uniform key times, or Blender endpoint pairs."""
    if not isinstance(spec, dict) or set(spec) not in ({"tracks"}, {"poses"}):
        raise ValueError("provide tracks or poses")
    if "tracks" in spec:
        p = torch.as_tensor(spec["tracks"], dtype=torch.float32)
        if p.ndim != 2 or p.shape[1] != 5:
            raise ValueError("expected [x,y,u,v,depth] tracks")
        p = torch.stack((p[:, [0, 1, 4]], p[:, 2:5]))
    else:
        p = torch.as_tensor(spec["poses"], dtype=torch.float32)
    if (
        p.ndim != 3
        or not 2 <= len(p) <= 512
        or not 1 <= p.shape[1] <= 1024
        or p.shape[2] != 3
        or not p.isfinite().all()
        or (p[:, :, :2] < 0).any()
        or (p[:, :, :2] > 1).any()
        or (p[:, :, 2] <= 0).any()
    ):
        raise ValueError("expected finite normalized point paths and positive depth")
    return p


def grid_shape(pos):
    axes = [axis.unique(sorted=True) for axis in pos.T]
    if (
        len(axes) != 3
        or len(axes[0]) < 2
        or not torch.equal(torch.cartesian_prod(*axes), pos)
    ):
        raise ValueError("expected time-major H3 grid")
    return tuple(map(len, axes))


def flow_field(points, shape, *, sparse):
    """Local displacement and inverse depth. No point correspondences across shots."""
    t, h, w = shape
    p = F.interpolate(
        points.flatten(1).T[None], size=t, mode="linear", align_corners=True
    )[0].T.reshape(t, -1, 3)
    y, x = torch.meshgrid(
        (torch.arange(h) + 0.5) / h, (torch.arange(w) + 0.5) / w, indexing="ij"
    )
    grid = torch.stack((x, y), -1).flatten(0, 1).to(p)
    radius = 0.075 if sparse else max(1 / max(w, h), 0.035)
    data = []
    for i, frame in enumerate(p):
        xy = frame[:, :2]
        dist, idx = torch.cdist(grid, xy).min(dim=1)
        weight = torch.exp(-0.5 * (dist / radius) ** 2)
        delta = xy - p[0, :, :2]
        velocity = xy - p[max(0, i - 1), :, :2]
        cond = torch.cat((delta, velocity, 1 / (1 + frame[:, 2:])), dim=1)
        data.append(torch.cat((cond[idx], weight[:, None]), dim=1))
    return torch.cat(data)


def track_grids(boxes, shape, device):
    """Map token centers to and from a common, face-relative crop."""
    from h3_layers import feather_box

    frames, height, width = shape
    rect = torch.tensor(boxes, device=device, dtype=torch.float32)
    rect = F.interpolate(rect.T[None], size=frames, mode="linear", align_corners=True)
    rect = rect[0].T[:, None, None]
    origin = rect[..., :2]
    extent = rect[..., 2:] - origin

    def centers(h, w):
        y, x = torch.meshgrid(
            (torch.arange(h, device=device) + 0.5) / h,
            (torch.arange(w, device=device) + 0.5) / w,
            indexing="ij",
        )
        return torch.stack((x, y), -1)

    xy = centers(height, width)
    mask = feather_box(*xy.unbind(-1), *rect.unbind(-1))
    # Quantize only the displacement. Interpolating to a crop and back
    # smooths high-frequency features even when the face is stationary.
    center = origin + extent * 0.5
    scale = center.new_tensor([width, height])
    offset = ((center - center.mean(0)) * scale).round() / scale
    return mask.flatten(), ((xy + offset) * 2 - 1, (xy - offset) * 2 - 1)


def aligned_mean(z, w, grids):
    """Accumulate masked features per sample, normalizing after backprojection."""
    gather, scatter = grids
    frames, height, width = scatter.shape[:3]
    batch, _, _, rank = z.shape

    def sample(data, grid):
        return F.grid_sample(
            data.flatten(0, 1),
            grid.repeat(batch, 1, 1, 1),
            mode="nearest",
            align_corners=False,
        ).unflatten(0, (batch, frames))

    packed = torch.cat((z * w, w.expand(batch, -1, -1, -1)), -1)
    packed = packed.transpose(2, 3).reshape(batch, frames, rank + 1, height, width)
    summed = sample(packed, gather).sum(1, keepdim=True)
    back = sample(summed.expand(-1, frames, -1, -1, -1), scatter)
    back = back.flatten(3).transpose(2, 3)
    support = back[..., -1:]
    return torch.where(support > 1e-6, back[..., :-1] / support.clamp_min(1e-6), z)


class TemporalFace(nn.Module):
    """Pool face tokens per frame and mix temporal context by self-attention."""

    def __init__(self, dim, out_dim, rank):
        super().__init__()
        self.reduce = nn.Linear(dim, rank, bias=False)
        self.qkv = nn.Linear(rank, 3 * rank, bias=False)
        self.expand = nn.Linear(2 * rank, out_dim, bias=False)
        nn.init.zeros_(self.expand.weight)

    def forward(self, x, mask, frames, temporal_share=0.0, grids=None):
        # x has shape (noise samples, video tokens, hidden dim).
        a = self.reduce(x.float())
        z = a.reshape(len(x), frames, -1, a.size(-1))
        w = mask.reshape(1, frames, -1, 1)
        denom = w.sum(2)
        pooled = (z * w).sum(2) / denom.clamp_min(1e-6)
        q, k, v = self.qkv(pooled).chunk(3, -1)
        context = F.scaled_dot_product_attention(
            q, k, v, attn_mask=(denom > 0).transpose(1, 2)
        )
        if grids is not None:
            a = torch.lerp(z, aligned_mean(z, w, grids), temporal_share).reshape_as(a)
        elif temporal_share:
            # For stationary portraits, share the projected local features only
            # across frames covering the same spatial token. Keep the original
            # attention context so the head can still express frame-level changes.
            support = w.sum(1, keepdim=True)
            mean = (z * w).sum(1, keepdim=True) / support.clamp_min(1e-6)
            a = torch.lerp(z, mean, temporal_share).reshape_as(a)
        shared = context[:, :, None].expand_as(z).reshape_as(a)
        return self.expand(torch.cat((a, shared), -1)) * mask[None, :, None]


class MotionField(nn.Module):
    def __init__(self, dim, out_dim, rank):
        super().__init__()
        self.reduce = nn.Linear(dim, rank, bias=False)
        self.condition = nn.Linear(5, rank, bias=False)
        self.expand = nn.Linear(rank, out_dim, bias=False)
        nn.init.zeros_(self.expand.weight)

    def forward(self, x, field, frames):
        gate = torch.tanh(self.condition(field[:, :5])) * field[:, 5:]
        return self.expand(self.reduce(x.float()) * gate)


def make_head(kind, dim, out_dim, rank):
    if kind not in ("face", "motion", "camera") or rank not in (8, 16, 32, 64):
        raise ValueError("invalid refiner configuration")
    return (TemporalFace if kind == "face" else MotionField)(dim, out_dim, rank)


def load_refiner(path, projection):
    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format_version") != "realizer-refiner-1"
            or meta.get("partition") != "transformer"
        ):
            raise ValueError("expected FL2VA refiner")
        kind = meta["kind"]
        head = make_head(
            kind, projection.in_features, projection.out_features, int(meta["rank"])
        )
        keys = f.keys()
        head.load_state_dict({key: f.get_tensor(key) for key in keys})
        if not all(p.isfinite().all() for p in head.parameters()):
            raise ValueError("invalid refiner weights")
        return kind, head.eval().requires_grad_(False).to(projection.weight.device)


def parse_condition(kind, spec):
    if kind == "face":
        from h3_layers import actor_spec

        if not isinstance(spec, dict):
            raise ValueError("expected a face region")
        region = spec.copy()
        share = region.pop("temporal_share", 0.0)
        if type(share) not in (int, float) or not 0 <= share <= 1:
            raise ValueError("temporal_share must be in [0,1]")
        if "track_boxes" in region:
            boxes = region.pop("track_boxes")
            if not isinstance(boxes, list) or not 2 <= len(boxes) <= 512:
                raise ValueError("expected 2 to 512 uniformly spaced face boxes")
            if set(region) - {"strength"} or not share:
                raise ValueError(
                    "track_boxes requires positive temporal_share and no other region"
                )
            for box in boxes:
                actor_spec(dict(region, box=box))
                if min(box[2] - box[0], box[3] - box[1]) < 1e-5:
                    raise ValueError("face box too small")
        else:
            actor_spec(region)
        if spec.get("adaptive"):
            raise ValueError("adaptive injection requires actor_region")
        return spec
    return track_tensor(spec)


def prepare_condition(kind, spec, pos):
    shape = grid_shape(pos)
    if kind == "face":
        from h3_layers import actor_mask

        region = parse_condition(kind, spec).copy()
        share = region.pop("temporal_share", 0.0)
        if "track_boxes" in region:
            field, grids = track_grids(region["track_boxes"], shape, pos.device)
            return field * region.get("strength", 1.0), shape[0], share, grids
        field = actor_mask(pos, region)
        if share:
            return field, shape[0], share
    else:
        field = flow_field(spec.to(pos.device), shape, sparse=kind == "motion")
    return field, shape[0]


def refine_video(
    output, hidden, indices, head, field, frames, temporal_share=0.0, grids=None
):
    """Only the target suffix is generated. Never modify conditioning frames."""
    if not 0 < len(field) <= len(indices) or len(field) % frames:
        raise ValueError("invalid target grid")
    rows = indices[-len(field) :]
    features = hidden.index_select(1, rows)
    if temporal_share:
        delta = head(
            features, field, frames, temporal_share=temporal_share, grids=grids
        )
    else:
        delta = head(features, field, frames)
    output[:, -len(field) :] += delta.to(output.dtype)
