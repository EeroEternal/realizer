"""Experimental ray-conditioned residual on target video tokens only."""

import numpy as np


def rays(poses, lens_mm, frames, height, width):
    """Blender Z-up, horizontal 36mm sensor, square pixels. Return (moment, direction)."""
    p = np.asarray(poses, dtype=float)
    if (
        p.ndim != 2
        or p.shape[1] != 7
        or not 2 <= len(p) <= 512
        or not np.isfinite(p).all()
        or not np.all(np.diff(p[:, 0]) > 0)
        or not 1 <= lens_mm <= 1000
    ):
        raise ValueError("expected increasing [frame,x,y,z,aim_x,aim_y,aim_z] samples")
    ts = np.linspace(p[0, 0], p[-1, 0], frames)
    samples = np.stack([np.interp(ts, p[:, 0], v) for v in p[:, 1:].T], axis=-1)
    origin = samples[:, :3]

    def norm(v):
        length = np.linalg.norm(v, axis=-1, keepdims=True)
        if np.min(length) < 1e-6:
            raise ValueError("degenerate camera direction")
        return v / length

    forward = norm(samples[:, 3:] - origin)
    right = norm(np.cross(forward, [0.0, 0.0, 1.0]))
    up = np.cross(right, forward)
    basis = np.stack((right[0], up[0], forward[0]), axis=1)
    y, x = np.indices((height, width))
    sx = (x + 0.5 - width / 2) * 36 / (width * lens_mm)
    sy = (height / 2 - y - 0.5) * 36 / (width * lens_mm)
    direction = (
        norm(
            forward[:, None, None]
            + right[:, None, None] * sx[..., None]
            + up[:, None, None] * sy[..., None]
        )
        @ basis
    )
    offset = ((origin - origin[0]) @ basis)[:, None, None]
    moment = np.cross(offset, direction)
    return np.concatenate([moment, direction], axis=-1).reshape(-1, 6).astype("float32")


def token_rays(spec, positions, *, relative=False):
    import torch

    shape = [len(torch.unique(axis)) for axis in positions.T]
    result = rays(spec["poses"], spec["lens_mm"], *shape)
    if len(result) != len(positions):
        raise ValueError("unexpected target video grid")
    if relative:
        # Subtract the first view at the same pixel before SP sharding.
        # A locked camera then produces exactly zero residual at every layer.
        axes = [axis.unique(sorted=True) for axis in positions.T]
        if not torch.equal(positions, torch.cartesian_prod(*axes)):
            raise ValueError("relative rays require time-major rectangular positions")
        grid = result.reshape(*shape, 6)
        result = (grid - grid[:1]).reshape(-1, 6)
    return torch.from_numpy(result).to(positions.device)


def camera_head(dim, out_dim, rank):
    import torch
    from torch import nn

    class Head(nn.Module):
        def __init__(self):
            super().__init__()
            self.reduce = nn.Linear(dim, rank, bias=False)
            self.ray = nn.Linear(6, rank, bias=False)
            self.expand = nn.Linear(rank, out_dim, bias=False)
            nn.init.zeros_(self.expand.weight)

        def forward(self, x, r):
            return self.expand(self.reduce(x) * torch.tanh(self.ray(r)))

    return Head()


def fit_camera(samples, rank, out):
    import torch
    from safetensors.torch import save_file

    x, y, r = [torch.cat(v) for v in zip(*samples[:-1])]
    vx, vy, vr = samples[-1]
    head = camera_head(x.shape[-1], y.shape[-1], rank).to(x.device)
    opt = torch.optim.AdamW(head.parameters(), lr=0.001)
    before = best = vy.square().mean().item()
    state = None
    for _ in range(150):
        opt.zero_grad()
        loss = (head(x, r) - y).square().mean()
        loss.backward()
        opt.step()
        with torch.no_grad():
            val = (head(vx, vr) - vy).square().mean().item()
            if val < best:
                best = val
                state = {
                    k: v.detach().cpu().clone() for k, v in head.state_dict().items()
                }
    if state:
        save_file(
            state,
            str(out),
            metadata={"format_version": "realizer-rays-1", "partition": "transformer"},
        )
    return {
        "validation_before": before,
        "validation_after": best,
        "exported": state is not None,
    }


def load_head(path, projection):
    from safetensors import safe_open
    from safetensors.torch import load_file

    with safe_open(path, framework="pt", device="cpu") as f:
        meta = f.metadata() or {}
        if (
            meta.get("format_version") != "realizer-rays-1"
            or meta.get("partition") != "transformer"
        ):
            raise ValueError("incompatible camera adapter")
    state = load_file(path)
    head = camera_head(
        projection.in_features, projection.out_features, state["reduce.weight"].shape[0]
    )
    head.load_state_dict(state)
    return head.eval().to(projection.weight.device)
