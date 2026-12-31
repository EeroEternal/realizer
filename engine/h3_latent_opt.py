"""Optional post-replay optimization of FastH3 spatial edit residuals."""

import math
import time

import torch
from h3_local_repair import Sample, project_labels

_CPU = torch.device("cpu")


def _edges(grid):
    """Spatial neighbours only. Never infer correspondence through occlusion."""
    rows = torch.arange(grid.numel()).reshape_as(grid)
    pairs = torch.cat(
        [
            torch.stack((rows.narrow(axis, 0, n), rows.narrow(axis, 1, n)), -1).reshape(
                -1, 2
            )
            for axis, n in ((1, grid.size(1) - 1), (2, grid.size(2) - 1))
        ]
    )
    codes = grid.flatten()[pairs]
    pairs = pairs[(codes == 1).any(1) & (codes <= 2).all(1)]
    boundary = (grid.flatten()[pairs] != 1).any(1)
    if not boundary.any():
        raise ValueError("expected an editable region with a visible spatial boundary")
    return pairs, boundary


@torch.inference_mode(False)
@torch.no_grad()
def optimize_local(
    reference: Sample,
    local: Sample,
    *,
    labels: torch.Tensor,
    video_shape: tuple[int, int, int],
    start: int,
    stop: int,
    max_delta: float,
    steps: int = 3,
    device: torch.device = _CPU,
) -> tuple[Sample, dict]:
    """Return a third CPU candidate and scalar diagnostics, leaving both inputs intact.

    Inputs are the CPU outputs of the same replay_packed_prompt call. Only
    editable video rows participate in autograd, never the model or audio.
    """
    if type(steps) is not int or not 1 <= steps <= 5:
        raise ValueError("expected 1 to 5 optimization steps")
    if type(max_delta) not in (int, float) or not 0 < max_delta <= 1:
        raise ValueError("expected max_delta in (0, 1]")
    if device.type not in ("cpu", "cuda"):
        raise ValueError("expected CPU or CUDA")
    if labels.shape != video_shape:
        raise ValueError("labels must match source video")
    grid, _ = project_labels(labels, start=start, stop=stop)
    pairs, boundary = _edges(grid)
    base, sound = reference
    video, audio = local
    for sample in (base, video):
        if (
            sample.shape != (grid.numel(), 96)
            or sample.device.type != "cpu"
            or sample.dtype not in (torch.float32, torch.float16, torch.bfloat16)
            or sample.dtype != base.dtype
            or not sample.isfinite().all()
        ):
            raise ValueError("expected finite matching CPU FastH3 video rows")
    editable = grid.flatten() == 1
    if not torch.equal(video[~editable], base[~editable]):
        raise ValueError("local replay changed protected video")
    if (sound is not None or audio is not None) and (
        sound is None
        or audio is None
        or sound.device.type != "cpu"
        or audio.device.type != "cpu"
        or audio.dtype != sound.dtype
        or not torch.equal(sound, audio)
    ):
        raise ValueError("local replay changed reference audio")

    if device.type == "cuda":
        torch.cuda.synchronize(device)
    started = time.perf_counter()
    # Background and protected rows have exactly zero residual. Map them
    # to one constant row, so no full-frame differentiable tensor is needed.
    origin = video[editable].to(device, torch.float32)
    target = base[editable].to(device, torch.float32)
    indices = editable.long().cumsum(0).masked_fill_(~editable, 0)
    left, right = indices[pairs].to(device).unbind(1)
    boundary = boundary.to(device)

    def energy(x):
        residual = torch.cat((x.new_zeros(1, 96), x - target))
        return (residual[left] - residual[right]).square()

    current = origin
    initial = energy(current)
    boundary_before = boundary_loss = initial[boundary].mean().item()
    losses = [initial.mean().item()]
    del initial
    if not math.isfinite(losses[0]) or not math.isfinite(boundary_loss):
        raise ValueError("non-finite residual energy")
    reason = "budget"
    for _ in range(steps):
        # The four-neighbour graph Laplacian has spectral norm <= 8.
        with torch.enable_grad():
            variable = current.detach().requires_grad_()
            (gradient,) = torch.autograd.grad(energy(variable).sum() / 2, variable)
        proposal = current - gradient / 8
        # Check the cumulative bound and improvement in the delivered dtype.
        proposal = origin + (proposal - origin).clamp(-max_delta, max_delta)
        rounded = proposal.to(video.dtype).float()
        candidate = torch.where(
            (rounded.double() - origin).abs() <= max_delta, rounded, current
        )
        errors = energy(candidate)
        loss = errors.mean().item()
        seam = errors[boundary].mean().item()
        if not math.isfinite(loss) or loss >= losses[-1]:
            reason = "no_improvement"
            break
        if not math.isfinite(seam) or seam > boundary_loss:
            reason = "boundary_regression"
            break
        boundary_loss = seam
        losses.append(loss)
        current = candidate

    result = video.detach().clone()
    result[editable] = current.to("cpu", video.dtype)
    report = {
        "objective": "spatial_residual_mse",
        "device": str(device),
        "steps": steps,
        "accepted_steps": len(losses) - 1,
        "stop_reason": reason,
        "losses": losses,
        "boundary_before": boundary_before,
        "boundary_after": boundary_loss,
        "max_delta": max_delta,
        "actual_max_delta": (current.double() - origin).abs().max().item(),
        "cuda_peak_allocated_bytes": (
            torch.cuda.max_memory_allocated(device) if device.type == "cuda" else None
        ),
        "elapsed_seconds": time.perf_counter() - started,
    }
    return (result, None if audio is None else audio.detach().clone()), report
