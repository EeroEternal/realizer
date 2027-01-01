"""Opt-in, single-shot FastH3 replay with protected video tokens and reference audio."""

from collections.abc import Callable
import math
from typing import TypeAlias

import torch
from fast_dit import DenoiseBranch, DenoiseCheckpointManager

Sample: TypeAlias = tuple[torch.Tensor, torch.Tensor | None]
Step: TypeAlias = Callable[[int, float, torch.Tensor, torch.Tensor | None], Sample]
StepFactory: TypeAlias = Callable[[DenoiseBranch], Step]


def editable_tokens(labels: torch.Tensor, *, start: int, stop: int) -> torch.Tensor:
    """Project film_lsp_eval labels onto the packed H3 (time, row, column) grid."""
    grid, _ = project_labels(labels, start=start, stop=stop)
    return (grid == 1).reshape(-1, 1)


def editable_audio_tokens(
    num_audio_rows: int,
    *,
    frames: int,
    start: int,
    stop: int,
    audio_channels: int = 2,
) -> torch.Tensor:
    """Project a video frame window [start, stop) onto channel-major H3 audio rows.

    MiniMax-H3 packs generated audio rows as [audio_channels, num_audio_latents].
    Returns a CPU bool mask of shape (num_audio_rows, 1) that is True strictly
    inside the aligned temporal window across all channels.
    """
    if type(audio_channels) is not int or audio_channels < 1:
        raise ValueError("audio_channels must be a positive int")
    if (
        type(num_audio_rows) is not int
        or num_audio_rows < audio_channels
        or num_audio_rows % audio_channels != 0
    ):
        raise ValueError("num_audio_rows must be a positive multiple of audio_channels")
    if (
        type(frames) is not int
        or frames < 5
        or type(start) is not int
        or type(stop) is not int
        or not 0 <= start < stop <= frames
    ):
        raise ValueError("invalid audio edit window")
    num_latents = num_audio_rows // audio_channels
    a0 = max(0, min(num_latents - 1, int(math.floor(start * num_latents / frames))))
    a1 = max(a0 + 1, min(num_latents, int(math.ceil(stop * num_latents / frames))))
    mask = torch.zeros((audio_channels, num_latents), dtype=torch.bool)
    mask[:, a0:a1] = True
    return mask.reshape(-1, 1)


def project_labels(
    labels: torch.Tensor, *, start: int, stop: int
) -> tuple[torch.Tensor, torch.Tensor]:
    """Return winning label per token (4 = outside window) and bin per frame."""
    if labels.ndim != 3 or labels.dtype != torch.uint8 or labels.device.type != "cpu":
        raise ValueError("expected CPU uint8 labels [frames, height, width]")
    frames, height, width = labels.shape
    if (
        frames < 5
        or (frames - 5) % 17
        or min(height, width) < 32
        or height % 32
        or width % 32
    ):
        raise ValueError("expected 17*n+5 frames and spatial multiples of 32")
    if (
        type(start) is not int
        or type(stop) is not int
        or not 0 <= start < stop <= frames
    ):
        raise ValueError("invalid edit window")
    if labels.max().item() > 3:
        raise ValueError("unknown region label")

    # Nearest evenly spaced endpoint, as in film_camera_data. Keep short-lived
    # targets by pooling every source frame, never just the bin's center frame.
    bins = (frames - 5) // 17 * 5 + 2
    indices = (torch.arange(frames) * (bins - 1) + (frames - 1) // 2) // (frames - 1)
    # Max priority: outside window > occluded > protected > target > background.
    tiles = labels.reshape(frames, height // 32, 32, width // 32, 32).amax((2, 4))
    tiles[:start] = 4
    tiles[stop:] = 4
    grid = tiles.new_zeros((bins, height // 32, width // 32))
    grid.scatter_reduce_(0, indices[:, None, None].expand_as(tiles), tiles, "amax")
    return grid, indices


def _check_output(value, template):
    if template is None and value is None:
        return
    if (
        template is None
        or not isinstance(value, torch.Tensor)
        or value.shape != template.shape
        or value.dtype != template.dtype
        or value.device != template.device
    ):
        raise ValueError("step changed latent layout or audio presence")


@torch.no_grad()
def replay_local(
    manager: DenoiseCheckpointManager,
    checkpoint_id: str,
    *,
    device: torch.device,
    labels: torch.Tensor,
    video_shape: tuple[int, int, int],
    start: int,
    stop: int,
    include_retake: bool = False,
    audio_mask: torch.Tensor | None = None,
    reference: StepFactory,
    edit: StepFactory,
) -> tuple[Sample, Sample] | tuple[Sample, Sample, Sample]:
    """Return independent CPU (reference, local) samples from the same pre-step state.

    Each factory builds a fresh scheduler from its branch. One call advances
    exactly one scheduled step, using the supplied video/audio as current state.
    With include_retake, call edit again on a fresh branch and append its
    unmasked video result. By default both edits restore the reference audio at
    every step; when audio_mask is provided, local replay co-denoises only the
    masked audio rows while keeping all outside-window audio pinned to reference.
    """
    if labels.shape != video_shape:
        raise ValueError("labels must match source video frames, height and width")
    mask = editable_tokens(labels, start=start, stop=stop).to(device)
    amask: torch.Tensor | None = None
    if audio_mask is not None:
        if (
            not isinstance(audio_mask, torch.Tensor)
            or audio_mask.dtype != torch.bool
            or audio_mask.ndim != 2
            or audio_mask.shape[1] != 1
        ):
            raise ValueError("expected bool audio_mask [audio_rows, 1]")
        amask = audio_mask.to(device)
    trajectory: list[Sample] = []
    with manager.branch(checkpoint_id, device=device) as branch:
        state = branch.checkpoint
        if state.world_size != 1 or state.latents.shape != (mask.shape[0], 96):
            raise ValueError("expected one packed FastH3 video matching the label grid")
        if amask is not None and (
            state.audio_latents is None or state.audio_latents.shape[0] != amask.shape[0]
        ):
            raise ValueError("audio_mask does not match packed audio latent rows")
        if not 0 <= state.step_index < len(state.timesteps):
            raise ValueError("missing or invalid checkpoint schedule")
        steps = tuple(enumerate(state.timesteps))[state.step_index :]
        advance = reference(branch)
        video, audio = state.latents, state.audio_latents
        for index, timestep in steps:
            video, audio = advance(index, timestep, video, audio)
            _check_output(video, state.latents)
            _check_output(audio, state.audio_latents)
            trajectory.append(
                (
                    video.to("cpu", copy=True),
                    None if audio is None else audio.to("cpu", copy=True),
                )
            )
    del advance, branch, state, video, audio

    def run_edit(*, restrict_video: bool) -> Sample:
        with manager.branch(checkpoint_id, device=device) as branch:
            state = branch.checkpoint
            advance = edit(branch)
            video, audio = state.latents, state.audio_latents
            for (index, timestep), (base, sound) in zip(steps, trajectory, strict=True):
                candidate, candidate_audio = advance(index, timestep, video, audio)
                _check_output(candidate, state.latents)
                _check_output(candidate_audio, state.audio_latents)
                video = (
                    torch.where(mask, candidate, base.to(device))
                    if restrict_video
                    else candidate
                )
                # A subsequent in-place step must never mutate the CPU reference.
                if sound is None:
                    audio = None
                elif amask is None:
                    audio = sound.to(device, copy=True)
                elif restrict_video:
                    audio = torch.where(amask, candidate_audio, sound.to(device))
                else:
                    audio = candidate_audio
            return video.cpu(), None if audio is None else audio.cpu()

    local = run_edit(restrict_video=True)
    if include_retake:
        return trajectory[-1], local, run_edit(restrict_video=False)
    return trajectory[-1], local
