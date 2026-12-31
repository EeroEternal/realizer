"""Opt-in prompt edits from a single FastH3 denoise loop's pre-step state."""

import torch
from fast_dit import FastH3Transformer
from h3_scheduler_replay import H3SchedulerReplay


def _check_layout(layout, video, audio, prompt, nv, na, shape):
    if prompt.ndim != 3 or prompt.shape[0] != 1:
        raise ValueError("expected one packed prompt")
    if video.ndim != 2 or audio.ndim != 2 or video.device != audio.device:
        raise ValueError("expected packed video and audio matrices on one device")
    if not (0 <= nv < len(video) and 0 <= na < len(audio)):
        raise ValueError("invalid condition row counts")
    indices = [
        layout[key] for key in ("video_indices", "audio_indices", "text_indices")
    ]
    counts = [len(video), len(audio), prompt.shape[1]]
    total = sum(counts)
    if (
        any(idx.shape != (n,) for idx, n in zip(indices, counts, strict=True))
        or layout["token_tags"].shape != (total,)
        or layout["position_ids"].shape != (total, 3)
        or not torch.equal(
            torch.cat(indices).sort().values, torch.arange(total, device=video.device)
        )
    ):
        raise ValueError("packed layout does not match latent and text rows")

    # Equal token counts alone cannot distinguish a transposed tracking mask.
    positions = layout["position_ids"][indices[0][nv:]]
    frames, height, width = shape
    grid = ((frames - 5) // 17 * 5 + 2, height // 32, width // 32)
    if len(positions) != grid[0] * grid[1] * grid[2]:
        raise ValueError("video grid does not match generated rows")
    for axis in range(3):
        coords = positions[:, axis].reshape(grid).movedim(axis, 0)
        line = coords[:, 0, 0]
        if not (line.diff() > 0).all() or not torch.equal(
            coords,
            line[:, None, None].expand_as(coords),
        ):
            raise ValueError("video grid does not match packed position order")


@torch.no_grad()
def replay_packed_prompt(
    transformer: FastH3Transformer,
    block_state,
    *,
    scheduler,
    audio_scheduler,
    index: int,
    edit_prompt_embeds: torch.Tensor,
    labels: torch.Tensor,
    video_shape: tuple[int, int, int],
    start: int,
    stop: int,
    include_retake: bool = False,
):
    """Synchronously replay the standard H3 block with a layout-preserving edit.

    Call before prediction at index. Branches share the static layout,
    conditioning prefixes and row plan without advancing the live loop.
    Return (reference, local), appending a full-video edit if include_retake.
    """
    if transformer.training or transformer.sp_size != 1:
        raise ValueError("expected a single-rank FastH3 transformer in eval mode")
    video, audio = block_state.latents, block_state.audio_latents
    nv = block_state.num_condition_video_rows
    na = block_state.num_condition_audio_rows
    prompt = block_state.prompt_embeds
    if (
        edit_prompt_embeds.shape != prompt.shape
        or edit_prompt_embeds.dtype != prompt.dtype
        or edit_prompt_embeds.device != prompt.device
    ):
        raise ValueError("edit prompt must preserve shape, dtype and device")
    layout = block_state.denoiser_input_fields
    _check_layout(layout, video, audio, prompt, nv, na, video_shape)
    plan = block_state.row_timestep_plan
    saved = H3SchedulerReplay(
        index=index,
        video=video[nv:],
        audio=audio[na:],
        scheduler=scheduler,
        audio_scheduler=audio_scheduler,
    )
    if len(plan) != len(scheduler.timesteps):
        raise ValueError("row plan length differs from scheduler")
    for i in range(index, len(plan)):
        times, rows = plan[i]
        if rows.shape != layout["token_tags"].shape:
            raise ValueError("invalid row timestep layout")
        levels = times.index_select(0, rows)
        if not (
            (levels[layout["video_indices"][nv:]] == scheduler.timesteps[i]).all()
            and (
                levels[layout["audio_indices"][na:]] == audio_scheduler.timesteps[i]
            ).all()
        ):
            raise ValueError("row plan differs from generated video or audio schedule")

    def factory(embeds):
        def predict(i, _vt, _at, current_video, current_audio):
            times, rows = plan[i]
            dv, da = transformer(
                hidden_states=torch.cat((video[:nv], current_video))[None],
                audio_hidden_states=torch.cat((audio[:na], current_audio))[None],
                encoder_hidden_states=embeds,
                timestep=times,
                timestep_indices=rows,
                attention_kwargs=block_state.attention_kwargs,
                return_dict=False,
                **layout,
            )
            return dv[0, nv:], da[0, na:]

        return lambda branch: predict

    return saved.replay(
        device=video.device,
        video_shape=video_shape,
        labels=labels,
        start=start,
        stop=stop,
        include_retake=include_retake,
        reference=factory(prompt),
        edit=factory(edit_prompt_embeds),
    )
