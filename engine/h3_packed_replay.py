"""Opt-in prompt edits from a single FastH3 denoise loop's pre-step state."""

from collections.abc import Sequence
from dataclasses import dataclass
import math

import torch
from fast_dit import FastH3Transformer, VideoReference
from h3_local_repair import editable_audio_tokens, project_labels
from h3_scheduler_replay import H3SchedulerReplay


@dataclass(frozen=True)
class PersonGuide:
    """Tracked packed cells: 0 ignored, 1 identity, 2 mouth."""

    regions: torch.Tensor
    reference_bin: int
    layer: int | Sequence[int]
    identity: float = 0.0
    mouth: float = 0.0

    def _resolve_layers(self, layer_count: int) -> tuple[int, ...]:
        raw = self.layer
        if type(raw) is int:
            layers = (raw,)
        elif isinstance(raw, (tuple, list)) and raw and all(type(x) is int for x in raw):
            layers = tuple(raw)
            if len(set(layers)) != len(layers):
                raise ValueError("duplicate person guide layers")
        else:
            raise ValueError("invalid person guide layer")
        if any(not 0 <= lid < layer_count for lid in layers):
            raise ValueError("invalid person guide layer")
        return layers

    def prepare(self, labels, start, stop, video_rows, layer_count):
        grid, _ = project_labels(labels, start=start, stop=stop)
        regions = self.regions
        if (
            not isinstance(regions, torch.Tensor)
            or regions.device.type != "cpu"
            or regions.dtype != torch.uint8
            or regions.shape != grid.shape
            or regions.max().item() > 2
        ):
            raise ValueError("expected CPU uint8 person regions matching video grid")
        layers = self._resolve_layers(layer_count)
        t = self.reference_bin
        if type(t) is not int or not 0 <= t < len(grid):
            raise ValueError("invalid reference bin")
        # Outside-window cells hide occlusions in the edit grid. Check the
        # source against the unwindowed annotations and require protection.
        full, _ = project_labels(labels, start=0, stop=len(labels))
        if ((regions[t] != 0) & (full[t] != 2)).any():
            raise ValueError("reference cells must be protected and visible")
        rows = video_rows.reshape(grid.shape)
        refs = []
        for code, strength in enumerate((self.identity, self.mouth), start=1):
            if type(strength) not in (int, float) or not 0 <= strength <= 1:
                raise ValueError("invalid person guide strength")
            if not strength:
                continue
            source = regions[t] == code
            target = (regions == code) & (grid == 1)
            if not source.any() or not target.any():
                raise ValueError("missing person reference or editable target")
            refs.append(
                VideoReference(
                    rows[target.to(rows.device)],
                    rows[t][source.to(rows.device)],
                    float(strength),
                )
            )
        if not refs:
            return {}
        ref_tuple = tuple(refs)
        return {lid: ref_tuple for lid in layers}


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
    person_guide: PersonGuide | None = None,
    prompt_scale: float = 1.0,
    audio_window: tuple[int, int] | None = None,
    audio_channels: int = 2,
):
    """Synchronously replay the standard H3 block with a layout-preserving edit.

    Call before prediction at index. Branches share the static layout,
    conditioning prefixes and row plan without advancing the live loop.
    Return (reference, local), appending a full-video edit if include_retake.
    """
    if transformer.training or transformer.sp_size != 1:
        raise ValueError("expected a single-rank FastH3 transformer in eval mode")
    if (
        type(prompt_scale) not in (int, float)
        or not math.isfinite(prompt_scale)
        or not 0 < prompt_scale <= 4.0
    ):
        raise ValueError("invalid prompt_scale")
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
    if prompt_scale == 1.0:
        effective_edit_embeds = edit_prompt_embeds
    else:
        effective_edit_embeds = (
            prompt.float()
            + float(prompt_scale) * (edit_prompt_embeds.float() - prompt.float())
        ).to(dtype=prompt.dtype)
        if not torch.isfinite(effective_edit_embeds).all():
            raise ValueError("nonfinite scaled edit prompt embeds")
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

    original_kwargs = block_state.attention_kwargs
    if "video_references" in (original_kwargs or {}):
        raise ValueError("video_references reserved for person guide")
    edit_kwargs = original_kwargs
    if person_guide is not None:
        if include_retake:
            raise ValueError("person guide requires local replay without retake")
        if labels.shape != video_shape:
            raise ValueError("labels must match source video")
        refs = person_guide.prepare(
            labels,
            start,
            stop,
            layout["video_indices"][nv:],
            len(transformer.transformer_blocks),
        )
        if refs:
            edit_kwargs = {**(original_kwargs or {}), "video_references": refs}

    import inspect

    _valid_params = set(inspect.signature(transformer.forward).parameters)
    layout_kwargs = {k: v for k, v in layout.items() if k in _valid_params}

    def factory(embeds, attention_kwargs):
        def predict(i, _vt, _at, current_video, current_audio):
            times, rows = plan[i]
            dv, da = transformer(
                hidden_states=torch.cat((video[:nv], current_video))[None],
                audio_hidden_states=torch.cat((audio[:na], current_audio))[None],
                encoder_hidden_states=embeds,
                timestep=times,
                timestep_indices=rows,
                attention_kwargs=attention_kwargs,
                return_dict=False,
                **layout_kwargs,
            )
            return dv[0, nv:], da[0, na:]

        return lambda branch: predict

    audio_mask: torch.Tensor | None = None
    if audio_window is not None:
        if (
            not isinstance(audio_window, (tuple, list))
            or len(audio_window) != 2
            or any(type(x) is not int for x in audio_window)
        ):
            raise ValueError("audio_window must be a (start_frame, stop_frame) int pair")
        a_start, a_stop = audio_window
        audio_mask = editable_audio_tokens(
            len(audio) - na,
            frames=video_shape[0],
            start=a_start,
            stop=a_stop,
            audio_channels=audio_channels,
        )

    return saved.replay(
        device=video.device,
        video_shape=video_shape,
        labels=labels,
        start=start,
        stop=stop,
        include_retake=include_retake,
        audio_mask=audio_mask,
        reference=factory(prompt, original_kwargs),
        edit=factory(effective_edit_embeds, edit_kwargs),
    )
