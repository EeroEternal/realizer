"""Offline MiniMax H3 joint video/audio scheduler adapter for local repair."""

from collections.abc import Callable
from copy import deepcopy
import inspect
from typing import TYPE_CHECKING

import torch
from fast_dit import DenoiseBranch, DenoiseCheckpointManager, DiffusionControlState
from h3_local_repair import StepFactory, replay_local

if TYPE_CHECKING:
    from diffusers import MiniMaxH3Scheduler

Predict = Callable[
    [int, torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor],
    tuple[torch.Tensor, torch.Tensor],
]
PredictFactory = Callable[[DenoiseBranch], Predict]


def _snapshot(scheduler, index):
    from diffusers import MiniMaxH3Scheduler

    if type(scheduler) is not MiniMaxH3Scheduler or "step" in vars(scheduler):
        raise ValueError("expected an unwrapped MiniMaxH3Scheduler")
    if scheduler.timesteps is None or not 0 <= index < len(scheduler.timesteps):
        raise ValueError("missing or exhausted H3 schedule")
    cursor = scheduler.step_index
    if cursor is None:
        cursor = scheduler.begin_index or 0
    if cursor != index:
        raise ValueError("scheduler cursor does not match checkpoint step")
    # Preserve the final grid verbatim. Passing shifted sigmas to set_timesteps
    # can apply shift_provided_sigmas a second time.
    saved = deepcopy(scheduler)
    saved.timesteps = saved.timesteps.cpu()
    saved.sigmas = saved.sigmas.cpu()
    return saved


def _restore(saved, device):
    scheduler = deepcopy(saved)
    scheduler.timesteps = scheduler.timesteps.to(device)
    scheduler.sigmas = scheduler.sigmas.to(device)
    return scheduler


def _advance(scheduler, timestep, velocity, sample, generator):
    if velocity.shape != sample.shape or velocity.device != sample.device:
        raise ValueError("velocity must match generated latent rows")
    kwargs = {"return_dict": False}
    if "generator" in inspect.signature(scheduler.step).parameters:
        kwargs["generator"] = generator
    return scheduler.step(
        velocity.float(),
        timestep,
        sample,
        **kwargs,
    )[0]


class H3SchedulerReplay:
    """Capture before prediction, using only generated rows (no conditioning rows)."""

    def __init__(
        self,
        *,
        index: int,
        video: torch.Tensor,
        audio: torch.Tensor,
        scheduler: "MiniMaxH3Scheduler",
        audio_scheduler: "MiniMaxH3Scheduler",
        control: DiffusionControlState | None = None,
        generator: torch.Generator | None = None,
    ):
        if type(index) is not int or video.device != audio.device:
            raise ValueError("expected an integer index and co-located samples")
        if scheduler is audio_scheduler:
            raise ValueError("expected independent video and audio schedulers")
        self._video = _snapshot(scheduler, index)
        self._audio = _snapshot(audio_scheduler, index)
        if len(self._video.timesteps) != len(self._audio.timesteps):
            raise ValueError("video and audio schedule lengths differ")
        self._manager = DenoiseCheckpointManager(max_checkpoints=1)
        self._manager.capture(
            checkpoint_id="joint",
            step_index=index,
            latents=video,
            audio_latents=audio,
            scheduler_step_index=scheduler.step_index,
            timesteps=self._video.timesteps.tolist(),
            sigmas=self._video.sigmas.tolist(),
            control_state=control,
            generator=generator,
        )

    def _factory(self, build: PredictFactory) -> StepFactory:
        def factory(branch):
            device = branch.checkpoint.latents.device
            video_schedule = _restore(self._video, device)
            audio_schedule = _restore(self._audio, device)
            predict = build(branch)

            def step(index, _timestep, video, audio):
                vt = video_schedule.timesteps[index]
                at = audio_schedule.timesteps[index]
                dv, da = predict(index, vt, at, video, audio)
                # Match H3's video-first RNG consumption, including edited audio
                # that replay_local will replace with the reference trajectory.
                return (
                    _advance(video_schedule, vt, dv, video, branch.generator),
                    _advance(audio_schedule, at, da, audio, branch.generator),
                )

            return step

        return factory

    def replay(
        self,
        *,
        device: torch.device,
        video_shape: tuple[int, int, int],
        labels: torch.Tensor,
        start: int,
        stop: int,
        include_retake: bool = False,
        audio_mask: torch.Tensor | None = None,
        reference: PredictFactory,
        edit: PredictFactory,
    ):
        return replay_local(
            self._manager,
            "joint",
            device=device,
            video_shape=video_shape,
            labels=labels,
            start=start,
            stop=stop,
            include_retake=include_retake,
            audio_mask=audio_mask,
            reference=self._factory(reference),
            edit=self._factory(edit),
        )
