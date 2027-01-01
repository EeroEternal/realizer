import inspect
import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
Scheduler = pytest.importorskip(
    "diffusers.schedulers.scheduling_minimax_h3"
).MiniMaxH3Scheduler
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))
from h3_scheduler_replay import H3SchedulerReplay

_INIT_PARAMS = inspect.signature(Scheduler.__init__).parameters
_STEP_HAS_GENERATOR = "generator" in inspect.signature(Scheduler.step).parameters
_HAS_STOCHASTIC = "stochastic_sampling" in _INIT_PARAMS


def setup_joint(stochastic=False, seed=1947):
    if stochastic and not _HAS_STOCHASTIC:
        pytest.skip("MiniMaxH3Scheduler does not support stochastic_sampling")
    video_kwargs = {"shift": 3}
    audio_kwargs = {"shift": 2}
    if "shift_provided_sigmas" in _INIT_PARAMS:
        video_kwargs["shift_provided_sigmas"] = True
    if _HAS_STOCHASTIC:
        video_kwargs["stochastic_sampling"] = stochastic
        audio_kwargs["stochastic_sampling"] = stochastic
    video = Scheduler(**video_kwargs)
    audio = Scheduler(**audio_kwargs)
    video.set_timesteps(sigmas=[1, 0.75, 0.42, 0.1, 0])
    audio.set_timesteps(5)
    return {
        "scheduler": video,
        "audio_scheduler": audio,
        "generator": torch.Generator().manual_seed(seed),
        "video": torch.zeros(4, 96, dtype=torch.bfloat16),
        "audio": torch.ones(3, 8),
        "index": 0,
    }


def velocities(index, vt, at, video, audio):
    return video * 0.25 + vt + index, audio * 0.5 + at


def continuous(state):
    i = state["index"]
    v, a = state["scheduler"], state["audio_scheduler"]
    vt, at = v.timesteps[i], a.timesteps[i]
    dv, da = velocities(i, vt, at, state["video"], state["audio"])
    step_kwargs = {"generator": state["generator"]} if _STEP_HAS_GENERATOR else {}
    for name, sched, t, pred in (("video", v, vt, dv), ("audio", a, at, da)):
        state[name] = sched.step(
            pred.float(), t, state[name], **step_kwargs
        ).prev_sample
    state["index"] += 1


def replay(saved, edit=lambda branch: velocities):
    labels = torch.zeros(5, 32, 64, dtype=torch.uint8)
    labels[:, :, :32] = 1
    return saved.replay(
        device=torch.device("cpu"),
        labels=labels,
        video_shape=tuple(labels.shape),
        start=0,
        stop=5,
        reference=lambda branch: velocities,
        edit=edit,
    )


@pytest.mark.parametrize("seed", [1947, 1948, 1949])
@pytest.mark.parametrize("stochastic", [False, True])
def test_midpoint_matches_uninterrupted_joint_sampling(seed, stochastic):
    state = setup_joint(stochastic, seed)
    continuous(state)
    saved = H3SchedulerReplay(**state)
    for _ in range(3):
        continuous(state)
    state["scheduler"].set_timesteps(3)
    state["audio_scheduler"].sigmas.zero_()
    rng = state["generator"].get_state()
    for video, audio in replay(saved):
        assert torch.equal(video, state["video"])
        assert torch.equal(audio, state["audio"])

    def edited(index, vt, at, video, audio):
        dv, da = velocities(index, vt, at, video, audio)
        return dv + 2, da + 3

    original, (video, audio) = replay(saved, lambda branch: edited)
    assert torch.equal(original[0], state["video"])
    assert torch.equal(video[1::2], state["video"][1::2])
    assert not torch.equal(video[::2], state["video"][::2])
    assert torch.equal(audio, state["audio"])
    assert torch.equal(rng, state["generator"].get_state())


def test_global_rng_recovered_after_failed_prediction():
    state = setup_joint(_HAS_STOCHASTIC)
    state["generator"] = None
    saved = H3SchedulerReplay(**state)
    rng = torch.get_rng_state()

    def broken(index, vt, at, video, audio):
        return video, audio[:1]

    with pytest.raises(ValueError, match="velocity"):
        replay(saved, lambda branch: broken)
    assert torch.equal(rng, torch.get_rng_state())
    first, second = replay(saved)
    assert all(torch.equal(x, y) for x, y in zip(first, second, strict=True))
    assert torch.equal(rng, torch.get_rng_state())
    assert state["scheduler"].step_index is state["audio_scheduler"].step_index is None


def test_reject_desynchronized_schedules_and_wrappers():
    state = setup_joint()
    with pytest.raises(ValueError, match="independent"):
        H3SchedulerReplay(**{**state, "audio_scheduler": state["scheduler"]})
    state["audio_scheduler"].set_timesteps(4)
    with pytest.raises(ValueError, match="lengths"):
        H3SchedulerReplay(**state)
    state["audio_scheduler"].set_timesteps(5)
    state["audio_scheduler"].set_begin_index(1)
    with pytest.raises(ValueError, match="cursor"):
        H3SchedulerReplay(**state)
    state["scheduler"].step = lambda *args: None
    with pytest.raises(ValueError, match="unwrapped"):
        H3SchedulerReplay(**state)


def test_stochastic_retake_restarts_both_schedulers_and_generator():
    state = setup_joint(stochastic=True)
    continuous(state)
    saved = H3SchedulerReplay(**state)
    rng = state["generator"].get_state()
    labels = torch.ones(5, 32, 64, dtype=torch.uint8)

    def edited(index, vt, at, video, audio):
        dv, da = velocities(index, vt, at, video, audio)
        return dv + 2, da + 3

    ref, local, retake = saved.replay(
        device=torch.device("cpu"),
        labels=labels,
        video_shape=tuple(labels.shape),
        start=0,
        stop=5,
        reference=lambda branch: velocities,
        edit=lambda branch: edited,
        include_retake=True,
    )
    assert not torch.equal(ref[0], local[0])
    assert torch.equal(local[0], retake[0])
    assert torch.equal(ref[1], retake[1])
    assert torch.equal(rng, state["generator"].get_state())
    assert state["scheduler"].step_index == state["audio_scheduler"].step_index == 1
