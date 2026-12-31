import sys
from pathlib import Path

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

from fast_dit import DenoiseCheckpointManager
from h3_local_repair import editable_tokens, replay_local


def test_fast_motion_and_protection_priority():
    labels = torch.zeros(22, 64, 64, dtype=torch.uint8)
    labels[0, 0, 0] = labels[1, 0, 63] = 1
    labels[2, 63, 0] = labels[3, 63, 63] = 1
    labels[4, 32, 1] = 2
    labels[5, 32, 32] = 3
    labels[-1, 63, 63] = 1
    original = labels.clone()
    mask = editable_tokens(labels, start=0, stop=22)
    assert mask.shape == (28, 1)
    assert mask[:, 0].nonzero().flatten().tolist() == [0, 1, 27]
    assert torch.equal(labels, original)


def test_window_vetoes_partial_bins():
    labels = torch.ones(22, 32, 32, dtype=torch.uint8)
    assert editable_tokens(labels, start=1, stop=21).flatten().tolist() == [
        False,
        True,
        True,
        True,
        True,
        True,
        False,
    ]


@pytest.mark.parametrize("shape", [(6, 32, 32), (5, 32, 31), (5, 0, 32)])
def test_bad_grids(shape):
    with pytest.raises(ValueError):
        editable_tokens(torch.zeros(shape, dtype=torch.uint8), start=0, stop=5)


def test_invalid_annotations():
    labels = torch.zeros(5, 32, 32, dtype=torch.uint8)
    for start, stop in [(-1, 1), (0, 6), (2, 2), (0.5, 2)]:
        with pytest.raises(ValueError):
            editable_tokens(labels, start=start, stop=stop)
    labels[-1] = 4
    with pytest.raises(ValueError, match="label"):
        editable_tokens(labels, start=0, stop=1)


def setup_replay(seed=1947, audio=True):
    manager = DenoiseCheckpointManager()
    manager.capture(
        checkpoint_id="window",
        step_index=1,
        latents=torch.zeros(4, 96),
        audio_latents=torch.zeros(3) if audio else None,
        timesteps=[900, 600, 300],
        generator=torch.Generator().manual_seed(seed),
    )
    return {
        "manager": manager,
        "checkpoint_id": "window",
        "device": torch.device("cpu"),
        "video_shape": (5, 32, 64),
        "labels": torch.zeros(5, 32, 64, dtype=torch.uint8),
        "start": 0,
        "stop": 5,
    }


def factory(delta, seen):
    def build(branch):
        def advance(index, timestep, video, audio):
            seen.append(
                (
                    index,
                    timestep,
                    video.clone(),
                    None if audio is None else audio.clone(),
                )
            )
            video.add_(torch.rand(video.shape, generator=branch.generator)).add_(delta)
            if audio is not None:
                audio.add_(index + delta)
            return video, audio

        return advance

    return build


@pytest.mark.parametrize("seed", [1947, 1948, 1949])
def test_every_step_restores_background_and_audio(seed):
    args = setup_replay(seed)
    args["labels"][:, :, :32] = 1
    baseline, edited = [], []
    (base, sound), (local, track) = replay_local(
        **args, reference=factory(0, baseline), edit=factory(1, edited)
    )
    assert [(i, t) for i, t, *_ in edited] == [(1, 600), (2, 300)]
    for ref, result, delta in [(baseline[1][2], edited[1][2], 1), (base, local, 2)]:
        assert torch.equal(ref[1::2], result[1::2])
        torch.testing.assert_close(ref[::2] + delta, result[::2])
    assert torch.equal(edited[1][3], torch.ones(3))
    assert torch.equal(sound, track) and sound.tolist() == [3, 3, 3]
    track.zero_()
    assert sound.tolist() == [3, 3, 3]


@pytest.mark.parametrize("target,delta", [(0, 1), (1, 1), (1, 0)])
def test_empty_full_and_noop_without_audio(target, delta):
    args = setup_replay(audio=False)
    args["labels"].fill_(target)
    (base, sound), (local, track) = replay_local(
        **args, reference=factory(0, []), edit=factory(delta, [])
    )
    assert sound is track is None
    if target and delta:
        torch.testing.assert_close(local, base + 2)
    else:
        assert torch.equal(base, local)


def test_failed_edit_preserves_rng_and_checkpoint():
    args = setup_replay()
    rng = torch.get_rng_state()

    def fail(index, timestep, video, audio):
        video.fill_(8)
        torch.rand(1)
        return video[:-1], audio

    with pytest.raises(ValueError, match="layout"):
        replay_local(**args, reference=factory(0, []), edit=lambda branch: fail)
    assert torch.equal(rng, torch.get_rng_state())
    with args["manager"].branch("window", device=args["device"]) as branch:
        assert branch.checkpoint.latents.count_nonzero() == 0


def test_swapped_dimensions_rejected_even_with_equal_token_count():
    args = setup_replay()
    args["video_shape"] = (5, 64, 32)
    with pytest.raises(ValueError, match="source video"):
        replay_local(**args, reference=factory(0, []), edit=factory(1, []))


@pytest.mark.parametrize(
    "field,value",
    [("world_size", 2), ("timesteps", []), ("latents", torch.zeros(4, 95))],
)
def test_incompatible_checkpoint_rejected(field, value):
    args = setup_replay()
    options = {
        "checkpoint_id": "window",
        "step_index": 0,
        "latents": torch.zeros(4, 96),
        "timesteps": [300],
    }
    options[field] = value
    args["manager"].capture(**options)
    with pytest.raises(ValueError):
        replay_local(**args, reference=factory(0, []), edit=factory(1, []))


def test_retake_reuses_reference_and_restores_audio_with_empty_mask():
    args = setup_replay()
    seen, edits = [], []

    def build(branch):
        edits.append([])
        return factory(1, edits[-1])(branch)

    (base, sound), (local, track), (full, audio) = replay_local(
        **args, reference=factory(0, seen), edit=build, include_retake=True
    )
    assert len(seen) == 2 and len(edits) == 2
    for steps in edits:
        assert torch.equal(steps[1][3], seen[1][3])
    torch.testing.assert_close(edits[1][1][2], seen[1][2] + 1)
    torch.testing.assert_close(full, base + 2)
    assert torch.equal(local, base)
    assert torch.equal(audio, sound)
    audio.zero_()
    full.zero_()
    assert torch.equal(track, sound) and sound.count_nonzero() == 3
    assert torch.equal(local, base) and base.count_nonzero() > 0


def test_retake_failure_does_not_leak_state():
    args = setup_replay(audio=False)
    rng = torch.get_rng_state()
    builds = []

    def build(branch):
        builds.append(branch)
        if len(builds) == 2:
            torch.rand(1)
            branch.checkpoint.latents.fill_(8)
            raise RuntimeError("retake failed")
        return factory(1, [])(branch)

    with pytest.raises(RuntimeError, match="retake failed"):
        replay_local(**args, reference=factory(0, []), edit=build, include_retake=True)
    assert torch.equal(rng, torch.get_rng_state())
    with args["manager"].branch("window", device=args["device"]) as branch:
        assert branch.checkpoint.latents.count_nonzero() == 0
