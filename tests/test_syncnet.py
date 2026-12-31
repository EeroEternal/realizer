import numpy as np
import pytest

from realizer.film_syncnet import control_check, measure


@pytest.mark.parametrize("delay", [-4, 0, 3])
def test_sign_and_common_support(delay):
    lip = np.random.default_rng(2).normal(size=(90, 16))
    mask = np.ones(90, dtype=bool)
    mask[37] = False
    aud = np.roll(lip, delay, axis=0)
    result = measure(lip, aud, mask)
    assert result["windows"] == 73
    assert result["candidate_ms"] == delay * 40
    assert result["distances"][str(delay * 40)] == 0


def test_ambiguous_and_missing():
    lip = np.random.default_rng(3).normal(size=(80, 16))
    mask = np.ones(80, dtype=bool)
    assert measure(lip, np.zeros_like(lip), mask)["status"] == "ambiguous"
    assert measure(np.zeros_like(lip), lip, mask)["candidate_ms"] is None
    assert measure(lip, np.roll(lip, 8, axis=0), mask)["status"] == "boundary"
    assert measure(lip, lip, ~mask)["status"] == "insufficient"
    assert measure(lip, lip, mask, 1, 1.3)["status"] == "insufficient"


def test_distinct_phrase_delays():
    lip = np.random.default_rng(4).normal(size=(160, 16))
    audio = np.roll(lip, -3, axis=0)
    audio[80:] = np.roll(lip, 2, axis=0)[80:]
    valid = np.ones(160, dtype=bool)
    assert measure(lip, audio, valid, 1, 2)["candidate_ms"] == -120
    assert measure(lip, audio, valid, 4, 5)["candidate_ms"] == 80


def test_shift_check_requires_both_controls():
    def candidate(lag):
        return {"status": "candidate", "candidate_ms": lag}

    assert control_check(candidate(40), candidate(-80), candidate(160)) == "consistent"
    assert control_check(candidate(40), candidate(160), candidate(-80)) == "unstable"
    assert (
        control_check(candidate(40), {"status": "ambiguous"}, candidate(160))
        == "inconclusive"
    )


@pytest.mark.parametrize("fps", [24, 25, 24000 / 1001])
def test_native_delay_at_end_of_long_clip(fps):
    audio = np.random.default_rng(5).normal(size=(6200, 16))
    starts = np.arange(int(60 * fps) - 4)
    offsets = np.rint((starts + 2.5) * 100 / fps - 10).astype(int)
    lip = audio[offsets]
    result = measure(lip, np.roll(audio, 12, axis=0), np.ones(len(lip), bool),
                     56, 59, native_fps=fps)
    assert result["candidate_ms"] == 120
    assert result["windows"] == round(3 * fps)
    assert result["distances"]["120"] == 0
