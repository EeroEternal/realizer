import sys
from types import SimpleNamespace

import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")
pytest.importorskip("PIL")

from realizer import film_identity as identity
from realizer.film_gait import ankle_offset, cadence
from realizer.film_performance import speech_only


def test_profile_walking():
    steps = [0.4 if i // 12 % 2 else -0.4 for i in range(100)]
    result = cadence(steps, 24)
    assert result["steps_per_minute"] == 120
    assert result["interval_cv"] == 0
    assert cadence([None] * 100, 24)["status"] == "inconclusive"
    assert (
        cadence(steps[:35] + [None] * 30 + steps[-35:], 24)["status"] == "inconclusive"
    )
    assert cadence([0.2, -0.2] * 40, 24)["status"] == "review_intervals"


def test_hidden_feet():
    body = [
        SimpleNamespace(x=0.5, y=0.5, visibility=0.9, presence=0.95) for _ in range(33)
    ]
    for i in [11, 12]:
        body[i].y = 0.25
    body[27].x = 0.6
    assert ankle_offset([body], 100, 200) == pytest.approx(0.2)
    assert ankle_offset([body, body], 100, 200) is None
    body[28].y = 1.2
    assert ankle_offset([body], 100, 200) is None


def test_legacy_and_sface_profiles(tmp_path, monkeypatch):
    from contextlib import nullcontext

    monkeypatch.setattr(identity, "detector", nullcontext)
    sentinel = object()
    monkeypatch.setattr(identity, "sface_encoder", lambda: sentinel)

    def extract(frame, reader, encoder):
        dim = 128 if encoder is sentinel else 576
        return np.zeros(dim), None, None, None

    monkeypatch.setattr(identity, "extract", extract)
    for n in [576, 128]:
        file = tmp_path / f"{n}.npz"
        kwargs = {"encoder": "sface-2021dec"} if n == 128 else {}
        np.savez(file, center=np.zeros(n), basis=np.zeros((0, n)), **kwargs)
        assert identity.check_identity(file, [1, 2])["score"] == 100.0
    np.savez(file, center=np.zeros(128), basis=np.zeros((0, 128)), encoder="unknown")
    with pytest.raises(ValueError):
        identity.check_identity(file, [1, 2])


def test_speech_gating_preserves_timeline(tmp_path, monkeypatch):
    path = tmp_path / "vad.onnx"
    path.touch()
    blocks = []
    config = SimpleNamespace(silero_vad=SimpleNamespace(window_size=4))

    class Vad:
        def __init__(self, *args, **kwargs):
            pass

        def accept_waveform(self, window):
            assert len(window) == 4

        def flush(self):
            blocks.extend(
                [
                    SimpleNamespace(start=2, samples=[1, 2]),
                    SimpleNamespace(start=8, samples=[1, 2, 3]),
                ]
            )

        def empty(self):
            return not blocks

        @property
        def front(self):
            return blocks[0]

        def pop(self):
            blocks.pop(0)

    monkeypatch.setitem(
        sys.modules,
        "sherpa_onnx",
        SimpleNamespace(VadModelConfig=lambda: config, VoiceActivityDetector=Vad),
    )
    np.testing.assert_array_equal(
        speech_only(np.arange(10), path), [0, 0, 2, 3, 0, 0, 0, 0, 8, 9]
    )


def test_offline_line_check():
    from realizer.film_dialogue_eval import compare_words

    assert compare_words("Keep my letters.", "KEEP MY LETTERS!")["status"] == "matched"
    assert compare_words("I'll write.", "I’ll write")["status"] == "matched"
    assert (
        compare_words("Keep my letters.", "Keep letters")["word_error_rate"] == 0.3333
    )
    assert compare_words("Keep my letters.", "")["status"] == "review"
    with pytest.raises(ValueError):
        compare_words("Send 3 letters.", "Send three letters")


def test_optional_cast_and_gait_filters():
    from realizer.film_passes import check_candidates

    record = {
        "selected": "A",
        "takes": [
            {
                "name": name,
                "path": name,
                "eligible": True,
                "status": "alternate",
                "score": 100 - i,
                "notes": [],
            }
            for i, name in enumerate(["A", "B", "C"])
        ],
    }
    check_candidates(
        record,
        "transcript",
        lambda p: {"status": "matched" if p != "A" else "review"},
        "matched",
        "transcript",
    )
    assert record["selected"] == "B"
    check_candidates(
        record,
        "gait",
        lambda p: {"status": "measured" if p != "B" else "inconclusive"},
        "measured",
        "gait",
    )
    assert record["selected"] == "C"
    assert not record["takes"][0]["eligible"]
    assert "gait" not in record["takes"][0]
