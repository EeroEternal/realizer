import pytest

np = pytest.importorskip("numpy")

from realizer import film_visemes as vis
from realizer.media import MediaError


def test_sentence_offsets_and_silence(monkeypatch):
    pcm = np.zeros((300, 160), dtype="<i2")
    pcm[40:100] = 9000
    pcm[200:250] = 9000

    def align(audio, words):
        assert len(audio) > 0
        return [{"start": 0.35, "end": 0.4, "word": words, "phone": "P"}]

    monkeypatch.setattr(vis, "align_pcm", align)
    result = vis.align_sentences(pcm.tobytes(), "Keep my letters. I will write.")
    assert [a["start"] for a in result] == [0.4, 2.0]
    assert result[-1]["word"] == "I will write"
    with pytest.raises(MediaError, match="pauses"):
        vis.align_sentences(pcm.tobytes(), "A. B. C.")
    with pytest.raises(MediaError, match="audible"):
        vis.align_sentences(bytes(3200), "No")


def test_natural_closures():
    def face(gap, x=100):
        return np.array([x, 100]), np.eye(2) * 80, gap

    poses = [face(0.15), face(0.01), face(0.02), face(0.16), face(0.12)]
    phones = [
        {"phone": "IY", "start": 0.04, "end": 0.08},
        {"phone": "M", "start": 0.12, "end": 0.16},
    ]
    assert vis.closure_sources(phones, 24, poses) == {1: 0, 3: 2}
    poses[2] = None
    poses[0] = face(0.25, 150)
    assert not vis.closure_sources(phones, 24, poses)
    poses[2] = face(0.01)
    poses[3] = face(0.01)
    assert not vis.closure_sources(phones, 24, poses)


def test_patch_preserves_surroundings():
    pytest.importorskip("cv2")
    frame = np.zeros((200, 200, 3), np.uint8)
    source = np.full_like(frame, 180)
    geometry = np.array([100.0, 100.0]), np.eye(2) * 80, 0
    assert vis.transfer_lips(frame, source, geometry, geometry)
    assert np.all(frame[100, 100] == 180)
    assert not frame[:60].any()
    assert not frame[:, :40].any()
    assert not vis.transfer_lips(frame, source, (np.zeros(2), geometry[1], 0), geometry)


def test_phrase_onset_requires_two_signals_and_continuous_tracking():
    phones = [{"phone": "T", "end": 1.0}, {"phone": "AY", "start": 2.0, "end": 2.06}]
    scores = [0.02] * 80
    scores[46] = 0.42
    geometry = [(np.zeros(2), np.eye(2) * 100, x) for x in scores]
    samples = [{"jaw": x} for x in scores]
    plan = vis.onset_plan(phones, 24, geometry, samples)
    assert plan[48] == 46
    assert 37 not in plan and 55 not in plan
    assert np.all(np.diff([plan.get(i, i) for i in range(80)]) > 0)
    assert not vis.onset_plan(phones, 24, geometry, [{"jaw": 0.05}] * 80)
    assert not vis.onset_plan(phones, 24, geometry, [*samples[:46], {}, *samples[47:]])
    geometry[50] = None
    assert not vis.onset_plan(phones, 24, geometry, samples)


def test_no_warp_of_static_background():
    pytest.importorskip("cv2")
    frame = np.random.default_rng(5).integers(0, 255, (80, 80, 3), dtype=np.uint8)
    assert np.array_equal(vis.interpolate(frame, frame, 0.5), frame)


def test_oblique_2d_tracking_does_not_enable_patch_transfer():
    points = [[0.2, 0.5, 0], [0.8, 0.5, 0.4], [0.5, 0.4, 0], [0.5, 0.6, 0]]
    assert vis.lip_geometry(points, 100, 100) is None
    tracked = vis.lip_geometry(points, 100, 100, for_patch=False)
    assert tracked[2] == pytest.approx(1 / 3)


def test_phrase_report_keeps_missing_landmarks_inconclusive():
    from realizer.film_performance import phrase_timing

    phones = [{"start": 0, "end": 1}, {"start": 2, "end": 3}]
    result = phrase_timing([{}] * 72, np.zeros(48000), 24, phones, 640, 480)
    assert [(r["start_frame"], r["end_exclusive"]) for r in result] == [
        (0, 36),
        (36, 72),
    ]
    assert all(r["lip_gap"]["status"] == "inconclusive" for r in result)
