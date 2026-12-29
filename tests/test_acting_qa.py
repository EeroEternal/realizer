import pytest

pytest.importorskip("cv2")
from realizer import film_acting_qa as qa
from realizer.feedback.failure_analyzer import FailureDiagnosis
from realizer.feedback.repair_planner import build_repair_plan
from realizer.film_project import Project
from realizer.world import ShotPlan


def test_no_bridging_and_coverage():
    assert qa.closed_mouth([0.3] * 5 + [None] + [0.3] * 5, 24)["status"] == "unverified"
    assert qa.closed_mouth([0.01] * 8 + [None] * 8, 24)["status"] == "unverified"
    assert qa.closed_mouth([0.02] * 8, 24)["status"] == "pass"
    result = qa.closed_mouth([0.02] * 8 + [0.25] * 6, 24)
    assert result["status"] == "fail"
    diag = FailureDiagnosis(
        shot_index=1,
        take_name="A",
        passed=False,
        primary_cause="acting",
        frame_issues=result["frame_issues"],
    )
    plan = build_repair_plan(
        diag, ShotPlan(prompt="test"), provider="mock", max_retakes=1, retakes_used=0
    )
    assert plan.target_frames == (8, 13)
    assert "closed" in plan.direction


@pytest.mark.parametrize(
    ("lag", "control", "expected"),
    [
        (40, "consistent", "near_zero"),
        (-240, "consistent", "review"),
        (120, "unstable", "unverified"),
        (160, "inconclusive", "unverified"),
    ],
)
def test_shift_controls(lag, control, expected):
    result = qa.dialogue_verdict(
        {"full": {"candidate_ms": lag, "shift_check": control, "status": "candidate"}}
    )
    assert result["status"] == expected
    assert result["audio_lag_ms"] == (lag if control == "consistent" else None)
    assert not result["frame_issues"]


def test_missing_audio(monkeypatch):
    monkeypatch.setattr(
        qa, "analyze", lambda *a, **kw: {"frames": 120, "fps": 24, "motion": {}}
    )
    assert (
        qa.inspect_acting(None, "dialogue", has_audio=False)["status"] == "unverified"
    )


def test_project():
    with pytest.raises(ValueError, match="solo shot"):
        Project(title="a", shots=[{"prompt": "p", "acting_qa": "dialogue"}])
    assert Project(title="a", shots=[{"prompt": "p"}]).shots[0].acting_qa is None


def test_only_keep_verified_alignment(monkeypatch, tmp_path):
    from realizer import film_acting_qa as qa
    from realizer import film_performance

    path = tmp_path / "input.mp4"
    path.write_bytes(b"original")
    original = qa.dialogue_verdict(
        {
            "full": {
                "status": "candidate",
                "shift_check": "consistent",
                "candidate_ms": 200,
            }
        }
    )
    monkeypatch.setattr(
        film_performance,
        "export_aligned",
        lambda v, a, out, report: out.write_bytes(b"corrected"),
    )
    check = {"status": "review", "audio_lag_ms": 160, "frames": 42}
    monkeypatch.setattr(qa, "inspect_acting", lambda *a, **kw: check)
    out = tmp_path / "out"
    assert qa.align_dialogue(path, original, out, None)["status"] == "rejected"
    assert not list(out.iterdir())
    check.update(status="near_zero", audio_lag_ms=0)
    original.update(frames=42)
    assert qa.align_dialogue(path, original, out, None)["status"] == "accepted"
    assert path.read_bytes() == b"original"
    with pytest.raises(FileExistsError):
        qa.align_dialogue(path, original, out, None)


def test_smile_requires_sustained_change():
    neutral = [{"smile": 0.05}] * 9
    smile = [{"smile": 0.35}] * 7
    assert qa.smile_onset(neutral + smile, 24)["status"] == "pass"
    assert qa.smile_onset(neutral + smile[:1] + neutral, 24)["status"] == "fail"
    assert qa.smile_onset(neutral + [{}] + smile, 24)["status"] == "unverified"
