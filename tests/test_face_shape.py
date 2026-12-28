import asyncio

import numpy as np
import pytest

pytest.importorskip("cv2")
from realizer import film, film_face_shape
from realizer.config import Settings
from realizer.feedback.failure_analyzer import FailureDiagnosis
from realizer.feedback.repair_planner import build_repair_plan, summarize_before_after
from realizer.film_face_shape import assess, frontal_ratio
from realizer.film_project import Project
from realizer.film_review import FrameIssue, plan_repair
from realizer.studio import ShotQualityReport
from realizer.world import ShotPlan


def test_geometry():
    points = np.zeros((478, 2))
    points[[33, 263, 1, 234, 454, 10, 152]] = [
        [10, 40],
        [60, 40],
        [35, 55],
        [0, 50],
        [80, 50],
        [40, 0],
        [40, 100],
    ]
    assert frontal_ratio(points) == pytest.approx(0.8)
    points[1, 0] = 54
    assert frontal_ratio(points) is None
    assert frontal_ratio(None) is None


def test_shape_windows():
    assert assess(1, [1.3] * 7 + [None] + [1.3] * 8, 30, 0.12)["status"] == "unverified"
    assert assess(1, [1] * 15 + [None] * 16, 30, 0.12)["status"] == "unverified"
    assert assess(None, [1] * 15, 30, 0.12)["status"] == "unverified"
    assert assess(1, [1] * 15, 30, 0.12)["status"] == "pass"
    result = assess(1, [1] * 15 + [None] + [0.8, 1.2] * 8, 30, 0.12)
    assert result["status"] == "fail"
    window = result["worst_window"]
    assert window["end_frame"] - window["start_frame"] == 14
    assert window["start_frame"] >= 16
    assert window["mean_error"] == 0.2


def test_shape_requires_portrait():
    with pytest.raises(ValueError, match="solo shot"):
        Project(
            title="empty", shots=[{"prompt": "scene", "max_face_ratio_error": 0.12}]
        )


def test_shape_review_and_budget(tmp_path, monkeypatch):
    pic = tmp_path / "actor.png"
    pic.touch()
    project = Project(
        title="test",
        actors={"A": {"appearance": "actor", "portraits": [pic]}},
        shots=[
            {
                "prompt": "portrait",
                "cast": {"A": {}},
                "max_face_ratio_error": 0.12,
                "retakes": 1,
            }
        ],
    )
    clip = tmp_path / "shot.mp4"
    report = ShotQualityReport(
        "test", str(clip), None, 320, 180, 4, 4, 0, 124, 8, 35, True
    )
    monkeypatch.setattr(film, "inspect_clip", lambda *a, **k: report)

    def evaluate(ratios):
        monkeypatch.setattr(
            film_face_shape,
            "check_shape",
            lambda p, v, limit: assess(0.8, ratios, 24, limit),
        )
        take = {}
        asyncio.run(
            film._evaluate_take(
                project=project,
                shot=project.shots[0],
                plan=ShotPlan(prompt="portrait"),
                folder=tmp_path,
                settings=Settings(h3_provider="mock"),
                vision=False,
                take=take,
                clip=clip,
                name="take",
                shot_index=1,
                total_frames=124,
                prev_scene_frame=None,
                wardrobes={},
                solo={},
                auto_flow_qa=False,
                repair_source=None,
                active_repair=None,
                retakes_used_for_record=0,
            )
        )
        return take

    take = evaluate([0.8] * 112 + [1.0] * 12)
    assert not take["eligible"]
    assert take["diagnosis"]["primary_cause"] == "identity"
    issues = [FrameIssue.model_validate(i) for i in take["diagnosis"]["frame_issues"]]
    assert plan_repair(issues, max_retakes=1, retakes_used=0)["target_frames"] == [
        112,
        123,
    ]
    assert plan_repair(issues, max_retakes=1, retakes_used=1)["action"] == "none"
    repair = build_repair_plan(
        FailureDiagnosis.model_validate(take["diagnosis"]),
        ShotPlan(prompt="test"),
        provider="mock",
        max_retakes=1,
        retakes_used=0,
    )
    assert repair.target_frames == (112, 123)
    assert "cheek width" in repair.direction
    fixed = evaluate([0.8] * 124)
    assert fixed["eligible"]
    assert summarize_before_after(take, fixed)["face_ratio_error_delta"] == -0.25
    assert evaluate([None] * 124)["warnings"]

    from realizer import film_acting_qa

    project.shots[0].acting_qa = "closed_mouth"
    monkeypatch.setattr(
        film_acting_qa,
        "inspect_acting",
        lambda *args, **kwargs: film_acting_qa.closed_mouth(
            [0.02] * 118 + [0.2] * 6, 24
        ),
    )
    failed = evaluate([0.8] * 124)
    assert not failed["eligible"]
    assert failed["diagnosis"]["primary_cause"] == "acting"
    assert failed["diagnosis"]["frame_issues"][0]["start_frame"] == 118
    project.shots[0].acting_qa = "dialogue"
    monkeypatch.setattr(
        film_acting_qa,
        "inspect_acting",
        lambda *args, **kwargs: {
            "status": "review",
            "audio_lag_ms": 240,
            "frame_issues": [],
        },
    )
    warned = evaluate([0.8] * 124)
    assert warned["eligible"] and "240 ms" in warned["warnings"][0]
