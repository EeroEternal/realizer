import pytest

pytest.importorskip("cv2")

from realizer.film_motion_qa import assess, framing, ranges
from realizer.film_project import Project


def example():
    gait = {
        "frames": 60,
        "fps": 24,
        "visible_frames": 60,
        "crossings": [4, 16, 28, 40, 52],
        "status": "measured",
    }
    rows = [{"step": [-0.01, 0], "margin": 0.06, "change": 8.0} for _ in range(60)]
    rows[0].update(step=None, change=None)
    return gait, rows


def test_direction_and_jump():
    gait, rows = example()
    assert assess(gait, rows, "right")["status"] == "clear"
    assert assess(gait, rows, "left")["issues"][0]["kind"] == "direction"
    rows[20]["step"] = [-0.09, 0.0]
    rows[30].update(step=None, change=50.0)
    assert assess(gait, rows)["issues"] == [
        {"kind": "jump", "start_frame": 19, "end_frame": 20},
        {"kind": "lost_track", "start_frame": 29, "end_frame": 30},
    ]


def test_freeze_stride_and_margin():
    gait, rows = example()
    gait["crossings"] = [4, 16, 40, 52]
    for row in rows[25:31]:
        row.update(change=0.01, margin=0.005)
    result = assess(gait, rows)
    assert [
        (i["kind"], i["start_frame"], i["end_frame"]) for i in result["issues"]
    ] == [("stride", 16, 40), ("freeze", 24, 30), ("foot_edge", 25, 30)]
    assert list(ranges([True] * 3 + [False] + [True] * 4, 4)) == [(4, 7)]


def test_low_coverage_and_multiple_people():
    assert framing([[], []]) == (None, None)
    gait, rows = example()
    gait.update(status="inconclusive", visible_frames=5)
    for row in rows:
        row.update(step=None, margin=None)
    result = assess(gait, rows, "left")
    assert result["status"] == "unverified"
    assert result["missing"] == ["gait", "camera", "framing"]
    assert not result["issues"]


def test_walk_is_opt_in():
    assert not Project(title="test", shots=[{"prompt": "a"}]).shots[0].profile_walk_qa
    with pytest.raises(ValueError, match="solo"):
        Project(title="test", shots=[{"prompt": "a", "profile_walk_qa": True}])
