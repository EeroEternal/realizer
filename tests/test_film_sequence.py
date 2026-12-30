import copy

import numpy as np
import pytest

from realizer import film_sequence as fs


def take(name, score=90, vector=None, **kwargs):
    return fs.Option(
        name,
        score,
        fs.Notes(**kwargs),
        "cast" if vector else None,
        np.array(vector) if vector else None,
    )


def test_search_across_cutaway_can_change_first_pick():
    layers = [
        [take("sharp", 95, [1, 0]), take("same", 93, [0, 1])],
        [take("train")],
        [take("return", 90, [0, 1])],
    ]
    assert fs.select(layers, fs.Policy())["selection"] == ["same", "train", "return"]
    narrow = fs.select(layers, fs.Policy(width=1))
    assert narrow["selection"][0] == "sharp" and narrow["pruned"]


def test_cup_state_and_unique_wave():
    layers = [
        [
            take("drink", updates={"cup": "up"}),
            take("set", 85, updates={"cup": "down"}),
        ],
        [take("early", once=["wave"]), take("glance", 80)],
        [take("wave", once=["wave"], requires={"cup": "down", "elder": "home"})],
    ]
    assert fs.select(layers, fs.Policy(initial={"elder": "home"}))["selection"] == [
        "set",
        "glance",
        "wave",
    ]
    assert fs.select(layers, fs.Policy())["blocked_at"] == 3


def test_locked_anchor_and_ineligible_alternates(tmp_path):
    path = tmp_path / "clip"
    path.touch()

    def shot():
        return {
            "selected": "original",
            "takes": [
                {
                    "name": name,
                    "score": score,
                    "status": status,
                    "eligible": ok,
                    "inspection": {"passed": True, "clip_path": str(path)},
                }
                for name, score, status, ok in [
                    ("alt", 94, "alternate", True),
                    ("original", 82, "selected", True),
                    ("bad", 99, "rejected", False),
                ]
            ],
        }

    report = {
        "shots": [
            shot(),
            dict(shot(), anchor_shot=1),
            dict(shot(), reused=True),
            shot(),
        ]
    }
    original = copy.deepcopy(report)
    result = fs.review(report, fs.Policy(shots={4: fs.Rules(locked=True)}))
    assert result["selection"] == ["original", "alt", "original", "original"]
    assert report == original
    path.unlink()
    assert fs.review(report, fs.Policy())["blocked_at"] == 1


@pytest.mark.parametrize("phone", ["p", "b", "m", "P", "B", "M"])
def test_bilabial_window_and_occlusion(phone):
    events = [fs.Closure(phone=phone, frame=2)]
    assert (
        fs.check_closures([0.01, 0.09, 0.07, 0.02], events, 24, 0.05)[0][
            "closest_frame"
        ]
        == 3
    )
    assert (
        fs.check_closures([0.01, 0.09, 0.07, 0.08], events, 24, 0.05)[0]["status"]
        == "open"
    )
    assert (
        fs.check_closures([0.01, None, None, None], events, 24, 0.05)[0]["status"]
        == "unknown"
    )
    with pytest.raises(ValueError, match="outside"):
        fs.check_closures([0.04], events, 24, 0.05)


def test_gap_standardized_for_scale_and_roll():
    face = np.zeros((478, 2))
    face[291] = [60, 80]
    face[14] = [-4, 3]
    assert fs.lip_gap(face) == pytest.approx(0.05)
    assert fs.lip_gap(face * 3) == pytest.approx(0.05)
    assert fs.lip_gap(face * 0.2) is None


def test_closed_but_motionless_is_not_speech():
    event = fs.Closure(phone="p", frame=2)
    frozen = fs.check_closures([0.007] * 8, [event], 24, 0.05)
    assert frozen[0]["status"] == "unverified_release"
    released = fs.check_closures(
        [0.09, 0.08, 0.006, 0.006, 0.04, 0.09], [event], 24, 0.05
    )
    assert released[0]["status"] == "closed"


def test_unreviewed_take_does_not_bypass_explicit_rejection(tmp_path):
    path = tmp_path / "clip"
    path.touch()
    report = {
        "shots": [
            {
                "selected": "bad",
                "takes": [
                    {
                        "name": name,
                        "eligible": True,
                        "status": "selected" if name == "bad" else "alternate",
                        "score": 95,
                        "inspection": {"passed": True, "clip_path": str(path)},
                    }
                    for name in ("bad", "new")
                ],
            }
        ]
    }
    policy = fs.Policy(
        shots={1: fs.Rules(takes={"bad": fs.Notes(reject="skin artifacts")})}
    )
    result = fs.review(report, policy)
    assert result["blocked_at"] == 1
    assert result["shots"][0]["takes"]["bad"]["excluded"] == "skin artifacts"


def test_view_centers_preserve_turns_and_ignore_duplicate_portraits():
    vectors = np.array([[1.0, 0], [0, 1.0], [-1.0, 0], [1.0, 0]])
    labels = ["front", "front", "screen_left", "front"]
    centers = fs.view_centers(vectors, labels)
    np.testing.assert_allclose(centers, [[2**-0.5, 2**-0.5], [-1, 0]])
    np.testing.assert_allclose(centers, fs.view_centers(vectors[::-1], labels[::-1]))
    assert (vectors[2] @ centers.T).max() == pytest.approx(1)
    assert fs.Policy().portrait_mode == "best"


def test_view_centers_reject_unusable_gallery():
    with pytest.raises(ValueError, match="inconsistent"):
        fs.view_centers([[1, 0], [-1, 0]], ["front", "front"])
    with pytest.raises(ValueError, match="empty"):
        fs.view_centers([], [])


@pytest.mark.parametrize("mode, count", [("best", 3), ("view_centers", 2)])
def test_review_uses_requested_gallery(tmp_path, monkeypatch, mode, count):
    from contextlib import nullcontext

    from realizer import film_identity as identity

    path = tmp_path / "clip.mp4"
    path.touch()
    take = {
        "name": "original",
        "score": 90,
        "eligible": True,
        "status": "selected",
        "inspection": {"passed": True, "clip_path": str(path)},
    }
    report = {
        "project": {"actors": {"lead": {"portraits": ["a", "b", "c"]}}},
        "shots": [{"selected": "original", "takes": [take]}],
    }
    monkeypatch.setattr(identity, "detector", nullcontext)
    monkeypatch.setattr(identity, "sface_encoder", object)
    monkeypatch.setattr(identity, "images", iter)
    portraits = iter([([1, 0], "front"), ([0, 1], "front"), ([-1, 0], "screen_left")])
    monkeypatch.setattr(identity, "extract", lambda *_: next(portraits))

    def analyze(path, notes, reader, encoder, refs, policy):
        assert refs.shape == (count, 2)
        return refs[0], {"median": 1.0, "closures": []}

    monkeypatch.setattr(fs, "analyze", analyze)
    policy = fs.Policy(portrait_mode=mode, shots={1: fs.Rules(actor="lead")})
    result = fs.review(report, policy)
    audit = result["shots"][0]["takes"]["original"]
    assert audit["portrait_mode"] == mode
    assert audit["portrait_views"] == {"front": 2, "screen_left": 1}
