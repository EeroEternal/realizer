from realizer.film_identity_loss import select


def report(delta):
    def take(name, d):
        return {
            "path": name,
            "detected": 20,
            "appearance_median": 0.6 + d,
            "appearance_p10": 0.5 + d,
            "paired_delta_median": d,
            "sharpness_median": 110,
            "weakest_run": {"mean": 0.48 + d},
        }

    return {
        "encoder": "sface-2021dec",
        "matched": 20,
        "sampled": 25,
        "takes": [take("base", 0), take("candidate", delta)],
    }


def test_identity_loss_requires_consistent_gain():
    assert select([report(0.01), report(0.02)])["selected"] == "candidate"
    assert select([report(0.04), report(-0.01)])["selected"] == "base"
    assert select([report(0)])["selected"] == "base"
    assert select([{**report(0.1), "matched": 6}])["selected"] == "base"


def test_identity_loss_rejects_lower_tail_and_detected_frame_loss():
    for key, value in [
        ("appearance_p10", 0.4),
        ("detected", 19),
        ("sharpness_median", 105),
    ]:
        result = report(0.02)
        result["takes"][1][key] = value
        assert select([result])["selected"] == "base"


def test_weakest_interval_can_reverse_gain():
    result = report(0.01)
    result["takes"][1]["weakest_run"]["mean"] = 0.32
    assert select([result])["selected"] == "base"


def test_named_trials_use_same_order_and_worst_reference(monkeypatch):
    from realizer import film_identity_trials as trials

    batches = [
        {"new": "first-new", "off": "first-base"},
        {"off": "second-base", "new": "second-new"},
    ]

    def compare(refs, paths, *, stride, sface):
        assert stride == 1 and sface
        assert paths[0].name.endswith("base")
        scores = [report(0.01), report(0.02)]
        if paths[0].name.startswith("second"):
            scores[-1] = report(-0.03)
        for score in scores:
            for take, path in zip(score["takes"], paths, strict=True):
                take["path"] = str(path)
        return scores

    monkeypatch.setattr(trials, "compare_many", compare)
    result = trials.evaluate(["portrait", "first frame"], batches, "off")
    assert result["selected"] == "off"
    assert result["ranking"][1]["worst_loss_delta"] == 0.03
    assert len(result["reports"]) == 4
    assert result["reports"][-1]["takes"][1]["video"].endswith("second-new")


def test_trials_reject_unpaired_or_duplicate_inputs():
    import pytest

    from realizer.film_identity_trials import evaluate

    a = {"off": "a", "new": "b"}
    for batches in (
        [a],
        [a, a],
        [a, {"off": "c", "other": "d"}],
        [a, {"off": "c", "new": "./c"}],
    ):
        with pytest.raises(ValueError):
            evaluate(["portrait"], batches, "off")
