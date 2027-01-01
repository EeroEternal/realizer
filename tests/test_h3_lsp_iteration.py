import json
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

torch = pytest.importorskip("torch")
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "engine"))

import h3_lsp_iteration as iteration
from h3_lsp_iteration import Review, iterate_shot


@pytest.fixture
def shot(monkeypatch):
    original = (torch.tensor([0]), torch.tensor([10]))

    def replay(source, **kwargs):
        return (
            original,
            (torch.tensor([int(source)]), original[1].clone()),
            None,
            {
                "predictions": 4,
                "program": source,
            },
        )

    monkeypatch.setattr(iteration, "execute_program", replay)
    return {
        "original": original,
        "proposals": map(str, range(1, 10)),
        "baseline_score": 0.2,
        "baseline_quality": 0.7,
        "target": 0.9,
        "prediction_budget": 40,
        "review": lambda sample: Review(0.3, 0.8, (True,)),
        "scheduler": SimpleNamespace(timesteps=range(3)),
        "index": 1,
    }


@pytest.mark.parametrize(
    "options,count,reason",
    [
        ({}, 5, "round_budget"),
        ({"max_rounds": 2}, 2, "round_budget"),
        ({"prediction_budget": 11}, 2, "prediction_budget"),
        ({"prediction_budget": 3}, 0, "prediction_budget"),
        ({"prediction_budget": 0}, 0, "prediction_budget"),
        ({"target": 0.2}, 0, "target"),
        ({"target": 0.3}, 1, "target"),
    ],
)
def test_budget_and_ties(shot, options, count, reason):
    result = iterate_shot(**(shot | options))
    audit = json.loads(json.dumps(result.audit, allow_nan=False))
    assert audit["stop_reason"] == reason
    assert len(audit["rounds"]) == count
    assert audit["predictions"] == 4 * count
    assert next(shot["proposals"]) == str(count + 1)
    assert audit["best_round"] == result.best[0].item() == min(count, 1)
    assert result.original[0].item() == 0
    assert not audit["manual_review"] and result.disputed is None


@pytest.mark.parametrize(
    "last,reason",
    [
        (Review(1, 0.75, (True,)), "regression"),
        (Review(0.4, 1, (True,)), "regression"),
        (Review(1, 1, (False, False)), "rejected"),
        (Review(1, 1, (False, True)), "conflict"),
        (Review(1, 0, (True, False)), "conflict"),
    ],
)
def test_rollback_to_best(shot, last, reason):
    reviews = iter([Review(0.5, 0.8, (True, True)), last])

    def review(sample):
        sample[0].zero_()
        sample[1].zero_()
        return next(reviews)

    result = iterate_shot(**(shot | {"review": review}))
    assert result.audit["stop_reason"] == reason
    assert result.audit["best_round"] == 1
    assert [r["accepted"] for r in result.audit["rounds"]] == [True, False]
    assert result.best[0].item() == 1
    assert result.original[0].item() == 0
    assert result.best[1].item() == result.original[1].item() == 10
    assert result.audit["manual_review"] == (reason == "conflict")
    if reason == "conflict":
        assert result.disputed[0].item() == 2
    else:
        assert result.disputed is None


def test_first_regression_preserves_original(shot):
    result = iterate_shot(**(shot | {"baseline_quality": 1}))
    assert result.audit["stop_reason"] == "regression"
    assert result.best == result.original
    result.best[0].fill_(9)
    assert result.original[0].item() == 0
    assert result.audit["best_round"] == 0


def test_no_proposals(shot):
    result = iterate_shot(**(shot | {"proposals": []}))
    assert result.audit["stop_reason"] == "no_proposals"
    assert result.audit["predictions"] == 0


def test_reference_audio_must_match(shot):
    result = iterate_shot(**(shot | {"original": (torch.tensor([0]), None)}))
    assert result.audit["stop_reason"] == "reference_mismatch"
    assert result.audit["predictions"] == 4
    assert result.audit["best_round"] == 0


@pytest.mark.parametrize(
    "change",
    [
        {"max_rounds": 0},
        {"max_rounds": 6},
        {"max_rounds": True},
        {"prediction_budget": -1},
        {"prediction_budget": 3.5},
        {"target": float("nan")},
        {"baseline_quality": True},
        {"baseline_score": -1},
        {"review": lambda _: None},
    ],
)
def test_invalid_settings(shot, change):
    with pytest.raises(ValueError):
        iterate_shot(**(shot | change))


@pytest.mark.parametrize(
    "args",
    [(1, 1, ()), (1, 1, (1,)), (float("inf"), 1, (True,)), (1, float("nan"), (True,))],
)
def test_invalid_review(args):
    with pytest.raises(ValueError):
        Review(*args)
