from __future__ import annotations

import json

import pytest
from pydantic import ValidationError

from realizer.scene import parse_script_plan, parse_shot_review


def _plan_payload() -> dict:
    return {
        "title": "出租屋·夜",
        "characters": [
            {"id": "wang_miao", "name": "王邈", "gender": "female", "appearance": "三十岁女性"},
            {"id": "husband", "name": "丈夫", "gender": "male"},
        ],
        "scenes": [
            {
                "heading": "出租屋·夜",
                "location": "出租屋",
                "shots": [
                    {
                        "id": "shot_1",
                        "beat": "看裁员邮件",
                        "characters": ["wang_miao"],
                        "continuity": "hard_cut",
                    },
                    {
                        "id": "shot_2",
                        "beat": "给丈夫打电话",
                        "characters": ["wang_miao", "husband"],
                        "continuity": "from_shot",
                        "from_shot": "shot_1",
                    },
                ],
            }
        ],
    }


def test_parse_script_plan_accepts_characters_and_continuity():
    plan = parse_script_plan(json.dumps(_plan_payload(), ensure_ascii=False))
    assert plan.title == "出租屋·夜"
    assert plan.characters[0].gender == "female"
    assert plan.scenes[0].shots[1].continuity == "from_shot"
    assert plan.scenes[0].shots[1].from_shot == "shot_1"


def test_parse_script_plan_normalizes_top_level_shots_and_character_map():
    payload = {
        "title": "Test",
        "characters": {
            "wang_miao": {"name": "王邈", "gender": "female"},
        },
        "location": "出租屋",
        "shots": [
            {
                "id": "shot_1",
                "beat": "看邮件",
                "characters": ["wang_miao"],
                "continuity": "hard_cut",
            }
        ],
    }
    plan = parse_script_plan(json.dumps(payload, ensure_ascii=False))
    assert plan.scenes[0].location == "出租屋"
    assert plan.characters[0].id == "wang_miao"
    assert plan.characters[0].name == "王邈"


def test_parse_script_plan_rejects_unknown_character():
    payload = _plan_payload()
    payload["scenes"][0]["shots"][0]["characters"] = ["ghost"]
    with pytest.raises(ValidationError):
        parse_script_plan(json.dumps(payload, ensure_ascii=False))


def test_parse_script_plan_requires_earlier_from_shot():
    payload = _plan_payload()
    payload["scenes"][0]["shots"][0]["continuity"] = "from_shot"
    payload["scenes"][0]["shots"][0]["from_shot"] = "shot_2"
    with pytest.raises(ValidationError):
        parse_script_plan(json.dumps(payload, ensure_ascii=False))


def test_parse_script_plan_requires_from_shot_id():
    payload = _plan_payload()
    payload["scenes"][0]["shots"][1]["from_shot"] = None
    with pytest.raises(ValidationError):
        parse_script_plan(json.dumps(payload, ensure_ascii=False))


def test_parse_shot_review_coerces_string_booleans_and_issue_string():
    review = parse_shot_review(
        json.dumps(
            {
                "accepted": "false",
                "score": "55",
                "issues": "wrong framing",
                "needs_prompt_revision": "true",
                "prompt_feedback": "tighten the framing",
            }
        )
    )
    assert review.accepted is False
    assert review.needs_prompt_revision is True
    assert review.issues == ["wrong framing"]
    assert review.score == 55


def test_parse_shot_review_wrapped_object():
    review = parse_shot_review(
        json.dumps(
            {
                "review": {
                    "accepted": True,
                    "score": 80,
                    "issues": [],
                }
            }
        )
    )
    assert review.accepted is True


def test_parse_script_plan_maps_character_names_to_ids():
    payload = _plan_payload()
    payload["scenes"][0]["shots"][0]["characters"] = ["王邈"]
    plan = parse_script_plan(json.dumps(payload, ensure_ascii=False))
    assert plan.scenes[0].shots[0].characters == ["wang_miao"]


@pytest.mark.parametrize(
    "shot_id",
    [
        "../../outside",
        "/tmp/studio-escape",
        r"..\..\outside",
        "shot/1",
        r"shot\1",
        ".",
        "..",
        ".hidden",
        "shot.1",
        "_shot",
        "-shot",
        "shot 1",
    ],
)
def test_plan_shot_rejects_unsafe_filesystem_ids(shot_id):
    payload = _plan_payload()
    payload["scenes"][0]["shots"][0]["id"] = shot_id

    with pytest.raises(ValidationError, match="shot id|String should match"):
        parse_script_plan(json.dumps(payload))


def test_script_plan_rejects_case_folded_shot_aliases():
    payload = _plan_payload()
    payload["scenes"][0]["shots"][0]["id"] = "Shot_1"
    payload["scenes"][0]["shots"][1]["id"] = "shot_1"
    payload["scenes"][0]["shots"][1]["continuity"] = "hard_cut"
    payload["scenes"][0]["shots"][1]["from_shot"] = None

    with pytest.raises(ValidationError, match="duplicate shot id"):
        parse_script_plan(json.dumps(payload))
