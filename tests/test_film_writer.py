import asyncio
import json
import sys

import pytest
from pydantic import ValidationError

from realizer import film, film_writer
from realizer.config import Settings
from realizer.film_project import Project
from realizer.film_writer import Production, Screenplay, write_project


def draft():
    return {
        "title": "Return",
        "logline": "A watchmaker discovers a letter.",
        "actors": {"Bo": {"appearance": "grey hair", "costume": "apron"}},
        "scenes": {"shop": {"title": "Open", "setting": "a workshop"}},
        "shots": [
            {
                "scene": "shop",
                "cast": ["Bo"],
                "action": "Bo opens a clock.",
                "lighting": "dawn",
                "lens_mm": 50,
                "movement": "push in",
                "outcome": "letter visible",
            },
            {
                "scene": "shop",
                "cast": [],
                "action": "Letter slips out.",
                "lighting": "dawn",
                "lens_mm": 50,
                "movement": "hold",
                "transition": "continue",
                "outcome": "letter falls",
            },
        ],
    }


@pytest.mark.parametrize(
    "field,value",
    [("sources", ["some.mp4"]), ("first_frame", "image.png"), ("takes", 8), ("retakes", 4)],
)
def test_model_cannot_inject_assets_or_change_budget(field, value):
    data = draft()
    data["shots"][0][field] = value
    with pytest.raises(ValidationError):
        Screenplay.model_validate(data)


def test_writer_repairs_invalid_reference_once(monkeypatch):
    seen = []

    async def reply(settings, messages, *, schema):
        seen.append(len(messages))
        data = draft()
        if len(seen) == 1:
            data["shots"][0]["cast"] = ["Ghost"]
        else:
            assert "unknown actor Ghost" in messages[-1]["content"]
        return json.dumps(data)

    monkeypatch.setattr(film_writer, "complete_chat", reply)
    _, project = asyncio.run(
        write_project("a clock", Production(shots=2, takes=2, retakes=1), Settings())
    )
    assert seen == [2, 4]
    plan = project.outline()["shots"]
    assert plan[1]["anchor_shot"] == 1
    assert "previous beat = letter visible" in plan[1]["prompt"]
    assert "End this shot with: letter visible" in plan[0]["prompt"]
    assert "letter falls" not in plan[0]["prompt"]
    assert sum(s["max_generations"] for s in plan) == 6


def test_invalid_count_never_films(monkeypatch, tmp_path):
    calls = []

    async def reply(settings, messages, *, schema):
        calls.append(1)
        return json.dumps(draft())

    monkeypatch.setattr(film_writer, "complete_chat", reply)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "realizer-film",
            "--idea",
            "clock",
            "--shots",
            "3",
            "--provider",
            "omni",
            "--out",
            str(tmp_path / "run"),
        ],
    )
    with pytest.raises(SystemExit) as error:
        film.main()
    assert error.value.code == 2 and calls == [1, 1]
    assert not (tmp_path / "run").exists()


def test_idea_cli_round_trip(monkeypatch, tmp_path):
    out = tmp_path / "script"

    async def reply(settings, messages, *, schema):
        assert schema["properties"]["shots"]["minItems"] == 2
        assert not settings.llm_api_key
        assert settings.llm_base_url == "http://127.0.0.1:18085/v1"
        assert json.loads(messages[1]["content"])["premise"] == "钟表铺"
        return "```json\n" + json.dumps(draft()) + "\n```"

    monkeypatch.setenv("REALIZER_LLM_API_KEY", "cloud-only")
    monkeypatch.setattr(film_writer, "complete_chat", reply)
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "realizer-film",
            "--idea",
            "钟表铺",
            "--writer",
            "cpu",
            "--shots",
            "2",
            "--duration",
            "7",
            "--retakes",
            "0",
            "--plan-only",
            "--out",
            str(out),
        ],
    )
    assert film.main() == 0
    project = Project.load(out / "project.json")
    assert project.shots[0].duration == 7 and project.shots[0].retakes == 0
    assert json.loads((out / "outline.json").read_text()) == project.outline()
    assert not (out / "film").exists()
    with pytest.raises(SystemExit):
        film.main()


def test_screenplay_compiles_director_grammar_fields():
    data = draft()
    data["shots"][0].update(
        {
            "subtext": "hides trembling hands behind the brass lid",
            "axis_side": "left",
            "gaze": "right",
            "target_duration": 3.5,
            "audio_lead_s": -0.5,
        }
    )
    screenplay = Screenplay.model_validate(data)
    project = screenplay.compile(Production(shots=2, duration=5, takes=1, retakes=0))
    shot0 = project.shots[0]
    assert shot0.subtext == "hides trembling hands behind the brass lid"
    assert shot0.axis_side == "left" and shot0.gaze == "right"
    assert shot0.target_duration == 3.5 and shot0.audio_lead_s == -0.5
    prompt0 = project.prompt(shot0)
    assert "Subtext" in prompt0 and "hides trembling hands" in prompt0
    assert "screen left" in prompt0 and "eyeline directed right" in prompt0
