import asyncio
import json
import subprocess
from pathlib import Path

import pytest
from pydantic import ValidationError

from realizer import film
from realizer.config import Settings
from realizer.film_project import Project
from realizer.media import MediaError, render_placeholder


def story():
    return json.loads((Path(__file__).parents[1] / "examples/story.json").read_text())


@pytest.mark.parametrize(
    ("change", "match"),
    [
        ({"scene": "missing"}, "unknown scene"),
        ({"resume_scene": True}, "no earlier shot"),
        ({"requires": {"facts": {"ferry": "arriving"}}}, "requires ferry"),
        (
            {"requires": {"relationships": {"Wei": {"Lin": "has not seen her brother for years"}}}},
            "requires relationship",
        ),
        ({"updates": {"relationships": {"Lin": {"unknown": "friends"}}}}, "invalid relationship"),
    ],
)
def test_invalid_script_fails_before_generation(change, match):
    script = story()
    script["shots"][0].update(change)
    with pytest.raises(ValidationError, match=match):
        Project.model_validate(script)


def test_scene_anchor_conflict():
    script = story()
    script["shots"][2]["continue_previous"] = True
    with pytest.raises(ValidationError, match="only one"):
        Project.model_validate(script)


def test_rejected_take_never_advances_story(tmp_path, monkeypatch):
    script = story()
    project = Project.model_validate(script)

    async def reject(*args):
        raise MediaError("no eligible take")

    project.shots[0].updates.facts["new"] = "never"
    monkeypatch.setattr(film, "choose", reject)
    out = tmp_path / "out"
    with pytest.raises(MediaError, match="no eligible"):
        asyncio.run(film.produce(project, out, Settings(h3_provider="mock")))
    data = json.loads((out / "report.json").read_text())
    assert data["story"] == script["story"]
    assert "story_after" not in data["shots"][0]


def test_intercut_story_and_chapters(tmp_path, monkeypatch):
    script = story()
    script["scenes"]["pier"]["title"] = "潮 #1; a=b"
    clip = tmp_path / "short.mp4"
    render_placeholder(clip, duration=1, size="320x180")

    # Use the ordinary mock generation path with short local clips.
    async def create(self, plan, *, seed):
        return str(seed)

    async def wait(self, task):
        from realizer.h3 import TaskInfo

        return TaskInfo(task, "succeeded", url=task)

    async def download(self, url, dest):
        return clip

    monkeypatch.setattr(film.MockH3, "create", create)
    monkeypatch.setattr(film.MockH3, "wait", wait)
    monkeypatch.setattr(film.MockH3, "download", download)
    script["shots"].append({"scene": "arrival", "cast": {"Lin": {}}, "prompt": "wave", "takes": 1})
    project = Project.model_validate(script)
    out = tmp_path / "movie"
    master = asyncio.run(film.produce(project, out, Settings(h3_provider="mock")))
    report = json.loads((out / "report.json").read_text())
    first, memory, back, arrival, wave = report["shots"]
    assert back["plan"]["first_frame"] == first["last_frame"]
    assert first["last_frame"] != memory["last_frame"]
    assert "always took" not in memory["plan"]["prompt"]
    assert "always took" in back["plan"]["prompt"]
    assert "pier" in back["plan"]["prompt"]
    assert "has recognized" not in arrival["plan"]["prompt"]
    assert "has recognized" in wave["plan"]["prompt"]
    assert report["story"] == wave["story_after"]
    assert project.story.model_dump() == script["story"]
    chapters = report["timeline"]["chapters"]
    assert [c["scene"] for c in chapters] == ["pier", "kitchen", "pier", "arrival"]
    assert chapters[-1]["end_frame"] == 120
    embedded = json.loads(
        subprocess.check_output(["ffprobe", "-v", "error", "-show_chapters", "-of", "json", str(master)])
    )["chapters"]
    assert [c["tags"]["title"] for c in embedded] == [c["title"] for c in chapters]
    assert [float(c["end_time"]) for c in embedded] == [1, 2, 3, 5]


def test_outline_keeps_future_events_out_of_prompts(tmp_path, monkeypatch):
    import sys

    manifest = tmp_path / "project.json"
    manifest.write_text(json.dumps(story()))
    out = tmp_path / "plan"
    monkeypatch.setattr(sys, "argv", ["realizer-film", str(manifest), "--out", str(out), "--plan-only"])
    assert film.main() == 0
    plan = json.loads((out / "outline.json").read_text())
    assert [s["anchor_shot"] for s in plan["shots"]] == [None, None, 1, None]
    assert "always took" not in plan["shots"][1]["prompt"]
    assert "always took" in plan["shots"][2]["prompt"]
    assert "has recognized" in plan["planned_final_story"]["relationships"]["Lin"]["Wei"]
    assert list(out.iterdir()) == [out / "outline.json"]
