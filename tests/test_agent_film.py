from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from realizer.agent_film import AgentFilmError, AgentFilmRunner
from realizer.config import Settings
from realizer.h3 import MockH3
from realizer.scene import PlanCharacter, PlanScene, PlanShot, ScriptPlan, ShotReview
from realizer.world import (
    DirectorDecision,
    ShotPlan,
    StatePatch,
    WorldState,
)


class FakeDirector:
    name = "fake"

    def __init__(self, plan: ScriptPlan, reviews: list[ShotReview]):
        self.plan = plan
        self.reviews = list(reviews)
        self.scene_calls = []
        self.plan_calls = []
        self.review_calls = []

    async def plan_scene(self, script, *, constraints=None):
        self.scene_calls.append((script, constraints))
        return self.plan

    async def plan_shot(self, state, intent, *, context=None):
        self.plan_calls.append((state.model_copy(deep=True), intent, context))
        feedback = None
        if context:
            feedback = (context.get("shot_context") or {}).get("prompt_feedback")
        last = state.continuity.last_frame
        prompt = f"prompt for {intent}"
        if feedback:
            prompt += f" [{feedback}]"
        plan = ShotPlan(
            prompt=prompt,
            mode="i2v" if last else "t2v",
            hard_cut=False if last else True,
            duration=5,
            rationale="fake plan",
            first_frame=last,
        )
        return DirectorDecision(
            patch=StatePatch(narrative=f"after {intent}"),
            plan=plan,
            source="agent:fake",
            storyboard_prompt=f"storyboard: {intent}",
        )

    async def review_shot(self, **kwargs):
        self.review_calls.append(kwargs)
        if not self.reviews:
            raise AssertionError("no scripted review")
        return self.reviews.pop(0)


def _plan() -> ScriptPlan:
    return ScriptPlan(
        title="Test",
        characters=[
            PlanCharacter(
                id="wang_miao",
                name="王邈",
                gender="female",
                appearance="三十岁女性",
            )
        ],
        scenes=[
            PlanScene(
                heading="出租屋·夜",
                location="出租屋",
                time_of_day="夜",
                shots=[
                    PlanShot(
                        id="shot_1",
                        beat="看邮件",
                        characters=["wang_miao"],
                        duration=5,
                        continuity="hard_cut",
                        prompt_brief="王邈看裁员邮件",
                    ),
                    PlanShot(
                        id="shot_2",
                        beat="打电话",
                        characters=["wang_miao"],
                        duration=5,
                        continuity="continue_previous",
                        prompt_brief="王邈拨通电话",
                    ),
                    PlanShot(
                        id="shot_3",
                        beat="看招聘信息",
                        characters=["wang_miao"],
                        duration=5,
                        continuity="from_shot",
                        from_shot="shot_1",
                        prompt_brief="王邈回到电脑前看招聘信息",
                    ),
                ],
            )
        ],
    )


def _settings(tmp_path: Path) -> Settings:
    return Settings(h3_provider="mock", data_dir=str(tmp_path / "cache"))


def test_agent_film_runs_plan_generate_review_and_mix(tmp_path: Path):
    settings = _settings(tmp_path)
    director = FakeDirector(
        _plan(),
        [ShotReview(accepted=True, score=80) for _ in range(3)],
    )
    h3 = MockH3(settings, delay=0)
    out = tmp_path / "run"
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        max_retries=2,
        score_threshold=60,
        base_seed=7,
    )
    report = asyncio.run(runner.run("第一场：出租屋·夜。她看着邮件。"))
    assert report["status"] == "complete"
    assert (out / "master.mp4").is_file()
    assert (out / "scene_plan.json").is_file()
    assert len(report["shots"]) == 3
    assert all(shot["status"] == "accepted" for shot in report["shots"])
    assert report["shots"][0]["storyboard_prompt"] == "storyboard: 王邈看裁员邮件"
    assert report["shots"][1]["plan"]["mode"] == "i2v"
    assert report["shots"][2]["plan"]["mode"] == "i2v"
    assert report["shots"][0]["selected_attempt"] == 1
    assert len(director.plan_calls) == 3
    assert len(director.review_calls) == 3

    first_frame = report["shots"][0]["last_frame"]
    assert first_frame is not None
    # continue_previous and from_shot both resolve to shot 1's last frame.
    assert director.plan_calls[1][0].continuity.last_frame == first_frame
    assert director.plan_calls[2][0].continuity.last_frame == first_frame
    assert Path(first_frame).is_file()
    assert (out / "shot-001" / "attempt-01.mp4").is_file()
    assert (out / "shot-001" / "selected-last.jpg").is_file()

    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "complete"
    assert saved["shots"][2]["selected"]["plan"]["prompt"].startswith(
        "prompt for 王邈回到电脑前"
    )
    asyncio.run(h3.aclose())


def test_agent_film_retries_with_prompt_feedback(tmp_path: Path):
    settings = _settings(tmp_path)
    director = FakeDirector(
        _plan(),
        [
            ShotReview(
                accepted=False,
                score=40,
                issues=["camera is wrong"],
                needs_prompt_revision=True,
                prompt_feedback="push the camera in more slowly",
            ),
            ShotReview(accepted=True, score=85),
        ],
    )
    # Only one shot is needed for this retry test.
    director.plan = ScriptPlan(
        title="Test",
        characters=director.plan.characters,
        scenes=[
            PlanScene(
                heading="出租屋·夜",
                location="出租屋",
                shots=[director.plan.scenes[0].shots[0]],
            )
        ],
    )
    h3 = MockH3(settings, delay=0)
    out = tmp_path / "run"
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        max_retries=2,
        score_threshold=60,
        base_seed=7,
    )
    report = asyncio.run(runner.run("她看着邮件。"))
    assert report["status"] == "complete"
    attempts = report["shots"][0]["attempts"]
    assert len(attempts) == 2
    assert attempts[0]["accepted"] is False
    assert attempts[1]["accepted"] is True
    assert len(director.plan_calls) == 2
    assert "push the camera in more slowly" in director.plan_calls[1][2]["shot_context"][
        "prompt_feedback"
    ]
    assert "push the camera in more slowly" in attempts[1]["prompt_feedback"]
    assert report["shots"][0]["selected_attempt"] == 2
    asyncio.run(h3.aclose())


def test_agent_film_stops_after_max_retries(tmp_path: Path):
    settings = _settings(tmp_path)
    director = FakeDirector(
        _plan(),
        [
            ShotReview(accepted=False, score=40, issues=["still wrong"]),
            ShotReview(accepted=False, score=40, issues=["still wrong"]),
        ],
    )
    director.plan = ScriptPlan(
        title="Test",
        characters=director.plan.characters,
        scenes=[
            PlanScene(
                heading="出租屋·夜",
                location="出租屋",
                shots=[director.plan.scenes[0].shots[0]],
            )
        ],
    )
    h3 = MockH3(settings, delay=0)
    out = tmp_path / "run"
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        max_retries=1,
        score_threshold=60,
        base_seed=7,
    )
    with pytest.raises(AgentFilmError, match="no accepted take"):
        asyncio.run(runner.run("她看着邮件。"))
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["shots"][0]["status"] == "failed"
    assert len(report["shots"][0]["attempts"]) == 2
    assert not (out / "master.mp4").exists()
    asyncio.run(h3.aclose())
