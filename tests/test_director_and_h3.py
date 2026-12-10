import asyncio
import json

import pytest

from realizer.config import Settings
from realizer.director import LLMDirector, RuleDirector, compose_prompt
from realizer.h3 import H3Error, build_payload, clamp_plan
from realizer.world import ShotPlan, WorldState

FRAME = "data:image/jpeg;base64,AAAA"


def settings() -> Settings:
    return Settings(h3_model="MiniMax-H3", h3_resolution="768P", h3_ratio="16:9", h3_duration=6)


def test_t2v_payload_shape():
    plan = ShotPlan(prompt="A slow push-in on a rainy street.", mode="t2v")
    payload = build_payload(plan, settings())
    assert payload["model"] == "MiniMax-H3"
    assert payload["content"] == [{"type": "text", "text": "A slow push-in on a rainy street."}]
    assert payload["resolution"] == "768P"
    assert payload["duration"] == 6
    assert payload["ratio"] == "16:9"


def test_i2v_uses_first_frame_role_and_adaptive_ratio():
    plan = ShotPlan(prompt="Camera walks forward.", mode="i2v", first_frame=FRAME)
    payload = build_payload(plan, settings())
    assert payload["content"][1] == {
        "type": "image_url",
        "image_url": {"url": FRAME},
        "role": "first_frame",
    }
    assert payload["ratio"] == "adaptive"


def test_frames_and_references_are_mutually_exclusive():
    plan = ShotPlan(
        prompt="x",
        mode="i2v",
        first_frame=FRAME,
        reference_images=[FRAME],
    )
    with pytest.raises(H3Error, match="cannot be combined"):
        build_payload(plan, settings())


def test_reference_audio_requires_media_reference():
    plan = ShotPlan(
        prompt="x",
        mode="r2v",
        reference_audios=["data:audio/wav;base64,AAAA"],
    )
    with pytest.raises(H3Error, match="must travel with"):
        build_payload(plan, settings())


def test_reference_roles_and_limits():
    plan = ShotPlan(
        prompt="Keep the character from image 1.",
        mode="r2v",
        reference_images=[FRAME] * 10,
    )
    with pytest.raises(H3Error, match="at most 9"):
        build_payload(plan, settings())

    plan = ShotPlan(prompt="Keep the character.", mode="r2v", reference_images=[FRAME])
    payload = build_payload(plan, settings())
    assert payload["content"][1]["role"] == "reference_image"


def test_t2v_rejects_adaptive_ratio():
    plan = ShotPlan(prompt="x", mode="t2v", ratio="adaptive")
    with pytest.raises(H3Error, match="explicit ratio"):
        build_payload(plan, settings())


def test_empty_and_overlong_prompts_are_rejected():
    with pytest.raises(H3Error, match="must not be empty"):
        build_payload(ShotPlan(prompt="   ", mode="t2v"), settings())
    with pytest.raises(H3Error, match="limit is 7000"):
        build_payload(ShotPlan(prompt="x" * 7001, mode="t2v"), settings())


def test_clamp_plan_respects_model_limits():
    plan = ShotPlan(prompt="x", mode="t2v", duration=99, resolution="4K", ratio="nope")
    clamped = clamp_plan(plan, settings())
    assert clamped.duration == 15
    assert clamped.resolution == "768P"
    assert clamped.ratio == "16:9"


def test_rule_director_starts_t2v_then_continues_from_last_frame():
    async def scenario():
        state = WorldState(location="Tokyo night street, neon signs")
        director = RuleDirector()

        first = await director.decide(state, "往前走")
        assert first.plan.mode == "t2v"
        assert first.plan.first_frame is None
        assert "forward" in first.plan.prompt
        assert first.patch.camera_movement

        state.continuity.last_frame = "/tmp/frame.jpg"
        second = await director.decide(state, "左转")
        assert second.plan.mode == "i2v"
        assert second.plan.first_frame == "/tmp/frame.jpg"
        assert "pans left" in second.plan.prompt

    asyncio.run(scenario())


def test_rule_director_updates_weather_and_time():
    decision = asyncio.run(
        RuleDirector().decide(WorldState(location="a quiet alley"), "突然下雨了")
    )
    assert decision.patch.weather == "rain, wet reflective ground"
    assert "rain" in decision.plan.prompt

def test_compose_prompt_mentions_style_and_no_cuts():
    state = WorldState(location="a market", objects=["red umbrella"])
    prompt = compose_prompt(state, "the camera moves forward")
    assert "red umbrella" in prompt
    assert state.continuity.style in prompt
    assert "no cuts" in prompt


def test_llm_director_parses_json_and_enforces_continuity():
    state = WorldState(location="a market")
    state.continuity.last_frame = "/tmp/frame.jpg"
    director = LLMDirector(settings())
    content = json.dumps(
        {
            "patch": {"camera_movement": "camera pans left", "narrative": "turning left"},
            "plan": {"prompt": "The camera pans left.", "mode": "t2v", "duration": 8},
        }
    )
    decision = director._parse(content, state)
    # t2v without a location change would break continuity, so it is upgraded.
    assert decision.plan.mode == "i2v"
    assert decision.plan.first_frame == "/tmp/frame.jpg"
    assert decision.plan.duration == 8


def test_llm_director_rejects_empty_prompt():
    director = LLMDirector(settings())
    with pytest.raises(ValueError):
        director._parse(json.dumps({"plan": {"prompt": "  "}}), WorldState(location="x"))


def test_llm_director_falls_back_without_key():
    decision = asyncio.run(
        LLMDirector(settings()).decide(WorldState(location="x"), "往前走")
    )
    assert decision.source == "rule"
    assert decision.warning
