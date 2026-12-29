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


def test_t2v_never_sends_adaptive_ratio():
    plan = ShotPlan(prompt="x", mode="t2v", ratio="adaptive")
    # t2v requires a concrete ratio, so an adaptive request falls back to the
    # configured one instead of failing at the API.
    payload = build_payload(plan, settings())
    assert payload["ratio"] == "16:9"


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


def test_highspeed_rejects_2k_and_max_starts_at_five_seconds():
    highspeed = Settings(h3_model="MiniMax-H3-Highspeed", h3_resolution="2K")
    clamped = clamp_plan(ShotPlan(prompt="x", mode="t2v", duration=4), highspeed)
    assert clamped.resolution == "768P"

    max_settings = Settings(h3_model="MiniMax-H3-Max", h3_resolution="768P")
    clamped = clamp_plan(ShotPlan(prompt="x", mode="t2v", duration=4), max_settings)
    assert clamped.duration == 5


def test_session_duration_cap_is_applied():
    capped = Settings(h3_model="MiniMax-H3-Highspeed", h3_max_duration=6)
    clamped = clamp_plan(ShotPlan(prompt="x", mode="t2v", duration=15), capped)
    assert clamped.duration == 6
    # A cap below the model minimum must not produce an illegal duration.
    too_low = Settings(h3_model="MiniMax-H3-Max", h3_max_duration=2)
    assert clamp_plan(ShotPlan(prompt="x", mode="t2v", duration=5), too_low).duration == 5


def test_lite_uses_a_concrete_ratio_for_i2v():
    lite = Settings(h3_model="MiniMax-H3-Lite", h3_resolution="768P", h3_ratio="16:9")
    clamped = clamp_plan(ShotPlan(prompt="x", mode="i2v", first_frame=FRAME), lite)
    assert clamped.ratio == "16:9"


def test_optional_fields_are_only_sent_when_used():
    plan = ShotPlan(prompt="x", mode="t2v")
    assert "audio" not in build_payload(plan, settings())
    assert "extra" not in build_payload(plan, settings())

    quiet = Settings(h3_model="MiniMax-H3", h3_audio=False, h3_prompt_expansion="balanced")
    payload = build_payload(plan, quiet)
    assert payload["audio"] is False
    # prompt_expansion_mode is Max-only, so it must not leak onto MiniMax-H3.
    assert "extra" not in payload

    max_settings = Settings(h3_model="MiniMax-H3-Max", h3_prompt_expansion="quality")
    assert build_payload(plan, max_settings)["extra"] == {"prompt_expansion_mode": "quality"}


def test_query_accepts_task_and_flat_shapes():
    import httpx

    from realizer.h3 import H3Client

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith("/video_generation"):
            return httpx.Response(200, json={"task_id": "t-1"})
        if "flat" in request.url.path:
            return httpx.Response(
                200,
                json={
                    "id": "t-2",
                    "status": "succeeded",
                    "content": {"url": "https://x/y.mp4"},
                    "resolution": "768P",
                    "duration": 4,
                    "usage": {"output_seconds": 4, "input_image_count": 1},
                },
            )
        return httpx.Response(
            200,
            json={"task": {"id": "t-1", "status": "running", "content": {}}},
        )

    async def scenario():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        h3 = H3Client(Settings(h3_api_key="k"), client=client)
        assert await h3.create(ShotPlan(prompt="x", mode="t2v")) == "t-1"
        nested = await h3.query("t-1")
        assert (nested.status, nested.url) == ("running", None)
        assert nested.usage is None
        flat = await h3.query("flat")
        assert (flat.status, flat.url) == ("succeeded", "https://x/y.mp4")
        assert flat.usage == {"output_seconds": 4, "input_image_count": 1}
        assert (flat.resolution, flat.duration) == ("768P", 4)

    asyncio.run(scenario())


def test_cost_from_usage_uses_measured_seconds():
    from realizer.pricing import cost_from_usage

    settings = Settings(
        h3_provider="minimax", h3_model="MiniMax-H3-Highspeed", h3_resolution="768P"
    )
    usage = {"output_seconds": 4, "input_image_count": 1}
    assert cost_from_usage(usage, settings, "768P") == 0.24
    # The first five input images of a task are free; the 6th and 7th cost
    # $0.03 each on Highspeed, on top of 4 output seconds at $0.06.
    assert cost_from_usage({"output_seconds": 4, "input_image_count": 7}, settings) == 0.30
    # Models without a published per-image price are not charged for images.
    assert cost_from_usage(
        {"output_seconds": 4, "input_image_count": 7},
        Settings(h3_provider="minimax", h3_model="MiniMax-H3-NC", h3_resolution="768P"),
    ) == 0.12
    assert cost_from_usage(None, settings) is None
    assert cost_from_usage(usage, Settings(h3_provider="mock")) is None


def test_query_and_download_retry_transport_errors(tmp_path):
    import httpx

    from realizer.h3 import H3Client

    state = {"query": 0, "download": 0}

    def handler(request: httpx.Request) -> httpx.Response:
        if request.url.path.endswith(".mp4"):
            state["download"] += 1
            if state["download"] == 1:
                raise httpx.ConnectError("connection reset", request=request)
            return httpx.Response(200, content=b"video-bytes")
        state["query"] += 1
        if state["query"] == 1:
            raise httpx.ConnectError("connection reset", request=request)
        return httpx.Response(
            200,
            json={"task": {"id": "t-1", "status": "succeeded", "content": {"url": "https://x/y.mp4"}}},
        )

    async def scenario():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        h3 = H3Client(Settings(h3_api_key="k", h3_retry_delay=0.0), client=client)
        info = await h3.query("t-1")
        assert info.status == "succeeded"
        dest = await h3.download(info.url, tmp_path / "clip.mp4")
        assert dest.read_bytes() == b"video-bytes"
        assert state == {"query": 2, "download": 2}

    asyncio.run(scenario())


def test_query_gives_up_after_the_last_attempt():
    import httpx

    from realizer.h3 import H3Client

    def handler(request: httpx.Request) -> httpx.Response:
        raise httpx.ConnectError("still down", request=request)

    async def scenario():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        h3 = H3Client(Settings(h3_api_key="k", h3_retry_delay=0.0), client=client)
        with pytest.raises(H3Error, match="after 3 attempts"):
            await h3.query("t-1")

    asyncio.run(scenario())


def test_http_errors_surface_code_and_request_id():
    import httpx

    from realizer.h3 import H3Client

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            402,
            json={
                "type": "error",
                "error": {"type": "insufficient_credits", "message": "no credits"},
                "request_id": "req-9",
            },
        )

    async def scenario():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        h3 = H3Client(Settings(h3_api_key="k"), client=client)
        with pytest.raises(H3Error) as excinfo:
            await h3.create(ShotPlan(prompt="x", mode="t2v"))
        assert excinfo.value.http_status == 402
        assert excinfo.value.request_id == "req-9"
        assert "req-9" in str(excinfo.value)

    asyncio.run(scenario())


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
    # t2v without an explicit hard cut would break continuity, so it is upgraded.
    assert decision.plan.mode == "i2v"
    assert decision.plan.first_frame == "/tmp/frame.jpg"
    assert decision.plan.duration == 8


def test_location_rewrite_is_not_a_hard_cut():
    state = WorldState(location="a market")
    state.continuity.last_frame = "/tmp/frame.jpg"
    content = json.dumps(
        {
            "patch": {"location": "inside the convenience store"},
            "plan": {"prompt": "The camera walks through the door.", "mode": "t2v"},
        }
    )
    decision = LLMDirector(settings())._parse(content, state)
    assert decision.plan.mode == "i2v"
    assert decision.plan.first_frame == "/tmp/frame.jpg"


def test_explicit_hard_cut_drops_the_frame():
    state = WorldState(location="a market")
    state.continuity.last_frame = "/tmp/frame.jpg"
    content = json.dumps(
        {
            "patch": {"location": "a sunny beach at noon"},
            "plan": {"prompt": "Waves roll in.", "mode": "i2v", "hard_cut": True},
        }
    )
    decision = LLMDirector(settings())._parse(content, state)
    assert decision.plan.mode == "t2v"
    assert decision.plan.first_frame is None


def test_reference_request_survives_continuity():
    state = WorldState(location="a market")
    state.continuity.last_frame = "/tmp/frame.jpg"
    content = json.dumps(
        {
            "plan": {
                "prompt": "Keep the character from image 1.",
                "mode": "r2v",
                "reference_images": [FRAME],
            }
        }
    )
    decision = LLMDirector(settings())._parse(content, state)
    assert decision.plan.mode == "r2v"
    assert decision.plan.first_frame is None


def test_without_a_frame_i2v_becomes_t2v():
    content = json.dumps({"plan": {"prompt": "A street.", "mode": "i2v"}})
    decision = LLMDirector(settings())._parse(content, WorldState(location="a market"))
    assert decision.plan.mode == "t2v"


def test_llm_director_rejects_empty_prompt():
    director = LLMDirector(settings())
    with pytest.raises(ValueError):
        director._parse(json.dumps({"plan": {"prompt": "  "}}), WorldState(location="x"))


def test_director_sends_the_last_frame_as_an_image(tmp_path):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"\xff\xd8\xff\xd9")
    state = WorldState(location="a market")
    state.continuity.last_frame = str(frame)
    director = LLMDirector(Settings(llm_api_key="k"))
    captured = {}

    async def fake_complete(messages):
        captured["messages"] = messages
        return json.dumps({"plan": {"prompt": "The camera moves on.", "mode": "i2v"}})

    director._complete = fake_complete
    decision = asyncio.run(director.decide(state, "往前走"))

    parts = captured["messages"][1]["content"]
    assert isinstance(parts, list)
    assert parts[0]["type"] == "text"
    assert parts[1]["type"] == "image_url"
    assert parts[1]["image_url"]["url"].startswith("data:image/jpeg;base64,")
    assert decision.plan.first_frame == str(frame)


def test_director_retries_as_text_when_vision_fails(tmp_path):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"\xff\xd8\xff\xd9")
    state = WorldState(location="a market")
    state.continuity.last_frame = str(frame)
    director = LLMDirector(Settings(llm_api_key="k"))
    seen = []

    async def fake_complete(messages):
        seen.append(messages[1]["content"])
        if isinstance(messages[1]["content"], list):
            raise RuntimeError("image input not supported")
        return json.dumps({"plan": {"prompt": "The camera moves on.", "mode": "i2v"}})

    director._complete = fake_complete
    decision = asyncio.run(director.decide(state, "往前走"))

    assert len(seen) == 2 and isinstance(seen[1], str)
    assert decision.source == "llm"
    assert decision.warning is None


def test_vision_can_be_disabled(tmp_path):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"\xff\xd8\xff\xd9")
    state = WorldState(location="a market")
    state.continuity.last_frame = str(frame)
    director = LLMDirector(Settings(llm_api_key="k", llm_vision=False))
    captured = {}

    async def fake_complete(messages):
        captured["content"] = messages[1]["content"]
        return json.dumps({"plan": {"prompt": "The camera moves on.", "mode": "i2v"}})

    director._complete = fake_complete
    asyncio.run(director.decide(state, "往前走"))
    assert isinstance(captured["content"], str)


def test_drift_check_reports_only_contradictions(tmp_path):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"\xff\xd8\xff\xd9")
    director = LLMDirector(Settings(llm_api_key="k"))
    replies = [
        json.dumps({"contradiction": True, "note": "画面是白天，状态写的是夜晚"}),
        json.dumps({"contradiction": False, "note": ""}),
        "not json at all",
    ]

    async def fake_complete(messages):
        return replies.pop(0)

    director._complete = fake_complete
    state = WorldState(location="a market", time_of_day="night")

    assert asyncio.run(director.check_drift(state, str(frame))) == "画面是白天，状态写的是夜晚"
    assert asyncio.run(director.check_drift(state, str(frame))) is None
    assert asyncio.run(director.check_drift(state, str(frame))) is None


def test_drift_check_needs_vision(tmp_path):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"\xff\xd8\xff\xd9")
    director = LLMDirector(Settings(llm_api_key="k", llm_vision=False))

    async def boom(messages):
        raise AssertionError("must not call the model without vision")

    director._complete = boom
    assert asyncio.run(director.check_drift(WorldState(location="x"), str(frame))) is None


def test_llm_director_falls_back_without_key():
    decision = asyncio.run(
        LLMDirector(settings()).decide(WorldState(location="x"), "往前走")
    )
    assert decision.source == "rule"
    assert decision.warning


# --- Sand AI (Ark-compatible) ---------------------------------------------


def sand_settings() -> Settings:
    return Settings(
        h3_provider="sand", sand_api_key="k", h3_ratio="16:9", h3_duration=5
    )


def test_sand_t2v_payload_uses_the_ark_shape():
    from realizer.h3 import build_sand_payload

    payload = build_sand_payload(ShotPlan(prompt="A rainy street.", mode="t2v"), sand_settings())
    assert payload["model"] == "magi-2"
    assert payload["content"] == [{"type": "text", "text": "A rainy street."}]
    assert payload["resolution"] == "1080p"
    assert payload["duration"] == 5
    assert payload["ratio"] == "16:9"
    # MiniMax-only knobs would be rejected as unknown create fields.
    for key in ("audio", "response_format", "extra", "aigc_watermark"):
        assert key not in payload


def test_sand_i2v_keeps_a_concrete_ratio():
    from realizer.h3 import build_sand_payload

    plan = ShotPlan(prompt="Turn left.", mode="i2v", first_frame=FRAME)
    payload = build_sand_payload(plan, sand_settings())
    assert payload["content"][1] == {
        "type": "image_url",
        "image_url": {"url": FRAME},
        "role": "first_frame",
    }
    # Sand has no `adaptive`: a first-frame request still names its ratio.
    assert payload["ratio"] == "16:9"


def test_sand_clamp_falls_back_to_1080p_and_caps_duration():
    from realizer.h3 import clamp_plan

    plan = ShotPlan(prompt="x", mode="t2v", duration=99, resolution="768P", ratio="adaptive")
    clamped = clamp_plan(plan, sand_settings())
    assert clamped.resolution == "1080p"
    # The session cap (h3_max_duration, default 15) is the tighter of the two.
    assert clamped.duration == 15
    assert clamped.ratio == "16:9"

    long_session = sand_settings().model_copy(update={"h3_max_duration": 20})
    assert clamp_plan(plan, long_session).duration == 20


def test_sand_rejects_an_inline_reference_video():
    from realizer.h3 import build_sand_payload

    plan = ShotPlan(
        prompt="x",
        mode="r2v",
        reference_images=[FRAME],
        reference_videos=["data:video/mp4;base64,AAAA"],
    )
    with pytest.raises(H3Error, match="public HTTPS"):
        build_sand_payload(plan, sand_settings())


def test_sand_frames_and_references_stay_mutually_exclusive():
    from realizer.h3 import build_sand_payload

    plan = ShotPlan(prompt="x", mode="i2v", first_frame=FRAME, reference_images=[FRAME])
    with pytest.raises(H3Error, match="cannot be combined"):
        build_sand_payload(plan, sand_settings())


def test_sand_create_and_query_read_the_ark_fields():
    import httpx

    from realizer.h3 import SandArkClient

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "g-1"})
        if request.url.path.endswith("/g-2"):
            return httpx.Response(
                200,
                json={
                    "id": "g-2",
                    "status": "expired",
                    "error": {"code": "Expired", "message": "gone"},
                },
            )
        return httpx.Response(
            200,
            json={
                "id": "g-1",
                "status": "succeeded",
                "content": {"video_url": "https://x/y.mp4"},
                "resolution": "1080p",
                "duration": 5,
            },
        )

    async def scenario():
        client = httpx.AsyncClient(transport=httpx.MockTransport(handler))
        sand = SandArkClient(sand_settings(), client=client)
        assert await sand.create(ShotPlan(prompt="x", mode="t2v")) == "g-1"
        info = await sand.query("g-1")
        assert (info.status, info.url) == ("succeeded", "https://x/y.mp4")
        # Sand reports no usage, so the cost stays a list-price estimate.
        assert info.usage is None
        expired = await sand.query("g-2")
        assert expired.done and expired.error == "Expired: gone"
        await client.aclose()

    asyncio.run(scenario())


def test_sand_polls_at_its_own_interval():
    from realizer.h3 import H3Client, SandArkClient

    assert SandArkClient(sand_settings()).poll_interval == 10.0
    assert H3Client(Settings(h3_api_key="k")).poll_interval == 3.0


def test_build_h3_picks_the_client_for_the_provider():
    from realizer.h3 import H3Client, MockH3, OmniClient, SandArkClient, build_h3

    assert isinstance(build_h3(Settings(h3_provider="mock")), MockH3)
    assert isinstance(build_h3(sand_settings()), SandArkClient)
    assert isinstance(build_h3(Settings(h3_provider="omni")), OmniClient)
    assert isinstance(build_h3(Settings(h3_api_key="k")), H3Client)


def test_omni_client_t2va_and_fl2va(tmp_path):
    import httpx
    from realizer.h3 import OmniClient

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append({"url": str(request.url), "body": request.content})
        return httpx.Response(200, content=b"FAKE_MP4_BYTES")

    async def scenario():
        settings = Settings(
            h3_provider="omni",
            omni_base_url="http://127.0.0.1:8002",
            omni_steps=4,
            data_dir=str(tmp_path),
        )
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = OmniClient(settings, client=http)
            tid1 = await client.create(ShotPlan(prompt="Neon street in rain", mode="t2v", duration=5))
            info1 = await client.wait(tid1)
            assert info1.status == "succeeded"
            dest1 = await client.download(info1.url, tmp_path / "shot1.mp4")
            assert dest1.read_bytes() == b"FAKE_MP4_BYTES"

            frame = tmp_path / "frame.png"
            frame.write_bytes(b"PNG_DATA")
            tid2 = await client.create(
                ShotPlan(prompt="Camera pushes forward", mode="i2v", duration=5, first_frame=str(frame))
            )
            info2 = await client.wait(tid2)
            assert info2.status == "succeeded"

        assert len(seen) == 2
        assert seen[0]["url"] == "http://127.0.0.1:8002/v1/videos/sync"
        assert b"t2va" in seen[0]["body"]
        assert b'"task": "fl2va"' in seen[1]["body"]
        assert b"PNG_DATA" in seen[1]["body"]

    asyncio.run(scenario())


def test_omni_client_ref2va_uses_input_references_not_first_frame(tmp_path):
    import re

    import httpx
    from realizer.h3 import OMNI_MAX_REFERENCE_IMAGES, OmniClient

    seen: list[dict] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen.append(
            {
                "url": str(request.url),
                "content_type": request.headers.get("content-type", ""),
                "body": request.content,
            }
        )
        return httpx.Response(200, content=b"FAKE_MP4_BYTES")

    async def scenario():
        settings = Settings(
            h3_provider="omni",
            omni_base_url="http://127.0.0.1:8002",
            omni_steps=4,
            data_dir=str(tmp_path),
        )
        refs = []
        for name, data in (("front.png", b"FRONT_IMAGE"), ("side.jpg", b"SIDE_IMAGE")):
            path = tmp_path / name
            path.write_bytes(data)
            refs.append(path)

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = OmniClient(settings, client=http)
            task = await client.create(
                ShotPlan(
                    prompt="Keep the character from the reference images.",
                    mode="r2v",
                    reference_images=[str(path) for path in refs],
                )
            )
            info = await client.wait(task)
            assert info.status == "succeeded"
            assert info.usage["input_image_count"] == 2

            with pytest.raises(H3Error, match="cannot be combined"):
                await client.create(
                    ShotPlan(
                        prompt="x",
                        mode="r2v",
                        first_frame=str(refs[0]),
                        reference_images=[str(refs[0])],
                    )
                )

            too_many = [str(refs[0]) for _ in range(OMNI_MAX_REFERENCE_IMAGES + 1)]
            with pytest.raises(H3Error, match="at most 12"):
                await client.create(
                    ShotPlan(prompt="x", mode="r2v", reference_images=too_many)
                )

        assert len(seen) == 1
        assert seen[0]["url"] == "http://127.0.0.1:8002/v1/videos/sync"
        assert "multipart/form-data" in seen[0]["content_type"]
        body = seen[0]["body"]
        assert b'"task": "ref2va"' in body
        assert b"FRONT_IMAGE" in body
        assert b"SIDE_IMAGE" in body
        field_names = re.findall(rb'name="([^"]+)"', body)
        assert field_names.count(b"input_references") == 2
        assert b"input_reference" not in field_names

    asyncio.run(scenario())


def test_sand_pricing_is_a_list_price_estimate():
    from realizer.pricing import active_model, cost_from_usage, estimate_shot_cost

    s = sand_settings()
    assert active_model(s) == "magi-2"
    plan = ShotPlan(prompt="x", mode="t2v", duration=5, resolution="1080p")
    assert estimate_shot_cost(plan, s) == 0.4
    # No usage block on the Ark response, so there is nothing to measure.
    assert cost_from_usage({"output_seconds": 5}, s) is None


# --- TokenHub Seedance 2.6 Flash ------------------------------------------


def seedance_settings() -> Settings:
    return Settings(
        h3_provider="seedance",
        seedance_api_key="k",
        h3_ratio="16:9",
        h3_duration=5,
        seedance_generate_audio=True,
        seedance_watermark=False,
    )


def test_seedance_t2v_payload_uses_ark_task_shape():
    from realizer.h3 import build_seedance_payload

    payload = build_seedance_payload(
        ShotPlan(prompt="A rainy street.", mode="t2v", duration=5),
        seedance_settings(),
    )
    assert payload == {
        "model": "doubao-seedance-2-6-flash-261215",
        "content": [{"type": "text", "text": "A rainy street."}],
        "generate_audio": True,
        "ratio": "16:9",
        "duration": 5,
        "watermark": False,
    }


def test_seedance_first_frame_uses_adaptive_ratio_and_role():
    from realizer.h3 import build_seedance_payload

    payload = build_seedance_payload(
        ShotPlan(prompt="Continue.", mode="i2v", first_frame=FRAME, duration=5),
        seedance_settings(),
    )
    assert payload["ratio"] == "adaptive"
    assert payload["content"][1] == {
        "type": "image_url",
        "image_url": {"url": FRAME},
        "role": "first_frame",
    }


def test_seedance_reference_images_use_reference_role():
    from realizer.h3 import build_seedance_payload

    payload = build_seedance_payload(
        ShotPlan(
            prompt="Use the character references.",
            mode="r2v",
            reference_images=[FRAME, FRAME],
            duration=5,
        ),
        seedance_settings(),
    )
    assert payload["ratio"] == "16:9"
    assert [item["role"] for item in payload["content"][1:]] == [
        "reference_image",
        "reference_image",
    ]


def test_seedance_rejects_too_many_reference_images():
    from realizer.h3 import build_seedance_payload

    with pytest.raises(H3Error, match="at most 10 reference images"):
        build_seedance_payload(
            ShotPlan(prompt="x", mode="r2v", reference_images=[FRAME] * 11),
            seedance_settings(),
        )


def test_seedance_client_create_and_query():
    import httpx

    from realizer.h3 import SeedanceClient

    def handler(request: httpx.Request) -> httpx.Response:
        if request.method == "POST":
            return httpx.Response(200, json={"id": "seedance-task"})
        return httpx.Response(
            200,
            json={
                "id": "seedance-task",
                "status": "succeeded",
                "content": {"video_url": "https://x/video.mp4"},
                "duration": 5,
                "resolution": "720p",
            },
        )

    async def scenario():
        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = SeedanceClient(seedance_settings(), client=http)
            assert await client.create(ShotPlan(prompt="x", mode="t2v")) == "seedance-task"
            info = await client.query("seedance-task")
            assert (info.status, info.url, info.duration, info.resolution) == (
                "succeeded",
                "https://x/video.mp4",
                5,
                "720p",
            )

    asyncio.run(scenario())


def test_build_h3_selects_seedance():
    from realizer.h3 import SeedanceClient, build_h3

    assert isinstance(build_h3(seedance_settings()), SeedanceClient)
