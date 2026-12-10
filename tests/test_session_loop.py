import asyncio

import pytest

from realizer.config import Settings
from realizer.h3 import MockH3
from realizer.media import MediaError, extract_last_frame, to_media_url
from realizer.pricing import estimate_session_cost, estimate_shot_cost
from realizer.session import Engine, EngineError
from realizer.world import ShotPlan


def make_engine(tmp_path, **overrides) -> Engine:
    settings = Settings(
        h3_provider="mock",
        h3_poll_interval=0.05,
        h3_poll_timeout=30,
        data_dir=str(tmp_path / "data"),
        director="rule",
        **overrides,
    )
    return Engine(settings, h3=MockH3(settings, delay=0.0))


def test_cost_estimates_use_list_prices():
    settings = Settings(
        h3_provider="minimax",
        h3_model="MiniMax-H3-Highspeed",
        h3_resolution="768P",
        h3_duration=5,
    )
    plan = ShotPlan(prompt="x", mode="t2v", duration=5, resolution="768P")
    assert estimate_shot_cost(plan, settings) == 0.30
    assert estimate_shot_cost(plan, Settings(h3_provider="mock")) == 0.0


def test_budget_guard_blocks_before_submitting(tmp_path):
    async def scenario():
        settings = Settings(
            h3_provider="minimax",
            h3_model="MiniMax-H3-Highspeed",
            h3_resolution="768P",
            h3_duration=5,
            h3_poll_interval=0.05,
            data_dir=str(tmp_path / "data"),
            director="rule",
            budget_usd=0.25,
        )
        engine = Engine(settings, h3=MockH3(settings, delay=0.0))
        try:
            session = engine.new_session("a market")
            with pytest.raises(EngineError, match="budget guard"):
                await engine.act(session.id, "往前走")
            # Nothing was submitted, so nothing can have been billed.
            _, shots = engine.get(session.id)
            assert shots == []
            assert engine.estimated_cost(session.id) == 0.0
        finally:
            await engine.aclose()

    asyncio.run(scenario())


def test_budget_guard_allows_what_fits(tmp_path):
    async def scenario():
        settings = Settings(
            h3_provider="minimax",
            h3_model="MiniMax-H3-Highspeed",
            h3_resolution="768P",
            h3_duration=5,
            h3_poll_interval=0.05,
            data_dir=str(tmp_path / "data"),
            director="rule",
            budget_usd=0.5,
        )
        engine = Engine(settings, h3=MockH3(settings, delay=0.0))
        try:
            session = engine.new_session("a market")
            first = await engine.act_and_run(session.id, "往前走")
            assert first.status == "ready", first.error
            assert engine.estimated_cost(session.id) == 0.30
            with pytest.raises(EngineError, match="budget guard"):
                await engine.act(session.id, "左转")
        finally:
            await engine.aclose()

    asyncio.run(scenario())


def test_to_media_url_passthrough_and_inlining(tmp_path):
    assert to_media_url("https://example.com/a.png") == "https://example.com/a.png"
    assert to_media_url("data:image/png;base64,AAA") == "data:image/png;base64,AAA"
    assert to_media_url("mm_file://123") == "mm_file://123"

    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"\xff\xd8\xff\xd9")
    url = to_media_url(str(frame))
    assert url.startswith("data:image/jpeg;base64,")

    with pytest.raises(MediaError):
        to_media_url(str(tmp_path / "missing.jpg"))


def test_full_loop_keeps_continuity(tmp_path):
    async def scenario():
        engine = make_engine(tmp_path)
        try:
            session = engine.new_session("Tokyo night street, neon signs")
            first = await engine.act_and_run(session.id, "往前走")
            assert first.status == "ready", first.error
            assert first.plan.mode == "t2v"
            assert first.clip_path and first.last_frame_path
            assert first.latency is not None

            second = await engine.act_and_run(session.id, "左转")
            assert second.status == "ready", second.error
            # The second shot must continue from the first clip's last frame.
            assert second.plan.mode == "i2v"
            assert second.plan.first_frame == first.last_frame_path

            stored, shots = engine.get(session.id)
            assert len(shots) == 2
            assert stored.state.continuity.last_frame == second.last_frame_path
            assert stored.state.continuity.last_clip == second.clip_path
            assert stored.state.turn == 2
            assert "left" in stored.state.camera.movement
        finally:
            await engine.aclose()

    asyncio.run(scenario())


def test_one_generation_in_flight(tmp_path):
    async def scenario():
        engine = make_engine(tmp_path)
        try:
            session = engine.new_session("a market")
            await engine.act(session.id, "往前走")
            with pytest.raises(EngineError, match="already in flight"):
                await engine.act(session.id, "左转")
        finally:
            await engine.aclose()

    asyncio.run(scenario())


def test_shot_cap_and_auto_advance(tmp_path):
    async def scenario():
        engine = make_engine(tmp_path)
        try:
            session = engine.new_session("a market", max_shots=1)
            await engine.act_and_run(session.id, "往前走")
            with pytest.raises(EngineError, match="cap"):
                await engine.act(session.id, "左转")

            capped = engine.new_session("a harbour", auto_advance=True, max_shots=1)
            await engine.act_and_run(capped.id, "往前走")
            assert await engine.advance(capped.id) is None
        finally:
            await engine.aclose()

    asyncio.run(scenario())


def test_extract_last_frame_from_mock_clip(tmp_path):
    async def scenario():
        engine = make_engine(tmp_path)
        try:
            session = engine.new_session("a market")
            shot = await engine.act_and_run(session.id, "往前走")
            out = extract_last_frame(shot.clip_path, tmp_path / "again.jpg")
            assert out.exists() and out.stat().st_size > 0
        finally:
            await engine.aclose()

    asyncio.run(scenario())
