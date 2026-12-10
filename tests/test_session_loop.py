import asyncio

import pytest

from realizer.config import Settings
from realizer.h3 import H3Error, MockH3
from realizer.media import (
    MediaError,
    extract_first_frame,
    extract_last_frame,
    frame_similarity,
    render_placeholder,
    to_media_url,
)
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
            # Usage is recorded even offline; a mock provider has no real cost.
            assert first.usage and first.usage["output_seconds"] == 6
            assert first.cost_usd is None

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


def test_frame_similarity_of_identical_frames(tmp_path):
    clip = render_placeholder(tmp_path / "clip.mp4", duration=1)
    a = extract_first_frame(clip, tmp_path / "a.jpg")
    b = extract_first_frame(clip, tmp_path / "b.jpg")
    assert frame_similarity(a, b) == 99.0


def test_continuity_probe_flags_a_bad_seam(tmp_path):
    async def scenario():
        settings = Settings(
            h3_provider="mock",
            h3_poll_interval=0.05,
            data_dir=str(tmp_path / "data"),
            director="rule",
            seam_psnr_warn=99.0,
        )
        engine = Engine(settings, h3=MockH3(settings, delay=0.0))
        try:
            session = engine.new_session("a market")
            first = await engine.act_and_run(session.id, "往前走")
            second = await engine.act_and_run(session.id, "左转")
            # t2v has no previous frame to compare against.
            assert first.seam_psnr is None
            assert first.continuity_warning is None
            assert second.seam_psnr is not None
            assert second.continuity_warning and "PSNR" in second.continuity_warning
            assert second.first_frame_path
        finally:
            await engine.aclose()

    asyncio.run(scenario())


def test_retry_recovers_a_failed_download_without_a_new_task(tmp_path):
    class FlakyH3(MockH3):
        def __init__(self, settings):
            super().__init__(settings, delay=0.0)
            self.creates = 0
            self.fail_next_download = True

        async def create(self, plan):
            self.creates += 1
            return await super().create(plan)

        async def download(self, url, dest):
            if self.fail_next_download:
                self.fail_next_download = False
                raise RuntimeError("TLS/SSL connection has been closed (EOF)")
            return await super().download(url, dest)

    async def scenario():
        settings = Settings(
            h3_provider="mock",
            h3_poll_interval=0.05,
            data_dir=str(tmp_path / "data"),
            director="rule",
        )
        h3 = FlakyH3(settings)
        engine = Engine(settings, h3=h3)
        try:
            session = engine.new_session("a market")
            shot = await engine.act_and_run(session.id, "往前走")
            # The exception is recorded on the shot, not raised into the caller.
            assert shot.status == "failed"
            assert "TLS" in shot.error

            recovered = await engine.retry_shot(shot.id)
            assert recovered.status == "ready", recovered.error
            assert h3.creates == 1  # no second paid generation
            assert engine.estimated_cost(session.id) == 0.0  # mock provider

            with pytest.raises(EngineError, match="unknown shot"):
                await engine.retry_shot("nope")
        finally:
            await engine.aclose()

    asyncio.run(scenario())


def test_resume_pending_picks_up_a_stuck_shot(tmp_path):
    async def scenario():
        settings = Settings(
            h3_provider="mock",
            h3_poll_interval=0.05,
            data_dir=str(tmp_path / "data"),
            director="rule",
        )
        h3 = MockH3(settings, delay=0.0)
        engine = Engine(settings, h3=h3)
        session = engine.new_session("a market")
        shot = await engine.act(session.id, "往前走")
        assert shot.status == "submitted"
        await engine.aclose()

        # A fresh engine, as after a restart: the shot is still in flight.
        restarted = Engine(settings, h3=h3)
        try:
            resumed = await restarted.resume_pending()
            assert shot.id in resumed
            for _ in range(100):
                if restarted.store.get_shot(shot.id).status == "ready":
                    break
                await asyncio.sleep(0.05)
            assert restarted.store.get_shot(shot.id).status == "ready"
            # The session is usable again.
            follow_up = await restarted.act_and_run(session.id, "左转")
            assert follow_up.status == "ready", follow_up.error
        finally:
            await restarted.aclose()

    asyncio.run(scenario())


def test_act_reattaches_to_an_untracked_pending_shot(tmp_path):
    async def scenario():
        settings = Settings(
            h3_provider="mock",
            h3_poll_interval=0.05,
            data_dir=str(tmp_path / "data"),
            director="rule",
        )
        h3 = MockH3(settings, delay=0.0)
        engine = Engine(settings, h3=h3)
        session = engine.new_session("a market")
        shot = await engine.act(session.id, "往前走")
        assert shot.status == "submitted"
        await engine.aclose()

        restarted = Engine(settings, h3=h3)
        try:
            with pytest.raises(EngineError, match="re-attached"):
                await restarted.act(session.id, "左转")
            for _ in range(100):
                if restarted.store.get_shot(shot.id).status == "ready":
                    break
                await asyncio.sleep(0.05)
            assert restarted.store.get_shot(shot.id).status == "ready"
        finally:
            await restarted.aclose()

    asyncio.run(scenario())


def test_retry_refuses_a_shot_that_was_never_submitted(tmp_path):
    class RejectingH3(MockH3):
        async def create(self, plan):
            raise H3Error("rejected by the API")

    async def scenario():
        settings = Settings(
            h3_provider="mock",
            h3_poll_interval=0.05,
            data_dir=str(tmp_path / "data"),
            director="rule",
        )
        engine = Engine(settings, h3=RejectingH3(settings))
        try:
            session = engine.new_session("a market")
            shot = await engine.act(session.id, "往前走")
            assert shot.status == "failed" and shot.task_id is None
            with pytest.raises(EngineError, match="never submitted"):
                await engine.retry_shot(shot.id)
        finally:
            await engine.aclose()

    asyncio.run(scenario())


def test_prefetch_is_off_by_default_and_never_moves_the_world(tmp_path):
    async def scenario():
        engine = make_engine(tmp_path)
        try:
            session = engine.new_session("a market")
            await engine.act_and_run(session.id, "往前走")
            assert await engine.prefetch(session.id) is None

            engine.set_prefetch(session.id, True)
            before = engine.get(session.id)[0].state.model_dump()
            guess = await engine.prefetch(session.id)
            assert guess is not None and guess.speculative
            assert guess.intent == "继续前进"  # rule director's guess
            done = await engine.run_shot(guess.id)
            assert done.status == "ready", done.error
            # A guess must not touch the world until the user adopts it.
            assert engine.get(session.id)[0].state.model_dump() == before
        finally:
            await engine.aclose()

    asyncio.run(scenario())


def test_matching_intent_adopts_the_prefetched_clip(tmp_path):
    class CountingH3(MockH3):
        def __init__(self, settings):
            super().__init__(settings, delay=0.0)
            self.creates = 0

        async def create(self, plan):
            self.creates += 1
            return await super().create(plan)

    async def scenario():
        settings = Settings(
            h3_provider="mock",
            h3_poll_interval=0.05,
            data_dir=str(tmp_path / "data"),
            director="rule",
        )
        h3 = CountingH3(settings)
        engine = Engine(settings, h3=h3)
        try:
            session = engine.new_session("a market", prefetch=True)
            await engine.act_and_run(session.id, "往前走")
            guess = await engine.prefetch(session.id)
            await engine.run_shot(guess.id)
            assert h3.creates == 2

            adopted = await engine.act_and_run(session.id, "继续前进")
            assert adopted.id == guess.id
            assert adopted.speculative is False
            assert h3.creates == 2  # the guess was reused, nothing new was paid for
            state = engine.get(session.id)[0].state
            assert state.continuity.last_frame == adopted.last_frame_path
        finally:
            await engine.aclose()

    asyncio.run(scenario())


def test_wrong_guess_is_superseded(tmp_path):
    class CountingH3(MockH3):
        def __init__(self, settings):
            super().__init__(settings, delay=0.0)
            self.creates = 0

        async def create(self, plan):
            self.creates += 1
            return await super().create(plan)

    async def scenario():
        settings = Settings(
            h3_provider="mock",
            h3_poll_interval=0.05,
            data_dir=str(tmp_path / "data"),
            director="rule",
        )
        h3 = CountingH3(settings)
        engine = Engine(settings, h3=h3)
        try:
            session = engine.new_session("a market", prefetch=True)
            await engine.act_and_run(session.id, "往前走")
            guess = await engine.prefetch(session.id)
            await engine.run_shot(guess.id)

            real = await engine.act_and_run(session.id, "左转")
            assert real.id != guess.id
            assert h3.creates == 3
            assert engine.store.get_shot(guess.id).status == "superseded"
            state = engine.get(session.id)[0].state
            assert state.continuity.last_frame == real.last_frame_path
        finally:
            await engine.aclose()

    asyncio.run(scenario())


def test_prefetch_keeps_one_guess_in_flight(tmp_path):
    async def scenario():
        engine = make_engine(tmp_path)
        try:
            session = engine.new_session("a market", prefetch=True, max_speculative=1)
            await engine.act_and_run(session.id, "往前走")
            assert await engine.prefetch(session.id) is not None
            # One guess in flight is enough; a second one would just burn money.
            assert await engine.prefetch(session.id) is None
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


def test_extract_last_frame_is_the_final_frame(tmp_path):
    """The next clip is generated from this frame, so it must be the last one.

    The placeholder burns a running frame counter into the picture, which makes
    an off-by-one-second extraction visible.
    """
    import subprocess

    from realizer.media import ffmpeg_path

    clip = render_placeholder(tmp_path / "clip.mp4", duration=3)
    dump = tmp_path / "frames"
    dump.mkdir()
    subprocess.run(
        [ffmpeg_path(), "-hide_banner", "-loglevel", "error", "-y", "-i", str(clip),
         "-q:v", "2", str(dump / "%04d.jpg")],
        check=True,
    )
    frames = sorted(dump.glob("*.jpg"))
    assert len(frames) > 48

    out = extract_last_frame(clip, tmp_path / "last.jpg")
    to_final = frame_similarity(out, frames[-1])
    to_one_second_earlier = frame_similarity(out, frames[-25])

    assert to_final is not None and to_final > 40
    assert to_one_second_earlier is not None
    assert to_final > to_one_second_earlier + 5

