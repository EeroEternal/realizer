"""Tests for local Sand Ark-compatible MAGI-2 server and Realizer sand routing."""

from __future__ import annotations

import asyncio
import base64
from pathlib import Path

import httpx
import pytest

from engine.magi2_server import (
    MAGI2_SIZES,
    GenerationJob,
    GenerationResult,
    create_app,
    materialize_media,
    parse_ark_content,
    resolve_dimensions,
)
from realizer.config import Settings
from realizer.film_project import Shot
from realizer.film_router import production_route
from realizer.h3 import (
    H3Error,
    SandArkClient,
    build_sand_payload,
    clamp_plan,
    is_local_sand,
)
from realizer.pricing import default_resolution, estimate_shot_cost
from realizer.world import ShotPlan


class FakeMagi2Backend:
    """In-memory test backend that writes a synthetic MP4 payload and records jobs."""

    def __init__(self, *, fail_prompt: str | None = None) -> None:
        self.jobs: list[GenerationJob] = []
        self.fail_prompt = fail_prompt
        self._warm = False

    def cache_info(self) -> dict:
        return {
            "initialized": self._warm,
            "ram_gib": 237.2 if self._warm else 0.0,
            "vram_gib": 15.2 if self._warm else 0.0,
        }

    def generate(self, job: GenerationJob) -> GenerationResult:
        self.jobs.append(job)
        if self.fail_prompt and self.fail_prompt in job.prompt:
            raise RuntimeError("simulated OOM")
        cache_state = "warm" if self._warm else "cold"
        self._warm = True
        job.output_path.parent.mkdir(parents=True, exist_ok=True)
        job.output_path.write_bytes(b"\x00\x00\x00\x18ftypmp42FAKE_MAGI2_VIDEO")
        frames = 65 if job.fps == 12.5 else 125
        return GenerationResult(
            output_path=job.output_path,
            frames=frames,
            fps=job.fps,
            actual_duration_s=round(frames / job.fps, 3),
            encode_s=1.2,
            sampling_s=10.5 if cache_state == "cold" else 4.2,
            decode_s=0.8,
            cache_state=cache_state,
            peak_vram_gib=18.2,
            retained_ram_gib=237.2,
            retained_vram_gib=15.2,
        )


def test_resolve_dimensions_all_tiers_multiple_of_16():
    for tier, ratios in MAGI2_SIZES.items():
        for ratio, (w, h) in ratios.items():
            rw, rh, out_tier, out_ratio = resolve_dimensions(tier, ratio)
            assert (rw, rh) == (w, h)
            assert rw % 16 == 0 and rh % 16 == 0
            assert out_tier == tier and out_ratio == ratio

    # Cloud 1080p falls back cleanly to configured local default
    w, h, tier, ratio = resolve_dimensions("1080p", "16:9", default_resolution="720p")
    assert (w, h, tier, ratio) == (1280, 720, "720p", "16:9")

    # Unknown resolution and ratio fall back safely
    w, h, tier, ratio = resolve_dimensions("4K", "adaptive", default_resolution="480p")
    assert (w, h, tier, ratio) == (848, 480, "480p", "16:9")


def test_parse_ark_content_t2v_i2v_and_errors():
    parsed = parse_ark_content([{"type": "text", "text": "Rainy neon street"}])
    assert parsed["prompt"] == "Rainy neon street"
    assert parsed["first_frame"] is None

    parsed_i2v = parse_ark_content([
        {"type": "text", "text": "Slow push in"},
        {"type": "image_url", "image_url": {"url": "data:image/png;base64,iVBORw=="}, "role": "first_frame"},
    ])
    assert parsed_i2v["first_frame"] == "data:image/png;base64,iVBORw=="

    with pytest.raises(ValueError, match="non-empty text"):
        parse_ark_content([{"type": "image_url", "image_url": {"url": "x"}, "role": "first_frame"}])

    with pytest.raises(ValueError, match="cannot be combined"):
        parse_ark_content([
            {"type": "text", "text": "x"},
            {"type": "image_url", "image_url": {"url": "a"}, "role": "first_frame"},
            {"type": "image_url", "image_url": {"url": "b"}, "role": "reference_image"},
        ])


def test_materialize_data_uri(tmp_path: Path):
    raw = b"\x89PNG\r\n\x1a\nfake"
    uri = "data:image/png;base64," + base64.b64encode(raw).decode()
    out = materialize_media(uri, tmp_path, "ff")
    assert out.suffix == ".png"
    assert out.read_bytes() == raw


def test_local_sand_clamp_payload_pricing_and_routing():
    local_cfg = Settings(
        h3_provider="sand",
        sand_model="magi-2-local",
        sand_base_url="http://127.0.0.1:8015/api/v3",
        sand_api_key="",
        h3_ratio="16:9",
        h3_duration=5,
    )
    assert is_local_sand(local_cfg)
    assert default_resolution(local_cfg) == "480p"

    plan = ShotPlan(prompt="A foggy harbor.", mode="t2v", resolution="720p", duration=5)
    clamped = clamp_plan(plan, local_cfg)
    assert clamped.resolution == "720p"
    assert clamped.duration == 5

    payload = build_sand_payload(plan, local_cfg, seed=1951)
    assert payload["model"] == "magi-2-local"
    assert payload["resolution"] == "720p"
    assert payload["seed"] == 1951
    assert estimate_shot_cost(plan, local_cfg) == 0.0

    # Cloud magi-2 still requires API key and keeps 1080p & no seed field
    cloud_cfg = Settings(h3_provider="sand", sand_model="magi-2", sand_api_key="")
    assert not is_local_sand(cloud_cfg)
    with pytest.raises(H3Error, match="SAND_API_KEY"):
        SandArkClient(cloud_cfg)._headers()

    # Production routing picks sand for long_take & establishing when enabled
    long_shot = Shot(scene="alley", prompt="slow dolly", duration=10)
    assert production_route(long_shot, ("omni", "sand")) == "sand"


def test_sand_ark_client_end_to_end_against_magi2_server(tmp_path: Path):
    backend = FakeMagi2Backend(fail_prompt="TRIGGER_FAIL")
    app = create_app(
        backend,
        output_dir=tmp_path / "outputs",
        default_resolution="480p",
        default_fps=12.5,
        default_steps=16,
    )

    async def scenario():
        transport = httpx.ASGITransport(app=app)
        async with httpx.AsyncClient(transport=transport, base_url="http://testserver") as http:
            # 1. Health check before first job
            h0 = (await http.get("/health")).json()
            assert h0["status"] == "ok"
            assert h0["cache"]["initialized"] is False

            # 2. End-to-end SandArkClient T2V + I2V flow
            settings = Settings(
                h3_provider="sand",
                sand_model="magi-2-local",
                sand_base_url="http://testserver/api/v3",
                sand_api_key="",
                sand_poll_interval=0.02,
                h3_poll_timeout=10.0,
                h3_duration=5,
                h3_ratio="16:9",
            )
            client = SandArkClient(settings, client=http)

            # First clip (T2V, cold cache)
            t2v_plan = ShotPlan(prompt="Rainy ramen bar dialogue", mode="t2v", resolution="480p", duration=5)
            task1 = await client.create(t2v_plan, seed=1951)
            info1 = await client.wait(task1)
            assert info1.status == "succeeded"
            assert info1.url and info1.url.endswith(f"{task1}.mp4")
            dl1 = await client.download(info1.url, tmp_path / "clip1.mp4")
            assert dl1.read_bytes().endswith(b"FAKE_MAGI2_VIDEO")

            # Second clip (I2V with data URI, warm cache)
            img_file = tmp_path / "first.png"
            img_file.write_bytes(b"\x89PNG\r\n\x1a\nfakeimg")
            i2v_plan = ShotPlan(
                prompt="Slow dolly down rainy neon street",
                mode="i2v",
                first_frame=str(img_file),
                resolution="720p",
                duration=5,
            )
            task2 = await client.create(i2v_plan, seed=1952)
            info2 = await client.wait(task2)
            assert info2.status == "succeeded"
            raw2 = (await http.get(f"/api/v3/contents/generations/tasks/{task2}")).json()
            assert raw2["meta"]["cache_state"] == "warm"
            assert raw2["meta"]["seed"] == 1952
            assert (raw2["meta"]["width"], raw2["meta"]["height"]) == (1280, 720)
            assert backend.jobs[1].first_frame and backend.jobs[1].first_frame.startswith("data:image/png;base64,")

            # Third clip triggers backend error cleanly
            fail_id = await client.create(ShotPlan(prompt="TRIGGER_FAIL", mode="t2v"))
            with pytest.raises(H3Error, match="simulated OOM"):
                await client.wait(fail_id)

            # Health check reflects warm cache
            h1 = (await http.get("/health")).json()
            assert h1["cache"]["initialized"] is True
            assert h1["cache"]["ram_gib"] == 237.2

        app.state.manager.close()

    asyncio.run(scenario())
