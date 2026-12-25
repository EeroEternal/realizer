import asyncio
import json
from pathlib import Path

import httpx
import pytest
from PIL import Image

from realizer.config import Settings
from realizer.film_review import FrameIssue, build_review_record, grade
from realizer.h3 import (
    BACKEND_CAPABILITIES,
    H3Error,
    OmniClient,
    build_execution_audit,
    validate_against_capabilities,
)
from realizer.studio import ShotQualityReport
from realizer.world import ShotPlan


def _img(path: Path) -> str:
    Image.new("RGB", (64, 64), (80, 100, 120)).save(path)
    return str(path)


def test_capability_matrix_blocks_silent_drops_and_mutual_exclusion(tmp_path: Path):
    p1 = _img(tmp_path / "p1.png")
    p2 = _img(tmp_path / "p2.png")

    assert "omni" in BACKEND_CAPABILITIES and "h3" in BACKEND_CAPABILITIES

    # 1. Omni now supports Ref2VA up to 9 reference_images, but still rejects reference_videos explicitly
    r2v_plan = ShotPlan(prompt="test", mode="r2v", reference_images=[p1, p2])
    ok_omni = validate_against_capabilities(r2v_plan, "omni")
    assert len(ok_omni["assets"]) == 2
    vid_plan = ShotPlan(prompt="test", mode="r2v", reference_videos=[p1])
    with pytest.raises(H3Error, match="at most 0 reference_videos"):
        validate_against_capabilities(vid_plan, "omni")

    # 2. Mutual exclusion between first_frame and reference_images
    conflict_plan = ShotPlan(prompt="test", mode="i2v", first_frame=p1, reference_images=[p2])
    with pytest.raises(H3Error, match="cannot be combined"):
        validate_against_capabilities(conflict_plan, "h3")

    # 3. Exceeding max reference images (>9)
    too_many = ShotPlan(prompt="test", mode="r2v", reference_images=[p1] * 10)
    with pytest.raises(H3Error, match="at most 9"):
        validate_against_capabilities(too_many, "h3")

    # 4. Cloud H3 explicitly records unsupported L3 params as fallback_reasons (no silent drop)
    cloud_plan = ShotPlan(
        prompt="test",
        mode="r2v",
        reference_images=[p1],
        guidance_scale=6.5,
        negative_prompt="plastic skin",
        prompt_schedule=[{"start": 0.0, "end": 0.5, "prompt": "wide"}],
    )
    audit = build_execution_audit(cloud_plan, "h3", model="MiniMax-H3", seed=42)
    assert len(audit["assets"]) == 1 and "#" in audit["assets"][0]["asset_id"]
    assert any("guidance_scale" in r for r in audit["fallback_reasons"])
    assert any("prompt_schedule" in r for r in audit["fallback_reasons"])


def test_omni_client_records_sanitized_audit_and_denoise_trace(tmp_path: Path):
    f1 = _img(tmp_path / "first.png")
    f2 = _img(tmp_path / "last.png")
    trace = {
        "requested_steps": 4,
        "effective_steps": 5,
        "transformer_calls": 5,
        "scheduler_timesteps": [1000.0, 820.0, 610.0, 340.0, 120.0],
        "fallback_count": 1,
        "overlap_count": 1,
    }

    def handler(request: httpx.Request) -> httpx.Response:
        return httpx.Response(
            200,
            content=b"mp4-bytes",
            headers={
                "X-Model": "MiniMax-H3",
                "X-LoRA": "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
                "X-E2E-Seconds": "33.182",
                "X-Text-Embed-Scale": "1.120",
                "X-Denoise-Trace": json.dumps(trace),
            },
        )

    plan = ShotPlan(
        prompt="rainy station",
        mode="i2v",
        first_frame=f1,
        last_frame=f2,
        guidance_scale=1.0,
        num_inference_steps=4,
    )
    settings = Settings(
        h3_provider="omni",
        h3_api_key="super-secret-token-must-not-leak",
        omni_base_url="http://omni.test",
        clips_dir=tmp_path / "clips",
    )
    client = OmniClient(settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    task_id = asyncio.run(client.create(plan, seed=2026))
    info = asyncio.run(client.query(task_id))

    assert info.audit is not None
    serialized = json.dumps(info.audit)
    assert "super-secret-token" not in serialized
    assert info.audit["seed"] == 2026
    assert info.audit["effective_params"]["lora"].endswith(".safetensors")
    assert info.audit["denoise_trace"]["transformer_calls"] == 5
    assert [a["role"] for a in info.audit["assets"]] == ["first_frame", "last_frame"]


def test_omni_client_sends_ref2va_multipart_images(tmp_path: Path):
    r1 = _img(tmp_path / "actor_front.png")
    r2 = _img(tmp_path / "scene_alley.png")
    seen_body: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        seen_body["raw"] = request.content.decode("utf-8", errors="replace")
        return httpx.Response(
            200,
            content=b"ref2va-mp4",
            headers={
                "X-Model": "MiniMax-H3",
                "X-Task-Mode": "ref2va",
                "X-Reference-Count": "2",
                "X-E2E-Seconds": "29.100",
            },
        )

    plan = ShotPlan(prompt="actor walks through alley", mode="r2v", reference_images=[r1, r2])
    settings = Settings(h3_provider="omni", omni_base_url="http://omni.test", clips_dir=tmp_path / "clips")
    client = OmniClient(settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    task_id = asyncio.run(client.create(plan, seed=77))
    info = asyncio.run(client.query(task_id))

    assert "name=\"reference_images\"; filename=\"actor_front.png\"" in seen_body["raw"]
    assert "name=\"reference_images\"; filename=\"scene_alley.png\"" in seen_body["raw"]
    assert info.audit["effective_params"]["task"] == "ref2va"
    assert info.audit["effective_params"]["reference_count"] == 2
    assert info.usage["input_image_count"] == 2


def test_frame_level_review_record_and_budget_ledger():
    report = ShotQualityReport(
        clip_path="shot2.mp4",
        name="take1",
        passed=True,
        video_duration_s=6.0,
        audio_duration_s=6.0,
        width=1344,
        height=768,
        mean_luma=115.0,
        motion_score=4.2,
        av_sync_drift_s=0.02,
        contact_sheet_path="sheet.png",
        seam_psnr_db=22.1,
    )
    graded = grade(report, None, require_seam=True, seam_db=25.0)
    issue = FrameIssue(
        start_frame=68,
        end_frame=74,
        dimension="lighting",
        evidence="Aligned luma jumped +44.2 around frame 70 before train headlight cue (frame 96).",
        repair_action="Shift lighting cue to frame 96 or split shot at frame 72.",
        correction="lighting",
    )
    record = build_review_record(
        graded,
        shot_index=2,
        total_frames=144,
        frame_issues=[issue],
        max_retakes=3,
        retakes_used=1,
        unit_cost_usd=0.18,
        before_after={"before_take": "take1", "after_take": "take2", "luma_jump_delta": -31.5},
    )
    assert record["eligible"] is False
    assert record["can_retry"] is True
    assert record["budget"]["retakes_remaining"] == 2
    assert record["budget"]["spent_cost_usd"] == pytest.approx(0.36)
    assert record["frame_issues"][0]["start_frame"] == 68
    assert record["frame_issues"][0]["end_frame"] == 74
    assert record["before_after"]["after_take"] == "take2"
