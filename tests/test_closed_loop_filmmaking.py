"""End-to-end tests for the Issue #11 closed-loop AI filmmaking system."""

from __future__ import annotations

import asyncio
import json
import math
import subprocess
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image

from realizer import film
from realizer.cinematography import (
    LightSource,
    LightingPlan,
    evaluate_lighting_at,
    infer_lighting_plan,
    plan_camera_trajectory,
    planned_luma_allowance,
)
from realizer.config import Settings
from realizer.context_ir import compile_project_shot
from realizer.feedback import analyze_take, plan_structured_repair
from realizer.film_project import Camera, Project
from realizer.film_review import FrameIssue
from realizer.h3 import OmniClient
from realizer.media import ffmpeg_path
from realizer.memory import FilmMemory
from realizer.studio import ShotQualityReport
from realizer.world import ShotPlan


def _make_img(path: Path, color: tuple[int, int, int] = (90, 110, 130)) -> Path:
    Image.new("RGB", (128, 72), color).save(path)
    return path


def _make_smooth_mp4(path: Path, duration: int = 2, color: str = "0x405568") -> Path:
    subprocess.run(
        [
            ffmpeg_path(),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            f"color=c={color}:s=240x136:r=24:d={duration},geq=r='clip(70+25*sin(X/24+T*1.2),0,255)':g='clip(90+25*sin(X/24+T*1.2),0,255)':b='clip(115+25*cos(Y/20+T*0.8),0,255)'",
            "-f",
            "lavfi",
            "-i",
            f"sine=frequency=440:duration={duration}",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
    )
    return path


def _make_flicker_mp4(path: Path) -> Path:
    subprocess.run(
        [
            ffmpeg_path(),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x101010:s=240x136:r=24:d=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=0xF5F5F5:s=240x136:r=24:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(path),
        ],
        check=True,
    )
    return path


def test_film_memory_persists_and_bundles_references(tmp_path: Path):
    p1 = _make_img(tmp_path / "lin_front.png", (120, 90, 80))
    costume = _make_img(tmp_path / "coat.png", (30, 30, 35))
    scene_ref = _make_img(tmp_path / "station.png", (40, 60, 85))
    solo_kf = _make_img(tmp_path / "shot1_solo.jpg", (110, 95, 85))
    group_kf = _make_img(tmp_path / "shot2_group.jpg", (100, 100, 100))

    proj = Project.model_validate(
        {
            "title": "Memory Test",
            "actors": {
                "Lin": {
                    "appearance": "black trench coat",
                    "portraits": [str(p1)],
                    "costume_reference": {"image": str(costume)},
                },
                "Chen": {"appearance": "gray jacket"},
            },
            "scenes": {"station": {"title": "Station", "setting": "rainy platform", "room_tone": "rain"}},
            "scene_references": {"station": {"image": str(scene_ref)}},
            "shots": [{"scene": "station", "cast": {"Lin": {}}, "prompt": "Lin waits"}],
        }
    )

    mem = FilmMemory.from_project(proj)
    mem.characters.record_approved_shot("Lin", shot_index=1, scene="station", keyframe=solo_kf, is_solo=True, gaze="right")
    mem.characters.record_approved_shot("Lin", shot_index=2, scene="station", keyframe=group_kf, is_solo=False)
    mem.scenes.record_approved_shot("station", shot_index=1, last_frame=solo_kf, mean_luma=95.0)

    # Group keyframe must NOT be promoted into approved_keyframes
    assert mem.characters.get("Lin").approved_keyframes == [str(solo_kf)]
    refs = mem.bundle_shot_references(["Lin"], "station", max_total=9)
    assert refs == [str(p1), str(costume), str(solo_kf), str(scene_ref)]
    assert mem.scenes.latest_frame("station") == str(solo_kf)

    saved = mem.save(tmp_path / "memory.json")
    reloaded = FilmMemory.load(saved)
    assert reloaded.model_dump() == mem.model_dump()


def test_camera_trajectory_and_lighting_planner(tmp_path: Path):
    cam = Camera(lens_mm=85, start=(0, -4.5, 1.65), end=(0, -2.8, 1.65), target=(0, 0, 1.5), movement="dolly_in")
    traj = plan_camera_trajectory("S012", cam, duration=6.0, fps=24, width=1344, height=768, aperture=2.0)
    assert traj.total_frames == 144
    assert len(traj.frames) == 144
    assert traj.terminal_check["passed"] is True
    assert traj.frames[0].focus_distance_m > traj.frames[-1].focus_distance_m

    # Verify orthonormality of R_t in T_t = [R_t | p_t; 0 | 1]
    mat = np.array(traj.frames[72].extrinsics_c2w, dtype=float)
    rot = mat[:3, :3]
    assert np.allclose(rot.T @ rot, np.eye(3), atol=1e-4)
    assert math.isclose(float(np.linalg.det(rot)), 1.0, abs_tol=1e-4)

    # Unsafe terminal distance triggers warning
    too_close = Camera(lens_mm=85, start=(0, -3.0, 1.5), end=(0, -0.2, 1.5), target=(0, 0, 1.5))
    bad_traj = plan_camera_trajectory("S013", too_close, duration=4.0)
    assert bad_traj.terminal_check["passed"] is False

    # Lighting planner evaluates dynamic headlight sweep & grants luma allowance
    light_plan = LightingPlan(
        shot_id="S012",
        duration_s=6.0,
        ambient_kelvin=6500,
        sources=[
            LightSource(
                light_id="train_headlight",
                temperature_k=3200,
                position_start=(12, 2, 30),
                position_end=(3, 2, 4),
                intensity_curve=[(0.0, 0.05), (2.0, 0.25), (4.0, 0.75), (6.0, 1.0)],
            )
        ],
    )
    t0 = evaluate_lighting_at(light_plan, 0.0)
    t6 = evaluate_lighting_at(light_plan, 6.0)
    assert t6["key_intensity"] > t0["key_intensity"]
    assert t6["effective_kelvin"] < t0["effective_kelvin"]  # shifts warmer as 3200K headlight approaches
    assert planned_luma_allowance(light_plan, 48, 120) > 15.0

    # Static lighting grants zero extra allowance
    flat = infer_lighting_plan("S001", "even soft studio light", duration=5.0)
    assert planned_luma_allowance(flat, 0, 120) == 0.0


def test_context_ir_bridge_and_omni_l3_forwarding(tmp_path: Path):
    portrait = _make_img(tmp_path / "actor.png")
    set_ref = _make_img(tmp_path / "set.png")
    proj = Project.model_validate(
        {
            "title": "IR Bridge",
            "actors": {"Lin": {"appearance": "dark wool coat", "portraits": [str(portrait)]}},
            "scenes": {"tram": {"title": "Tram", "setting": "warm vintage tram", "room_tone": "rain"}},
            "scene_references": {"tram": {"image": str(set_ref)}},
            "shots": [
                {
                    "scene": "tram",
                    "cast": {"Lin": {}},
                    "prompt": "Lin looks out the rain-streaked window",
                    "lighting": "warm tungsten key sweeping across face",
                    "dialogue": [{"actor": "Lin", "text": "你终于来了"}],
                    "camera": {"lens_mm": 85, "movement": "[Static]"},
                }
            ],
        }
    )
    mem = FilmMemory.from_project(proj)
    ctx = compile_project_shot(proj, 1, memory=mem, provider="omni", enable_ref2va=True, enable_l3_schedule=True)
    plan = ctx.compiled.plan
    assert plan.mode == "r2v"
    assert plan.reference_images == [str(portrait), str(set_ref)]
    assert plan.text_embed_scale == 1.08
    assert plan.prompt_blend_mode == "blend"
    assert plan.prompt_base_weight == 0.5
    assert len(plan.prompt_schedule) == 2
    assert plan.guidance_scale is None  # 4-step FastH3 Turbo avoids destructive high CFG

    # Verify OmniClient forwards all L3 fields + Ref2VA multipart images
    seen: dict[str, str] = {}

    def handler(req: httpx.Request) -> httpx.Response:
        seen["raw"] = req.content.decode("utf-8", errors="replace")
        return httpx.Response(
            200,
            content=b"fake-mp4",
            headers={
                "X-Task-Mode": "ref2va",
                "X-Reference-Count": "2",
                "X-Text-Embed-Scale": "1.080",
            },
        )

    settings = Settings(h3_provider="omni", omni_base_url="http://omni.test", data_dir=str(tmp_path / "cache"))
    client = OmniClient(settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    tid = asyncio.run(client.create(plan, seed=101))
    info = asyncio.run(client.query(tid))
    assert '"text_embed_scale": 1.08' in seen["raw"]
    assert '"prompt_blend_mode": "blend"' in seen["raw"]
    assert '"prompt_base_weight": 0.5' in seen["raw"]
    assert info.audit["requested_params"]["text_embed_scale"] == 1.08
    assert info.audit["effective_params"]["task"] == "ref2va"


def test_structured_repair_and_closed_loop_produce_end_to_end(tmp_path: Path, monkeypatch):
    portrait = _make_img(tmp_path / "lead.png", (120, 85, 70))
    station = _make_img(tmp_path / "station.png", (45, 65, 90))
    flicker_clip = _make_flicker_mp4(tmp_path / "flicker.mp4")
    smooth_clip = _make_smooth_mp4(tmp_path / "smooth.mp4", duration=2)

    # 1. Verify structured repair upgrades replace -> blend(0.5) and damps text_embed_scale
    bad_plan = ShotPlan(
        prompt="rainy station",
        mode="r2v",
        reference_images=[str(portrait)],
        flow_shift=6.0,
        text_embed_scale=1.12,
        prompt_blend_mode="replace",
        prompt_base_weight=0.0,
        prompt_schedule=[{"start": 0.0, "end": 1.0, "prompt": "detail"}],
    )
    issue = FrameIssue(
        start_frame=20,
        end_frame=24,
        dimension="lighting",
        evidence="abrupt luma spike",
        repair_action="stabilize blend",
        correction="lighting",
    )
    repaired, decision = plan_structured_repair(
        bad_plan, [issue], provider="omni", max_retakes=2, retakes_used=0
    )
    assert decision.action == "retake_with_repair"
    assert repaired.prompt_blend_mode == "blend"
    assert repaired.prompt_base_weight == 0.5
    assert repaired.text_embed_scale == 1.0
    assert "prompt_blend_mode" in decision.parameter_changes

    # 2. Verify analyze_take detects unplanned flash on flicker_clip
    rep = ShotQualityReport("t1", str(flicker_clip), None, 240, 136, 2.0, 2.0, 0.0, 120.0, 4.0, None, True)
    diag = analyze_take(flicker_clip, rep, run_flow_qa=True, enforce_flow_gate=True)
    assert not diag.passed and diag.flow_qa is not None and not diag.flow_qa["passed"]
    assert diag.primary_correction in ("lighting", "physics")

    # 3. Full end-to-end film.produce() with OmniClient MockTransport:
    #    - Shot 1 take-01 returns flicker_clip -> rejected by optical-flow QA -> auto-retake repairs parameters
    #    - Shot 1 take-02 returns smooth_clip -> accepted with before/after proof + memory update
    #    - Shot 2 continues seamlessly from Shot 1's last frame (fl2va) and mixes into master.mp4!
    flicker_bytes = flicker_clip.read_bytes()
    smooth_bytes = smooth_clip.read_bytes()
    requests_seen: list[dict] = []

    def handler(req: httpx.Request) -> httpx.Response:
        body = req.content.decode("utf-8", errors="replace")
        idx = len(requests_seen)
        requests_seen.append({"idx": idx, "body": body})
        payload = flicker_bytes if idx == 0 else smooth_bytes
        trace = {"requested_steps": 4, "effective_steps": 5, "transformer_calls": 4, "blend_mode": "blend"}
        return httpx.Response(
            200,
            content=payload,
            headers={
                "X-Model": "MiniMax-H3",
                "X-LoRA": "minimax_h3_fl2v_turbo_4step_v1.0_768p_bf16.safetensors",
                "X-Task-Mode": "ref2va" if "reference_images" in body else "fl2va",
                "X-Reference-Count": "2" if "reference_images" in body else "0",
                "X-E2E-Seconds": "26.500",
                "X-Denoise-Trace": json.dumps(trace),
            },
        )

    orig_init = OmniClient.__init__

    def patched_init(self, settings, client=None):
        orig_init(self, settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    monkeypatch.setattr(film.OmniClient, "__init__", patched_init)

    proj = Project.model_validate(
        {
            "title": "Closed Loop Rain",
            "actors": {"Lin": {"appearance": "black coat", "portraits": [str(portrait)]}},
            "scenes": {"station": {"title": "Station", "setting": "rainy midnight platform", "room_tone": "rain"}},
            "scene_references": {"station": {"image": str(station)}},
            "shots": [
                {
                    "scene": "station",
                    "cast": {"Lin": {}},
                    "prompt": "Lin stands on rainy platform",
                    "lighting": "cool night ambient",
                    "takes": 1,
                    "retakes": 2,
                    "threshold": 30,
                    "camera": {"lens_mm": 85, "movement": "[Static]"},
                },
                {
                    "scene": "station",
                    "cast": {"Lin": {}},
                    "prompt": "Lin turns slowly toward approaching lights",
                    "continue_previous": True,
                    "takes": 1,
                    "retakes": 1,
                    "threshold": 30,
                    "camera": {"lens_mm": 35, "movement": "[Push in]"},
                },
            ],
        }
    )

    out = tmp_path / "closed_loop_film"
    settings = Settings(h3_provider="omni", omni_base_url="http://omni.test", seam_psnr_warn=0.0)
    master = asyncio.run(film.produce(proj, out, settings, strict_audit=False, flow_qa=True))

    assert master.is_file()
    assert (out / "memory.json").is_file()
    assert (out / "shot-001" / "camera_trajectory.json").is_file()
    assert (out / "shot-001" / "lighting_plan.json").is_file()

    rep_data = json.loads((out / "report.json").read_text())
    assert rep_data["status"] == "complete"
    assert "table_read" in rep_data
    assert rep_data["shots"][0]["context_ir"]["mode"] == "r2v"
    assert rep_data["shots"][1]["context_ir"]["mode"] == "i2v"

    # Shot 1 had 2 takes: take-01 rejected by optical-flow QA, take-02 repaired & selected!
    s1_takes = rep_data["shots"][0]["takes"]
    assert len(s1_takes) == 2
    assert s1_takes[0]["status"] == "rejected"
    assert s1_takes[0]["flow_qa"]["passed"] is False
    assert s1_takes[0]["audit"]["denoise_trace"]["transformer_calls"] == 4
    assert s1_takes[1]["status"] == "selected"
    assert s1_takes[1]["revised_from"] == "take-01"
    assert s1_takes[1]["repair"]["action"] == "retake_with_repair"
    ba = s1_takes[1]["review_record"]["before_after"]
    assert ba["improved"] is True
    assert ba["before_max_luma_spike"] > 100.0
    assert ba["after_max_luma_spike"] < 20.0

    # Verify strict_audit rejects a project with crew errors before burning compute
    bad_proj = Project.model_validate(
        {
            "title": "Bad Crew",
            "shots": [{"prompt": "[Push in] [Pull out] conflicting moves"}],
        }
    )
    with pytest.raises(ValueError, match="table read failed"):
        asyncio.run(film.produce(bad_proj, tmp_path / "blocked", settings, strict_audit=True))
    assert not (tmp_path / "blocked").exists()


def test_planned_lighting_ramp_suppresses_false_flicker_and_finish_hook(tmp_path: Path):
    from realizer.film_edit import Finish

    # 1. Create a video with a moderate planned brightness ramp (~30 luma jump at t=1s)
    ramp_mp4 = tmp_path / "ramp.mp4"
    subprocess.run(
        [
            ffmpeg_path(),
            "-y",
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x303030:s=240x136:r=24:d=1",
            "-f",
            "lavfi",
            "-i",
            "color=c=0x505050:s=240x136:r=24:d=1",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=2",
            "-filter_complex",
            "[0:v][1:v]concat=n=2:v=1:a=0[v]",
            "-map",
            "[v]",
            "-map",
            "2:a",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            "-c:a",
            "aac",
            "-shortest",
            str(ramp_mp4),
        ],
        check=True,
    )
    rep = ShotQualityReport("ramp", str(ramp_mp4), None, 240, 136, 2.0, 2.0, 0.0, 64.0, 4.0, None, True)
    # Without a lighting plan -> flagged as flicker (>14 luma spike)
    diag_unplanned = analyze_take(ramp_mp4, rep, run_flow_qa=True, enforce_flow_gate=True)
    assert not diag_unplanned.passed

    # With a matching LightingPlan ramping key light 0.1 -> 0.9 -> suppressed as planned transition!
    lplan = LightingPlan(
        shot_id="S012",
        duration_s=2.0,
        sources=[
            LightSource(
                light_id="headlight",
                temperature_k=3200,
                intensity_curve=[(0.0, 0.1), (0.8, 0.15), (1.2, 0.9), (2.0, 0.9)],
            )
        ],
    )
    diag_planned = analyze_take(ramp_mp4, rep, lighting_plan=lplan, run_flow_qa=True, enforce_flow_gate=True)
    assert diag_planned.passed
    assert len(diag_planned.suppressed_planned_transitions) >= 1

    # 2. Verify film.produce(..., finish_settings=...) automatically delivers finished film.mp4
    smooth = _make_smooth_mp4(tmp_path / "s.mp4", duration=2)
    proj = Project.model_validate(
        {
            "title": "Finished Film",
            "shots": [
                {"prompt": "opening", "sources": [str(smooth)], "threshold": 20},
                {"prompt": "ending", "sources": [str(smooth)], "threshold": 20},
            ],
        }
    )
    out = tmp_path / "finished_run"
    master = asyncio.run(
        film.produce(
            proj,
            out,
            Settings(h3_provider="mock"),
            finish_settings=Finish(titles=False, transition="cut", grade="amber", smart_trim=True, j_l_cut_s=-0.3),
        )
    )
    assert master.is_file()
    assert (out / "final" / "film.mp4").is_file()
    rep_json = json.loads((out / "report.json").read_text())
    assert rep_json["status"] == "complete"
    assert "finish" in rep_json and rep_json["finish"]["frames"] > 0


def test_optical_flow_decode_error_fails_closed(tmp_path: Path):
    """Regression: optical-flow decode errors must reject unverifiable takes when enforced."""
    corrupt = tmp_path / "corrupt.mp4"
    corrupt.write_bytes(b"\x00" * 2048)  # >1024B .mp4, invalid container -> ffmpeg decode fails
    rep = ShotQualityReport("t1", str(corrupt), None, 240, 136, 5.0, 5.0, 0.0, 110.0, 3.0, None, True)

    diag = analyze_take(corrupt, rep, run_flow_qa=True, enforce_flow_gate=True)
    assert diag.flow_qa is not None
    assert diag.flow_qa["method"] == "error"
    assert diag.flow_qa["passed"] is False
    assert diag.passed is False
    assert diag.primary_correction == "physics"
    assert any("unable to decode" in n for n in diag.failure_notes)
    assert len(diag.frame_issues) == 1


def test_effective_render_spec_and_flow_shift_override_preserved(tmp_path: Path, monkeypatch):
    """Regression: camera/lighting plans use effective clamped duration & portrait dimensions,
    and explicit REALIZER_OMNI_FLOW_SHIFT overrides are preserved end-to-end."""
    smooth = _make_smooth_mp4(tmp_path / "smooth.mp4", duration=2)
    smooth_bytes = smooth.read_bytes()
    captured: list[str] = []

    def handler(req: httpx.Request) -> httpx.Response:
        captured.append(req.content.decode("utf-8", errors="replace"))
        return httpx.Response(200, content=smooth_bytes, headers={"X-Task-Mode": "t2va"})

    orig_init = OmniClient.__init__

    def patched_init(self, settings, client=None):
        orig_init(self, settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    monkeypatch.setattr(film.OmniClient, "__init__", patched_init)

    proj = Project.model_validate(
        {
            "title": "Portrait Override",
            "shots": [
                {
                    "prompt": "Portrait night walk",
                    "duration": 4,  # Omni clamps 4s -> 5s (120 frames)
                    "takes": 1,
                    "retakes": 0,
                    "threshold": 20,
                    "camera": {"lens_mm": 50, "movement": "[Push in]"},
                }
            ],
        }
    )
    settings = Settings(
        h3_provider="omni",
        omni_base_url="http://omni.test",
        h3_resolution="768P",
        h3_ratio="9:16",  # Portrait -> 768x1344
        omni_flow_shift=7.5,  # Explicit override must not be clobbered by 5.5
    )
    out = tmp_path / "portrait_run"
    master = asyncio.run(film.produce(proj, out, settings, flow_qa=False))
    assert master.is_file()

    # Verify exported camera_trajectory.json & lighting_plan.json match effective 5s @ 768x1344
    cam_data = json.loads((out / "shot-001" / "camera_trajectory.json").read_text())
    light_data = json.loads((out / "shot-001" / "lighting_plan.json").read_text())
    assert cam_data["duration_s"] == 5.0
    assert cam_data["total_frames"] == 120
    assert len(cam_data["frames"]) == 120
    assert cam_data["intrinsics"]["width"] == 768
    assert cam_data["intrinsics"]["height"] == 1344
    assert light_data["duration_s"] == 5.0

    # Verify explicit flow_shift=7.5 was actually sent to Omni AND matches report.json
    assert "flow_shift=7.5" in captured[0]
    assert "width=768" in captured[0]
    assert "height=1344" in captured[0]
    rep = json.loads((out / "report.json").read_text())
    assert rep["flow_shift"] == 7.5
    assert rep["shots"][0]["plan"]["flow_shift"] == 7.5
    assert rep["shots"][0]["plan"]["duration"] == 5
    assert rep["shots"][0]["context_ir"]["effective_flow_shift"] == 7.5
    assert rep["shots"][0]["context_ir"]["effective_resolution"] == [768, 1344]
    assert rep["shots"][0]["takes"][0]["effective_params"]["flow_shift"] == 7.5


def test_repair_planner_respects_ref2va_flag_and_per_actor_cap(tmp_path: Path, monkeypatch):
    """Regression: identity repairs must honor enable_ref2va=False and enforce max_per_actor=2 on omni."""
    p1 = _make_img(tmp_path / "p1.png", (100, 90, 80))
    p2 = _make_img(tmp_path / "p2.png", (110, 90, 80))
    costume = _make_img(tmp_path / "coat.png", (30, 30, 30))
    kf1 = _make_img(tmp_path / "kf1.jpg", (95, 85, 75))
    scene_ref = _make_img(tmp_path / "scene.png", (40, 60, 80))

    proj = Project.model_validate(
        {
            "title": "Ref Constraints",
            "actors": {
                "Lin": {
                    "appearance": "coat",
                    "portraits": [str(p1), str(p2)],
                    "costume_reference": {"image": str(costume)},
                }
            },
            "scenes": {"alley": {"title": "Alley", "setting": "rainy alley"}},
            "scene_references": {"alley": {"image": str(scene_ref)}},
            "shots": [
                {
                    "scene": "alley",
                    "cast": {"Lin": {}},
                    "prompt": "Lin looks up",
                    "takes": 1,
                    "retakes": 1,
                    "threshold": 80,
                }
            ],
        }
    )
    mem = FilmMemory.from_project(proj)
    mem.characters.record_approved_shot("Lin", shot_index=1, scene="alley", keyframe=kf1, is_solo=True)

    base_t2v = ShotPlan(prompt="Lin looks up", mode="t2v")
    id_issue = FrameIssue(
        start_frame=0,
        end_frame=24,
        dimension="identity",
        evidence="face drift",
        repair_action="refresh identity refs",
        correction="identity",
    )

    # 1. enable_ref2va=False must NOT switch mode to r2v or attach reference_images
    repaired_no_r2v, dec_no_r2v = plan_structured_repair(
        base_t2v,
        [id_issue],
        provider="omni",
        memory=mem,
        actor_names=["Lin"],
        scene_id="alley",
        max_retakes=1,
        retakes_used=0,
        enable_ref2va=False,
    )
    assert dec_no_r2v.action == "retake_with_repair"
    assert repaired_no_r2v.mode == "t2v"
    assert repaired_no_r2v.reference_images == []
    assert "reference_images" not in dec_no_r2v.parameter_changes

    # 2. enable_ref2va=True on omni must enforce max_per_actor=2 (2 actor refs + 1 scene ref = 3, NOT 4)
    repaired_r2v, dec_r2v = plan_structured_repair(
        base_t2v,
        [id_issue],
        provider="omni",
        memory=mem,
        actor_names=["Lin"],
        scene_id="alley",
        max_retakes=1,
        retakes_used=0,
        enable_ref2va=True,
    )
    assert repaired_r2v.mode == "r2v"
    assert repaired_r2v.reference_images == [str(p1), str(p2), str(scene_ref)]
    assert len(repaired_r2v.reference_images) == 3

    # 3. End-to-end produce(..., enable_ref2va=False) keeps retakes in t2v even on identity rejection
    plans_seen: list[ShotPlan] = []
    scores = iter([40.0, 95.0])

    async def fake_create(self, plan, *, seed):
        plans_seen.append(plan)
        return str(seed)

    async def fake_wait(self, task):
        from realizer.h3 import TaskInfo

        return TaskInfo(task, "succeeded", url=task)

    async def fake_download(self, url, path):
        path.write_text(url)
        return path

    async def fake_review(*args):
        from realizer.film_review import VisionReview

        s = next(scores)
        return VisionReview(
            identity=s,
            physics=95,
            acting=95,
            framing=95,
            continuity=None,
            reason="check",
            correction="identity" if s < 80 else None,
        )

    monkeypatch.setattr(film.OmniClient, "create", fake_create)
    monkeypatch.setattr(film.OmniClient, "wait", fake_wait)
    monkeypatch.setattr(film.OmniClient, "download", fake_download)
    monkeypatch.setattr(film, "review_frames", fake_review)
    monkeypatch.setattr(
        film,
        "inspect_clip",
        lambda path, **kw: ShotQualityReport("t", str(path), None, 320, 180, 5, 5, 0, 120, 6, None, True),
    )
    monkeypatch.setattr(film, "extract_last_frame", lambda clip, path: path)
    monkeypatch.setattr(film, "mix", lambda *args: {"frames": 120})

    out = tmp_path / "no_r2v_retake"
    settings = Settings(h3_provider="omni", llm_api_key="test")
    asyncio.run(film.produce(proj, out, settings, vision=True, enable_ref2va=False, flow_qa=False))
    assert len(plans_seen) == 2
    assert all(p.mode == "t2v" and p.reference_images == [] for p in plans_seen)


def test_downward_duration_clamping_validates_dialogue_and_regenerates_frame_targets(
    tmp_path: Path, monkeypatch
):
    """Regression: downward clamping (e.g. 15s -> 14s on omni) must reject out-of-range
    dialogue before GPU rendering and keep in-range dialogue frame targets within clamped frames."""
    omni_settings = Settings(h3_provider="omni", omni_base_url="http://omni.test")

    # 1. Valid 15s project with dialogue at 14.5s -> omni clamps 15s -> 14s (336 frames),
    #    so both compile_project_shot() and produce() must reject BEFORE any GPU request or dir creation.
    out_of_range_proj = Project.model_validate(
        {
            "title": "Clamped Dialogue OOB",
            "actors": {"Lin": {"appearance": "black coat"}},
            "shots": [
                {
                    "cast": {"Lin": {}},
                    "prompt": "Lin speaks near the very end",
                    "duration": 15,
                    "dialogue": [{"actor": "Lin", "text": "再见", "start": 14.5}],
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="dialogue start 14.5s exceeds effective clamped duration 14s"):
        compile_project_shot(out_of_range_proj, 1, provider="omni", settings=omni_settings)

    gpu_called = False

    async def fail_if_called(self, plan, *, seed=None):
        nonlocal gpu_called
        gpu_called = True
        raise AssertionError("GPU create() must not be called for invalid clamped dialogue")

    monkeypatch.setattr(film.OmniClient, "create", fail_if_called)
    blocked_out = tmp_path / "clamped_oob"
    with pytest.raises(ValueError, match="dialogue start 14.5s exceeds effective clamped duration 14s"):
        asyncio.run(film.produce(out_of_range_proj, blocked_out, omni_settings))
    assert not gpu_called
    assert not blocked_out.exists()

    # 2. Acoustics effect offset at 14.5s on a 15s omni shot is also rejected pre-render.
    oob_acoustics_proj = Project.model_validate(
        {
            "title": "Clamped Acoustics OOB",
            "shots": [
                {
                    "prompt": "Late knock",
                    "duration": 15,
                    "acoustics": {"effect": "knock", "offset": 14.5},
                }
            ],
        }
    )
    with pytest.raises(ValueError, match="acoustics effect offset 14.5s exceeds effective clamped duration 14s"):
        asyncio.run(film.produce(oob_acoustics_proj, tmp_path / "acoustics_oob", omni_settings))

    # 3. Valid 15s shot with dialogue at 13.5s -> clamps 15s -> 14s (336 frames, indices 0..335)
    #    and regenerates frame_targets strictly inside [0, 335].
    in_range_proj = Project.model_validate(
        {
            "title": "Clamped Dialogue In Range",
            "actors": {"Lin": {"appearance": "black coat"}},
            "shots": [
                {
                    "cast": {"Lin": {}},
                    "prompt": "Lin whispers before cut",
                    "duration": 15,
                    "dialogue": [{"actor": "Lin", "text": "你终于来了", "start": 13.5}],
                }
            ],
        }
    )
    ctx = compile_project_shot(in_range_proj, 1, provider="omni", settings=omni_settings)
    assert ctx.compiled.plan.duration == 14
    assert ctx.control_plan.duration == 14
    assert ctx.control_plan.total_frames == 336
    assert ctx.camera_trajectory.total_frames == 336
    assert ctx.lighting_plan.duration_s == 14.0
    assert len(ctx.compiled.frame_targets) == 1
    ft = ctx.compiled.frame_targets[0]
    assert ft["start_frame"] == 324
    assert ft["end_frame"] == 335
    assert ft["end_frame"] < ctx.camera_trajectory.total_frames



