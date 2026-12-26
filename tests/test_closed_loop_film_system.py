"""End-to-end tests for the Issue #11 Phase 2 closed-loop AI film production system:
- CharacterMemory & SceneMemory persistence and approved-only promotion
- Context IR film bridge (Ref2VA + L3 blend schedule + explicit fallback audit)
- FailureAnalyzer & multi-lever RepairPlanner
- Full film.produce() loop: Table Read audit, Ref2VA multipart upload, optical-flow
  flicker rejection -> automated cosine-blend repair -> before/after improvement ledger,
  cross-cut color continuity, X-Denoise-Trace audit, and --resume crash recovery.
"""

from __future__ import annotations

import asyncio
import json
import subprocess
from pathlib import Path

import httpx
import pytest
from PIL import Image
from pydantic import ValidationError

from realizer import film
from realizer.config import Settings
from realizer.context_ir import compile_project_shot, shot_to_control_plan
from realizer.feedback import (
    analyze_take_failure,
    apply_repair_to_plan,
    build_repair_plan,
    summarize_before_after,
)
from realizer.film_project import Project
from realizer.film_review import FrameIssue
from realizer.h3 import H3Error, OmniClient
from realizer.media import ffmpeg_path
from realizer.memory import FilmMemory
from realizer.studio import ShotQualityReport
from realizer.world import ShotPlan


def _make_img(path: Path, color: tuple[int, int, int] = (90, 110, 130)) -> Path:
    Image.new("RGB", (64, 64), color).save(path)
    return path


def _make_video(path: Path, *, flicker: bool = False, color: str = "0x405060", duration: int = 2) -> Path:
    ff = ffmpeg_path()
    if not flicker:
        subprocess.run(
            [
                ff, "-y", "-v", "error",
                "-f", "lavfi", "-i", f"color=c={color}:s=320x180:r=24:d={duration}",
                "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest",
                str(path),
            ],
            check=True,
        )
    else:
        subprocess.run(
            [
                ff, "-y", "-v", "error",
                "-f", "lavfi", "-i", "color=c=0x101010:s=320x180:r=24:d=1",
                "-f", "lavfi", "-i", "color=c=0xF5F5F5:s=320x180:r=24:d=1",
                "-f", "lavfi", "-i", "sine=frequency=440:duration=2",
                "-filter_complex", "[0:v][1:v]concat=n=2:v=1:a=0[v]",
                "-map", "[v]", "-map", "2:a",
                "-c:v", "libx264", "-pix_fmt", "yuv420p",
                "-c:a", "aac", "-shortest",
                str(path),
            ],
            check=True,
        )
    return path


def test_character_and_scene_memory_promotes_approved_and_persists(tmp_path: Path):
    portrait = _make_img(tmp_path / "lin_portrait.png", (120, 100, 90))
    costume = _make_img(tmp_path / "lin_coat.png", (30, 30, 35))
    station = _make_img(tmp_path / "station_set.png", (50, 70, 110))
    frame1 = _make_img(tmp_path / "shot1_last.png", (140, 110, 80))

    project = Project(
        title="Rain Memory",
        actors={
            "Lin": {
                "appearance": "woman with dark hair",
                "costume": "black trench coat",
                "portraits": [portrait],
                "costume_reference": {"image": costume},
            },
            "Chen": {"appearance": "man in grey scarf"},
        },
        scenes={"platform": {"title": "Platform", "setting": "wet midnight tram station"}},
        scene_references={"platform": {"image": station}},
        shots=[
            {
                "prompt": "Lin stands on the platform",
                "scene": "platform",
                "cast": {"Lin": {}},
                "axis_side": "left",
                "gaze": "right",
                "lighting": "cool 6500K rain ambient",
            },
            {
                "prompt": "Chen watches from across the tracks",
                "scene": "platform",
                "cast": {"Chen": {}},
                "axis_side": "right",
                "gaze": "left",
            },
        ],
    )

    mem = FilmMemory.from_project(project)
    bundle1 = mem.collect_ref2va_bundle(project.shots[0])
    assert bundle1 == [str(portrait), str(costume), str(station)]

    mem.record_approved_shot(1, project.shots[0], last_frame=frame1)
    assert mem.characters.records["Lin"].last_axis_side == "left"
    assert mem.characters.records["Lin"].last_gaze == "right"
    assert mem.characters.records["Lin"].approved_stills == [str(frame1)]
    assert mem.scenes.records["platform"].color_profile is not None
    assert mem.scenes.records["platform"].color_profile.color_temp_rb == pytest.approx(60.0)
    assert mem.scenes.previous_frame_for_scene("platform") == frame1

    mem_file = tmp_path / "memory.json"
    mem.save(mem_file)
    restored = FilmMemory.load(mem_file)
    assert restored.to_dict() == mem.to_dict()


def test_context_ir_film_bridge_routes_ref2va_and_validates_exclusivity(tmp_path: Path):
    p1 = _make_img(tmp_path / "p1.png")
    s1 = _make_img(tmp_path / "s1.png")

    # Mutual exclusion between first_frame anchor and use_ref2va
    with pytest.raises(ValidationError, match="cannot be combined"):
        Project(
            title="Conflict",
            actors={"Lin": {"appearance": "dark coat", "portraits": [p1]}},
            shots=[{"prompt": "walk", "cast": {"Lin": {}}, "first_frame": p1, "use_ref2va": True}],
        )

    project = Project(
        title="Bridge",
        actors={"Lin": {"appearance": "dark coat", "portraits": [p1]}},
        scenes={"alley": {"title": "Alley", "setting": "neon rain alley"}},
        scene_references={"alley": {"image": s1}},
        shots=[
            {
                "prompt": "Lin enters alley",
                "scene": "alley",
                "cast": {"Lin": {}},
                "use_ref2va": True,
                "prefer_schedule": True,
            },
            {
                "prompt": "Lin turns",
                "scene": "alley",
                "cast": {"Lin": {}},
                "continue_previous": True,
            },
        ],
    )
    mem = FilmMemory.from_project(project)
    ir = shot_to_control_plan(project, 1, memory=mem, prefer_ref2va=True)
    assert ir.shot_id == "S001" and ir.preferred_mode == "r2v"
    assert str(p1) in ir.reference_images and str(s1) in ir.reference_images

    _, compiled = compile_project_shot(
        project,
        1,
        provider="omni",
        settings=Settings(h3_provider="omni"),
        memory=mem,
        prefer_ref2va=True,
        prefer_schedule=True,
    )
    assert compiled.plan.mode == "r2v"
    assert compiled.plan.reference_images == [str(p1), str(s1)]
    assert compiled.plan.prompt_blend_mode == "blend"
    assert compiled.plan.prompt_base_weight == 0.5
    assert len(compiled.plan.prompt_schedule) == 2


def test_failure_analyzer_and_multi_lever_repair_planner_for_omni():
    base_plan = ShotPlan(
        prompt="rainy station shot",
        mode="i2v",
        first_frame="f.png",
        duration=5,
        prompt_schedule=[{"start": 0.0, "end": 1.0, "prompt": "detail"}],
    )
    rep = ShotQualityReport(
        clip_path="take1.mp4",
        name="take-01",
        passed=True,
        video_duration_s=5.0,
        audio_duration_s=5.0,
        width=1344,
        height=768,
        mean_luma=110.0,
        motion_score=4.0,
        av_sync_drift_s=0.01,
        contact_sheet_path="s.jpg",
        seam_psnr_db=31.0,
    )

    # 1. Physics / high warp error with schedule active -> drops destabilizing schedule + stabilizes blend
    flow_bad = {
        "passed": False,
        "mean_warp_error": 18.4,
        "max_luma_spike": 6.0,
        "frame_issues": [
            FrameIssue(
                start_frame=48,
                end_frame=60,
                dimension="physics",
                evidence="warp_err=18.4",
                repair_action="stabilize motion",
                correction="physics",
            )
        ],
    }
    diag = analyze_take_failure(
        shot_index=1,
        take_name="take-01",
        report=rep,
        graded={"eligible": False, "score": 52.0},
        total_frames=120,
        eligible=False,
        flow_check=flow_bad,
    )
    assert diag.primary_cause == "physics" and diag.frame_issues[0].start_frame == 48
    repair = build_repair_plan(diag, base_plan, provider="omni", max_retakes=2, retakes_used=0)
    assert repair.action == "retake_with_repair"
    assert repair.param_adjustments["prompt_schedule"] == []
    assert repair.param_adjustments["flow_shift"] == 5.5
    repaired_plan = apply_repair_to_plan(base_plan, repair)
    assert repaired_plan.prompt_schedule == []
    assert repaired_plan.flow_shift == 5.5
    assert "Preserve object shapes" in repaired_plan.prompt

    # 2. Lighting jump with empty schedule -> generates effective 2-stage schedule + cosine blend curve
    no_sched_plan = base_plan.model_copy(update={"prompt_schedule": []})
    diag_light = diag.model_copy(update={"primary_cause": "lighting"})
    repair_light = build_repair_plan(diag_light, no_sched_plan, provider="omni", max_retakes=2, retakes_used=0)
    assert repair_light.param_adjustments["prompt_blend_curve"] == "cosine"
    assert repair_light.param_adjustments["prompt_base_weight"] == 0.5
    assert len(repair_light.param_adjustments["prompt_schedule"]) == 2
    repaired_light = apply_repair_to_plan(no_sched_plan, repair_light)
    assert len(repaired_light.prompt_schedule) == 2
    assert repaired_light.prompt_schedule[0]["start"] == 0.0
    assert repaired_light.prompt_schedule[-1]["end"] == 1.0

    # 3. Budget exhausted -> action="none"
    repair_none = build_repair_plan(diag_light, base_plan, provider="omni", max_retakes=2, retakes_used=2)
    assert repair_none.action == "none" and repair_none.retakes_remaining == 0

    # 4. Before/after delta computation
    ba = summarize_before_after(
        {"name": "take-01", "eligible": False, "score": 52.0, "diagnosis": {"metrics": {"mean_warp_error": 18.4, "max_luma_spike": 40.0}}},
        {"name": "take-02", "eligible": True, "score": 84.0, "diagnosis": {"metrics": {"mean_warp_error": 4.2, "max_luma_spike": 1.0}}},
        cause="physics",
    )
    assert ba["improved"] is True
    assert ba["warp_error_delta"] == pytest.approx(-14.2)
    assert ba["luma_spike_delta"] == pytest.approx(-39.0)


def test_produce_end_to_end_ref2va_flow_qa_auto_repair_and_audit(tmp_path: Path, monkeypatch):
    portrait = _make_img(tmp_path / "lin.png", (100, 95, 90))
    station = _make_img(tmp_path / "station.png", (70, 85, 105))
    bad_clip = _make_video(tmp_path / "flicker.mp4", flicker=True)
    good_clip = _make_video(tmp_path / "smooth.mp4", flicker=False, color="0x485868")
    good_clip2 = _make_video(tmp_path / "smooth2.mp4", flicker=False, color="0x4A5A6A")

    bad_bytes = bad_clip.read_bytes()
    good_bytes = good_clip.read_bytes()
    good2_bytes = good_clip2.read_bytes()
    seen_requests: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="replace")
        seen_requests.append(body)
        call_no = len(seen_requests)
        if call_no == 1:
            content = bad_bytes
            mode, refs, curve = "ref2va", "2", "constant"
        elif call_no == 2:
            content = good_bytes
            mode, refs, curve = "ref2va", "2", "cosine"
        else:
            content = good2_bytes
            mode, refs, curve = "fl2va", "0", "constant"
        trace = {
            "requested_steps": 4,
            "effective_steps": 5,
            "transformer_calls": 4,
            "blend_mode": "blend",
            "blend_curve": curve,
            "base_weight": 0.5,
            "fallback_count": 0,
            "overlap_count": 0,
        }
        return httpx.Response(
            200,
            content=content,
            headers={
                "X-Model": "MiniMax-H3",
                "X-LoRA": "turbo_4step.safetensors",
                "X-Task-Mode": mode,
                "X-Reference-Count": refs,
                "X-Blend-Curve": curve,
                "X-E2E-Seconds": "27.500",
                "X-Denoise-Trace": json.dumps(trace),
            },
        )

    orig_init = OmniClient.__init__

    def patched_init(self, settings, client=None):
        orig_init(self, settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    monkeypatch.setattr(OmniClient, "__init__", patched_init)

    project = Project(
        title="Auto Loop Demo",
        actors={"Lin": {"appearance": "black trench coat", "portraits": [portrait]}},
        scenes={"platform": {"title": "Platform", "setting": "rainy night platform", "room_tone": "rain"}},
        scene_references={"platform": {"image": station}},
        shots=[
            {
                "prompt": "Lin waits at the rainy platform",
                "scene": "platform",
                "cast": {"Lin": {}},
                "use_ref2va": True,
                "takes": 1,
                "retakes": 1,
                "threshold": 10,
                "allow_static": True,
                "max_warp_error": 12.0,
            },
            {
                "prompt": "Lin slowly turns toward the tram light",
                "scene": "platform",
                "cast": {"Lin": {}},
                "continue_previous": True,
                "prefer_schedule": True,
                "check_color_continuity": True,
                "takes": 1,
                "retakes": 0,
                "threshold": 10,
                "allow_static": True,
            },
        ],
    )
    out = tmp_path / "prod"
    settings = Settings(h3_provider="omni", omni_base_url="http://omni.test", seam_psnr_warn=5.0)
    master = asyncio.run(film.produce(project, out, settings, auto_flow_qa=True))
    assert master.is_file()
    assert len(seen_requests) == 3

    # Request 1 & 2 sent Ref2VA multipart images; Request 2 applied cosine repair curve + effective schedule!
    assert 'name="reference_images"; filename="lin.png"' in seen_requests[0]
    assert 'name="reference_images"; filename="station.png"' in seen_requests[0]
    assert '"prompt_blend_curve": "cosine"' in seen_requests[1]
    assert '"prompt_schedule": [' in seen_requests[1]
    # Request 3 sent fl2va first_frame + L3 blend prompt_schedule
    assert 'name="input_reference"; filename="selected-last.jpg"' in seen_requests[2]
    assert '"prompt_schedule":' in seen_requests[2]

    rep = json.loads((out / "report.json").read_text())
    assert rep["status"] == "complete"
    assert rep["table_read"]["passed"] is True
    shot1 = rep["shots"][0]
    assert shot1["plan"]["mode"] == "r2v"
    assert shot1["takes"][0]["status"] == "rejected"
    assert shot1["takes"][0]["optical_flow"]["passed"] is False
    assert shot1["takes"][0]["audit"]["denoise_trace"]["transformer_calls"] == 4
    assert shot1["selected"] == "take-02"
    assert shot1["before_after"]["improved"] is True
    assert shot1["before_after"]["luma_spike_delta"] < 0
    assert shot1["takes"][1]["review_record"]["budget"]["retakes_used"] == 1

    shot2 = rep["shots"][1]
    assert shot2["plan"]["mode"] == "i2v"
    assert shot2["takes"][0]["color_continuity"]["passed"] is True
    assert (out / "memory.json").is_file()
    mem = FilmMemory.load(out / "memory.json")
    assert mem.scenes.records["platform"].approved_shots == [1, 2]


def test_strict_audit_blocks_broken_eyeline_script(tmp_path: Path):
    project = Project(
        title="Broken Eyeline",
        actors={"A": {"appearance": "coat"}, "B": {"appearance": "scarf"}},
        scenes={"cafe": {"title": "Cafe", "setting": "quiet cafe"}},
        shots=[
            {"prompt": "A speaks", "scene": "cafe", "cast": {"A": {}}, "gaze": "right"},
            {"prompt": "B replies", "scene": "cafe", "cast": {"B": {}}, "gaze": "right"},
        ],
    )
    out = tmp_path / "blocked"
    with pytest.raises(ValueError, match="pre-shoot table read failed"):
        asyncio.run(film.produce(project, out, Settings(h3_provider="mock"), strict_audit=True))
    assert not out.exists()


def test_produce_resume_skips_completed_shots_and_restores_memory(tmp_path: Path, monkeypatch):
    good = _make_video(tmp_path / "ok.mp4", flicker=False, duration=1)
    created_shots: list[tuple[int, str | None]] = []
    fail_once = {"armed": True}

    async def fake_create(self, plan, *, seed):
        created_shots.append((seed, plan.first_frame))
        if seed >= 1012 and fail_once["armed"]:
            fail_once["armed"] = False
            raise H3Error("transient gpu error", uncertain=False)
        return str(seed)

    async def fake_wait(self, task):
        from realizer.h3 import TaskInfo

        return TaskInfo(task, "succeeded", url=f"file://{good}")

    monkeypatch.setattr(film.MockH3, "create", fake_create)
    monkeypatch.setattr(film.MockH3, "wait", fake_wait)

    project = Project(
        title="Resume Test",
        seed=1000,
        scenes={"hall": {"title": "Hall", "setting": "dark hall"}},
        shots=[
            {"prompt": "shot one", "scene": "hall", "takes": 1, "allow_static": True, "threshold": 10},
            {"prompt": "shot two", "scene": "hall", "continue_previous": True, "takes": 1, "allow_static": True, "threshold": 10},
            {"prompt": "shot three", "scene": "hall", "continue_previous": True, "takes": 1, "allow_static": True, "threshold": 10},
        ],
    )
    out = tmp_path / "resumable"
    with pytest.raises(H3Error, match="transient gpu error"):
        asyncio.run(film.produce(project, out, Settings(h3_provider="mock")))
    assert len(created_shots) == 2  # shot 1 succeeded, shot 2 failed

    # Resume must NOT regenerate shot 1, must advance shot 2 seed (1013, not 1012), and finish shots 2 & 3
    master = asyncio.run(film.produce(project, out, Settings(h3_provider="mock"), resume=True))
    assert master.is_file()
    assert len(created_shots) == 4  # 2 earlier + shot 2 retry + shot 3 (shot 1 skipped!)
    assert created_shots[2][0] == 1013  # advanced past failed seed 1012
    assert created_shots[2][1] == str(out / "shot-001/selected-last.jpg")
    rep = json.loads((out / "report.json").read_text())
    assert rep["status"] == "complete"
    assert rep["resumed"] is True
    assert rep["shots"][0]["reused"] is True
    assert rep["shots"][1].get("reused") is None
    assert [t["status"] for t in rep["shots"][1]["takes"]] == ["failed", "selected"]


def test_context_ir_prioritizes_explicit_refs_and_rejects_empty_ref2va(tmp_path: Path):
    # Create 9 memory refs across 3 actors (3 portraits each) + 2 explicit shot refs
    mem_imgs = [_make_img(tmp_path / f"mem_{i}.png") for i in range(9)]
    exp_imgs = [_make_img(tmp_path / f"exp_{i}.png") for i in range(2)]

    project = Project(
        title="Priority Test",
        actors={
            "A": {"appearance": "a", "portraits": mem_imgs[0:3]},
            "B": {"appearance": "b", "portraits": mem_imgs[3:6]},
            "C": {"appearance": "c", "portraits": mem_imgs[6:9]},
        },
        shots=[
            {
                "prompt": "group shot",
                "cast": {"A": {}, "B": {}, "C": {}},
                "reference_images": exp_imgs,
                "use_ref2va": True,
            }
        ],
    )
    mem = FilmMemory.from_project(project)
    _, compiled = compile_project_shot(
        project,
        1,
        provider="omni",
        settings=Settings(h3_provider="omni"),
        memory=mem,
        prefer_ref2va=True,
    )
    assert compiled.plan.mode == "r2v"
    assert len(compiled.plan.reference_images) == 9
    assert compiled.plan.reference_images[:2] == [str(exp_imgs[0]), str(exp_imgs[1])]
    assert any("prioritized 2 explicit reference_images" in msg for msg in compiled.dropped_or_adapted)

    # use_ref2va=True with zero available references must raise H3Error (no silent t2v downgrade)
    empty_proj = Project(
        title="No Refs",
        actors={"Solo": {"appearance": "coat"}},
        shots=[{"prompt": "solo", "cast": {"Solo": {}}, "use_ref2va": True}],
    )
    with pytest.raises(H3Error, match="requires at least one reference"):
        compile_project_shot(
            empty_proj,
            1,
            provider="omni",
            settings=Settings(h3_provider="omni"),
            memory=FilmMemory.from_project(empty_proj),
            prefer_ref2va=True,
        )


def test_resume_validates_project_settings_missing_clips_and_rebuilds_memory(tmp_path: Path, monkeypatch):
    good = _make_video(tmp_path / "ok.mp4", flicker=False, duration=1)
    created: list[int] = []

    async def fake_create(self, plan, *, seed):
        created.append(seed)
        return str(seed)

    async def fake_wait(self, task):
        from realizer.h3 import TaskInfo

        return TaskInfo(task, "succeeded", url=f"file://{good}")

    monkeypatch.setattr(film.MockH3, "create", fake_create)
    monkeypatch.setattr(film.MockH3, "wait", fake_wait)

    project = Project(
        title="Validated Resume",
        seed=500,
        actors={"Lin": {"appearance": "coat"}},
        scenes={"hall": {"title": "Hall", "setting": "dark hall"}},
        shots=[
            {"prompt": "shot one", "scene": "hall", "cast": {"Lin": {}}, "takes": 1, "allow_static": True, "threshold": 10},
            {"prompt": "shot two", "scene": "hall", "cast": {"Lin": {}}, "continue_previous": True, "takes": 1, "allow_static": True, "threshold": 10},
        ],
    )
    out = tmp_path / "val_resume"
    asyncio.run(film.produce(project, out, Settings(h3_provider="mock")))
    assert created == [500, 512]

    # Poison memory.json with a stale still to ensure resume rebuilds memory from verified selections only
    stale_mem = FilmMemory.load(out / "memory.json")
    stale_mem.characters.records["Lin"].approved_stills.append("/nonexistent/stale_still.jpg")
    stale_mem.save(out / "memory.json")

    # 1. Delete shot-002 clip -> only shot 1 reused, shot 2 regenerated, stale still purged
    Path(out / "shot-002/take-01.mp4").unlink()
    created.clear()
    asyncio.run(film.produce(project, out, Settings(h3_provider="mock"), resume=True))
    assert created == [512]
    rep = json.loads((out / "report.json").read_text())
    assert rep["shots"][0].get("reused") is True
    assert rep["shots"][1].get("reused") is None
    rebuilt_mem = FilmMemory.load(out / "memory.json")
    assert "/nonexistent/stale_still.jpg" not in rebuilt_mem.characters.records["Lin"].approved_stills

    # 2. Modify shot 1 prompt -> invalidates entire prefix, regenerates both shots fresh
    edited = Project.model_validate(
        {
            **project.model_dump(mode="json"),
            "shots": [
                {**project.model_dump(mode="json")["shots"][0], "prompt": "shot one rewritten"},
                project.model_dump(mode="json")["shots"][1],
            ],
        }
    )
    created.clear()
    asyncio.run(film.produce(edited, out, Settings(h3_provider="mock"), resume=True))
    assert created == [500, 512]
    rep2 = json.loads((out / "report.json").read_text())
    assert rep2["resumed"] is False
    assert all(not s.get("reused") for s in rep2["shots"])


def test_resume_preserves_budget_reconciles_submitted_and_blocks_uncertain(tmp_path: Path, monkeypatch):
    from realizer.h3 import TaskInfo
    from realizer.media import MediaError

    good = _make_video(tmp_path / "ok.mp4", flicker=False, duration=1)
    project = Project(
        title="Reconcile Test",
        seed=800,
        shots=[{"prompt": "one", "takes": 1, "retakes": 1, "allow_static": True, "threshold": 10}],
    )
    base_report = {
        "provider": "mock",
        "steps": None,
        "flow_shift": None,
        "vision_model": None,
        "project": project.model_dump(mode="json"),
        "status": "failed",
        "shots": [
            {
                "scene": None,
                "anchor_shot": None,
                "seed_base": 800,
                "takes": [],
            }
        ],
    }

    # Case A: uncertain take with no task_id -> must refuse to resubmit with 0 create() calls
    out_uncertain = tmp_path / "uncertain"
    (out_uncertain / "shot-001").mkdir(parents=True)
    r_unc = json.loads(json.dumps(base_report))
    r_unc["shots"][0]["takes"] = [{"name": "take-01", "seed": 800, "status": "uncertain", "error": "timeout"}]
    (out_uncertain / "report.json").write_text(json.dumps(r_unc))

    create_calls: list[int] = []

    async def spy_create(self, plan, *, seed):
        create_calls.append(seed)
        return f"task-{seed}"

    monkeypatch.setattr(film.MockH3, "create", spy_create)
    with pytest.raises(H3Error, match="unreconciled uncertain"):
        asyncio.run(film.produce(project, out_uncertain, Settings(h3_provider="mock"), resume=True))
    assert create_calls == []

    # Case B: submitted take that succeeded on backend -> reconciled & downloaded with 0 create() calls!
    out_sub = tmp_path / "submitted_ok"
    (out_sub / "shot-001").mkdir(parents=True)
    r_sub = json.loads(json.dumps(base_report))
    r_sub["shots"][0]["takes"] = [{"name": "take-01", "seed": 800, "task": "task-recovered", "status": "submitted"}]
    (out_sub / "report.json").write_text(json.dumps(r_sub))

    async def fake_query(self, task_id):
        assert task_id == "task-recovered"
        return TaskInfo(task_id, "succeeded", url=f"file://{good}")

    monkeypatch.setattr(film.MockH3, "query", fake_query)
    master = asyncio.run(film.produce(project, out_sub, Settings(h3_provider="mock"), resume=True))
    assert master.is_file()
    assert create_calls == []
    rep_sub = json.loads((out_sub / "report.json").read_text())
    assert rep_sub["shots"][0]["selected"] == "take-01"

    # Case C: budget already exhausted (2 rejected takes for takes=1, retakes=1) -> 0 create() calls!
    out_exhaust = tmp_path / "exhausted"
    (out_exhaust / "shot-001").mkdir(parents=True)
    r_exh = json.loads(json.dumps(base_report))
    r_exh["shots"][0]["takes"] = [
        {"name": "take-01", "seed": 800, "status": "rejected", "eligible": False, "score": 10},
        {"name": "take-02", "seed": 801, "status": "rejected", "eligible": False, "score": 12},
    ]
    (out_exhaust / "report.json").write_text(json.dumps(r_exh))
    with pytest.raises(MediaError, match="no eligible take"):
        asyncio.run(film.produce(project, out_exhaust, Settings(h3_provider="mock"), resume=True))
    assert create_calls == []


def test_color_continuity_exception_rejects_required_take_and_triggers_retake(tmp_path: Path, monkeypatch):
    good = _make_video(tmp_path / "ok.mp4", flicker=False, color="0x485868", duration=1)

    async def fake_create(self, plan, *, seed):
        return str(seed)

    async def fake_wait(self, task):
        from realizer.h3 import TaskInfo

        return TaskInfo(task, "succeeded", url=f"file://{good}")

    orig_color_check = film.color_continuity_check
    calls = {"n": 0}

    def flaky_color_check(prev_frame, curr_frame, **kw):
        calls["n"] += 1
        if calls["n"] == 1:
            raise OSError("corrupt decoded frame")
        return orig_color_check(prev_frame, curr_frame, **kw)

    monkeypatch.setattr(film.MockH3, "create", fake_create)
    monkeypatch.setattr(film.MockH3, "wait", fake_wait)
    monkeypatch.setattr(film, "color_continuity_check", flaky_color_check)

    project = Project(
        title="Color Error Gate",
        scenes={"room": {"title": "Room", "setting": "quiet room"}},
        shots=[
            {"prompt": "shot 1", "scene": "room", "takes": 1, "allow_static": True, "threshold": 10},
            {
                "prompt": "shot 2",
                "scene": "room",
                "continue_previous": True,
                "check_color_continuity": True,
                "takes": 1,
                "retakes": 1,
                "allow_static": True,
                "threshold": 10,
            },
        ],
    )
    out = tmp_path / "color_err"
    master = asyncio.run(film.produce(project, out, Settings(h3_provider="mock")))
    assert master.is_file()
    rep = json.loads((out / "report.json").read_text())
    shot2 = rep["shots"][1]
    assert shot2["takes"][0]["status"] == "rejected"
    assert shot2["takes"][0]["color_continuity"]["unverified"] is True
    assert "corrupt decoded frame" in shot2["takes"][0]["color_continuity"]["error"]
    assert shot2["takes"][0]["correction"] == "color_match"
    assert shot2["selected"] == "take-02"
    assert shot2["takes"][1]["color_continuity"]["passed"] is True
    assert shot2["before_after"]["improved"] is True


def test_omni_client_durable_recovery_across_fresh_client_instance(tmp_path: Path, monkeypatch):
    good = _make_video(tmp_path / "good.mp4", flicker=False, duration=1)
    good_bytes = good.read_bytes()
    out = tmp_path / "omni_restart"
    (out / "shot-001").mkdir(parents=True)

    # Process 1: OmniClient.create() succeeds and persists MP4 + JSON sidecar under out/cache/clips
    def first_handler(request: httpx.Request) -> httpx.Response:
        trace = {"requested_steps": 4, "effective_steps": 5, "transformer_calls": 4}
        return httpx.Response(
            200,
            content=good_bytes,
            headers={
                "X-Model": "MiniMax-H3",
                "X-Task-Mode": "t2va",
                "X-Denoise-Trace": json.dumps(trace),
            },
        )

    settings = Settings(h3_provider="omni", omni_base_url="http://omni.test", data_dir=str(out / "cache"))
    client1 = OmniClient(settings, client=httpx.AsyncClient(transport=httpx.MockTransport(first_handler)))
    task_id = asyncio.run(client1.create(ShotPlan(prompt="shot one", duration=5), seed=900))
    asyncio.run(client1.aclose())

    # Process crashes after checkpointing take-01 as "submitted"
    project = Project(
        title="Omni Restart",
        seed=900,
        shots=[{"prompt": "shot one", "takes": 1, "retakes": 0, "allow_static": True, "threshold": 10}],
    )
    prior_report = {
        "provider": "omni",
        "steps": settings.omni_steps,
        "flow_shift": settings.omni_flow_shift,
        "vision_model": None,
        "auto_flow_qa": False,
        "seam_psnr_warn": settings.seam_psnr_warn,
        "project": project.model_dump(mode="json"),
        "status": "failed",
        "shots": [
            {
                "scene": None,
                "anchor_shot": None,
                "seed_base": 900,
                "takes": [{"name": "take-01", "seed": 900, "task": task_id, "status": "submitted"}],
            }
        ],
    }
    (out / "report.json").write_text(json.dumps(prior_report))

    # Process 2: fresh OmniClient whose HTTP transport forbids any new POST submission
    http_calls = []

    def fail_if_called(request: httpx.Request) -> httpx.Response:
        http_calls.append(request.url)
        raise AssertionError("fresh OmniClient must recover cached task without resubmitting")

    orig_init = OmniClient.__init__

    def fresh_init(self, cfg, client=None):
        orig_init(self, cfg, client=httpx.AsyncClient(transport=httpx.MockTransport(fail_if_called)))

    monkeypatch.setattr(OmniClient, "__init__", fresh_init)
    master = asyncio.run(film.produce(project, out, settings, resume=True))
    assert master.is_file()
    assert http_calls == []
    rep = json.loads((out / "report.json").read_text())
    assert rep["shots"][0]["selected"] == "take-01"
    assert rep["shots"][0]["takes"][0]["audit"]["denoise_trace"]["transformer_calls"] == 4


def test_resume_evaluates_interrupted_reviewing_take_without_resubmitting(tmp_path: Path, monkeypatch):
    good = _make_video(tmp_path / "good.mp4", flicker=False, duration=1)
    out = tmp_path / "reviewing_resume"
    shot_dir = out / "shot-001"
    shot_dir.mkdir(parents=True)
    downloaded = shot_dir / "take-01.mp4"
    downloaded.write_bytes(good.read_bytes())

    project = Project(
        title="Reviewing Resume",
        seed=800,
        shots=[{"prompt": "one", "takes": 1, "retakes": 0, "allow_static": True, "threshold": 10}],
    )
    prior_report = {
        "provider": "mock",
        "steps": None,
        "flow_shift": None,
        "vision_model": None,
        "auto_flow_qa": False,
        "seam_psnr_warn": 25.0,
        "project": project.model_dump(mode="json"),
        "status": "failed",
        "shots": [
            {
                "scene": None,
                "anchor_shot": None,
                "seed_base": 800,
                "takes": [
                    {
                        "name": "take-01",
                        "seed": 800,
                        "task": "mock-800",
                        "path": str(downloaded),
                        "status": "reviewing",
                    }
                ],
            }
        ],
    }
    (out / "report.json").write_text(json.dumps(prior_report))

    create_calls: list[int] = []

    async def spy_create(self, plan, *, seed):
        create_calls.append(seed)
        return str(seed)

    monkeypatch.setattr(film.MockH3, "create", spy_create)
    master = asyncio.run(film.produce(project, out, Settings(h3_provider="mock"), resume=True))
    assert master.is_file()
    assert create_calls == []  # must NOT submit seed 801 when seed 800 is already downloaded
    rep = json.loads((out / "report.json").read_text())
    assert rep["shots"][0]["selected"] == "take-01"
    assert len(rep["shots"][0]["takes"]) == 1


def test_resume_preserves_subsequent_selections_and_pending_tasks_on_second_interruption(
    tmp_path: Path, monkeypatch
):
    good = _make_video(tmp_path / "ok.mp4", flicker=False, duration=1)
    out = tmp_path / "mid_resume_crash"
    s1_clip = out / "shot-001" / "take-01.mp4"
    s2_clip = out / "shot-002" / "take-01.mp4"
    (out / "shot-001").mkdir(parents=True)
    (out / "shot-002").mkdir(parents=True)
    (out / "shot-003").mkdir(parents=True)
    s1_clip.write_bytes(good.read_bytes())
    s2_clip.write_bytes(good.read_bytes())

    project = Project(
        title="Second Crash",
        seed=700,
        shots=[
            {"prompt": "one", "takes": 1, "allow_static": True, "threshold": 10},
            {"prompt": "two", "takes": 1, "allow_static": True, "threshold": 10},
            {"prompt": "three", "takes": 1, "allow_static": True, "threshold": 10},
        ],
    )
    insp1 = {
        "name": "take-01", "clip_path": str(s1_clip), "contact_sheet_path": None,
        "width": 320, "height": 180, "video_duration_s": 1.0, "audio_duration_s": 1.0,
        "av_sync_drift_s": 0.0, "mean_luma": 80.0, "motion_score": 1.0, "seam_psnr_db": None, "passed": True,
    }
    insp2 = {**insp1, "clip_path": str(s2_clip)}
    prior_report = {
        "provider": "mock",
        "steps": None,
        "flow_shift": None,
        "vision_model": None,
        "auto_flow_qa": False,
        "seam_psnr_warn": 25.0,
        "project": project.model_dump(mode="json"),
        "status": "failed",
        "shots": [
            {
                "scene": None, "anchor_shot": None, "seed_base": 700, "selected": "take-01",
                "takes": [{"name": "take-01", "seed": 700, "status": "selected", "eligible": True, "score": 80.0, "inspection": insp1}],
            },
            {
                "scene": None, "anchor_shot": None, "seed_base": 712, "selected": "take-01",
                "takes": [{"name": "take-01", "seed": 712, "status": "selected", "eligible": True, "score": 82.0, "inspection": insp2}],
            },
            {
                "scene": None, "anchor_shot": None, "seed_base": 724,
                "takes": [{"name": "take-01", "seed": 724, "task": "task-pending-3", "status": "submitted"}],
            },
        ],
    }
    (out / "report.json").write_text(json.dumps(prior_report))

    def crash_on_shot1_extract(clip, path):
        raise RuntimeError("power loss during shot 1 rebuild")

    monkeypatch.setattr(film, "extract_last_frame", crash_on_shot1_extract)
    with pytest.raises(RuntimeError, match="power loss during shot 1 rebuild"):
        asyncio.run(film.produce(project, out, Settings(h3_provider="mock"), resume=True))

    # After 2nd crash during Shot 1 rebuild, Shot 2 selection & Shot 3 pending task MUST still be intact!
    after = json.loads((out / "report.json").read_text())
    assert len(after["shots"]) == 3
    assert after["shots"][1]["selected"] == "take-01"
    assert after["shots"][2]["takes"][0]["status"] == "submitted"
    assert after["shots"][2]["takes"][0]["task"] == "task-pending-3"


def test_resume_persists_and_revalidates_auto_flow_qa_and_seam_psnr_warn(tmp_path: Path, monkeypatch):
    from realizer.h3 import TaskInfo
    from realizer.media import MediaError

    flicker = _make_video(tmp_path / "flicker.mp4", flicker=True)
    smooth = _make_video(tmp_path / "smooth.mp4", flicker=False, duration=2)

    # Sub-case A: Run 1 with auto_flow_qa=False accepts flickering clip;
    # Run 2 with resume=True, auto_flow_qa=True MUST revalidate, reject take-01, and retake take-02!
    clips = iter([flicker, smooth])
    seeds_seen: list[int] = []

    async def fake_create(self, plan, *, seed):
        seeds_seen.append(seed)
        return str(seed)

    async def fake_wait(self, task):
        return TaskInfo(task, "succeeded", url=f"file://{next(clips)}")

    monkeypatch.setattr(film.MockH3, "create", fake_create)
    monkeypatch.setattr(film.MockH3, "wait", fake_wait)

    project = Project(
        title="Stricter Flow QA",
        seed=600,
        shots=[{"prompt": "one", "takes": 1, "retakes": 1, "allow_static": True, "threshold": 10}],
    )
    out = tmp_path / "flow_strict"
    asyncio.run(film.produce(project, out, Settings(h3_provider="mock"), auto_flow_qa=False))
    rep1 = json.loads((out / "report.json").read_text())
    assert rep1["auto_flow_qa"] is False
    assert rep1["shots"][0]["selected"] == "take-01"
    assert "optical_flow" not in rep1["shots"][0]["takes"][0]

    asyncio.run(film.produce(project, out, Settings(h3_provider="mock"), resume=True, auto_flow_qa=True))
    rep2 = json.loads((out / "report.json").read_text())
    assert rep2["auto_flow_qa"] is True
    assert seeds_seen == [600, 601]
    assert rep2["shots"][0]["takes"][0]["status"] == "rejected"
    assert rep2["shots"][0]["takes"][0]["optical_flow"]["passed"] is False
    assert rep2["shots"][0]["selected"] == "take-02"
    assert rep2["shots"][0]["takes"][1]["optical_flow"]["passed"] is True

    # Sub-case B: Raising seam_psnr_warn on resume invalidates Shot 2 with low seam PSNR (18.0 < 30.0)
    out_seam = tmp_path / "seam_strict"
    s1_clip = out_seam / "shot-001" / "take-01.mp4"
    s2_clip = out_seam / "shot-002" / "take-01.mp4"
    (out_seam / "shot-001").mkdir(parents=True)
    (out_seam / "shot-002").mkdir(parents=True)
    s1_clip.write_bytes(smooth.read_bytes())
    s2_clip.write_bytes(smooth.read_bytes())
    p_seam = Project(
        title="Stricter Seam",
        seed=650,
        shots=[
            {"prompt": "one", "takes": 1, "retakes": 0, "allow_static": True, "threshold": 10},
            {"prompt": "two", "continue_previous": True, "takes": 1, "retakes": 0, "allow_static": True, "threshold": 10},
        ],
    )
    insp_s1 = {
        "name": "take-01", "clip_path": str(s1_clip), "contact_sheet_path": None,
        "width": 320, "height": 180, "video_duration_s": 2.0, "audio_duration_s": 2.0,
        "av_sync_drift_s": 0.0, "mean_luma": 80.0, "motion_score": 1.0, "seam_psnr_db": None, "passed": True,
    }
    insp_s2 = {**insp_s1, "clip_path": str(s2_clip), "seam_psnr_db": 18.0}
    seam_report = {
        "provider": "omni",
        "steps": 4,
        "flow_shift": 6.0,
        "vision_model": None,
        "auto_flow_qa": False,
        "seam_psnr_warn": 10.0,
        "project": p_seam.model_dump(mode="json"),
        "status": "complete",
        "shots": [
            {
                "scene": None, "anchor_shot": None, "seed_base": 650, "selected": "take-01",
                "plan": {"first_frame": None},
                "takes": [{"name": "take-01", "seed": 650, "status": "selected", "eligible": True, "score": 80.0, "inspection": insp_s1}],
            },
            {
                "scene": None, "anchor_shot": 1, "seed_base": 662, "selected": "take-01",
                "plan": {"first_frame": str(out_seam / "shot-001" / "selected-last.jpg")},
                "takes": [{"name": "take-01", "seed": 662, "status": "selected", "eligible": True, "score": 80.0, "inspection": insp_s2}],
            },
        ],
    }
    (out_seam / "report.json").write_text(json.dumps(seam_report))
    # Raising seam_psnr_warn to 30.0 with retakes=0 must reject Shot 2 instead of silently reusing it
    with pytest.raises(MediaError, match="shot-002: no eligible take"):
        asyncio.run(
            film.produce(
                p_seam,
                out_seam,
                Settings(h3_provider="omni", seam_psnr_warn=30.0),
                resume=True,
            )
        )
    rep_seam = json.loads((out_seam / "report.json").read_text())
    assert rep_seam["seam_psnr_warn"] == 30.0
    assert rep_seam["shots"][0].get("reused") is True
    assert rep_seam["shots"][1]["takes"][0]["status"] == "rejected"
    assert rep_seam["shots"][1]["takes"][0]["correction"] == "continuity"
    assert rep_seam["shots"][1]["takes"][0]["diagnosis"]["passed"] is False
    assert rep_seam["shots"][1]["takes"][0]["review_record"]["eligible"] is False


def test_resume_revalidates_all_alternates_and_repairs_on_stricter_seam_gate(
    tmp_path: Path, monkeypatch
):
    smooth = _make_video(tmp_path / "smooth.mp4", flicker=False, color="0x405060", duration=2)
    smooth_bytes = smooth.read_bytes()
    out = tmp_path / "multi_seam"
    s1_clip = out / "shot-001" / "take-01.mp4"
    s2_t1 = out / "shot-002" / "take-01.mp4"
    s2_t2 = out / "shot-002" / "take-02.mp4"
    (out / "shot-001").mkdir(parents=True)
    (out / "shot-002").mkdir(parents=True)
    for p in (s1_clip, s2_t1, s2_t2):
        p.write_bytes(smooth_bytes)

    project = Project(
        title="Multi-Take Seam Revalidation",
        seed=750,
        shots=[
            {"prompt": "shot one", "takes": 1, "retakes": 0, "allow_static": True, "threshold": 10},
            {
                "prompt": "shot two",
                "continue_previous": True,
                "takes": 2,
                "retakes": 1,
                "allow_static": True,
                "threshold": 10,
            },
        ],
    )
    insp_s1 = {
        "name": "take-01", "clip_path": str(s1_clip), "contact_sheet_path": None,
        "width": 320, "height": 180, "video_duration_s": 2.0, "audio_duration_s": 2.0,
        "av_sync_drift_s": 0.0, "mean_luma": 80.0, "motion_score": 1.0, "seam_psnr_db": None, "passed": True,
    }
    passing_diag_t1 = {
        "shot_index": 2, "take_name": "take-01", "passed": True, "primary_cause": None,
        "causes": [], "frame_issues": [], "metrics": {"score": 75.0, "seam_psnr_db": 20.0}, "summary": "passed",
    }
    passing_diag_t2 = {
        "shot_index": 2, "take_name": "take-02", "passed": True, "primary_cause": None,
        "causes": [], "frame_issues": [], "metrics": {"score": 80.0, "seam_psnr_db": 21.0}, "summary": "passed",
    }
    prior_report = {
        "provider": "omni",
        "steps": 4,
        "flow_shift": 6.0,
        "vision_model": None,
        "auto_flow_qa": False,
        "seam_psnr_warn": 15.0,
        "project": project.model_dump(mode="json"),
        "status": "complete",
        "shots": [
            {
                "scene": None, "anchor_shot": None, "seed_base": 750, "selected": "take-01",
                "plan": {"first_frame": None, "duration": 5},
                "takes": [{"name": "take-01", "seed": 750, "status": "selected", "eligible": True, "score": 80.0, "inspection": insp_s1}],
            },
            {
                "scene": None, "anchor_shot": 1, "seed_base": 762, "selected": "take-02",
                "plan": {"first_frame": str(out / "shot-001" / "selected-last.jpg"), "duration": 5},
                "takes": [
                    {
                        "name": "take-01", "seed": 762, "status": "alternate", "eligible": True, "score": 75.0,
                        "inspection": {**insp_s1, "clip_path": str(s2_t1), "seam_psnr_db": 20.0},
                        "diagnosis": passing_diag_t1,
                        "review_record": {"eligible": True, "score": 75.0},
                    },
                    {
                        "name": "take-02", "seed": 763, "status": "selected", "eligible": True, "score": 80.0,
                        "inspection": {**insp_s1, "clip_path": str(s2_t2), "seam_psnr_db": 21.0},
                        "diagnosis": passing_diag_t2,
                        "review_record": {"eligible": True, "score": 80.0},
                    },
                ],
            },
        ],
    }
    (out / "report.json").write_text(json.dumps(prior_report))

    seen_bodies: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(request.content.decode("utf-8", errors="replace"))
        return httpx.Response(
            200,
            content=smooth_bytes,
            headers={"X-Model": "MiniMax-H3", "X-Task-Mode": "fl2va"},
        )

    orig_init = OmniClient.__init__

    def patched_init(self, cfg, client=None):
        orig_init(self, cfg, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    monkeypatch.setattr(OmniClient, "__init__", patched_init)

    # Resume with stricter 30 dB seam requirement: BOTH 21 dB winner AND 20 dB alternate must be rejected,
    # and the retake must apply the continuity repair plan instead of returning action="none".
    master = asyncio.run(
        film.produce(
            project,
            out,
            Settings(h3_provider="omni", omni_base_url="http://omni.test", seam_psnr_warn=30.0),
            resume=True,
        )
    )
    assert master.is_file()
    assert len(seen_bodies) == 1  # only take-03 retake ran
    assert '"prompt_base_weight": 0.65' in seen_bodies[0]
    assert '"text_embed_scale": 0.95' in seen_bodies[0]
    assert "Start exactly on the supplied frame" in seen_bodies[0]

    rep = json.loads((out / "report.json").read_text())
    shot2 = rep["shots"][1]
    # Both prior takes rejected with updated diagnosis & review_record
    for prior_t in shot2["takes"][:2]:
        assert prior_t["status"] == "rejected"
        assert prior_t["eligible"] is False
        assert prior_t["diagnosis"]["passed"] is False
        assert prior_t["diagnosis"]["primary_cause"] == "continuity"
        assert prior_t["review_record"]["eligible"] is False
    # Retake take-03 succeeded with continuity repair applied from take-02
    assert shot2["selected"] == "take-03"
    assert shot2["takes"][2]["seed"] == 764
    assert shot2["takes"][2]["revised_from"] == "take-02"
    assert shot2["takes"][2]["repair_plan"]["action"] == "retake_with_repair"
    assert shot2["takes"][2]["repair_plan"]["primary_cause"] == "continuity"
    assert shot2["before_after"]["improved"] is True


def test_resume_revalidates_interrupted_batch_alternates_under_auto_flow_qa_and_repairs(
    tmp_path: Path, monkeypatch
):
    flicker = _make_video(tmp_path / "flicker.mp4", flicker=True)
    smooth = _make_video(tmp_path / "smooth.mp4", flicker=False, color="0x405060", duration=2)
    flicker_bytes = flicker.read_bytes()
    smooth_bytes = smooth.read_bytes()

    out = tmp_path / "interrupted_flow_batch"
    s1_t1 = out / "shot-001" / "take-01.mp4"
    (out / "shot-001").mkdir(parents=True)
    s1_t1.write_bytes(flicker_bytes)

    project = Project(
        title="Interrupted Batch Flow QA",
        seed=820,
        shots=[{"prompt": "rainy neon street", "takes": 2, "retakes": 1, "allow_static": True, "threshold": 10}],
    )
    insp_t1 = {
        "name": "take-01", "clip_path": str(s1_t1), "contact_sheet_path": None,
        "width": 320, "height": 180, "video_duration_s": 2.0, "audio_duration_s": 2.0,
        "av_sync_drift_s": 0.0, "mean_luma": 120.0, "motion_score": 4.0, "seam_psnr_db": None, "passed": True,
    }
    prior_report = {
        "provider": "omni",
        "steps": 4,
        "flow_shift": 6.0,
        "vision_model": None,
        "auto_flow_qa": False,
        "seam_psnr_warn": 25.0,
        "project": project.model_dump(mode="json"),
        "status": "failed",
        "shots": [
            {
                "scene": None,
                "anchor_shot": None,
                "seed_base": 820,
                "plan": {"first_frame": None, "duration": 5},
                "takes": [
                    {
                        "name": "take-01", "seed": 820, "status": "alternate", "eligible": True, "score": 82.0,
                        "inspection": insp_t1,
                        "diagnosis": {
                            "shot_index": 1, "take_name": "take-01", "passed": True,
                            "primary_cause": None, "causes": [], "frame_issues": [],
                            "metrics": {"score": 82.0}, "summary": "passed",
                        },
                        "review_record": {"eligible": True, "score": 82.0},
                    },
                    {"name": "take-02", "seed": 821, "status": "failed", "error": "transient gpu drop"},
                ],
            }
        ],
    }
    (out / "report.json").write_text(json.dumps(prior_report))

    seen_bodies: list[str] = []

    def handler(request: httpx.Request) -> httpx.Response:
        seen_bodies.append(request.content.decode("utf-8", errors="replace"))
        # First call (take-03 completing batch=2) also flickers; second call (take-04 repair retake) is smooth!
        body_bytes = flicker_bytes if len(seen_bodies) == 1 else smooth_bytes
        return httpx.Response(200, content=body_bytes, headers={"X-Model": "MiniMax-H3", "X-Task-Mode": "t2va"})

    orig_init = OmniClient.__init__

    def patched_init(self, cfg, client=None):
        orig_init(self, cfg, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))

    monkeypatch.setattr(OmniClient, "__init__", patched_init)

    master = asyncio.run(
        film.produce(
            project,
            out,
            Settings(h3_provider="omni", omni_base_url="http://omni.test"),
            resume=True,
            auto_flow_qa=True,
        )
    )
    assert master.is_file()
    assert len(seen_bodies) == 2
    # Retake (2nd request = take-04) must receive cosine blend + 2-stage schedule repair!
    from urllib.parse import unquote_plus

    retake_body = unquote_plus(seen_bodies[1])
    assert '"prompt_blend_curve": "cosine"' in retake_body
    assert '"prompt_schedule": [' in retake_body

    rep = json.loads((out / "report.json").read_text())
    takes = rep["shots"][0]["takes"]
    # Interrupted batch alternate take-01 was revalidated and rejected with updated diagnosis & review_record
    assert takes[0]["status"] == "rejected"
    assert takes[0]["eligible"] is False
    assert takes[0]["optical_flow"]["passed"] is False
    assert takes[0]["diagnosis"]["passed"] is False
    assert takes[0]["review_record"]["eligible"] is False
    assert takes[1]["status"] == "failed"
    assert takes[2]["status"] == "rejected"
    assert rep["shots"][0]["selected"] == "take-04"
    assert takes[3]["repair_plan"]["action"] == "retake_with_repair"
    assert takes[3]["optical_flow"]["passed"] is True


def test_resume_preserves_later_unconfirmed_task_when_earlier_clip_missing(
    tmp_path: Path, monkeypatch
):
    """P1 regression (film.py:889): missing clip on Shot 1 must not drop Shot 2's unconfirmed task."""
    out = tmp_path / "missing_s1_pending_s2"
    (out / "shot-001").mkdir(parents=True)
    (out / "shot-002").mkdir(parents=True)

    project = Project(
        title="Missing Prefix With Pending Tail",
        seed=810,
        shots=[
            {"prompt": "shot one", "takes": 1, "allow_static": True, "threshold": 10},
            {"prompt": "shot two", "takes": 1, "allow_static": True, "threshold": 10},
        ],
    )
    missing_clip = out / "shot-001" / "deleted-take-01.mp4"
    prior_report = {
        "provider": "mock",
        "steps": None,
        "flow_shift": None,
        "vision_model": None,
        "auto_flow_qa": False,
        "seam_psnr_warn": 25.0,
        "project": project.model_dump(mode="json"),
        "status": "failed",
        "shots": [
            {
                "scene": None,
                "anchor_shot": None,
                "seed_base": 810,
                "selected": "take-01",
                "takes": [
                    {
                        "name": "take-01",
                        "seed": 810,
                        "status": "selected",
                        "eligible": True,
                        "score": 80.0,
                        "inspection": {"clip_path": str(missing_clip)},
                    }
                ],
            },
            {
                "scene": None,
                "anchor_shot": None,
                "seed_base": 822,
                "takes": [
                    {
                        "name": "take-01",
                        "seed": 822,
                        "status": "uncertain",
                        "error": "network timeout after submit",
                    }
                ],
            },
        ],
    }
    (out / "report.json").write_text(json.dumps(prior_report))

    # Resuming must re-render Shot 1 cleanly, then STOP at Shot 2 due to its uncertain task (no duplicate submit!)
    with pytest.raises(Exception, match="uncertain|unconfirmed|take-01"):
        asyncio.run(film.produce(project, out, Settings(h3_provider="mock"), resume=True))

    after = json.loads((out / "report.json").read_text())
    assert len(after["shots"]) == 2
    assert after["shots"][1]["takes"][0]["status"] == "uncertain"


def test_resume_invalidates_old_clip_when_ratio_resolution_or_duration_changes(tmp_path: Path):
    """P1 regression (film.py:834): changing 10s landscape -> 5s portrait must NOT reuse old clip."""
    good = _make_video(tmp_path / "old_10s_16x9.mp4", flicker=False, duration=1)
    out = tmp_path / "changed_params"
    s1_clip = out / "shot-001" / "take-01.mp4"
    (out / "shot-001").mkdir(parents=True)
    s1_clip.write_bytes(good.read_bytes())

    project = Project(
        title="Param Change",
        seed=900,
        shots=[{"prompt": "wide skyline", "duration": 10, "takes": 1, "allow_static": True}],
    )
    insp = {
        "name": "take-01", "clip_path": str(s1_clip), "contact_sheet_path": None,
        "width": 1280, "height": 720, "video_duration_s": 10.0, "audio_duration_s": 10.0,
        "av_sync_drift_s": 0.0, "mean_luma": 80.0, "motion_score": 1.0, "seam_psnr_db": None, "passed": True,
    }
    old_settings = Settings(h3_provider="mock", h3_ratio="16:9", h3_resolution="768P", h3_max_duration=15)
    new_settings = Settings(h3_provider="mock", h3_ratio="9:16", h3_resolution="480P", h3_max_duration=5)

    # Case 1: With generation_config recorded
    prior_with_cfg = {
        "provider": "mock",
        "steps": None,
        "flow_shift": None,
        "vision_model": None,
        "generation_config": film._generation_config(old_settings, provider="mock", vision=False),
        "project": project.model_dump(mode="json"),
        "shots": [
            {
                "scene": None, "anchor_shot": None, "seed_base": 900, "selected": "take-01",
                "plan": {"mode": "t2v", "duration": 10, "resolution": "768P", "ratio": "16:9"},
                "takes": [{"name": "take-01", "seed": 900, "status": "selected", "eligible": True, "score": 85.0, "inspection": insp}],
            }
        ],
    }
    (out / "report.json").write_text(json.dumps(prior_with_cfg))
    comp1, inc1, _ = film._load_resumed_state(out, project, new_settings, vision=False, auto_flow_qa=False)
    assert comp1 == {} and inc1 == {}

    # Case 2: Legacy report without generation_config (must still catch plan duration/ratio mismatch!)
    prior_legacy = {k: v for k, v in prior_with_cfg.items() if k != "generation_config"}
    (out / "report.json").write_text(json.dumps(prior_legacy))
    comp2, inc2, _ = film._load_resumed_state(out, project, new_settings, vision=False, auto_flow_qa=False)
    assert comp2 == {} and inc2 == {}


def test_film_context_extract_timeline_handles_late_dialogue_precision():
    """P2 regression (film_context.py:47): 4.999s dialogue in a 5s shot must not round to (5.0, 5.0)."""
    from realizer.context_ir.film_context import shot_to_control_plan

    project = Project.model_validate(
        {
            "title": "Late Cue",
            "actors": {"Lin": {"appearance": "short hair"}},
            "shots": [
                {
                    "prompt": "Lin whispers at the very end",
                    "duration": 5,
                    "cast": {"Lin": {}},
                    "dialogue": [{"actor": "Lin", "text": "走吧", "start": 4.999}],
                }
            ],
        }
    )
    ir = shot_to_control_plan(project, 1)
    assert len(ir.timeline) == 1
    t0, t1 = ir.timeline[0].time
    assert t0 < t1 and t0 == pytest.approx(4.999) and t1 == pytest.approx(5.0)

