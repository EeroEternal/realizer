from pathlib import Path

from PIL import Image

from realizer.film_crew_audit import table_read
from realizer.film_project import Project
from realizer.film_router import classify_shot, route_project, route_shot


def _make_portrait(path: Path) -> Path:
    Image.new("RGB", (64, 64), (120, 90, 70)).save(path)
    return path


def test_shot_router_classifies_and_bundles_multi_ref(tmp_path: Path):
    p1 = _make_portrait(tmp_path / "front.png")
    p2 = _make_portrait(tmp_path / "side.png")
    set_img = _make_portrait(tmp_path / "alley.png")

    proj = Project.model_validate(
        {
            "title": "Router Test",
            "actors": {"Lin": {"appearance": "short hair", "portraits": [str(p1), str(p2)]}},
            "scenes": {"alley": {"title": "Alley", "setting": "rainy neon alley", "room_tone": "rain"}},
            "scene_references": {"alley": {"image": str(set_img)}},
            "shots": [
                {"scene": "alley", "prompt": "Wide rainy neon street", "camera": {"lens_mm": 24, "movement": "Static"}},
                {
                    "scene": "alley",
                    "cast": {"Lin": {}},
                    "prompt": "Lin speaks softly",
                    "dialogue": [{"actor": "Lin", "text": "快走吧"}],
                    "camera": {"lens_mm": 85, "movement": "Static"},
                },
                {
                    "scene": "alley",
                    "cast": {"Lin": {}},
                    "prompt": "Lin runs through rain",
                    "duration": 12,
                    "camera": {"lens_mm": 35, "movement": "[Tracking shot]"},
                },
            ],
        }
    )

    assert classify_shot(proj.shots[0]) == "establishing"
    assert classify_shot(proj.shots[1]) == "dialogue_closeup"
    assert classify_shot(proj.shots[2]) == "long_take"

    r1 = route_shot(proj, 1)
    assert r1.provider == "fasth3" and r1.mode == "i2v"  # scene ref present
    r2 = route_shot(proj, 2)
    assert r2.provider == "veo" and r2.mode == "multi_ref" and len(r2.references) == 3
    r3 = route_shot(proj, 3)
    assert r3.provider == "seedance" and r3.mode == "multi_ref"

    # Respects constrained available providers
    manifest = route_project(proj, available=("fasth3", "omni"))
    assert manifest["provider_counts"] == {"fasth3": 3}
    assert manifest["multi_ref_shots"] == []


def test_table_read_catches_crew_violations():
    proj = Project.model_validate(
        {
            "title": "Flawed Draft",
            "actors": {
                "A": {"appearance": "tall"},
                "B": {"appearance": "short"},
            },
            "scenes": {
                "room": {"title": "Room", "setting": "small room"},
                "street": {"title": "Street", "setting": "night street"},
            },
            "shots": [
                {
                    "scene": "room",
                    "cast": {"A": {}},
                    "prompt": "[Push in] [Pull out] A speaks",
                    "axis_side": "left",
                    "gaze": "right",
                    "camera": {"lens_mm": 50, "movement": "Push in"},
                },
                {
                    "scene": "room",
                    "cast": {"B": {}},
                    "prompt": "B replies looking same way",
                    "axis_side": "right",
                    "gaze": "right",
                    "camera": {"lens_mm": 50, "movement": "Static"},
                },
                {
                    "scene": "room",
                    "cast": {"A": {}},
                    "prompt": "A turns",
                    "continue_previous": True,
                    "axis_side": "right",
                    "camera": {"lens_mm": 50, "movement": "Static"},
                },
                {
                    "scene": "street",
                    "cast": {"A": {}},
                    "prompt": "A walks outside",
                    "camera": {"lens_mm": 50, "movement": "Static"},
                },
            ],
        }
    )
    report = table_read(proj)
    codes = {iss.code for iss in report.issues}
    assert not report.passed
    assert "multi_move_conflict" in codes
    assert "eyeline_conflict" in codes
    assert "repetitive_framing" in codes
    assert "uniform_pacing" in codes
    assert "missing_room_tone" in codes
    assert "missing_actor_portrait" in codes


def test_table_read_passes_well_crafted_project(tmp_path: Path):
    p = _make_portrait(tmp_path / "lead.png")
    proj = Project.model_validate(
        {
            "title": "Polished Cinema",
            "actors": {
                "A": {"appearance": "dark coat", "portraits": [str(p)]},
                "B": {"appearance": "glasses"},
            },
            "scenes": {
                "cafe": {"title": "Cafe", "setting": "rainy cafe", "room_tone": "room", "reverb": "small_room"},
            },
            "shots": [
                {
                    "scene": "cafe",
                    "cast": {"A": {}},
                    "prompt": "Establishing wide shot of rainy cafe",
                    "target_duration": 4.2,
                    "axis_side": "left",
                    "gaze": "right",
                    "camera": {"lens_mm": 24, "movement": "[Push in]"},
                },
                {
                    "scene": "cafe",
                    "cast": {"B": {}},
                    "prompt": "Reverse close-up of B listening",
                    "target_duration": 2.4,
                    "audio_lead_s": -0.5,
                    "axis_side": "right",
                    "gaze": "left",
                    "camera": {"lens_mm": 85, "movement": "[Static]"},
                },
            ],
        }
    )
    report = table_read(proj)
    assert report.passed and report.score == 100.0 and not report.issues


def test_build_shot_plan_r2v_and_omni_diffusion_controls(tmp_path: Path):
    import asyncio
    import json
    import httpx
    from realizer.config import Settings
    from realizer.film_router import build_shot_plan
    from realizer.h3 import OmniClient, build_payload

    p1 = _make_portrait(tmp_path / "front.png")
    p2 = _make_portrait(tmp_path / "side.png")
    proj = Project.model_validate(
        {
            "title": "Diffusion Control",
            "actors": {"Lin": {"appearance": "short hair", "portraits": [str(p1), str(p2)]}},
            "scenes": {"alley": {"title": "Alley", "setting": "rainy neon alley"}},
            "shots": [
                {
                    "scene": "alley",
                    "cast": {"Lin": {}},
                    "prompt": "Close-up of Lin thinking",
                    "camera": {"lens_mm": 85, "movement": "[Static]"},
                },
            ],
        }
    )
    # Without anchor_frame -> R2V multi-ref with dialogue_closeup diffusion preset
    plan_r2v = build_shot_plan(proj, 1)
    assert plan_r2v.mode == "r2v" and len(plan_r2v.reference_images) == 2
    assert plan_r2v.guidance_scale == 6.5 and plan_r2v.flow_shift == 3.5
    assert "plastic skin" in (plan_r2v.negative_prompt or "")
    payload = build_payload(plan_r2v, Settings())
    assert sum(1 for c in payload["content"] if c.get("role") == "reference_image") == 2

    # With anchor_frame -> switches cleanly to i2v (mutual exclusion respected)
    plan_i2v = build_shot_plan(proj, 1, anchor_frame=str(p1))
    assert plan_i2v.mode == "i2v" and plan_i2v.first_frame == str(p1) and not plan_i2v.reference_images

    # Verify OmniClient forwards fine-grained diffusion controls
    captured: dict[str, str] = {}

    def handler(request: httpx.Request) -> httpx.Response:
        body = request.content.decode("utf-8", errors="replace")
        captured["body"] = body
        return httpx.Response(200, content=b"fake-mp4")

    plan_sched = plan_i2v.model_copy(
        update={
            "num_inference_steps": 16,
            "prompt_schedule": [
                {"start": 0.0, "end": 0.35, "prompt": "wide framing"},
                {"start": 0.35, "end": 1.0, "prompt": "fine raindrop texture"},
            ],
        }
    )
    settings = Settings(h3_provider="omni", omni_base_url="http://omni.test", clips_dir=tmp_path / "clips")
    client = OmniClient(settings, client=httpx.AsyncClient(transport=httpx.MockTransport(handler)))
    task_id = asyncio.run(client.create(plan_sched, seed=42))
    assert task_id.startswith("omni-")
    assert "guidance_scale" in captured["body"] and "6.5" in captured["body"]
    assert "prompt_schedule" in captured["body"] and "fine raindrop texture" in captured["body"]
    assert "16" in captured["body"]

