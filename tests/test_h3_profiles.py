import pytest

from engine.h3_profiles import profile


@pytest.mark.parametrize("partition", ["ref2va", "fl2va"])
@pytest.mark.parametrize("quality,steps", [("turbo4", 4), ("turbo8", 8), ("base", 24)])
def test_profile(partition, quality, steps):
    p = profile({"H3_PARTITION": partition, "H3_QUALITY": quality})
    assert p.steps == steps
    assert bool(p.lora) == (quality != "base")
    ref = partition == "ref2va"
    p.validate(ref, steps)
    with pytest.raises(ValueError):
        p.validate(not ref, steps)
    with pytest.raises(ValueError):
        p.validate(ref, p.max_steps + 1)


def test_reject_unmatched_weights():
    assert profile({"H3_LORA_PATH": ""}).quality == "base"
    for config in (
        {"H3_PARTITION": "ref2va"},
        {"H3_QUALITY": "base"},
        {"H3_QUALITY": "turbo8"},
    ):
        with pytest.raises(ValueError):
            profile({**config, "H3_LORA_PATH": profile({}).lora})


def test_routing(monkeypatch, tmp_path):
    pytest.importorskip("PIL")
    monkeypatch.setenv("P2_MEDIA_DIR", str(tmp_path))
    from engine import p2_gateway as g

    monkeypatch.delenv("P2_REF2VA_BASE_URL", raising=False)
    with pytest.raises(g.HTTPException) as exc:
        g.engine_target(True, "base")
    assert exc.value.status_code == 503
    monkeypatch.setenv("P2_REF2VA_BASE_URL", "http://ref/")
    assert g.engine_target(True, "base") == ("http://ref", "transformer_ref")
    with pytest.raises(g.HTTPException):
        g.engine_target(False, "other")


def test_detail_cut(tmp_path):
    pytest.importorskip("cv2")
    import numpy as np

    from realizer.film_finish import TemporalDetail, finish

    d = TemporalDetail()
    x = np.zeros((48, 64, 3), np.float32)
    d.blend(x, x + 10)
    assert np.allclose(d.blend(x, x), 3.5)
    assert not d.blend(x + 100, x).any()
    assert d.cuts == 1
    with pytest.raises(FileExistsError):
        finish(tmp_path, tmp_path, None)


def test_ray_projection():
    np = pytest.importorskip("numpy")
    from engine.h3_camera import rays

    poses = [[1, 0, 0, 0, 0, 1, 0], [23, 1, 0, 0, 1, 1, 0]]
    grid = rays(poses, 35, 3, 2, 4).reshape(3, 8, 6)
    np.testing.assert_allclose(grid[0, :, :3], 0)
    np.testing.assert_allclose(grid[0, :, 3:], grid[-1, :, 3:])
    assert np.linalg.norm(grid[-1, :, :3]) > 1
    np.testing.assert_allclose((grid[:, :, :3] * grid[:, :, 3:]).sum(-1), 0, atol=1e-6)
    with pytest.raises(ValueError):
        rays(poses[::-1], 35, 3, 2, 4)


def test_passes_keep_seed_and_endpoints(tmp_path, monkeypatch):
    import asyncio

    from realizer import film_passes as passes
    from realizer.film_project import Project, Shot

    first = tmp_path / "first.jpg"
    last = tmp_path / "last.jpg"
    for p in (first, last):
        p.write_bytes(b"img")
    project = Project(
        title="Demo",
        shots=[Shot(prompt="Walk.", first_frame=first, last_frame=last, takes=3)],
    )
    calls = []

    async def profile_check(self, partition, quality):
        assert partition == "transformer"
        return (4, 6.0) if quality == "turbo4" else (24, 12.0)

    async def choose(
        project, shot, client, plan, folder, config, vision, record, *args, **kwargs
    ):
        calls.append(
            (
                record["seed_base"],
                shot.takes,
                plan.num_inference_steps,
                plan.flow_shift,
                plan.first_frame,
                plan.last_frame,
            )
        )
        record.update(
            selected="pick",
            takes=[{"name": "pick", "seed": project.seed + 2, "path": "p.mp4"}],
        )

    monkeypatch.setattr(passes.OmniClient, "require_profile", profile_check)
    monkeypatch.setattr(passes, "choose", choose)
    asyncio.run(
        passes.shoot(project, 1, tmp_path / "run", "http://draft", "http://base")
    )
    assert calls == [
        (project.seed, 3, 4, 6.0, str(first), str(last)),
        (project.seed + 2, 1, 24, 12.0, str(first), str(last)),
    ]


def test_mismatched_worker(tmp_path):
    import asyncio

    import httpx

    from realizer.config import Settings
    from realizer.h3 import H3Error, OmniClient
    from realizer.world import ShotPlan

    async def run():
        def respond(req):
            if req.method == "GET":
                return httpx.Response(
                    200,
                    json={
                        "status": "healthy",
                        "partition": "transformer",
                        "quality": "base",
                        "default_steps": 24,
                        "default_shift": 12,
                    },
                )
            return httpx.Response(
                200, headers={"X-H3-Partition": "transformer", "X-H3-Quality": "turbo4"}
            )

        async with httpx.AsyncClient(transport=httpx.MockTransport(respond)) as http:
            client = OmniClient(Settings(data_dir=str(tmp_path)), http)
            with pytest.raises(H3Error):
                await client.require_profile("transformer_ref", "base")
            assert await client.require_profile("transformer", "base") == (24, 12.0)
            with pytest.raises(H3Error):
                await client.create(ShotPlan(prompt="move", num_inference_steps=24))
        assert not list(tmp_path.rglob("*.mp4"))

    asyncio.run(run())


def test_alignment_requires_recheck(monkeypatch, tmp_path):
    pytest.importorskip("numpy")
    from realizer import film_performance as p
    from realizer.film_passes import check_dialogue

    take = {
        "eligible": True,
        "name": "first",
        "notes": [],
        "path": str(tmp_path / "in.mp4"),
        "score": 92,
    }
    record = {"takes": [take], "selected": "first"}

    def analyze(path, *args, **kwargs):
        return {
            "lip_timing": {
                "status": "near_zero" if "aligned" in path.name else "check_offset",
                "audio_lag_ms": 0 if "aligned" in path.name else 167,
            }
        }

    monkeypatch.setattr(p, "analyze", analyze)
    monkeypatch.setattr(p, "export_aligned", lambda *args: {"dialogue_shift_ms": -167})
    check_dialogue(record, None, align=True)
    assert take["path"].endswith("-aligned.mp4")
    assert take["original_path"].endswith("in.mp4")
    assert take["timing"]["status"] == "near_zero"
    monkeypatch.setattr(
        p, "analyze", lambda *args, **kw: {"lip_timing": {"status": "inconclusive"}}
    )
    with pytest.raises(ValueError):
        check_dialogue(record, None, align=True)
    assert "selected" not in record


def test_seedvr_windows():
    pytest.importorskip("cv2")
    from realizer.film_seedvr import windows

    for n in range(2, 363):
        for size, overlap in [(9, 3), (17, 5), (33, 5)]:
            spans = list(windows(n, size, overlap))
            assert spans[0][0] == 0 and spans[-1][1] == n
            assert all(2 <= b - a <= size for a, b in spans)
            assert sum(b - a for a, b in spans) - (len(spans) - 1) * overlap == n


def test_native_performance_and_track():
    from realizer.film_project import Camera, Project
    from realizer.film_router import classify_shot

    data = {
        "title": "Departure",
        "actors": {"Sam": {"appearance": "soldier"}},
        "shots": [
            {
                "prompt": "Window",
                "cast": {"Sam": {}},
                "camera": {"path": "track"},
                "native_dialogue": [
                    {"actor": "Sam", "text": "See you around, old friend."}
                ],
            }
        ],
    }
    project = Project.model_validate(data)
    shot = project.shots[0]
    prompt = project.prompt(shot)
    assert "speaks English" in prompt and "Mandarin" not in prompt
    assert "track right" in prompt and "dolly in" not in prompt
    assert classify_shot(shot) == "dialogue_closeup"
    assert Camera(path="track", movement="custom").movement == "custom"
    data["shots"][0]["original_db"] = None
    with pytest.raises(ValueError):
        Project.model_validate(data)


def test_partition_specific_adapter_errors():
    ref = profile({"H3_PARTITION": "ref2va"})
    ref.validate_adapters([], None, None)
    with pytest.raises(ValueError, match="H3_LAYER_LORA"):
        ref.validate_adapters(["actor"], None, None)
    with pytest.raises(ValueError, match="camera control"):
        ref.validate_adapters([], None, "rays")
    base = profile({"H3_PARTITION": "fl2va"})
    base.validate_adapters(["actor"], None, "rays")
    with pytest.raises(ValueError, match="choose either"):
        base.validate_adapters([], "camera", "rays")
