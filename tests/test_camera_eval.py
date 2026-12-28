import pytest

cv2 = pytest.importorskip("cv2")
np = pytest.importorskip("numpy")
from realizer.film_camera_eval import motion


@pytest.mark.parametrize("direction", [-1, 1])
def test_pan_sign(direction):
    img = np.random.default_rng(12).integers(0, 256, (192, 320), dtype=np.uint8)
    result = motion(np.roll(img, direction * i, axis=1) for i in (0, 4, 8))
    assert result["x_pct"] == pytest.approx(direction * 2.5, abs=0.1)
    assert abs(result["y_pct"]) < 0.1
    assert abs(result["zoom_pct"]) < 0.1
    assert result["inlier_pct"] > 90


def test_blank():
    with pytest.raises(ValueError, match="features"):
        motion([np.zeros((192, 320), np.uint8)] * 2)


def test_negative_travel_links_prompt_and_path():
    from realizer.film_previs import trajectory
    from realizer.film_project import Camera

    camera = Camera(path="track", travel_m=-1)
    assert "track left" in camera.movement
    _, pos, aim = trajectory(camera.model_dump(), 22)[-1]
    assert pos[0] == aim[0] == -1
    assert Camera(path="track", travel_m=-1, movement="custom").movement == "custom"
    for path, travel in [("push", -1), ("track", 0), ("track", -51)]:
        with pytest.raises(ValueError):
            Camera(path=path, travel_m=travel)


def test_track_selection(monkeypatch):
    from realizer import film_camera_eval as evaluator
    from realizer.film_passes import check_track

    def measure(name, stride=1):
        assert stride == 1
        return {
            "x_pct": {"a": 2, "b": -4}[name],
            "y_pct": 0,
            "zoom_pct": 1,
            "inlier_pct": 70,
        }

    monkeypatch.setattr(evaluator, "measure", measure)
    record = {
        "selected": "a",
        "takes": [
            {
                "name": name,
                "score": score,
                "path": name,
                "notes": [],
                "eligible": True,
                "status": "selected" if name == "a" else "alternate",
            }
            for name, score in [("a", 95), ("b", 90)]
        ],
    }
    record["takes"].append({"status": "failed"})
    check_track(record, 1)
    assert record["selected"] == "b"
    assert record["takes"][0]["track"]["status"] == "wrong_direction"
    assert evaluator.track_status(measure("a"), -1) == "matched"
    assert evaluator.track_status({**measure("b"), "zoom_pct": 12}, 1) == "off_axis"
    assert (
        evaluator.track_status({**measure("b"), "inlier_pct": 20}, 1) == "inconclusive"
    )
    with pytest.raises(ValueError, match="lateral"):
        check_track(record, -1)
    assert "selected" not in record


def test_track_selection_changes_base_seed(tmp_path, monkeypatch):
    import asyncio
    import json

    from realizer import film_camera_eval, film_passes
    from realizer.film_project import Camera, Project, Shot

    first = tmp_path / "anchor.jpg"
    first.write_bytes(b"test")
    shot = Shot(
        prompt="City",
        first_frame=first,
        takes=2,
        camera=Camera(path="track", travel_m=-1.2),
    )
    project = Project(title="Street test", shots=[shot])
    seeds = []

    async def profile(self, partition, quality):
        return (24, 12.0) if quality == "base" else (4, 6.0)

    async def choose(
        project, shot, client, plan, folder, config, vision, record, *args, **kwargs
    ):
        seeds.append(record["seed_base"])
        assert client.camera_rays["poses"][-1][1] == pytest.approx(-1.2)
        names = ["wrong", "good"] if record["quality"] == "turbo4" else ["good"]
        record.update(
            selected=names[0],
            takes=[
                {
                    "name": n,
                    "path": n,
                    "eligible": True,
                    "score": 90 - i,
                    "notes": [],
                    "seed": record["seed_base"] + i,
                    "status": "alternate" if i else "selected",
                }
                for i, n in enumerate(names)
            ],
        )

    def measure(path, stride):
        return {
            "x_pct": 5 if path == "good" else -5,
            "y_pct": 0,
            "zoom_pct": 0,
            "inlier_pct": 90,
        }

    monkeypatch.setattr(film_passes.OmniClient, "require_profile", profile)
    monkeypatch.setattr(film_passes, "choose", choose)
    monkeypatch.setattr(film_camera_eval, "measure", measure)
    out = tmp_path / "shoot"
    asyncio.run(
        film_passes.shoot(
            project,
            1,
            out,
            "http://draft",
            "http://base",
            camera=True,
            verify_track=True,
        )
    )
    assert seeds == [project.seed, project.seed + 1]
    report = json.loads((out / "report.json").read_text())
    assert report["draft"] == report["selected"] == "good"
    assert report["passes"][0]["takes"][0]["track"]["status"] == "wrong_direction"


def test_mid_shot_reversal_despite_correct_endpoint():
    img = np.random.default_rng(22).integers(0, 256, (192, 320), dtype=np.uint8)
    steady = motion(np.roll(img, i, axis=1) for i in (0, 2, 4, 6, 8))
    reverse = motion(np.roll(img, i, axis=1) for i in (0, 6, 2, 6, 8))
    assert reverse["x_pct"] == pytest.approx(steady["x_pct"], abs=0.1)
    assert steady["x_backtrack_pct"] < 0.1
    assert steady["x_linear_max_error_pct"] < 0.1
    assert reverse["x_backtrack_pct"] == pytest.approx(1.25, abs=0.1)
    assert reverse["x_linear_max_error_pct"] == pytest.approx(1.25, abs=0.1)


def test_anchor_tracks_structure_despite_foreground_shift():
    from realizer.film_camera_eval import anchor_motion

    first = np.random.default_rng(8).integers(0, 256, (320, 640), dtype=np.uint8)
    last = np.roll(first, 40, axis=1)
    last[:160] = np.roll(first[:160], -64, axis=1)
    result = anchor_motion(first, last, [200, 20, 240, 120])
    assert result["status"] == "measured"
    assert result["x_pct"] == pytest.approx(-10, abs=0.1)
    assert abs(result["zoom_pct"]) < 0.1


def test_anchor_rejects_bad_box_and_blank_image():
    from realizer.film_camera_eval import anchor_motion

    blank = np.zeros((128, 128), dtype=np.uint8)
    with pytest.raises(ValueError, match="anchor"):
        anchor_motion(blank, blank, (110, 0, 50, 50))
    result = anchor_motion(blank, blank, (0, 0, 100, 100))
    assert result["status"] == "inconclusive"
    assert "zoom_pct" not in result
