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


def test_reference_track_normalizes_time_and_measures_midpoint():
    from realizer.film_camera_eval import compare_track

    start = {"inlier_pct": 90, "x_trace_pct": [0, 5, 10]}
    candidate = {"inlier_pct": 88, "x_trace_pct": [0, 2.5, 5, 7.5, 10]}
    assert compare_track(start, candidate)["x_rmse_pct"] == 0
    candidate["x_trace_pct"][2] = -3
    result = compare_track(start, candidate)
    assert result["x_rmse_pct"] > 0 and result["peak_error_at"] == 0.5
    assert result["x_end_error_pct"] == 0
    candidate["inlier_pct"] = 20
    assert compare_track(start, candidate)["status"] == "inconclusive"


def test_projected_points_follow_matching_frame(monkeypatch):
    from realizer.film_camera_eval import projection_error

    rng = np.random.default_rng(7)
    img = rng.integers(0, 256, (192, 320, 3), dtype=np.uint8)

    class Capture:
        def __init__(self, first):
            self.frames = iter([first, np.roll(first, 4, axis=1)])

        def get(self, key):
            return 2

        def read(self):
            return True, next(self.frames)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture(img))
    points = [[x / 320, 0.5, (x + 4) / 320, 0.5, 2] for x in range(40, 280, 8)]
    report = projection_error("test", [points])
    assert report["mean_median_px"] < 0.1
    assert report["samples"][0]["motion_ratio"] == pytest.approx(1, abs=0.02)
    img.fill(0)
    assert projection_error("test", [points])["mean_median_px"] is None


def test_end_frame_snap_is_not_tracking():
    from realizer.film_camera_eval import track_status

    img = np.random.default_rng(51).integers(0, 256, (192, 320), dtype=np.uint8)
    good = motion(np.roll(img, i, axis=1) for i in range(17))
    snap = motion(np.roll(img, i, axis=1) for i in [0] * 16 + [16])
    reverse = motion(np.roll(img, i, axis=1) for i in [0, 2, 4, 6, 8, 6, 4, 2, 4, 6, 8, 10, 12, 14, 16])
    assert track_status(good, -1) == "matched"
    assert track_status(snap, -1) == "jump"
    assert track_status(reverse, -1) == "reversal"


def test_temporal_tracker_follows_measured_shift_not_target(monkeypatch):
    from realizer.film_camera_eval import projection_error

    img = np.random.default_rng(51).integers(0, 256, (192, 320, 3), dtype=np.uint8)
    shifts = list(range(0, 97, 4))

    class Capture:
        def __init__(self, path):
            self.frames = (np.roll(img, step, axis=1) for step in shifts)

        def get(self, key):
            return len(shifts)

        def read(self):
            return True, next(self.frames)

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", Capture)
    tracks = [
        [[x / 320, y / 192, (x + step) / 320, y / 192, 2]
         for x in range(32, 192, 12) for y in range(48, 160, 24)]
        for step in shifts[1:]
    ]
    good = projection_error("test", tracks, temporal=True)
    assert good["mean_median_px"] < 0.1
    for row in tracks:
        for point in row:
            point[2] = point[0]
    wrong = projection_error("test", tracks, temporal=True)
    assert wrong["samples"][-1]["median_px"] == pytest.approx(96, abs=0.1)
    assert wrong["samples"][-1]["matched"] == good["samples"][-1]["matched"]


@pytest.mark.parametrize(
    "stride, indices", [(3, [0, 3, 4]), (2, [0, 2, 4]), (10, [0, 4])]
)
def test_sampled_pan_includes_last_frame_at_actual_time(monkeypatch, stride, indices):
    from realizer.film_camera_eval import compare_track, measure

    image = np.random.default_rng(7).integers(0, 256, (160, 672, 3), dtype=np.uint8)

    class Capture:
        frames = iter(np.roll(image, i * 2, axis=1) for i in range(5))

        def read(self):
            frame = next(self.frames, None)
            return frame is not None, frame

        def release(self):
            pass

    monkeypatch.setattr(cv2, "VideoCapture", lambda path: Capture())
    result = measure("pan", stride, trace=True)
    assert result["trace_times"] == [i / 4 for i in indices]
    assert result["x_pct"] == pytest.approx(100 * 8 / 672, abs=0.03)
    assert result["x_linear_max_error_pct"] < 0.03
    reference = {"x_trace_pct": [0, 100 * 8 / 672], "inlier_pct": 100}
    assert compare_track(reference, result)["x_rmse_pct"] < 0.03
