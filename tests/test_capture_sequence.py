import json

import pytest

np = pytest.importorskip("numpy")
cv2 = pytest.importorskip("cv2")

from realizer.film_capture import (
    blend_bridge,
    bridge_anchors,
    encode,
    join,
    rasterize,
    render,
)
from realizer.film_capture_edit import Edit
from realizer.film_capture_plan import motion_peaks


@pytest.mark.parametrize("bridges", [False, True])
def test_sequence_keeps_boats_camera_plate_and_water_in_sync(tmp_path, bridges):
    pose = {"C": [0, 0, 6], "R": [[1, 0, 0], [0, 0, -1], [0, 1, 0]], "f": 320, "cx": 320, "cy": 192}
    meta = {
        "schema": "realizer.capture.v1",
        "poses": {"0": pose, "246": {**pose, "C": [1, 0, 6]}},
        "width": 640,
        "height": 384,
        "fps": 24,
        "units": "arbitrary",
        "dense_points": 1,
    }
    (tmp_path / "world.json").write_text(json.dumps(meta))
    np.savez(
        tmp_path / "mvs_cloud.npz",
        xyz=[[0, 15, 5]],
        rgb=np.array([[1, 2, 3]], np.uint8),
        confidence=[1.0],
        support=[1],
    )
    (tmp_path / "reference.json").write_text(json.dumps({"source_frames": list(range(247))}))
    with encode(tmp_path / "reference.mp4") as stream:
        for i in range(247):
            stream.write(bytes([i]) * 640 * 384 * 3)
    edit = Edit(
        camera={"follow": ["launch"], "orbit_deg": -5, "motion_limits": {"max_speed": 5}},
        boats={"launch": {"route": [[-4, 20], [0, 21], [4, 20]], "size": [2, 1, 1]}},
        water_z=0,
        water={"bounds": [[-6, 18], [6, 23]]},
    )
    out = tmp_path / "guides"
    path = render(
        tmp_path,
        out,
        edit=edit,
        background=tmp_path,
        anchor_object="launch",
        segments=2,
        bridges=bridges,
    )
    info = json.loads(path.read_text())
    assert info["frames"] == 247
    assert [(s["start"], s["end"]) for s in info["segments"]] == [(0, 123), (123, 246)]
    a, b = [(out / s["manifest"]).parent for s in info["segments"]]
    left, right = [json.loads((p / "manifest.json").read_text())[0] for p in (a, b)]
    assert (a / "frame124.png").read_bytes() == (b / "frame001.png").read_bytes()
    assert left["camera"]["world_to_camera"][-1] == right["camera"]["world_to_camera"][0]
    assert right["camera"]["source_frames"] == list(range(123, 247))
    assert left["boat_poses_xyz_yaw_rad"][-1] == right["boat_poses_xyz_yaw_rad"][0]
    assert right["boat_poses_xyz_yaw_rad"][0]["launch"][:2] == [0, 20.5]
    assert right["boat_poses_xyz_yaw_rad"][-1]["launch"][:2] == [4, 20]
    assert info["camera_motion"] == motion_peaks(
        {"poses": left["camera"]["poses"] + right["camera"]["poses"][1:]}
    )
    with np.load(a / "water.npz") as prev, np.load(b / "water.npz") as nxt:
        assert np.array_equal(prev["alpha"][-1], nxt["alpha"][0])
        assert nxt["alpha"][0, :, :, 1].any()
    with np.load(a / "sample-123.npz") as prev, np.load(b / "sample-000.npz") as nxt:
        for key in prev.files:
            assert np.array_equal(prev[key], nxt[key])
    if bridges:
        assert info["bridges"] == [
            {"manifest": "bridge-001/manifest.json", "start": 62, "end": 185}
        ]
        folder = out / "bridge-001"
        bridge = json.loads((folder / "manifest.json").read_text())[0]
        assert bridge["camera"]["source_frames"] == list(range(62, 186))
        for key in ("boat_poses_xyz_yaw_rad", "visibility"):
            assert bridge[key] == left[key][62:] + right[key][1:63]
        with (
            np.load(folder / "water.npz") as middle,
            np.load(a / "water.npz") as prev,
            np.load(b / "water.npz") as nxt,
        ):
            assert np.array_equal(
                middle["alpha"], np.concatenate([prev["alpha"][62:], nxt["alpha"][1:63]])
            )
        bridge_anchors(path, "guide.mp4")
        for part, f in [(a, "frame001.png"), (b, "frame124.png")]:
            reader = cv2.VideoCapture(str(part / "guide.mp4"))
            reader.set(cv2.CAP_PROP_POS_FRAMES, 62)
            assert np.array_equal(reader.read()[1], cv2.imread(str(folder / "anchors" / f)))
            reader.release()
    movie = join(path, tmp_path / "joined.mp4", bridge_clip="guide.mp4" if bridges else None)
    cap = cv2.VideoCapture(str(movie))
    assert cap.get(cv2.CAP_PROP_FRAME_COUNT) == 247
    cap.release()


def test_join_rejects_short_segment_without_partial_output(tmp_path):
    p = tmp_path / "sequence.json"
    p.write_text(
        json.dumps(
            {
                "frames": 124,
                "fps": 24,
                "segments": [{"manifest": "segment-001/manifest.json", "start": 0, "end": 123}],
            }
        )
    )
    folder = tmp_path / "segment-001"
    folder.mkdir()
    with encode(folder / "guide.mp4") as stream:
        stream.write(bytes(640 * 384 * 3))
    target = tmp_path / "joined.mp4"
    with pytest.raises(ValueError, match="invalid frame"):
        join(p, target)
    assert not target.exists()


def test_long_plan_samples_seam_once_and_checks_entire_trajectory():
    from realizer.film_capture_camera import Survey
    from realizer.film_capture_plan import plan_camera

    pose = {"C": [0, 0, 6], "R": [[1, 0, 0], [0, 0, -1], [0, 1, 0]], "f": 320, "cx": 320, "cy": 192}
    survey = Survey({"0": pose, "246": pose}, 640, 384, 24)
    with pytest.raises(ValueError, match="segment"):
        survey.path(0, 0)
    camera = survey.path(0, 2)
    edit = Edit(
        camera={"follow": ["launch"], "tilt_deg": 15, "motion_limits": {"max_speed": 1}},
        boats={"launch": {"route": [[0, 10], [1, 10], [2, 10]]}},
        water_z=0,
    )
    camera["world_to_camera"][123][0][3] = -2
    # The full-rate motion check must include this isolated jump at the seam.
    with pytest.raises(ValueError, match="max_speed"):
        plan_camera(camera, edit, {}, None, None, None, None)
    camera = survey.path(0, 2)
    xyz = np.array([[0, 10, 0]], np.float32)

    def project(i, matrix):
        xyz[0, 0] = i / 123
        depth, index = rasterize(xyz, matrix)
        return depth, index, None, None, None

    _, _, info = plan_camera(
        camera, edit, {}, xyz, {"launch": (slice(0, 1), None)}, project, rasterize
    )
    assert len(info["sample_indices"]) == 49
    assert info["sample_indices"].count(123) == 1


def test_blend_keeps_shared_time_and_unmodified_outer_frames(tmp_path):
    info = {"fps": 24, "frames": 247, "segments": []}
    colors = [40, 160]
    for i, color in enumerate(colors):
        folder = tmp_path / f"segment-{i + 1:03}"
        folder.mkdir()
        info["segments"].append(
            {"start": 123 * i, "end": 123 * (i + 1), "manifest": folder.name + "/manifest.json"}
        )
        with encode(folder / "guide.mp4") as stream:
            frame = bytes([color]) * 640 * 384 * 3
            for _ in range(124):
                stream.write(frame)
    sequence = tmp_path / "sequence.json"
    sequence.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="radius"):
        join(sequence, tmp_path / "out.mp4", blend=63)
    path = join(sequence, tmp_path / "out.mp4", blend=4)
    cap = cv2.VideoCapture(str(path))
    values = [cap.read()[1].mean() for _ in range(247)]
    assert not cap.grab()
    cap.release()
    assert values[119] == pytest.approx(40, abs=6)
    assert values[123] == pytest.approx(100, abs=6)
    assert values[127] == pytest.approx(160, abs=6)
    assert np.all(np.diff(values[119:128]) > 0)


def test_bridge_fades_are_aligned_across_three_segments(tmp_path, monkeypatch):
    from realizer import film_capture

    info = {"fps": 24, "frames": 370, "segments": [], "bridges": []}
    for i in range(3):
        start = 123 * i
        info["segments"].append(
            {"start": start, "end": start + 123, "manifest": f"segment-{i + 1:03}/manifest.json"}
        )
        if i < 2:
            info["bridges"].append(
                {
                    "start": start + 62,
                    "end": start + 185,
                    "manifest": f"bridge-{i + 1:03}/manifest.json",
                }
            )

    def fake_frames(path):
        value = {"bridge-001": 120, "bridge-002": 200}.get(path.parent.name, 40)
        frame = np.full((384, 640, 3), value, np.uint8)
        for _ in range(124):
            yield frame

    monkeypatch.setattr(film_capture, "read_segment", fake_frames)
    seq = tmp_path / "sequence.json"
    seq.write_text(json.dumps(info))
    target = tmp_path / "joined.mp4"
    for opts in ({"fade": 0}, {"fade": 62}, {"blend": 1}):
        with pytest.raises(ValueError, match="fade"):
            join(seq, target, bridge_clip="bridge.mp4", **opts)
    join(seq, target, bridge_clip="bridge.mp4", fade=48)
    cap = cv2.VideoCapture(str(target))
    levels = [cap.read()[1].mean() for _ in range(370)]
    assert not cap.grab()
    cap.release()
    for index, value in [
        (62, 40),
        (86, 80),
        (123, 120),
        (124, 120),
        (161, 80),
        (185, 40),
        (209, 120),
        (246, 200),
        (308, 40),
    ]:
        assert levels[index] == pytest.approx(value, abs=6)
    info["bridges"][1]["start"] += 1
    seq.write_text(json.dumps(info))
    with pytest.raises(ValueError, match="bridge order"):
        join(seq, tmp_path / "bad.mp4", bridge_clip="bridge.mp4")
    assert not (tmp_path / "bad.mp4").exists()


def test_alignment_tracks_known_shift_without_double_edges():
    rng = np.random.default_rng(2)
    source = cv2.GaussianBlur(rng.integers(0, 256, (112, 192, 3), dtype=np.uint8), (3, 3), 0.65)
    a, b = source[:, :176], source[:, 4:180]
    for shift in (1, 2, 3):
        weight = shift / 4
        expected = source[:, shift : shift + 176]
        aligned = blend_bridge(a, b, weight, "align")
        plain = cv2.addWeighted(a, 1 - weight, b, weight, 0)
        interior = np.s_[10:-10, 10:-10]
        assert (
            cv2.absdiff(aligned, expected)[interior].mean()
            < 0.2 * cv2.absdiff(plain, expected)[interior].mean()
        )
        assert np.max(cv2.absdiff(aligned, blend_bridge(b, a, 1 - weight, "align"))) <= 1
    assert np.array_equal(blend_bridge(a, b, 0, "align"), a)
    assert np.array_equal(blend_bridge(a, b, 1, "align"), b)
    assert np.array_equal(blend_bridge(a, a, 0.5, "align"), a)


def test_alignment_rejects_unreliable_flow_and_requires_bridge(tmp_path, monkeypatch):
    with pytest.raises(ValueError, match="requires a bridge"):
        join(tmp_path / "missing.json", tmp_path / "out.mp4", bridge_mode="align")
    # The same motion in both directions cannot describe a valid correspondence.
    monkeypatch.setattr(
        cv2, "calcOpticalFlowFarneback", lambda src, *args: np.full((*src.shape, 2), 3, np.float32)
    )
    a = np.full((64, 64, 3), 20, np.uint8)
    a[:, 20:40] = 180
    b = a + 40
    assert np.array_equal(blend_bridge(a, b, 0.5, "align"), a + 20)


def test_bridge_detail_recovers_contrast_without_motion(monkeypatch):
    def unexpected_flow(*args):
        pytest.fail("detail mode should not run motion estimation")

    monkeypatch.setattr(cv2, "calcOpticalFlowFarneback", unexpected_flow)
    a = np.full((32, 32, 3), 120, np.uint8)
    a[:, ::2] = 160
    b = np.full_like(a, 140)
    plain = blend_bridge(a, b, 0.5, "fade")
    enhanced = blend_bridge(a, b, 0.5, "detail")
    assert np.array_equal(plain, cv2.addWeighted(a, 0.5, b, 0.5, 0))
    assert plain.std() < enhanced.std() < a.std()
    assert cv2.absdiff(plain, enhanced).max() <= 12
    assert np.array_equal(blend_bridge(a, b, 1, "detail"), b)


def test_fixed_camera_can_outlast_survey_without_extrapolation():
    from realizer.film_capture_camera import Survey

    pose = {"C": [0, 0, 0], "R": np.eye(3).tolist(), "f": 320, "cx": 320, "cy": 192}
    survey = Survey({"0": pose, "10": {**pose, "C": [10, 0, 0]}}, 640, 384, 25)
    fixed = survey.path(9.5, 4, fixed_source=True)
    assert fixed["source_frames"] == [9.5] * 493
    assert all(pose[1] == 9.5 for pose in fixed["poses"])
    with pytest.raises(ValueError, match="outside"):
        survey.path(11, 4, fixed_source=True)
    with pytest.raises(ValueError, match="outside"):
        survey.path(9.5, 4)


def test_static_drift_compares_same_unedited_world_points():
    from examples.eval_capture_sequence import color_drift, static_colors

    ids = np.array([[0, 1, 2, -1]])
    owners = np.array([0, 0, 1])
    colors = static_colors(ids, owners, np.full((1, 4, 3), 80, np.uint8))
    assert colors[0].tolist() == [0, 1]
    second = (np.array([1, 2]), np.array([[75, 80, 90], [10, 20, 30]], np.uint8))
    assert color_drift([colors, second]) == {"shared_points": 1, "mae_from_first": [0.0, 5.0]}
    assert color_drift([colors, (np.array([3]), np.zeros((1, 3)))])["mae_from_first"] is None


def test_sequence_evaluator_uses_shared_frame_once(tmp_path, monkeypatch):
    from examples import eval_capture_sequence as evaluation

    path = tmp_path / "sequence.json"
    parts = [
        {"start": n * 123, "end": (n + 1) * 123, "manifest": f"segment-{n + 1:03}/manifest.json"}
        for n in range(3)
    ]
    path.write_text(json.dumps({"fps": 24, "frames": 370, "segments": parts}))
    clip = tmp_path / "joined.mp4"
    with encode(clip) as stream:
        for count, level in [(124, 30), (123, 90), (123, 180)]:
            frame = bytes([level]) * 640 * 384 * 3
            for _ in range(count):
                stream.write(frame)
    boundaries = []

    def metrics(folder, images):
        assert len(images) == 124
        boundaries.append([float(images[i].mean()) for i in (0, -1)])
        return {}, (np.array([1]), np.array([[1, 2, 3]]))

    monkeypatch.setattr(evaluation, "segment_metrics", metrics)
    result = evaluation.evaluate(path, clip)
    assert np.allclose(boundaries, [[30, 30], [30, 90], [90, 180]], atol=5)
    assert [s["after_frame"] for s in result["seams"]] == [124, 247]
    assert np.allclose([s["mae"] for s in result["seams"]], [60, 90], atol=5)
    assert all(s["nearby_median"] == 0 for s in result["seams"])
    assert result["street"]["frame_mae"] == pytest.approx(150 / 369, abs=0.03)
    assert result["street"]["mean_absolute_laplacian"] == 0
    assert result["street"]["mean_gradient"] == 0
    path.write_text(json.dumps({"fps": 24, "frames": 247, "segments": parts[:2]}))
    with pytest.raises(ValueError, match="too many"):
        evaluation.evaluate(path, clip)
