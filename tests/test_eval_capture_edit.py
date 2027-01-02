import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from examples.eval_capture_edit import (
    full_anchor_scores,
    orange_scores,
    shared_errors,
    static_tracks,
)


def test_only_common_landmarks_and_sufficient_support():
    tracks = [
        [np.full(12, 3.0), np.full(12, 99.0), np.array([1.0] * 12 + [99.0] * 13)],
        [np.full(12, 5.0), np.array([2.0] * 11 + [np.nan]), np.array([7.0] * 12 + [np.nan] * 13)],
    ]
    count, means = shared_errors(tracks)
    assert count == 2 and means == pytest.approx([2.0, 6.0])
    assert shared_errors([[np.ones(11)], [np.ones(11)]]) == (0, [None, None])


def test_orange_overlap_ignores_separate_distractors_but_counts_excess():
    image = np.zeros((30, 30, 3), np.uint8)
    target = np.zeros((30, 30), bool)
    assert orange_scores(image, target) is None
    target[5:10, 5:10] = True
    image[15:30] = (50, 96, 215)
    assert orange_scores(image, target) == (0, 0, None)
    image[target] = (50, 96, 215)
    assert orange_scores(image, target) == (1, 1, 0)
    image[5:10, 10:15] = (50, 96, 215)
    assert orange_scores(image, target) == pytest.approx((0.5, 0.5, 2.5))


def test_matched_run_preserves_inputs_and_never_overwrites(tmp_path, monkeypatch):
    import httpx
    from PIL import Image

    from examples import render_capture_pair

    for file in ("frame001.png", "frame124.png"):
        Image.new("RGB", (640, 384)).save(tmp_path / file)
    calls = []

    def handler(request):
        if request.method == "GET":
            return httpx.Response(200, json={"geometry_grid": [124, 384, 640]})
        assert request.url.path == "/v1/videos/sync"
        assert b"frame001.png" in request.content and b"frame124.png" in request.content
        assert b"3103" in request.content
        status = "on" if b"geometry_guide" in request.content else "off"
        calls.append(status)
        return httpx.Response(200, headers={"X-H3-Geometry-Guide": status}, content=status.encode())

    client = httpx.Client
    monkeypatch.setattr(
        httpx, "Client", lambda **kw: client(transport=httpx.MockTransport(handler), **kw)
    )
    render_capture_pair.run(tmp_path, "edited", "http://localhost", 3103)
    assert (tmp_path / "generated.mp4").read_bytes() == b"on"
    assert (tmp_path / "baseline.mp4").read_bytes() == b"off"
    with pytest.raises(FileExistsError):
        render_capture_pair.run(tmp_path, "edited", "http://localhost", 3103)
    assert calls == ["on", "off"]


def test_anchor_counts_misses_and_excludes_invisible_frames():
    mask = np.zeros((6, 6), np.uint8)
    mask[1:4, 1:4] = 1
    blank = np.zeros((6, 6, 3), np.uint8)
    seen = blank.copy()
    seen[mask.astype(bool)] = (50, 96, 215)
    scores = full_anchor_scores([seen, blank, seen], [mask, mask, mask * 0])
    assert scores == {
        "visible_frames": 2,
        "detected_frames": 1,
        "box_iou": 0.5,
        "center_median_px": 0,
        "center_p90_px": 0,
    }


def test_appearance_offset_handles_image_edges_and_missing_targets():
    from examples.eval_capture_edit import appearance_offset

    mask = np.zeros((20, 20), np.uint8)
    mask[:6, :6] = 1
    image = np.zeros((20, 20, 3), np.uint8)
    template = np.random.default_rng(12).integers(0, 256, (6, 6, 3), dtype=np.uint8)
    image[3:9, 4:10] = template
    assert appearance_offset(image, mask, template) == pytest.approx((5, 1), abs=1e-5)
    assert appearance_offset(image, mask * 0, template) is None
    assert appearance_offset(image, mask, template * 0) is None


def test_static_camera_tracks_drop_boat_ids_but_keep_buildings(tmp_path):
    np.savez(tmp_path / "sample-000.npz", point_id=[[2, 0, 1]])
    np.savez(tmp_path / "provenance.npz", object_id=[2, 0, 1])
    tracks = [[(x, 0.5, 0.1, 0.2, 5) for x in (0.15, 0.5, 0.85)]]
    row = {"trajectory_tracks": tracks, "object_ids": {"1": "tower", "2": "boat"}}
    assert static_tracks(tmp_path, row) == tracks
    row["edit"] = {"boats": {"boat": {}}}
    assert static_tracks(tmp_path, row) == [[tracks[0][0], tracks[0][2]]]
