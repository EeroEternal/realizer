import pytest

np = pytest.importorskip("numpy")
pytest.importorskip("cv2")

from examples.eval_capture_edit import orange_scores, shared_errors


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
