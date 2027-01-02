import hashlib
import json

import httpx
import pytest
from PIL import Image

from examples.render_capture_pair import run


def test_style_pair(tmp_path, monkeypatch):
    anchors = [tmp_path / f"anchor-{i:03}.png" for i in range(2)]
    for path, color in zip(anchors, ("red", "blue"), strict=True):
        Image.new("RGB", (640, 384), color).save(path)
    out = tmp_path / "style"
    posts = []

    def request(req):
        if req.url.path == "/health":
            return httpx.Response(200, json={"geometry_grid": [124, 384, 640]})
        assert req.url.path == "/v1/videos/sync"
        posts.append(req.content)
        assert req.content.index(anchors[0].read_bytes()) < req.content.index(
            anchors[1].read_bytes()
        )
        guide = "on" if b"geometry_guide" in req.content else "off"
        return httpx.Response(200, headers={"X-H3-Geometry-Guide": guide}, content=b"video")

    client = httpx.Client(transport=httpx.MockTransport(request), base_url="http://test")
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    args = tmp_path, "edited", "http://test", 3103
    run(*args, anchors=anchors, out=out)
    assert len(posts) == 2
    for name in ("generated", "baseline"):
        record = json.loads((out / f"{name}.json").read_text())
        assert (
            record["anchor_sha256"]["last_reference"]
            == hashlib.sha256(anchors[1].read_bytes()).hexdigest()
        )
        assert (out / f"{name}.mp4").read_bytes() == b"video"
    with pytest.raises(FileExistsError):
        run(*args, anchors=anchors, out=out)


def test_invalid_anchor(tmp_path):
    args = tmp_path, "edited", "http://test", 3103
    path = tmp_path / "wrong.png"
    Image.new("RGB", (384, 640)).save(path)
    with pytest.raises(ValueError, match="--out"):
        run(*args, anchors=[path, path])
    with pytest.raises(ValueError, match="640x384"):
        run(*args, anchors=[path, path], out=tmp_path / "style")


def test_sequence_client_passes_only_adjacent_handles(tmp_path, monkeypatch):
    from examples.render_capture_sequence import run as render_sequence

    path = tmp_path / "sequence.json"
    path.write_text(json.dumps({"segments": [{}, {}, {}]}))
    for n in range(1, 4):
        folder = tmp_path / f"segment-{n:03}"
        folder.mkdir()
        for frame in (1, 124):
            Image.new("RGB", (640, 384), "blue").save(folder / f"frame{frame:03}.png")
    posts = []

    def request(req):
        if req.url.path == "/health":
            return httpx.Response(
                200, json={"geometry_segments": 3, "geometry_grid": [124, 384, 640]}
            )
        posts.append(req.content)
        n = len(posts)
        headers = {"X-H3-Geometry-Guide": "on"}
        if n < 3:
            headers["X-H3-Continuation"] = f"handoff-{n}"
        return httpx.Response(200, headers=headers, content=b"video")

    client = httpx.Client(transport=httpx.MockTransport(request), base_url="http://test")
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    render_sequence(path, "http://test", "silent", mix=0.65, carry=0.35)
    assert b"handoff" not in posts[0]
    assert b"handoff-1" in posts[1]
    assert b"handoff-2" in posts[2] and b"handoff-1" not in posts[2]
    assert (tmp_path / "segment-003" / "continued.mp4").read_bytes() == b"video"
    with pytest.raises(FileExistsError):
        render_sequence(path, "http://test", "silent")


def test_sequence_renders_bridges_from_adjacent_midpoints(tmp_path, monkeypatch):
    from examples import render_capture_sequence as seq

    path = tmp_path / "sequence.json"
    path.write_text(json.dumps({"segments": [{}, {}, {}], "bridges": [{}, {}]}))
    for i in range(1, 4):
        folder = tmp_path / f"segment-{i:03}"
        folder.mkdir()
        for name in ("frame001.png", "frame124.png"):
            (folder / name).write_bytes(b"input")
        if i < 3:
            (tmp_path / f"bridge-{i:03}").mkdir()
    posts = []

    def request(req):
        if req.url.path == "/health":
            return httpx.Response(
                200,
                json={
                    "geometry_segments": 3,
                    "geometry_grid": [124, 384, 640],
                    "geometry_bridges": 2,
                },
            )
        posts.append(req.content)
        headers = {"X-H3-Geometry-Guide": "on"}
        if len(posts) < 3:
            headers["X-H3-Continuation"] = "next"
        return httpx.Response(200, headers=headers, content=f"generated-{len(posts)}".encode())

    client = httpx.Client(transport=httpx.MockTransport(request), base_url="http://test")
    monkeypatch.setattr(httpx, "Client", lambda **kwargs: client)
    monkeypatch.setattr(seq, "midpoint", lambda path: path.read_bytes())
    seq.run(path, "http://test", "silent", mix=0.65, bridges=True, late_strength=0.55)
    assert len(posts) == 5
    assert all(b'"late_strength": 0.55' in post for post in posts)
    for n, post in enumerate(posts[3:], 1):
        assert f'"bridge": {n}'.encode() in post and b"continuation" not in post
        assert post.index(f"generated-{n}".encode()) < post.index(f"generated-{n + 1}".encode())
        assert (
            tmp_path / f"bridge-{n:03}/continued.mp4"
        ).read_bytes() == f"generated-{n + 3}".encode()


def test_midpoint_uses_frame_63(tmp_path):
    cv2 = pytest.importorskip("cv2")
    np = pytest.importorskip("numpy")
    from examples.render_capture_sequence import midpoint
    from realizer.film_capture import encode

    path = tmp_path / "part.mp4"
    with encode(path) as stream:
        for i in range(124):
            stream.write(bytes([190 if i == 62 else 55]) * 640 * 384 * 3)
    frame = cv2.imdecode(np.frombuffer(midpoint(path), np.uint8), cv2.IMREAD_COLOR)
    assert frame.mean() == pytest.approx(190, abs=6)
