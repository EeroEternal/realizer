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
