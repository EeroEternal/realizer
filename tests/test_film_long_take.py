import base64
import io
import json
from pathlib import Path

import httpx
import pytest

Image = pytest.importorskip("PIL.Image")

from realizer import film_long_take as lt
from realizer.config import Settings
from realizer.context_ir import compile_project_shot
from realizer.film_project import Project


@pytest.fixture
def inputs(tmp_path):
    project = Project.load(Path(__file__).parents[1] / "examples/long-take.json")
    frames = []
    for i in range(4):
        frame = tmp_path / f"{i}.png"
        Image.new("RGB", (32, 18), (20 * i, 30, 40)).save(frame)
        frames.append(frame)
    style = tmp_path / "master.png"
    Image.new("RGB", (8, 8), "orange").save(style)
    return project, frames, style, tmp_path / "result"


def test_shared_endpoints_compile_for_omni(inputs):
    source, frames, style, out = inputs
    source.shots[0].use_previs = True
    source.shots[1].continue_previous = True
    source.shots[1].duration = 6
    path = lt.plan(*inputs, render=lt.preview, mode="preview")
    project = Project.load(path)
    assert source.shots[1].continue_previous
    assert project.anchor_shots() == [None] * 3
    manifest = json.loads((out / "timeline.json").read_text())
    assert [a["seconds"] for a in manifest["anchors"]] == [0, 5, 11, 16]
    assert "mooring posts" in manifest["anchors"][1]["prompt"]
    assert "toward the ferry" in manifest["anchors"][1]["prompt"]
    assert lt.read_rgb(project.shots[0].first_frame).tobytes() != lt.read_rgb(frames[0]).tobytes()
    for i, shot in enumerate(project.shots):
        _, compiled = compile_project_shot(
            project, i + 1, provider="omni", settings=Settings(h3_provider="omni"),
            anchor_frame=shot.first_frame, last_frame=shot.last_frame,
        )
        assert compiled.plan.first_frame == str(out / f"anchor-{i:03}.png")
        assert compiled.plan.last_frame == str(out / f"anchor-{i+1:03}.png")
        assert not compiled.plan.reference_images
        assert f"[0-{shot.duration}s]" in compiled.plan.prompt


def test_edit_request_order_and_shared_style(inputs, monkeypatch):
    project, frames, style, out = inputs
    calls = []

    def post(url, *, headers, data, files, timeout):
        assert headers["Authorization"] == "Bearer test"
        assert data["model"] == "test-editor"
        assert [field for field, _ in files] == ["image[]", "image[]"]
        geometry, master = [lt.read_rgb(io.BytesIO(file[1])) for _, file in files]
        assert master.tobytes() == lt.read_rgb(style).tobytes()
        calls.append(geometry.getpixel((0, 0))[0])
        encoded = base64.b64encode(lt.png(geometry.resize((64, 36)))).decode()
        return httpx.Response(200, json={"data": [{"b64_json": encoded}]}, request=httpx.Request("POST", url))

    monkeypatch.setenv("REALIZER_STYLE_API_KEY", "test")
    monkeypatch.setattr(httpx, "post", post)
    edit = lt.image_editor("https://example.invalid/edit", "test-editor")
    path = lt.plan(*inputs, render=edit, mode="edit/test-editor")
    assert calls == [0, 20, 40, 60]
    assert lt.read_rgb(Project.load(path).shots[-1].last_frame).size == (32, 18)


@pytest.mark.parametrize("error", ["count", "source", "ratio", "corrupt"])
def test_preflight_before_render(inputs, error):
    project, frames, style, out = inputs
    if error == "count":
        frames.pop()
    elif error == "source":
        project.shots[-1].reference_images = [style]
    elif error == "ratio":
        Image.new("RGB", (16, 16)).save(frames[-1])
    else:
        frames[-1].write_bytes(b"bad")
    with pytest.raises((ValueError, OSError)):
        lt.plan(*inputs, render=lambda *_: pytest.fail("early request"), mode="edit")
    assert not out.exists()


def test_previs_cut(inputs):
    _, frames, _, out = inputs
    for i in (1, 2):
        stage = out / f"shot-{i:03}"
        stage.mkdir(parents=True)
        (stage / "start.png").write_bytes(frames[i - 1].read_bytes())
        (stage / "end.png").write_bytes(frames[i].read_bytes())
    assert len(lt.previs_frames(out, 2)) == 3
    (stage / "start.png").write_bytes(frames[3].read_bytes())
    with pytest.raises(ValueError, match="shot 2"):
        lt.previs_frames(out, 2)


def test_bad_render_does_not_publish_project(inputs):
    *_, out = inputs
    with pytest.raises(ValueError, match="aspect ratio"):
        lt.plan(*inputs, render=lambda *_: Image.new("RGB", (5, 5)), mode="edit")
    assert not (out / "project.json").exists()
