import base64
import io
import json
import subprocess
from pathlib import Path

import httpx
import numpy as np
import pytest

Image = pytest.importorskip("PIL.Image")
cv2 = pytest.importorskip("cv2")

from realizer import film_long_take as lt
from realizer import film_long_take_qa as ltqa
from realizer.config import Settings
from realizer.context_ir import compile_project_shot
from realizer.film_project import Project
from realizer.media import ffmpeg_path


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


def _write_test_mp4(path: Path, frames_bgr: list[np.ndarray], fps: int = 24) -> Path:
    h, w = frames_bgr[0].shape[:2]
    subprocess.run(
        [
            ffmpeg_path(),
            "-y",
            "-v",
            "error",
            "-f",
            "rawvideo",
            "-pix_fmt",
            "bgr24",
            "-s",
            f"{w}x{h}",
            "-r",
            str(fps),
            "-i",
            "-",
            "-an",
            "-c:v",
            "libx264",
            "-pix_fmt",
            "yuv420p",
            str(path),
        ],
        input=b"".join(f.tobytes() for f in frames_bgr),
        check=True,
    )
    return path


def test_shared_endpoints_compile_for_omni(inputs):
    source, frames, style, out = inputs
    source.shots[0].use_previs = True
    source.shots[1].continue_previous = True
    source.shots[1].duration = 6
    path = lt.plan(*inputs, render=lt.preview, mode="preview")
    project = Project.load(path)
    assert source.shots[1].continue_previous
    assert project.anchor_shots() == [None] * 3
    assert not project.shots[0].check_color_continuity
    assert project.shots[1].check_color_continuity
    manifest = json.loads((out / "timeline.json").read_text())
    assert [a["seconds"] for a in manifest["anchors"]] == [0, 5, 11, 16]
    assert "mooring posts" in manifest["anchors"][1]["prompt"]
    assert "toward the ferry" in manifest["anchors"][1]["prompt"]
    assert "Single instantaneous freeze-frame" in manifest["anchors"][1]["prompt"]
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
        assert "Picture 1 aligns with the 0.00-second mark" in compiled.plan.prompt


def test_chain_first_and_actor_sheet_lock_identity(inputs, tmp_path):
    project, frames, style, out = inputs
    actor_sheet = tmp_path / "actor_turnaround.png"
    Image.new("RGB", (12, 8), (10, 120, 220)).save(actor_sheet)

    seen_refs = []

    def fake_render(geometry: Image.Image, ref: Image.Image, prompt: str) -> Image.Image:
        seen_refs.append((ref.size, ref.getpixel((1, 1)), prompt))
        # Paint anchor-000 distinctively so we can verify anchors 1..3 chain from anchor-000!
        color = (200, 40, 90) if len(seen_refs) == 1 else (90, 140, 190)
        return Image.new("RGB", geometry.size, color)

    path = lt.plan(
        project,
        frames,
        style,
        out,
        render=fake_render,
        mode="edit/chained",
        actor_sheet=actor_sheet,
        chain_first=True,
    )
    assert Project.load(path)
    manifest = json.loads((out / "timeline.json").read_text())
    assert manifest["chain_first"] is True
    assert manifest["actor_sheet"] == "actor_sheet.png"
    assert [a["chained_from_anchor_0"] for a in manifest["anchors"]] == [False, True, True, True]
    # Anchor 0 received style+actor board (width 8 + 12 = 20, orange left); anchors 1..3 received R0+actor board (width 32 + 27 = 59, crimson left)
    assert seen_refs[0][0] == (20, 8)
    assert seen_refs[1][0][0] > 32
    assert seen_refs[1][1] == (200, 40, 90)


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


def test_long_take_qa_detects_cut_freeze_and_stitches_seams(tmp_path):
    rng = np.random.default_rng(7)
    base_tex = rng.integers(30, 210, size=(96, 256, 3), dtype=np.uint8)

    # Segment 1: smooth horizontal scroll (4 px/frame) across 16 frames
    seg1_frames = [base_tex[:, 2 * i : 2 * i + 128].copy() for i in range(16)]
    # Segment 2: shares exact boundary frame seg1[-1] at index 0, then continues smooth scroll!
    seg2_frames = [base_tex[:, 2 * (15 + i) : 2 * (15 + i) + 128].copy() for i in range(16)]

    p1 = _write_test_mp4(tmp_path / "seg1.mp4", seg1_frames)
    p2 = _write_test_mp4(tmp_path / "seg2.mp4", seg2_frames)

    r1 = ltqa.screen_segment(p1)
    assert r1["passed"] is True
    assert not r1["hidden_cuts"]
    assert r1["max_freeze_s"] == 0.0

    seam_smooth = ltqa.evaluate_seam(p1, p2, window=5)
    assert seam_smooth["seam_psnr_db"] > 28.0
    assert seam_smooth["boundary_velocity_jump"] < 0.25

    # Now create a defective clip with an abrupt color cut and 8 frozen frames
    bad_frames = list(seg1_frames[:6]) + [seg1_frames[5].copy() for _ in range(8)]
    cut_frame = np.zeros_like(seg1_frames[0])
    cut_frame[..., 2] = 240
    bad_frames.extend([cut_frame.copy(), cut_frame.copy()])
    p_bad = _write_test_mp4(tmp_path / "bad.mp4", bad_frames)
    r_bad = ltqa.screen_segment(p_bad)
    assert r_bad["passed"] is False
    assert r_bad["freeze_spans"]
    assert r_bad["hidden_cuts"]

    # Verify event retiming & anchor-deduplicated stitch (16 + 16 - 1 = 31 frames)
    sched = ltqa.retime_events(24, 24.0, [{"target_frame": 10, "observed_frame": 13}])
    assert sched[0] == 0 and sched[-1] == 23 and sched[10] == 13 and np.all(np.diff(sched) >= 0)

    stitched_out = tmp_path / "stitched.mp4"
    stitch_rep = ltqa.stitch_long_take([p1, p2], stitched_out, deduplicate_anchors=True)
    assert stitched_out.is_file()
    assert stitch_rep["deduplicated_boundary_frames"] == 1
    assert stitch_rep["total_frames"] == 31
