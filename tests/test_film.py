import asyncio
import json
import subprocess
from pathlib import Path

import httpx
import numpy as np
import pytest
from PIL import Image
from pydantic import ValidationError

from realizer import film
from realizer.config import Settings
from realizer.film_project import Project
from realizer.film_review import VisionReview, grade, review_frames
from realizer.h3 import H3Error, OmniClient
from realizer.media import MediaError, ffmpeg_path, render_placeholder
from realizer.studio import ShotQualityReport
from realizer.world import ShotPlan


def report(path, motion=8, seam=35):
    return ShotQualityReport("test", str(path), None, 320, 180, 4, 4, 0, 124, motion, seam, True)


@pytest.mark.parametrize(
    "bad",
    [
        {"continue_previous": True},
        {"cast": {"ghost": {}}},
        {"portrait_of": "Tom"},
        {"takes": 0},
        {"takes": 9},
        {"retakes": -1},
        {"use_previs": True, "portrait_of": "Tom"},
        {"camera": {"lens_mm": -5}},
    ],
)
def test_project_validation(bad):
    with pytest.raises(ValidationError):
        Project(title="invalid", shots=[{"prompt": "scene", **bad}])


def test_omni_transports_seed(tmp_path):
    async def run():
        def handler(req):
            assert b"seed=912" in req.content
            return httpx.Response(200, content=b"test")

        async with httpx.AsyncClient(transport=httpx.MockTransport(handler)) as http:
            client = OmniClient(Settings(data_dir=str(tmp_path)), http)
            await client.create(ShotPlan(prompt="test"), seed=912)

    asyncio.run(run())


def test_retakes_and_winner_continuity(tmp_path, monkeypatch):
    calls = []

    async def generate(self, plan, *, seed):
        calls.append((seed, plan.first_frame))
        return str(seed)

    async def wait(self, task):
        from realizer.h3 import TaskInfo

        return TaskInfo(task, "succeeded", url=task)

    async def download(self, url, path):
        path.write_text(url)
        return path

    def inspect(path, **kw):
        value = report(path, {40: 1, 41: 9, 52: 1, 53: 7}.get(int(path.read_text()), 1))
        value.passed = int(path.read_text()) in (40, 41, 53)
        return value

    def last(clip, path):
        path.write_text(Path(clip).read_text())
        return path

    monkeypatch.setattr(film.MockH3, "create", generate)
    monkeypatch.setattr(film.MockH3, "wait", wait)
    monkeypatch.setattr(film.MockH3, "download", download)
    monkeypatch.setattr(film, "inspect_clip", inspect)
    monkeypatch.setattr(film, "extract_last_frame", last)
    project = Project(
        title="race",
        seed=40,
        shots=[
            {"prompt": "one", "retakes": 2},
            {"prompt": "two", "continue_previous": True, "takes": 1, "retakes": 3},
            {"prompt": "three", "takes": 1, "retakes": 1},
        ],
    )
    out = tmp_path / "run"
    with pytest.raises(MediaError, match="no eligible"):
        asyncio.run(film.produce(project, out, Settings(h3_provider="mock")))
    anchor = str(out / "shot-001/selected-last.jpg")
    assert calls == [(40, None), (41, None), (52, anchor), (53, anchor), (64, None), (65, None)]
    assert Path(anchor).read_text() == "41"
    data = json.loads((out / "report.json").read_text())
    assert data["status"] == "failed"
    assert data["shots"][1]["selected"] == "take-02"
    assert not (out / "master.mp4").exists()


def test_uncertain_submission_never_repeated(tmp_path, monkeypatch):
    async def submit(self, plan, *, seed):
        raise H3Error("timeout", uncertain=True)

    monkeypatch.setattr(OmniClient, "create", submit)
    project = Project(title="test", shots=[{"prompt": "boat", "retakes": 4}])
    with pytest.raises(H3Error):
        asyncio.run(film.produce(project, tmp_path / "out", Settings(h3_provider="omni")))
    shots = json.loads((tmp_path / "out/report.json").read_text())["shots"]
    assert [t["status"] for t in shots[0]["takes"]] == ["uncertain"]


def test_review_evidence_and_weights(tmp_path, monkeypatch):
    pic = tmp_path / "actor.png"
    Image.new("RGB", (8, 8)).save(pic)
    project = Project(
        title="morning",
        actors={"A": {"appearance": "short hair", "portraits": [pic]}},
        shots=[{"prompt": "read", "cast": {"A": {}}}],
    )

    async def complete(settings, messages):
        content = messages[1]["content"]
        assert sum(c["type"] == "image_url" for c in content) == 3
        assert "short hair" in content[0]["text"]
        return '{"identity":80,"physics":70,"acting":60,"framing":50,"continuity":40,"reason":"ok"}'

    monkeypatch.setattr("realizer.film_review.complete_chat", complete)
    result = asyncio.run(review_frames(Settings(), project, project.shots[0], pic, pic))
    graded = grade(report(pic), result, require_seam=True, seam_db=25)
    assert graded["score"] == 66.5
    assert not grade(report(pic, seam=5), result, require_seam=True, seam_db=25)["eligible"]
    with pytest.raises(ValidationError):
        VisionReview.model_validate({**result.model_dump(), "identity": 101})
    project.actors["A"].portraits.clear()
    result = asyncio.run(review_frames_without_reference(project, pic, monkeypatch))
    assert result.identity is None and result.continuity is None


async def review_frames_without_reference(project, pic, monkeypatch):
    async def complete(settings, messages):
        return '{"identity":100,"physics":70,"acting":60,"framing":50,"continuity":99,"reason":"ok"}'

    monkeypatch.setattr("realizer.film_review.complete_chat", complete)
    return await review_frames(Settings(), project, project.shots[0], pic, None)


def test_import_silent_takes_and_mix_actor_line(tmp_path):
    # Use real FFmpeg to exercise decoding, timing, mixing, and missing audio.
    ff = ffmpeg_path()
    render_placeholder(tmp_path / "intro.mp4", duration=1, size="320x180")
    subprocess.run(
        [
            ff,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "testsrc2=s=256x144:r=24:d=1",
            "-c:v",
            "libx264",
            str(tmp_path / "silent.mp4"),
        ],
        check=True,
    )
    subprocess.run(
        [
            ff,
            "-v",
            "error",
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=600:duration=0.3",
            str(tmp_path / "line.wav"),
        ],
        check=True,
    )
    (tmp_path / "broken.mp4").write_bytes(b"invalid")
    manifest = tmp_path / "movie.json"
    manifest.write_text(
        json.dumps(
            {
                "title": "Arrival",
                "color_grade": {"gamma": 1.08, "split_tone": 0.045},
                "actors": {"A": {"appearance": "curls", "lines": {"hello": "line.wav"}}},
                "shots": [
                    {"prompt": "door", "sources": ["broken.mp4", "intro.mp4"]},
                    {
                        "prompt": "hello",
                        "sources": ["silent.mp4"],
                        "cast": {"A": {"line": "hello", "delay_s": 0.25}},
                    },
                ],
                "tracks": [{"kind": "foley", "file": "line.wav", "gain_db": -6, "start_s": 0.25}],
            }
        )
    )
    project = Project.load(manifest)
    out = tmp_path / "film"
    master = asyncio.run(film.produce(project, out, Settings(h3_provider="mock")))
    data = json.loads((out / "report.json").read_text())
    assert data["status"] == "complete"
    assert data["shots"][0]["selected"] == "take-02"
    assert data["timeline"]["frames"] == 48
    assert data["timeline"]["tracks"][1]["start_s"] == 1.25
    assert data["master"]["width"] == 320
    audio = np.frombuffer(
        subprocess.check_output(
            [ff, "-v", "error", "-i", str(master), "-ac", "1", "-ar", "8000", "-f", "f32le", "-"]
        ),
        dtype="<f4",
    )
    assert np.max(abs(audio[8500:9700])) < 0.001
    assert np.max(abs(audio[10400:11900])) > np.max(abs(audio[2400:3900])) * 1.7
    with pytest.raises(FileExistsError):
        asyncio.run(film.produce(project, out, Settings(h3_provider="mock")))


@pytest.mark.parametrize(("requested", "effective"), [(4, 5), (5, 5), (14, 14), (15, 14)])
def test_fast_h3_frame_alignment(requested, effective):
    from realizer.h3 import clamp_plan

    plan = ShotPlan(prompt="boat", duration=requested)
    assert clamp_plan(plan, Settings(h3_provider="omni")).duration == effective
    assert clamp_plan(plan, Settings(h3_provider="minimax")).duration == requested


def test_actor_reference_not_silently_dropped(tmp_path):
    actor = tmp_path / "actor.png"
    Image.new("RGB", (32, 32)).save(actor)
    with pytest.raises(ValidationError, match="only one"):
        Project(
            title="bad",
            actors={"A": {"appearance": "blue", "portraits": [actor]}},
            shots=[{"prompt": "pier", "cast": {"A": {}}, "portrait_of": "A", "first_frame": actor}],
        )


def test_wardrobe_tracking_and_occlusion(tmp_path):
    from realizer.film_project import Wardrobe
    from realizer.film_wardrobe import inspect_wardrobe

    with pytest.raises(ValidationError):
        Wardrobe(box=[0.4, 0, 0.2, 1])
    spec = Wardrobe(box=[0, 0, 0.1, 1], end_box=[0.9, 0, 1, 1], min_match=80)
    frames = []
    for i in range(6):
        frame = Image.new("RGB", (120, 60), "blue")
        x = 9 + i * 18
        frame.paste("yellow", (x - 1, 0, x + 13, 60))
        frames.append(frame)
    strip = tmp_path / "ref.png"
    assert inspect_wardrobe(frames, spec, strip, None)["score"] == 100
    frames[0] = Image.new("RGB", (120, 60), "blue")
    early = inspect_wardrobe(frames, spec, tmp_path / "early.png", None)
    assert early["passed"] and early["ignored_sample"] == 1
    assert early["reference_sample"] == 2
    assert early["samples"] == [0, 100, 100, 100, 100, 100]
    assert inspect_wardrobe(frames, spec, tmp_path / "one.png", strip)["passed"]
    frames[4] = frames[0]
    two = inspect_wardrobe(frames, spec, tmp_path / "two.png", tmp_path / "early.png")
    assert two["reference_sample"] == 2 and two["score"] == 0
    assert not two["passed"]
    spec.min_match = None
    assert inspect_wardrobe(frames, spec, tmp_path / "observe.png", strip)["passed"]


def test_actor_reference_only_from_first_winner(tmp_path, monkeypatch):
    files = []
    for name in ("blue", "gold", "red", "yellow"):
        path = tmp_path / f"{name}.png"
        Image.new("RGB", (24, 24), name).save(path)
        files.append(path)

    def inspect(path, **kw):
        kw["samples_out"].extend([Image.open(path).convert("RGB")] * 6)
        kw["contact_sheet_out"].write_bytes(path.read_bytes())
        value = report(path)
        value.contact_sheet_path = str(kw["contact_sheet_out"])
        return value

    requests = []

    async def complete(settings, messages):
        content = messages[1]["content"]
        requests.append([c["image_url"]["url"] for c in content if c["type"] == "image_url"])
        return json.dumps(
            {
                "identity": 92 if len(requests) > 2 else None,
                "physics": 95,
                "acting": 95,
                "framing": 25 if len(requests) == 1 else 95,
                "continuity": None,
                "reason": "ok",
            }
        )

    monkeypatch.setattr("realizer.film_review.complete_chat", complete)
    monkeypatch.setattr(film, "inspect_clip", inspect)
    monkeypatch.setattr(film, "extract_last_frame", lambda clip, path: path)
    cast = {"A": {"wardrobe": {"box": [0, 0, 1, 1], "min_match": 50}}}
    project = Project(
        title="continuity",
        actors={"A": {"appearance": "pilot"}},
        shots=[
            {"prompt": "one", "cast": cast, "sources": files[:2]},
            {"prompt": "two", "cast": cast, "sources": files[2:]},
            {"prompt": "three", "cast": cast, "sources": [files[0]]},
        ],
    )
    out = tmp_path / "run"
    with pytest.raises(MediaError, match="shot-003"):
        asyncio.run(
            film.produce(project, out, Settings(h3_provider="mock", llm_api_key="test"), vision=True)
        )
    first, second, last = json.loads((out / "report.json").read_text())["shots"]
    assert first["selected"] == second["selected"] == "take-02"
    assert len(requests) == 3 and requests[2][0] == requests[1][0]
    assert second["takes"][0]["status"] == "rejected"
    assert last["solo_references"] == second["solo_references"]
    assert last["takes"][0]["wardrobe"]["A"]["reference"] == first["takes"][1]["wardrobe"]["A"]["strip"]


def test_lighting_stats_and_identity_config():
    from realizer.studio import lighting_stats

    values = lighting_stats([Image.new("RGB", (10, 10), c) for c in ("white", "black", "gray")])
    assert values["max_luma_jump"] == 255
    assert values["near_white_pct"] == [100, 0, 0]
    assert values["near_black_pct"] == [0, 100, 0]
    solo = {"prompt": "pier", "cast": {"A": {}}, "lighting": "low sun"}
    actors = {"A": {"appearance": "curls"}}
    with pytest.raises(ValidationError, match="missing identity reference"):
        Project(title="pier", actors=actors, shots=[dict(solo, min_identity=80)])
    project = Project(title="pier", actors=actors, shots=[solo, dict(solo, min_identity=80)])
    assert "Lighting: low sun" in project.prompt(project.shots[0])
    with pytest.raises(ValidationError):
        Project(title="bad", shots=[solo], actors=actors, color_grade={"gamma": 0})


def test_strict_identity_and_exposure_rejections(tmp_path, monkeypatch):
    pic = tmp_path / "portrait.png"
    Image.new("RGB", (30, 30), "gray").save(pic)
    project = Project(
        title="pier",
        actors={"A": {"appearance": "curls", "portraits": [pic]}},
        shots=[
            {
                "prompt": "turn",
                "cast": {"A": {}},
                "sources": [pic] * 4,
                "min_identity": 85,
                "max_luma_jump": 20,
            }
        ],
    )
    out = tmp_path / "out"
    settings = Settings(h3_provider="mock", llm_api_key="test", llm_vision=True)
    with pytest.raises(ValueError, match="requires --vision"):
        asyncio.run(film.produce(project, out, settings))
    assert not out.exists()
    scores = iter([None, 84, 85])

    async def complete(settings, messages):
        assert "Ignore wardrobe" in messages[0]["content"]
        return json.dumps(
            {
                "identity": next(scores),
                "physics": 100,
                "acting": 100,
                "framing": 100,
                "continuity": None,
                "reason": "review",
            }
        )

    def inspect(path, **kw):
        kw["contact_sheet_out"].write_bytes(pic.read_bytes())
        result = report(path)
        result.lighting = {"max_luma_jump": 21 if kw["name"] == "take-01" else 20}
        return result

    monkeypatch.setattr("realizer.film_review.complete_chat", complete)
    monkeypatch.setattr(film, "inspect_clip", inspect)
    monkeypatch.setattr(film, "extract_last_frame", lambda clip, path: path)
    monkeypatch.setattr(film, "mix", lambda *args: {"frames": 96})
    asyncio.run(film.produce(project, out, settings, vision=True))
    shot = json.loads((out / "report.json").read_text())["shots"][0]
    assert shot["selected"] == "take-04"
    assert [t["status"] for t in shot["takes"]] == ["rejected"] * 3 + ["selected"]
    for take, note in zip(shot["takes"], ["luma jump", "insufficient facial", "identity 84"]):
        assert note in take["notes"][-1]


def test_local_vision_keeps_cloud_settings_out(tmp_path, monkeypatch):
    import sys

    manifest = tmp_path / "test.json"
    manifest.write_text('{"title":"test","shots":[{"prompt":"pier"}]}')
    monkeypatch.setenv("REALIZER_LLM_API_KEY", "cloud-only")
    monkeypatch.setenv("REALIZER_LLM_BASE_URL", "https://cloud.invalid")
    monkeypatch.setenv("REALIZER_LLM_REASONING_EFFORT", "high")
    monkeypatch.setattr(
        sys,
        "argv",
        [
            "realizer-film",
            str(manifest),
            "--out",
            str(tmp_path / "run"),
            "--provider",
            "omni",
            "--local-vision",
        ],
    )

    async def capture(project, output, settings, **options):
        assert options["vision"] and settings.h3_provider == "omni"
        assert settings.llm_base_url == "http://127.0.0.1:18084/v1"
        assert settings.llm_model == "realizer-vision"
        assert not settings.llm_api_key and not settings.llm_reasoning_effort

    monkeypatch.setattr(film, "produce", capture)
    assert film.main() == 0


def test_retake_uses_best_review_without_changing_brief(tmp_path, monkeypatch):
    from realizer.film_review import DIRECTIONS

    calls = []
    reviews = iter([(60, "acting"), (30, "lighting"), (50, "physics"), (95, None)])

    async def create(self, plan, *, seed):
        calls.append((plan.prompt, plan.first_frame))
        return str(seed)

    async def wait(self, task):
        from realizer.h3 import TaskInfo

        return TaskInfo(task, "succeeded", url=task)

    async def download(self, url, path):
        return path

    async def review(*args):
        score, correction = next(reviews)
        return VisionReview(
            identity=None,
            physics=score,
            acting=score,
            framing=score,
            continuity=score,
            reason="private review text",
            correction=correction,
        )

    monkeypatch.setattr(film.MockH3, "create", create)
    monkeypatch.setattr(film.MockH3, "wait", wait)
    monkeypatch.setattr(film.MockH3, "download", download)
    monkeypatch.setattr(film, "review_frames", review)
    monkeypatch.setattr(film, "inspect_clip", lambda path, **kw: report(path))
    monkeypatch.setattr(film, "extract_last_frame", lambda clip, path: path)
    monkeypatch.setattr(film, "mix", lambda *args: {"frames": 96})
    anchor = tmp_path / "first.jpg"
    Image.new("RGB", (32, 32)).save(anchor)
    project = Project(
        title="test",
        shots=[{"prompt": "wait", "first_frame": anchor, "takes": 2, "retakes": 3, "threshold": 85}],
    )
    out = tmp_path / "out"
    asyncio.run(
        film.produce(project, out, Settings(h3_provider="mock", llm_api_key="test"), vision=True)
    )
    shot = json.loads((out / "report.json").read_text())["shots"][0]
    base = shot["plan"]["prompt"]
    assert calls == [
        (prompt, str(anchor))
        for prompt in [
            base,
            base,
            base + "\n" + DIRECTIONS["acting"],
            base + "\n" + DIRECTIONS["physics"],
        ]
    ]
    assert [t["revised_from"] for t in shot["takes"][2:]] == ["take-01", "take-03"]
    assert shot["selected"] == "take-04"


def test_bob_previs_script_and_fov():
    from realizer.film_previs_bob import build_pipe, lens_mm_to_vfov

    assert 23.0 < lens_mm_to_vfov(50, 672, 384) < 23.5
    assert 32.5 < lens_mm_to_vfov(35, 672, 384) < 33.0
    script = build_pipe(
        {
            "camera": {
                "lens_mm": 35,
                "start": [0, -7, 1.5],
                "end": [0, -5, 1.5],
                "target": [0, 0, 1],
            },
            "cast": {"Lin": {"start": [-1, 0, 0], "end": [0, 0, 0]}},
        }
    )
    assert "progress = 0.0" in script
    assert "cast_0_lin = join(" in script
    assert "render(size=(672, 384)" in script


def test_bob_previs_validation_and_integration(tmp_path):
    from realizer.film_previs_bob import find_bob

    project = Project(
        title="previs",
        actors={"Lin": {"appearance": "pilot"}},
        shots=[
            {
                "prompt": "pier",
                "cast": {"Lin": {"start": [-1, 0, 0], "end": [0, 0, 0]}},
                "camera": {"lens_mm": 35, "start": [0, -7, 1.5], "end": [0, -5, 1.5]},
                "use_previs": True,
            }
        ],
    )
    with pytest.raises(ValueError, match="use_previs needs --bob or --blender"):
        asyncio.run(film.produce(project, tmp_path / "missing", Settings(h3_provider="mock")))
    with pytest.raises(ValueError, match="not both"):
        asyncio.run(
            film.produce(
                project,
                tmp_path / "both",
                Settings(h3_provider="mock"),
                blender="blender",
                bob="auto",
            )
        )
    try:
        bob_bin = find_bob()
    except FileNotFoundError:
        pytest.skip("bob executable not available")
    out = tmp_path / "bob-run"
    master = asyncio.run(
        film.produce(project, out, Settings(h3_provider="mock"), bob=bob_bin)
    )
    assert master.exists()
    shot_dir = out / "shot-001"
    for name in ("stage.pipe", "stage.glb", "start.png", "middle.png", "end.png"):
        assert (shot_dir / name).is_file()
    start_img = Image.open(shot_dir / "start.png")
    end_img = Image.open(shot_dir / "end.png")
    assert start_img.size == (672, 384)
    assert np.mean(np.abs(np.asarray(start_img, dtype=float) - np.asarray(end_img, dtype=float))) > 1.0
    data = json.loads((out / "report.json").read_text())
    assert data["shots"][0]["previs"] == str(shot_dir / "start.png")
    assert data["shots"][0]["plan"]["mode"] == "i2v"
    assert data["shots"][0]["plan"]["first_frame"] == str(shot_dir / "start.png")

