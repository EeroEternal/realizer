import json
import time
from pathlib import Path

import httpx
import pytest
from fastapi.testclient import TestClient

from realizer import h3
from realizer.config import Settings
from realizer.film_web import Draft, Revision, revision_plan
from realizer.server import create_app


@pytest.fixture
def script():
    return json.loads((Path(__file__).parents[1] / "web/demo.json").read_bytes())


def test_revision_follows_last_frames(script):
    for beat, scene, transition in zip(
        script["shots"],
        ["scene_01", "scene_02", "scene_01", "scene_01"],
        ["cut", "cut", "return", "continue"],
        strict=True,
    ):
        beat.update(scene=scene, transition=transition)
    project = Draft(script=script).project()
    report = {"status": "complete", "shots": [{} for _ in range(4)]}
    assert revision_plan(project, report, Revision(shot=1)) == {1: {}}


def wait_for_job(client, url):
    end = time.monotonic() + 60
    while time.monotonic() < end:
        state = client.get(url).json()
        if state["status"] == "complete":
            return state["shots"][0]
        assert state["status"] != "failed", state.get("error")
        time.sleep(0.2)
    pytest.fail("studio timed out")


def test_studio_versions(tmp_path, script, monkeypatch):
    render = h3.render_placeholder
    monkeypatch.setattr(
        h3, "render_placeholder", lambda *a, **kw: render(*a, size="640x360", **kw)
    )
    script["shots"] = script["shots"][:1]
    draft = {"script": script, "takes": 2}
    app = create_app(Settings(data_dir=str(tmp_path), h3_provider="mock"))
    with TestClient(app, base_url="http://testserver/api/studio/") as client:
        assert (
            client.post("project", json={**draft, "sources": ["extra"]}).status_code
            == 422
        )
        assert client.post("draft", json=draft).json()["duration"] == 5
        assert client.post("project", json=draft).json()["title"] == script["title"]
        url = "jobs/" + client.post("jobs", json=draft).json()["id"]
        first = wait_for_job(client, url)
        assert client.get(url + "/clips/1/0").status_code == 404
        assert client.get(url + "/clips/1/1").headers["content-type"] == "video/mp4"
        assert (
            client.post(url + "/revise", json={"shot": 1, "take": 3}).status_code == 422
        )
        alt = next(
            i for i, t in enumerate(first["takes"], 1) if t["status"] == "alternate"
        )
        result = client.post(url + "/revise", json={"shot": 1, "take": alt})
        new = "jobs/" + result.json()["id"]
        second = wait_for_job(client, new)
        assert second["reused"] and second["selected"] != first["selected"]
        assert wait_for_job(client, url) == first
        master = client.get(new + "/master?download=true")
        assert "realizer.mp4" in master.headers["content-disposition"]


def test_board_to_omni(tmp_path, script, monkeypatch):
    from realizer import film_board

    async def plan(settings, messages, **kwargs):
        assert settings.llm_api_key == ""
        assert script["shots"][0]["action"] in messages[0]["content"]
        return json.dumps(
            {
                "location": "street",
                "light": "rain",
                "framing": "wide",
                "focus": "center",
                "pose": "walking",
                "prop": "umbrella",
            }
        )

    monkeypatch.setattr(film_board, "complete_chat", plan)
    clip = h3.render_placeholder(tmp_path / "test.mp4", duration=5, size="640x360")
    requests = []

    def respond(request):
        requests.append(request)
        return httpx.Response(200, content=clip.read_bytes())

    original = h3.OmniClient.__init__

    def connect(self, settings):
        original(
            self,
            settings,
            client=httpx.AsyncClient(transport=httpx.MockTransport(respond)),
        )
        self._owns_client = True

    monkeypatch.setattr(h3.OmniClient, "__init__", connect)
    script["shots"] = script["shots"][:1]
    beat = script["shots"][0]
    draft = {"script": script, "provider": "omni"}
    app = create_app(
        Settings(data_dir=str(tmp_path), h3_provider="mock", seam_psnr_warn=0)
    )
    with TestClient(app, base_url="http://testserver/api/studio/") as client:
        assert client.post("boards", content=b"invalid").status_code == 422
        board = client.post("boards/generate/1", json=draft).json()["board"]
        png = client.get("boards/" + board).content
        assert png.startswith(b"\x89PNG")
        beat["board"] = client.post("boards", content=png).json()["board"]
        assert (
            "first_frame" not in client.post("project", json=draft).json()["shots"][0]
        )
        beat.update(use_board=True, transition="continue")
        assert client.post("jobs", json=draft).status_code == 422
        beat.update(transition="cut")
        job = client.post("jobs", json=draft).json()["id"]
        wait_for_job(client, "jobs/" + job)
        assert len(requests) == 1
        assert requests[0].url.path == "/v1/videos/sync"
        body = requests[0].content
        assert b"input_reference" in body and b"fl2va" in body and png in body


def test_strict_review_and_revision(script):
    script["shots"][2]["cast"] = []
    draft = Draft(script=script, vision=True, min_identity=80)
    project = draft.project()
    assert [s.min_identity for s in project.shots] == [None, 80, None, None]
    report = {
        "vision_model": "local",
        "status": "complete",
        "shots": [{} for _ in range(4)],
    }
    assert revision_plan(project, report, Revision(shot=1)) == {2: {}}
    assert set(revision_plan(project, report, Revision(shot=2))) == {0, 2, 3}


def test_automatic_pipeline(tmp_path, script, monkeypatch):
    from realizer import film_web
    from realizer.film import save
    from realizer.film_board import Layout
    from realizer.film_writer import Screenplay

    script["shots"] = script["shots"][:2]

    async def write(idea, limits, settings, **kw):
        assert limits.shots == 2 and kw["recurring"]
        return Screenplay(**script), None

    async def compose(*args):
        return Layout(
            location="room",
            light="day",
            framing="close",
            focus="left",
            pose="still",
            prop="none",
        )

    async def render(project, folder, config, **kw):
        assert kw["vision"] and project.shots[1].min_identity == 75
        assert all(shot.first_frame is None for shot in project.shots)
        folder.mkdir()
        save(folder / "report.json", {"shots": [{"takes": []}]})

    def finish(source, output, report, options):
        assert options.pace == "calm" and source.name == "master.mp4"
        return {"frames": 240, "fps": 24, "shots": [], "lines": []}

    monkeypatch.setattr(film_web, "render_edit", finish)
    monkeypatch.setattr(film_web, "write_project", write)
    monkeypatch.setattr(film_web, "compose", compose)
    monkeypatch.setattr("realizer.film.produce", render)
    app = create_app(Settings(data_dir=str(tmp_path), h3_provider="mock"))
    with TestClient(app, base_url="http://testserver/api/studio/") as client:
        data = {"idea": "red umbrella", "shots": 2, "min_identity": 75}
        assert client.post("auto", json=data).status_code == 422
        data["vision"] = True
        data["finishing"] = {"pace": "calm"}
        url = "jobs/" + client.post("auto", json=data).json()["id"]
        wait_for_job(client, url)
        result = client.get(url).json()
        assert result["automatic"]
        assert result["director_edit"] == result["edits"][0]["id"]
        assert result["edits"][0]["status"] == "complete"
        for beat in result["draft"]["script"]["shots"]:
            assert (
                client.get("boards/" + beat["board"]).headers["content-type"]
                == "image/png"
            )


def test_auto_writer_failure(tmp_path, monkeypatch):
    async def fail(*args, **kwargs):
        raise RuntimeError("writer unavailable")

    monkeypatch.setattr("realizer.film_web.write_project", fail)
    app = create_app(Settings(data_dir=str(tmp_path), h3_provider="mock"))
    with TestClient(app, base_url="http://testserver/api/studio/") as client:
        job = client.post("auto", json={"idea": "storm"}).json()["id"]
        for _ in range(50):
            state = client.get("jobs/" + job).json()
            if state["status"] == "failed":
                break
            time.sleep(0.05)
        assert state["draft"] is None and state["error"] == "writer unavailable"


def test_auto_link_only_same_solo_and_scene(script):
    from realizer.film_web import Automatic
    from realizer.film_writer import Screenplay

    script["shots"][1]["scene"] = script["shots"][0]["scene"]
    script["shots"][3]["scene"] = script["shots"][2]["scene"]
    source = Screenplay(**script)
    auto = Automatic(idea="repair shop", link_solo=True)
    assert auto.make_draft(source).project().anchor_shots() == [None, 1, None, None]
    assert (
        Automatic(idea="repair shop").make_draft(source).project().anchor_shots()
        == [None] * 4
    )


def test_finish_after_interrupted_review(tmp_path, script, monkeypatch):
    from realizer import film
    from realizer.film_review import VisionReview

    calls = []

    async def review(*args):
        if "interrupted" not in calls:
            calls.append("interrupted")
            raise httpx.ReadError("disconnected")
        return VisionReview(
            identity=None,
            physics=95,
            acting=95,
            framing=95,
            continuity=None,
            reason="clear",
        )

    def render(path, **kw):
        calls.append("video")
        return original(path, size="640x360", **kw)

    original = h3.render_placeholder
    monkeypatch.setattr(h3, "render_placeholder", render)
    monkeypatch.setattr(film, "review_frames", review)
    script["shots"] = script["shots"][:1]
    app = create_app(Settings(data_dir=str(tmp_path), h3_provider="mock"))
    with TestClient(app, base_url="http://testserver/api/studio/") as client:
        data = {"script": script, "vision": True, "retakes": 1}
        url = "jobs/" + client.post("jobs", json=data).json()["id"]
        for _ in range(250):
            state = client.get(url).json()
            if state["status"] == "failed":
                break
            time.sleep(0.1)
        assert state["can_finish"]
        new = "jobs/" + client.post(url + "/finish").json()["id"]
        assert wait_for_job(client, new)["selected"] == "take-01"
        assert calls.count("video") == 1
        assert client.post(new + "/finish").status_code == 409


def test_fixed_references_and_review_only(tmp_path, script, monkeypatch):
    from realizer import film_review
    from realizer.film_project import Project

    original = h3.render_placeholder
    renders = []

    def render(path, **kw):
        renders.append(path)
        return original(path, size="640x360", **kw)

    async def evaluate(settings, messages, **kwargs):
        content = messages[1]["content"]
        assert len([item for item in content if item["type"] == "image_url"]) == 2
        labels = " ".join(item.get("text", "") for item in content)
        assert "Costume reference" in labels and "Set reference" in labels
        assert "First selected solo" not in labels
        return json.dumps(scores)

    scores = {
        "identity": 92,
        "costume": 83,
        "setting": 85,
        "framing": 90,
        "acting": 90,
        "continuity": None,
        "physics": 90,
        "reason": "clear",
    }
    monkeypatch.setattr(h3, "render_placeholder", render)
    monkeypatch.setattr(film_review, "complete_chat", evaluate)
    script["shots"] = script["shots"][:1]
    app = create_app(Settings(data_dir=str(tmp_path), h3_provider="mock"))
    with TestClient(app, base_url="http://testserver/api/studio/") as client:
        url = "jobs/" + client.post("jobs", json={"script": script}).json()["id"]
        wait_for_job(client, url)
        assert client.post(url + "/still/0").status_code == 404
        still = client.post(url + "/still/1").json()["board"]
        name = script["shots"][0]["cast"][0]
        scene = script["shots"][0]["scene"]
        refs = {
            "portraits": {name: still},
            "costumes": {name: still},
            "scenes": {scene: still},
            "min_costume": 80,
            "min_setting": 80,
        }
        draft = {
            "script": script,
            "vision": True,
            "min_identity": 80,
            "references": refs,
        }
        project = Project.model_validate(client.post("project", json=draft).json())
        assert project.shots[0].min_identity == 80
        assert project.shots[0].first_frame is None
        assert project.actors[name].portraits == [project.scene_references[scene].image]
        assert (
            client.post(url + "/review", json={**draft, "duration": 9}).status_code
            == 422
        )
        new = "jobs/" + client.post(url + "/review", json=draft).json()["id"]
        assert wait_for_job(client, new)["takes"][0]["scores"]["costume"] == 83
        assert client.get(new).json()["review_of"] == url.split("/")[-1]
        scores.update(costume=None, setting=55)
        rejected = "jobs/" + client.post(url + "/review", json=draft).json()["id"]
        for _ in range(250):
            state = client.get(rejected).json()
            if state["status"] == "failed":
                break
            time.sleep(0.1)
        assert state["status"] == "failed"
        take = state["shots"][0]["takes"][0]
        assert not take["eligible"]
        assert any("costume unverified" in note for note in take["notes"])
        assert any("setting 55" in note for note in take["notes"])
        assert len(renders) == 1
        assert client.get(url + "/master").status_code == 200
        refs["scenes"] = {"unknown": still}
        assert client.post("draft", json=draft).status_code == 422
        refs["scenes"] = {scene: "/tmp/no.jpg"}
        assert client.post("draft", json=draft).status_code == 422


def test_dub_reuses_picture(tmp_path, script, monkeypatch):
    import numpy as np

    from realizer import film_sound

    calls = []
    render = h3.render_placeholder

    def synth(text, voice, speed=1):
        calls.append(voice)
        return 0.3 * np.sin(np.arange(8000) / 6)

    monkeypatch.setattr(film_sound, "speak", synth)
    monkeypatch.setattr(
        h3, "render_placeholder", lambda *a, **kw: render(*a, size="640x360", **kw)
    )
    script["shots"] = script["shots"][:1]
    shot = script["shots"][0]
    actor = shot["cast"][0]
    draft = {"script": script, "takes": 1}
    app = create_app(Settings(data_dir=str(tmp_path), h3_provider="mock"))
    with TestClient(app, base_url="http://testserver/api/studio/") as client:
        res = client.post("voice", json={"voice": 8, "text": "你好"})
        assert res.content.startswith(b"RIFF")
        job = client.post("jobs", json=draft).json()["id"]
        url = "jobs/" + job
        wait_for_job(client, url)
        monkeypatch.setattr(h3, "render_placeholder", lambda *a, **kw: pytest.fail("reshoot"))
        draft["sound"] = {"music": "warm", "voices": {actor: 8}}
        shot["dialogue"] = [{"actor": actor, "text": "你好", "start": 5}]
        assert client.post(url + "/dub", json=draft).status_code == 422
        shot["dialogue"][0]["start"] = 1
        shot["dialogue"].append({"actor": actor, "text": "再见", "start": 3})
        shot["dialogue"][1]["start"] = 1
        assert client.post(url + "/dub", json=draft).status_code == 422
        shot["dialogue"][1]["start"] = 3
        shot["acoustics"] = {"effect": "tick", "offset": 1, "ambience": "room"}
        draft["sound"]["profiles"] = {actor: "unknown-profile"}
        assert client.post(url + "/dub", json=draft).status_code == 422
        del draft["sound"]["profiles"]
        action = shot["action"]
        shot["action"] = "走路"
        assert client.post(url + "/dub", json=draft).status_code == 422
        shot["action"] = action
        new = "jobs/" + client.post(url + "/dub", json=draft).json()["id"]
        wait_for_job(client, new)
        state = client.get(new).json()
        assert state["dub_of"] == job
        assert calls == [8, 8, 8]
        assert state["sound"]["lines"][1]["start"] == 3
        for file in ["dialogue.wav", "score.wav", "effects.wav"]:
            assert client.get(new + "/audio/" + file).content.startswith(b"RIFF")
        assert "00:00:03,500" in client.get(new + "/audio/dialogue.srt").text
        assert client.get(url + "/audio/dialogue.wav").status_code == 404
        export = new + "/edits"
        assert client.post(export, json={"grade": "bad"}).status_code == 422
        version = client.post(export, json={"pace": "brisk"}).json()["id"]
        endpoint = export + "/" + version
        for _ in range(300):
            result = client.get(endpoint).json()
            if result["status"] != "running":
                break
            time.sleep(0.1)
        assert result["status"] == "complete", result
        assert 103 < result["frames"] < 112
        assert client.get(endpoint + "/film.mp4").headers["content-type"] == "video/mp4"
        assert "你好" in client.get(endpoint + "/dialogue.srt").text
        assert client.get(new).json()["edits"][0]["id"] == version
        assert client.get(url + "/edits/" + version).status_code == 404
        assert calls == [8, 8, 8]
