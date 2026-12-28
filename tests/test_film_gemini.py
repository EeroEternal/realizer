import json
from pathlib import Path

import httpx
import pytest

from realizer import film_gemini as movie
from realizer.config import Settings


def response(findings):
    return {
        "candidates": [
            {
                "finishReason": "STOP",
                "content": {
                    "parts": [
                        {"thought": True, "text": "omit"},
                        {
                            "text": json.dumps(
                                {"summary": "<script>", "findings": findings}
                            )
                        },
                    ]
                },
            }
        ]
    }


def finding():
    return {
        "category": "props",
        "severity": "major",
        "evidence": "tripod",
        "suggestion": "remove",
        "start_s": 2.25,
        "end_s": 3.5,
    }


def test_explicit_request(monkeypatch, tmp_path):
    assert Settings().gemini_movie_model is None
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    with pytest.raises(ValueError, match="GEMINI_API_KEY"):
        movie.review(tmp_path / "fake.mp4", "scene")
    monkeypatch.setenv("GEMINI_API_KEY", "test-only")
    monkeypatch.setattr(movie, "preview", lambda _: (b"video", 4.0))

    def send(request):
        assert request.url.host == "generativelanguage.googleapis.com"
        assert request.headers["x-goog-api-key"] == "test-only"
        assert b"test-only" not in request.content
        part = json.loads(request.content)["contents"][0]["parts"][0]
        assert part["inlineData"]["mimeType"] == "video/mp4"
        return httpx.Response(200, json=response([finding()]))

    out = movie.review(
        tmp_path / "fake.mp4", "scene", transport=httpx.MockTransport(send)
    )
    assert out["status"] == "review"
    path = tmp_path / "report.html"
    movie.write_report(path, [(tmp_path / "A B.mp4", out)])
    html = path.read_text()
    assert "A%20B.mp4" in html and "&lt;script&gt;" in html and "2.250" in html
    assert movie.parse_response(response([]), 4)["status"] == "no_findings"


@pytest.mark.parametrize(
    "bad",
    [
        {"end_s": 1},
        {"start_s": 4},
        {"category": "other"},
        {"end_s": 7},
        {"evidence": ""},
    ],
)
def test_invalid_findings(bad):
    with pytest.raises(ValueError):
        movie.parse_response(response([{**finding(), **bad}]), 4)


def test_incomplete_is_not_pass(monkeypatch):
    with pytest.raises(ValueError):
        movie.parse_response({"candidates": [{"finishReason": "MAX_TOKENS"}]}, 4)

    def unavailable(*args, **kwargs):
        raise httpx.ReadTimeout("private response")

    monkeypatch.setattr(movie, "review", unavailable)
    result = movie.review_take(Path("clip.mp4"), "brief", "gemini-4-neon")
    assert result["status"] == "unverified"
    assert "private" not in str(result)


def test_pipeline_keeps_opinion_advisory(monkeypatch, tmp_path):
    import asyncio

    from realizer import film
    from realizer.film_project import Project
    from realizer.studio import ShotQualityReport
    from realizer.world import ShotPlan

    project = Project(title="test", shots=[{"prompt": "walk"}])
    clip = tmp_path / "take.mp4"
    report = ShotQualityReport(
        "test", str(clip), None, 320, 180, 4, 4, 0, 124, 8, 35, True
    )
    monkeypatch.setattr(film, "inspect_clip", lambda *a, **kw: report)
    calls = []

    def check(path, brief, model):
        calls.append((path, brief, model))
        return movie.parse_response(response([finding()]), 4)

    monkeypatch.setattr(movie, "review_take", check)

    def evaluate(model):
        take = {}
        asyncio.run(
            film._evaluate_take(
                project=project,
                shot=project.shots[0],
                plan=ShotPlan(prompt="walk"),
                folder=tmp_path,
                settings=Settings(h3_provider="mock", gemini_movie_model=model),
                vision=False,
                take=take,
                clip=clip,
                name="take",
                shot_index=1,
                total_frames=96,
                prev_scene_frame=None,
                wardrobes={},
                solo={},
                auto_flow_qa=False,
                repair_source=None,
                active_repair=None,
                retakes_used_for_record=0,
            )
        )
        return take

    assert "gemini_movie" not in evaluate(None)
    assert not calls
    reviewed = evaluate(movie.DEFAULT_MODEL)
    assert calls == [(clip, "walk", movie.DEFAULT_MODEL)]
    assert reviewed["eligible"] and reviewed["gemini_movie"]["status"] == "review"
    assert reviewed["warnings"] and "correction" not in reviewed
