"""Route-level tests for the read-only task center and film-task JSON API."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from realizer.config import Settings
from realizer.server import create_app

RUN_ID = "run-a"


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings(
        director="rule",
        h3_provider="mock",
        data_dir=str(tmp_path / "data"),
    )
    app = create_app(settings)
    with TestClient(app) as test_client:
        yield test_client


def write_transcript(run: Path, calls: list[dict]) -> None:
    (run / "agent_transcript.json").write_text(
        json.dumps({"calls": calls}, ensure_ascii=False),
        encoding="utf-8",
    )


def write_run(
    tmp_path: Path,
    run_id: str = RUN_ID,
    *,
    transcript: list[dict] | None = None,
) -> Path:
    """Write one report-shaped run with real master and shot media on disk."""
    run = tmp_path / "data" / "agent-film" / run_id
    shot_dir = run / "shot-001"
    shot_dir.mkdir(parents=True)
    (run / "master.mp4").write_bytes(b"master-video")
    (run / "master.jpg").write_bytes(b"master-image")
    (shot_dir / "attempt-01.mp4").write_bytes(b"shot-video")
    (shot_dir / "attempt-01.jpg").write_bytes(b"shot-image")
    (shot_dir / "selected-last.jpg").write_bytes(b"last-frame")

    prefix = f"data/agent-film/{run_id}/shot-001"
    review = {"accepted": True, "score": 82.5, "issues": []}
    report = {
        "title": "任务标题",
        "status": "needs_retake",
        "created_at": 1797566832.133,
        "script": "第一场 夜。\n第二场 日。",
        "provider": "omni",
        "review_method": "video_path",
        "scene_plan": {
            "title": "场景计划",
            "logline": "一句简介",
            "characters": [{"id": "wang_miao"}],
            "scenes": [{"heading": "出租屋·夜"}],
        },
        "shots": [
            {
                "shot_id": "shot_1",
                "status": "accepted",
                "plan": {
                    "prompt": "final English video prompt",
                    "mode": "t2v",
                    "duration": 8,
                    "first_frame": f"{prefix}/attempt-01.jpg",
                },
                "selected_attempt": 1,
                "attempts": [
                    {
                        "attempt": 1,
                        "clip": f"{prefix}/attempt-01.mp4",
                        "contact_sheet": f"{prefix}/attempt-01.jpg",
                        "review": review,
                        "accepted": True,
                    }
                ],
                "selected": {
                    "attempt": 1,
                    "clip": f"{prefix}/attempt-01.mp4",
                    "contact_sheet": f"{prefix}/attempt-01.jpg",
                    "last_frame": f"{prefix}/selected-last.jpg",
                },
                "review": review,
            }
        ],
        "master": {
            "clip_path": "master.mp4",
            "contact_sheet_path": "master.jpg",
            "video_duration_s": 8.25,
            "passed": True,
        },
    }
    (run / "report.json").write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8"
    )
    if transcript is not None:
        write_transcript(run, transcript)
    return run


def transcript_calls() -> list[dict]:
    return [
        {
            "index": 1,
            "kind": "plan_scene",
            "shot_id": None,
            "title": "Scene plan",
            "agent": "director",
            "model": "model-a",
            "session_id": "ses_1",
            "time_created": 100,
            "user_text": "plan the scene",
            "assistant_texts": [{"message_seq": 1, "ordinal": 0, "text": "thinking"}],
            "tool_calls": [
                {"message_seq": 1, "ordinal": 0, "name": "skill", "input": {}}
            ],
            "final_text": '{"title": "t"}',
        },
        {
            "index": 2,
            "kind": "plan_shot",
            "shot_id": "shot_1",
            "title": "Shot 1",
            "agent": "director",
            "model": "model-b",
            "session_id": "ses_2",
            "time_created": 200,
            "user_text": "设计镜头",
            "assistant_texts": [],
            "tool_calls": [],
            "final_text": "镜头设计",
        },
    ]


def test_task_pages_serve_the_task_center_shell(client: TestClient, tmp_path: Path):
    write_run(tmp_path)

    for path in ("/tasks", f"/tasks/{RUN_ID}"):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["content-type"].startswith("text/html")
        assert 'id="app"' in response.text


def test_task_center_static_assets_are_served(client: TestClient):
    for path, content_type in (
        ("/tasks.css", "text/css"),
        ("/tasks.js", "text/javascript"),
    ):
        response = client.get(path)
        assert response.status_code == 200, path
        assert response.headers["content-type"].startswith(content_type)


def test_list_endpoint_returns_the_run_summary(client: TestClient, tmp_path: Path):
    write_run(tmp_path)

    response = client.get("/api/film-tasks")

    assert response.status_code == 200
    payload = response.json()
    assert payload["errors"] == []
    assert len(payload["tasks"]) == 1
    task = payload["tasks"][0]
    assert task["id"] == RUN_ID
    assert task["title"] == "任务标题"
    assert task["status"] == "needs_retake"
    assert task["shot_count"] == 1
    assert task["accepted_count"] == 1
    assert task["average_score"] == 82.5
    assert task["master_url"] == f"/api/film-tasks/{RUN_ID}/media/master.mp4"
    assert task["cover_url"] == f"/api/film-tasks/{RUN_ID}/media/master.jpg"
    assert "script" not in task
    assert str(tmp_path) not in response.text


def test_unknown_task_json_routes_are_clean_404s(client: TestClient):
    for path in (
        "/api/film-tasks/missing",
        "/api/film-tasks/missing/calls",
        "/api/film-tasks/missing/calls/1",
        "/api/film-tasks/missing/media/master.mp4",
    ):
        response = client.get(path)
        assert response.status_code == 404, path
        assert "Traceback" not in response.text


def test_detail_returns_shots_and_master_without_filesystem_paths(
    client: TestClient, tmp_path: Path
):
    write_run(tmp_path)

    response = client.get(f"/api/film-tasks/{RUN_ID}")

    assert response.status_code == 200
    detail = response.json()
    assert detail["id"] == RUN_ID
    assert detail["script"] == "第一场 夜。\n第二场 日。"
    assert detail["script_source"] == "report"
    assert detail["scene_plan"]["title"] == "场景计划"
    assert detail["master"]["url"] == (
        f"/api/film-tasks/{RUN_ID}/media/master.mp4"
    )
    assert detail["master"]["poster_url"] == (
        f"/api/film-tasks/{RUN_ID}/media/master.jpg"
    )
    assert detail["shots"][0]["plan"]["prompt"] == "final English video prompt"
    assert detail["shots"][0]["selected"]["clip_url"] == (
        f"/api/film-tasks/{RUN_ID}/media/shot-001/attempt-01.mp4"
    )
    assert str(tmp_path) not in response.text


def test_detail_for_a_malformed_report_is_a_clean_404(
    client: TestClient, tmp_path: Path
):
    run = write_run(tmp_path)
    (run / "report.json").write_text("{not json", encoding="utf-8")

    response = client.get(f"/api/film-tasks/{RUN_ID}")

    assert response.status_code == 404
    assert str(tmp_path) not in response.text


def test_media_returns_bytes_with_the_media_mime_type(
    client: TestClient, tmp_path: Path
):
    write_run(tmp_path)

    video = client.get(f"/api/film-tasks/{RUN_ID}/media/master.mp4")
    assert video.status_code == 200
    assert video.content == b"master-video"
    assert video.headers["content-type"].startswith("video/mp4")

    clip = client.get(
        f"/api/film-tasks/{RUN_ID}/media/shot-001/attempt-01.mp4"
    )
    assert clip.status_code == 200
    assert clip.content == b"shot-video"
    assert clip.headers["content-type"].startswith("video/mp4")

    image = client.get(f"/api/film-tasks/{RUN_ID}/media/master.jpg")
    assert image.status_code == 200
    assert image.content == b"master-image"
    assert image.headers["content-type"].startswith("image/jpeg")


def test_media_rejects_non_media_suffixes_traversal_and_symlink_escape(
    client: TestClient, tmp_path: Path
):
    run = write_run(tmp_path)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    (run / "escape.mp4").symlink_to(outside)

    for relative in (
        "report.json",
        "script.txt",
        "escape.mp4",
        "..%5Coutside.mp4",
        "..%2Foutside.mp4",
    ):
        response = client.get(
            f"/api/film-tasks/{RUN_ID}/media/{relative}"
        )
        assert response.status_code == 404, relative
        assert response.content != b"outside", relative

    missing = client.get(f"/api/film-tasks/{RUN_ID}/media/missing.mp4")
    assert missing.status_code == 404


def test_calls_list_and_detail_from_a_transcript(
    client: TestClient, tmp_path: Path
):
    calls = transcript_calls()
    write_run(tmp_path, transcript=calls)

    listed = client.get(f"/api/film-tasks/{RUN_ID}/calls")
    assert listed.status_code == 200
    payload = listed.json()
    assert payload["available"] is True
    assert payload["count"] == 2
    assert [call["index"] for call in payload["calls"]] == [1, 2]
    assert payload["calls"][0]["tool_names"] == ["skill"]
    assert "user_text" not in payload["calls"][0]

    detail = client.get(f"/api/film-tasks/{RUN_ID}/calls/1")
    assert detail.status_code == 200
    assert detail.json() == calls[0]
    assert detail.json()["user_text"] == "plan the scene"

    assert client.get(f"/api/film-tasks/{RUN_ID}/calls/99").status_code == 404
    assert client.get(f"/api/film-tasks/{RUN_ID}/calls/0").status_code == 404
    # The ``int`` path parameter lets FastAPI reject non-integers before lookup.
    assert client.get(f"/api/film-tasks/{RUN_ID}/calls/abc").status_code == 422


def test_calls_for_a_missing_transcript_are_available_false(
    client: TestClient, tmp_path: Path
):
    write_run(tmp_path)

    response = client.get(f"/api/film-tasks/{RUN_ID}/calls")

    assert response.status_code == 200
    payload = response.json()
    assert payload["available"] is False
    assert payload["count"] == 0
    assert payload["calls"] == []
    assert payload["note"]
    assert client.get(f"/api/film-tasks/{RUN_ID}/calls/1").status_code == 404


def test_existing_health_and_index_routes_still_work(client: TestClient):
    health = client.get("/api/health")
    assert health.status_code == 200
    assert health.json()["director"] == "rule"
    assert health.json()["h3_provider"] == "mock"

    index = client.get("/")
    assert index.status_code == 200
    assert index.headers["content-type"].startswith("text/html")


def test_detail_contains_symlink_loop_asset_instead_of_returning_500(
    client: TestClient, tmp_path: Path
):
    run = write_run(tmp_path)
    (run / "loop-a.mp4").symlink_to("loop-b.mp4")
    (run / "loop-b.mp4").symlink_to("loop-a.mp4")
    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["master"]["clip_path"] = "loop-a.mp4"
    report_path.write_text(json.dumps(report), encoding="utf-8")
    client.raise_server_exceptions = False

    detail = client.get(f"/api/film-tasks/{RUN_ID}")
    listed = client.get("/api/film-tasks")

    assert detail.status_code == 200
    assert detail.json()["master"]["url"] is None
    assert detail.json()["master"]["sources"] == []
    assert detail.json()["master"]["poster_url"] == (
        f"/api/film-tasks/{RUN_ID}/media/master.jpg"
    )
    assert listed.status_code == 200
    assert listed.json()["errors"] == []
    assert listed.json()["tasks"][0]["master_url"] is None


def test_invalid_transcript_own_index_returns_documented_unavailable_state(
    client: TestClient, tmp_path: Path
):
    write_run(
        tmp_path,
        transcript=[
            {"index": 1, "kind": "valid", "tool_calls": []},
            {"index": None, "kind": "invalid", "tool_calls": []},
        ],
    )

    listed = client.get(f"/api/film-tasks/{RUN_ID}/calls")
    detail = client.get(f"/api/film-tasks/{RUN_ID}")
    missing = client.get(f"/api/film-tasks/{RUN_ID}/calls/1")

    assert listed.status_code == 200
    assert listed.json()["available"] is False
    assert listed.json()["count"] == 0
    assert listed.json()["calls"] == []
    assert listed.json()["note"]
    assert detail.status_code == 200
    assert detail.json()["calls"]["available"] is False
    assert missing.status_code == 404


@pytest.mark.parametrize("payload", [b"{not json", b"\xff\xfe invalid utf-8"])
def test_malformed_and_invalid_utf8_transcript_routes_stay_available(
    client: TestClient, tmp_path: Path, payload: bytes
):
    run = write_run(tmp_path)
    (run / "agent_transcript.json").write_bytes(payload)

    listed = client.get(f"/api/film-tasks/{RUN_ID}/calls")
    detail = client.get(f"/api/film-tasks/{RUN_ID}")

    assert listed.status_code == 200
    assert listed.json()["available"] is False
    assert listed.json()["calls"] == []
    assert listed.json()["note"]
    assert detail.status_code == 200
    assert detail.json()["calls"]["available"] is False


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_non_finite_report_numbers_never_escape_as_serialization_500s(
    client: TestClient, tmp_path: Path, number: str
):
    write_run(tmp_path, "valid")
    broken = write_run(tmp_path, "broken")
    report_path = broken / "report.json"
    original = report_path.read_text(encoding="utf-8")
    marker = '"created_at": 1797566832.133'
    assert marker in original
    report_path.write_text(original.replace(marker, f'"created_at": {number}'))
    client.raise_server_exceptions = False

    listed = client.get("/api/film-tasks")
    detail = client.get("/api/film-tasks/broken")

    assert listed.status_code == 200
    assert [task["id"] for task in listed.json()["tasks"]] == ["valid"]
    assert [error["id"] for error in listed.json()["errors"]] == ["broken"]
    assert detail.status_code == 404
    assert "Traceback" not in detail.text


def test_non_finite_transcript_number_is_unavailable_not_a_500(
    client: TestClient, tmp_path: Path
):
    run = write_run(tmp_path)
    (run / "agent_transcript.json").write_text(
        '{"calls": [{"index": 1, "time_created": NaN, "tool_calls": []}]}',
        encoding="utf-8",
    )
    client.raise_server_exceptions = False

    listed = client.get(f"/api/film-tasks/{RUN_ID}/calls")
    call = client.get(f"/api/film-tasks/{RUN_ID}/calls/1")
    detail = client.get(f"/api/film-tasks/{RUN_ID}")

    assert listed.status_code == 200
    assert listed.json()["available"] is False
    assert listed.json()["calls"] == []
    assert call.status_code == 404
    assert detail.status_code == 200
    assert detail.json()["calls"]["available"] is False
