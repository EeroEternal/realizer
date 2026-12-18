from __future__ import annotations

import json
from pathlib import Path

import pytest

from realizer.taskboard import (
    TaskError,
    data_root,
    list_tasks,
    media_url,
    resolve_asset,
    task_root,
    validate_task_id,
)


def write_run(
    root: Path,
    run_id: str,
    *,
    title="Run",
    status="complete",
    created=1.0,
    shots=None,
    master=True,
) -> Path:
    run = root / "data" / "agent-film" / run_id
    run.mkdir(parents=True)
    report = {
        "title": title,
        "status": status,
        "created_at": created,
        "script": "第一场 夜。",
        "provider": "omni",
        "review_method": "video_path",
        "shots": shots or [],
        "master": {},
    }
    if master:
        (run / "master.mp4").write_bytes(b"mp4")
        (run / "master.jpg").write_bytes(b"jpg")
        report["master"] = {
            "clip_path": "master.mp4",
            "contact_sheet_path": "master.jpg",
        }
    (run / "report.json").write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8"
    )
    return run


def test_list_tasks_finds_runs_sorted_newest_first(tmp_path):
    write_run(tmp_path, "run-a", title="First", created=1.0)
    write_run(tmp_path, "run-b", title="Second", status="needs_retake", created=2.0)

    result = list_tasks(tmp_path / "data", tmp_path)

    assert result["errors"] == []
    assert [task["id"] for task in result["tasks"]] == ["run-b", "run-a"]
    newest = result["tasks"][0]
    assert newest["title"] == "Second"
    assert newest["status"] == "needs_retake"
    assert newest["created_at"] == 2.0
    assert newest["provider"] == "omni"
    assert newest["review_method"] == "video_path"
    assert newest["script_excerpt"] == "第一场 夜。"
    assert newest["shot_count"] == 0
    assert newest["accepted_count"] == 0
    assert newest["rejected_count"] == 0
    assert newest["average_score"] is None
    assert newest["master_url"] == "/api/film-tasks/run-b/media/master.mp4"
    assert newest["cover_url"] == "/api/film-tasks/run-b/media/master.jpg"
    assert "script" not in newest


def test_list_tasks_counts_shots_and_averages_review_scores(tmp_path):
    shots = [
        {"shot_id": "shot_1", "status": "accepted", "review": {"score": 80}},
        {"shot_id": "shot_2", "status": "rejected", "review": {"score": 60}},
    ]
    write_run(tmp_path, "run-a", shots=shots)

    task = list_tasks(tmp_path / "data", tmp_path)["tasks"][0]

    assert task["shot_count"] == 2
    assert task["accepted_count"] == 1
    assert task["rejected_count"] == 1
    assert task["average_score"] == 70.0


def test_list_tasks_average_score_is_unrounded_arithmetic_mean(tmp_path):
    shots = [
        {"shot_id": "shot_1", "status": "accepted", "review": {"score": 1}},
        {"shot_id": "shot_2", "status": "accepted", "review": {"score": 2}},
        {"shot_id": "shot_3", "status": "accepted", "review": {"score": 2}},
        {"shot_id": "shot_4", "status": "accepted", "review": {"score": 2}},
    ]
    write_run(tmp_path, "run-a", shots=shots)

    task = list_tasks(tmp_path / "data", tmp_path)["tasks"][0]

    assert task["average_score"] == 1.75


def test_list_tasks_uses_selected_attempt_review_when_shot_has_none(tmp_path):
    shots = [
        {
            "shot_id": "shot_1",
            "status": "accepted",
            "selected_attempt": 2,
            "attempts": [
                {"attempt": 1, "review": {"score": 20}},
                {"attempt": 2, "review": {"score": 90}},
            ],
        }
    ]
    write_run(tmp_path, "run-a", shots=shots)

    task = list_tasks(tmp_path / "data", tmp_path)["tasks"][0]

    assert task["average_score"] == 90.0


def test_list_tasks_does_not_borrow_review_from_unselected_attempt(tmp_path):
    shots = [
        {
            "shot_id": "shot_1",
            "status": "accepted",
            "selected_attempt": 2,
            "attempts": [
                {"attempt": 1, "review": {"score": 95}},
                {"attempt": 2, "review": None},
            ],
        }
    ]
    write_run(tmp_path, "run-a", shots=shots)

    task = list_tasks(tmp_path / "data", tmp_path)["tasks"][0]

    assert task["average_score"] is None


def test_list_tasks_missing_master_yields_null_urls(tmp_path):
    write_run(tmp_path, "run-a", master=False)

    task = list_tasks(tmp_path / "data", tmp_path)["tasks"][0]

    assert task["master_url"] is None
    assert task["cover_url"] is None


def test_list_tasks_cover_falls_back_to_selected_contact_sheet(tmp_path):
    run = write_run(tmp_path, "run-a", master=False)
    shot_dir = run / "shot-001"
    shot_dir.mkdir()
    (shot_dir / "attempt-01.jpg").write_bytes(b"jpg")
    shots = [
        {
            "shot_id": "shot_1",
            "status": "accepted",
            "selected_attempt": 1,
            "attempts": [
                {
                    "attempt": 1,
                    "contact_sheet": str(shot_dir / "attempt-01.jpg"),
                }
            ],
        }
    ]
    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["shots"] = shots
    report_path.write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")

    task = list_tasks(tmp_path / "data", tmp_path)["tasks"][0]

    assert task["master_url"] is None
    assert task["cover_url"] == (
        "/api/film-tasks/run-a/media/shot-001/attempt-01.jpg"
    )


def test_list_tasks_skips_missing_and_malformed_reports(tmp_path):
    write_run(tmp_path, "valid", title="Valid")
    (tmp_path / "data" / "agent-film" / "no-report").mkdir(parents=True)
    broken = tmp_path / "data" / "agent-film" / "broken"
    broken.mkdir(parents=True)
    (broken / "report.json").write_text("{not json", encoding="utf-8")

    result = list_tasks(tmp_path / "data", tmp_path)

    assert [task["id"] for task in result["tasks"]] == ["valid"]
    assert result["errors"]
    assert result["errors"][0]["id"] == "broken"


def test_list_tasks_records_invalid_task_id_and_keeps_valid_runs(tmp_path):
    write_run(tmp_path, "valid", title="Valid")
    write_run(tmp_path, "bad name", title="Bad")

    result = list_tasks(tmp_path / "data", tmp_path)

    assert [task["id"] for task in result["tasks"]] == ["valid"]
    assert [error["id"] for error in result["errors"]] == ["bad name"]
    assert "TaskError" in result["errors"][0]["error"]


def test_list_tasks_records_malformed_shapes_and_keeps_valid_runs(tmp_path):
    write_run(tmp_path, "valid", title="Valid")
    write_run(
        tmp_path,
        "broken",
        title="Broken",
        shots=[{"shot_id": "shot_1", "status": "accepted", "attempts": 1}],
    )

    result = list_tasks(tmp_path / "data", tmp_path)

    assert [task["id"] for task in result["tasks"]] == ["valid"]
    assert [error["id"] for error in result["errors"]] == ["broken"]
    assert "ValueError" in result["errors"][0]["error"]


def test_list_tasks_resolves_relative_data_dir_against_repo_root(
    tmp_path, monkeypatch
):
    write_run(tmp_path, "run-a")
    other = tmp_path / "elsewhere"
    other.mkdir()
    monkeypatch.chdir(other)

    result = list_tasks("data", tmp_path)

    assert [task["id"] for task in result["tasks"]] == ["run-a"]


def test_data_root_and_task_root(tmp_path):
    assert data_root(tmp_path / "data", tmp_path / "repo") == tmp_path / "data"
    assert data_root("data", tmp_path / "repo") == tmp_path / "repo" / "data"
    assert task_root("data", tmp_path / "repo") == (
        tmp_path / "repo" / "data" / "agent-film"
    )


def test_media_url_builds_quoted_api_path():
    assert media_url("run-1", "shot-001/attempt-01.mp4") == (
        "/api/film-tasks/run-1/media/shot-001/attempt-01.mp4"
    )
    assert media_url("run-1", "shot 1/attempt 1.mp4") == (
        "/api/film-tasks/run-1/media/shot%201/attempt%201.mp4"
    )


def test_validate_task_id_accepts_run_names():
    assert validate_task_id("rental-night-run") == "rental-night-run"
    assert validate_task_id("run_001.v2") == "run_001.v2"


@pytest.mark.parametrize(
    "task_id", ["..", "../x", ".hidden/../x", ".", "", "a/b", "a b"]
)
def test_validate_task_id_rejects_unsafe_names(task_id):
    with pytest.raises(TaskError):
        validate_task_id(task_id)


def test_resolve_asset_finds_copied_run_relative_suffix(tmp_path):
    run_dir = tmp_path / "copied" / "agent-film" / "new-run"
    clip = run_dir / "shot-001" / "attempt-01.mp4"
    clip.parent.mkdir(parents=True)
    clip.write_bytes(b"mp4")

    resolved = resolve_asset(
        run_dir,
        "data/agent-film/old-run/shot-001/attempt-01.mp4",
        tmp_path,
    )

    assert resolved == clip.resolve()


def test_resolve_asset_finds_stale_absolute_path(tmp_path):
    run_dir = tmp_path / "copied" / "agent-film" / "new-run"
    clip = run_dir / "master.mp4"
    run_dir.mkdir(parents=True)
    clip.write_bytes(b"mp4")

    resolved = resolve_asset(
        run_dir,
        "/home/buildhost/realizer/data/agent-film/new-run/master.mp4",
        tmp_path,
    )

    assert resolved == clip.resolve()


def test_resolve_asset_rejects_paths_outside_run(tmp_path):
    run_dir = tmp_path / "data" / "agent-film" / "run-a"
    run_dir.mkdir(parents=True)
    (tmp_path / "secret.mp4").write_bytes(b"mp4")

    assert resolve_asset(run_dir, "../secret.mp4", tmp_path) is None
    assert resolve_asset(run_dir, "/tmp/secret.mp4", tmp_path) is None
    assert resolve_asset(run_dir, None, tmp_path) is None


def test_resolve_asset_requires_an_existing_file(tmp_path):
    run_dir = tmp_path / "data" / "agent-film" / "run-a"
    run_dir.mkdir(parents=True)
    (run_dir / "sub").mkdir()

    assert resolve_asset(run_dir, "missing.mp4", tmp_path) is None
    assert resolve_asset(run_dir, "sub", tmp_path) is None
