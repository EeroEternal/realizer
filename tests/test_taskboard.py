from __future__ import annotations

import json
from pathlib import Path

import pytest

from realizer.taskboard import (
    MediaError,
    TaskError,
    TaskNotFound,
    compat_paths,
    data_root,
    get_call,
    list_calls,
    list_tasks,
    load_task,
    media_url,
    resolve_asset,
    resolve_media,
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


def write_detail_run(root: Path, run_id: str = "run-a") -> Path:
    """Write one report-shaped shot with real media on disk."""
    run = write_run(root, run_id)
    shot_dir = run / "shot-001"
    shot_dir.mkdir()
    for name in (
        "attempt-01.mp4",
        "attempt-01.jpg",
        "first.jpg",
        "selected-last.jpg",
    ):
        (shot_dir / name).write_bytes(name.encode("ascii"))

    prefix = f"data/agent-film/{run_id}/shot-001"
    current_review = {
        "accepted": True,
        "score": 87.5,
        "issues": ["current issue"],
    }
    old_review = {
        "accepted": False,
        "score": 41,
        "issues": ["old issue"],
    }
    attempt = {
        "attempt": 1,
        "seed": 123,
        "task": "video-task-1",
        "clip": f"{prefix}/attempt-01.mp4",
        "contact_sheet": f"{prefix}/attempt-01.jpg",
        "technical": {"passed": True, "video_duration_s": 8.0},
        "technical_pass": True,
        "review": current_review,
        "review_6frame": old_review,
        "accepted": True,
        "error": None,
    }
    shot = {
        "shot_id": "shot_1",
        "scene_index": 2,
        "scene_heading": "出租屋·夜",
        "beat": "A quiet beat",
        "characters": ["wang_miao"],
        "dialogue": ["王邈：好。"],
        "screen_text": ["新工作"],
        "shot_design": "medium-wide",
        "prompt_brief": "establish the room",
        "continuity": "hard_cut",
        "from_shot": None,
        "status": "accepted",
        "plan": {
            "prompt": "final English video prompt",
            "mode": "t2v",
            "duration": 8,
            "first_frame": f"{prefix}/first.jpg",
            "last_frame": None,
            "rationale": "continuity",
        },
        "storyboard_prompt": "storyboard prompt",
        "selected_attempt": 1,
        "attempts": [attempt],
        "selected": {
            "attempt": 1,
            "seed": 123,
            "clip": f"{prefix}/attempt-01.mp4",
            "last_frame": f"{prefix}/selected-last.jpg",
        },
        "last_frame": f"{prefix}/selected-last.jpg",
    }

    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["shots"] = [shot]
    report["scene_plan"] = {
        "title": "Report scene plan",
        "logline": "report logline",
        "characters": [{"id": "wang_miao"}],
        "scenes": [{"heading": "出租屋·夜"}],
    }
    report["master"].update(
        {
            "video_duration_s": 8.25,
            "passed": True,
            "review_note": "master note",
        }
    )
    report_path.write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8"
    )
    return run


def update_report(run: Path, **updates) -> dict:
    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.update(updates)
    report_path.write_text(
        json.dumps(report, ensure_ascii=False), encoding="utf-8"
    )
    return report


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


def test_load_task_serializes_detail_and_selected_assets(tmp_path):
    write_detail_run(tmp_path)

    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert {
        "id",
        "title",
        "status",
        "created_at",
        "script",
        "script_source",
        "scene_plan",
        "master",
        "shots",
        "review_method",
    } <= detail.keys()
    assert detail["id"] == "run-a"
    assert detail["title"] == "Run"
    assert detail["status"] == "complete"
    assert detail["created_at"] == 1.0
    assert detail["provider"] == "omni"
    assert detail["review_method"] == "video_path"
    assert detail["script"] == "第一场 夜。"
    assert detail["script_source"] == "report"
    assert detail["scene_plan"]["title"] == "Report scene plan"

    master = detail["master"]
    assert master["url"] == "/api/film-tasks/run-a/media/master.mp4"
    assert master["poster_url"] == "/api/film-tasks/run-a/media/master.jpg"
    assert master["duration_s"] == 8.25
    assert master["passed"] is True
    assert master["status_note"] == "master note"
    assert master["sources"] == [
        {"label": "原版", "url": "/api/film-tasks/run-a/media/master.mp4"}
    ]

    assert len(detail["shots"]) == 1
    shot = detail["shots"][0]
    assert shot["shot_id"] == "shot_1"
    assert shot["index"] == 1
    assert shot["scene_index"] == 2
    assert shot["scene_heading"] == "出租屋·夜"
    assert shot["duration"] == 8
    assert shot["plan"]["prompt"] == "final English video prompt"
    assert shot["plan"]["first_frame"] == (
        "/api/film-tasks/run-a/media/shot-001/first.jpg"
    )
    assert shot["plan"]["last_frame"] is None
    assert shot["storyboard_prompt"] == "storyboard prompt"
    assert shot["review"] == {
        "accepted": True,
        "score": 87.5,
        "issues": ["current issue"],
    }
    assert shot["review_6frame"] == {
        "accepted": False,
        "score": 41,
        "issues": ["old issue"],
    }
    assert shot["accepted"] is True
    assert shot["selected_attempt"] == 1
    assert shot["first_frame_url"] == (
        "/api/film-tasks/run-a/media/shot-001/first.jpg"
    )
    assert shot["last_frame_url"] == (
        "/api/film-tasks/run-a/media/shot-001/selected-last.jpg"
    )

    selected = shot["selected"]
    assert selected["clip_url"] == (
        "/api/film-tasks/run-a/media/shot-001/attempt-01.mp4"
    )
    assert selected["contact_sheet_url"] == (
        "/api/film-tasks/run-a/media/shot-001/attempt-01.jpg"
    )
    assert selected["last_frame_url"] == (
        "/api/film-tasks/run-a/media/shot-001/selected-last.jpg"
    )
    assert selected["review"]["issues"] == ["current issue"]
    assert selected["sources"] == [
        {
            "label": "原版",
            "url": "/api/film-tasks/run-a/media/shot-001/attempt-01.mp4",
        }
    ]

    attempt = shot["attempts"][0]
    assert attempt["attempt"] == 1
    assert attempt["seed"] == 123
    assert attempt["task"] == "video-task-1"
    assert attempt["clip_url"] == selected["clip_url"]
    assert attempt["contact_sheet_url"] == selected["contact_sheet_url"]
    assert attempt["technical"] == {"passed": True, "video_duration_s": 8.0}
    assert attempt["technical_pass"] is True
    assert attempt["review"]["score"] == 87.5
    assert attempt["review_6frame"]["score"] == 41
    assert attempt["accepted"] is True
    assert attempt["error"] is None
    assert attempt["sources"] == selected["sources"]


def test_load_task_prefers_script_and_scene_plan_files(tmp_path):
    run = write_detail_run(tmp_path)
    (run / "script.txt").write_text("script.txt contents", encoding="utf-8")
    file_scene_plan = {
        "title": "File scene plan",
        "logline": "file logline",
        "characters": [],
        "scenes": [],
    }
    (run / "scene_plan.json").write_text(
        json.dumps(file_scene_plan), encoding="utf-8"
    )

    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert detail["script"] == "script.txt contents"
    assert detail["script_source"] == "script.txt"
    assert detail["scene_plan"] == file_scene_plan


def test_load_task_optional_files_fall_back_to_report(tmp_path):
    write_run(tmp_path, "run-a", master=False)

    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert detail["script"] == "第一场 夜。"
    assert detail["script_source"] == "report"
    assert detail["scene_plan"] == {
        "title": "",
        "logline": "",
        "characters": [],
        "scenes": [],
    }
    assert detail["master"] is None


def test_load_task_missing_script_and_scene_plan_have_empty_defaults(tmp_path):
    run = write_run(tmp_path, "run-a", master=False)
    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.pop("script")
    report["scene_plan"] = {
        "title": "Report scene plan",
        "logline": "report logline",
        "characters": [{"id": "report-character"}],
        "scenes": [{"heading": "report scene"}],
    }
    report_path.write_text(json.dumps(report), encoding="utf-8")

    fallback = load_task(tmp_path / "data", tmp_path, "run-a")
    assert fallback["script"] == ""
    assert fallback["scene_plan"]["title"] == "Report scene plan"

    report.pop("scene_plan")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    empty = load_task(tmp_path / "data", tmp_path, "run-a")
    assert empty["script"] == ""
    assert empty["scene_plan"] == {
        "title": "",
        "logline": "",
        "characters": [],
        "scenes": [],
    }


def test_load_task_legacy_review_is_current_and_ignores_sidecars(tmp_path):
    run = write_detail_run(tmp_path)
    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report.pop("review_method")
    report_path.write_text(json.dumps(report), encoding="utf-8")
    sidecar_review = {"accepted": False, "score": 1, "issues": ["sidecar issue"]}
    (run / "video_path_reviews.json").write_text(
        json.dumps({"shot_1": sidecar_review}), encoding="utf-8"
    )
    (run / "report_6frame.json").write_text(
        json.dumps({"shots": [{"review": sidecar_review}]}), encoding="utf-8"
    )

    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert detail["review_method"] == "legacy"
    shot = detail["shots"][0]
    assert shot["review"] == {
        "accepted": True,
        "score": 87.5,
        "issues": ["current issue"],
    }
    assert shot["selected"]["review"] == shot["review"]
    assert shot["attempts"][0]["review"] == shot["review"]
    assert shot["review_6frame"]["issues"] == ["old issue"]


def test_load_task_resolves_copied_stale_paths_without_using_cwd(
    tmp_path, monkeypatch
):
    run = write_detail_run(tmp_path, "new-run")
    report_path = run / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    report["master"]["clip_path"] = (
        "/home/buildhost/realizer/data/agent-film/old-run/master.mp4"
    )
    attempt = report["shots"][0]["attempts"][0]
    attempt["clip"] = "data/agent-film/old-run/shot-001/attempt-01.mp4"
    attempt["contact_sheet"] = (
        "/home/buildhost/realizer/data/agent-film/old-run/shot-001/attempt-01.jpg"
    )
    report["shots"][0]["selected"]["clip"] = attempt["clip"]
    outside = tmp_path / "outside.jpg"
    outside.write_bytes(b"outside")
    report["shots"][0]["selected"]["last_frame"] = str(outside)
    report["shots"][0]["last_frame"] = str(outside)
    report_path.write_text(json.dumps(report), encoding="utf-8")
    elsewhere = tmp_path / "elsewhere"
    elsewhere.mkdir()
    monkeypatch.chdir(elsewhere)

    detail = load_task("data", tmp_path, "new-run")

    assert detail["master"]["url"] == "/api/film-tasks/new-run/media/master.mp4"
    shot = detail["shots"][0]
    assert shot["attempts"][0]["clip_url"] == (
        "/api/film-tasks/new-run/media/shot-001/attempt-01.mp4"
    )
    assert shot["selected"]["contact_sheet_url"] == (
        "/api/film-tasks/new-run/media/shot-001/attempt-01.jpg"
    )
    assert shot["selected"]["last_frame_url"] is None
    assert shot["last_frame_url"] is None


def test_compat_paths_and_sources_keep_original_first(tmp_path):
    run = write_detail_run(tmp_path)
    clip = run / "shot-001" / "attempt-01.mp4"
    compat = run / "shot-001" / "attempt-01-compat.mp4"
    webm = run / "shot-001" / "attempt-01.webm"
    master_compat = run / "master-compat.mp4"
    for path in (compat, webm, master_compat):
        path.write_bytes(b"compat")

    assert compat_paths(clip) == [compat, webm]

    detail = load_task(tmp_path / "data", tmp_path, "run-a")
    assert detail["master"]["sources"] == [
        {"label": "原版", "url": "/api/film-tasks/run-a/media/master.mp4"},
        {
            "label": "兼容版 · MP4 · master-compat.mp4",
            "url": "/api/film-tasks/run-a/media/master-compat.mp4",
        },
    ]
    expected_shot_sources = [
        {
            "label": "原版",
            "url": "/api/film-tasks/run-a/media/shot-001/attempt-01.mp4",
        },
        {
            "label": "兼容版 · MP4 · attempt-01-compat.mp4",
            "url": "/api/film-tasks/run-a/media/shot-001/attempt-01-compat.mp4",
        },
        {
            "label": "兼容版 · WEBM · attempt-01.webm",
            "url": "/api/film-tasks/run-a/media/shot-001/attempt-01.webm",
        },
    ]
    assert detail["shots"][0]["selected"]["sources"] == expected_shot_sources
    assert detail["shots"][0]["attempts"][0]["sources"] == expected_shot_sources


def test_list_tasks_master_sources_include_compat_after_original(tmp_path):
    run = write_run(tmp_path, "run-a")
    (run / "master-compat.mp4").write_bytes(b"compat")

    task = list_tasks(tmp_path / "data", tmp_path)["tasks"][0]

    assert task["master_sources"] == [
        {"label": "原版", "url": "/api/film-tasks/run-a/media/master.mp4"},
        {
            "label": "兼容版 · MP4 · master-compat.mp4",
            "url": "/api/film-tasks/run-a/media/master-compat.mp4",
        },
    ]


def test_load_task_maps_reference_only_chinese_prompt(tmp_path):
    run = write_detail_run(tmp_path)
    (run / "video_model_prompts.json").write_text(
        json.dumps(
            {"shots": [{"shot_id": "shot_1", "h3_prompt_zh": "中文参考提示词"}]}
        ),
        encoding="utf-8",
    )

    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert detail["shots"][0]["prompt_zh"] == "中文参考提示词"
    assert detail["shots"][0]["prompt_zh_label"] == "参考译文（未发送）"
    assert detail["prompt_translation_available"] is True


def test_load_task_missing_chinese_prompt_file_leaves_reference_none(tmp_path):
    write_detail_run(tmp_path)

    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert detail["shots"][0]["prompt_zh"] is None
    assert detail["shots"][0]["prompt_zh_label"] is None
    assert detail["prompt_translation_available"] is False


@pytest.mark.parametrize("task_id", ["missing", ".", "../outside", "bad name"])
def test_load_task_invalid_or_missing_id_raises_task_not_found(tmp_path, task_id):
    with pytest.raises(TaskNotFound):
        load_task(tmp_path / "data", tmp_path, task_id)


def test_load_task_malformed_report_raises_task_error(tmp_path):
    run = write_run(tmp_path, "run-a")
    (run / "report.json").write_text("{not json", encoding="utf-8")

    with pytest.raises(TaskError):
        load_task(tmp_path / "data", tmp_path, "run-a")


@pytest.mark.parametrize(
    "suffix", [".mp4", ".webm", ".jpg", ".jpeg", ".png", ".webp", ".gif"]
)
def test_resolve_media_serves_allowed_file_suffixes(tmp_path, suffix):
    run = write_run(tmp_path, "run-a")
    media = run / f"asset{suffix}"
    media.write_bytes(b"media")

    resolved = resolve_media(tmp_path / "data", tmp_path, "run-a", media.name)

    assert resolved == media.resolve()
    assert resolved.read_bytes() == b"media"


@pytest.mark.parametrize("relative", ["../outside.mp4", "report.json", "missing.mp4"])
def test_resolve_media_rejects_traversal_disallowed_suffix_and_missing_file(
    tmp_path, relative
):
    write_run(tmp_path, "run-a")

    with pytest.raises(MediaError):
        resolve_media(tmp_path / "data", tmp_path, "run-a", relative)


def test_resolve_media_rejects_absolute_path(tmp_path):
    write_run(tmp_path, "run-a")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")

    with pytest.raises(MediaError):
        resolve_media(tmp_path / "data", tmp_path, "run-a", str(outside))


def test_resolve_media_rejects_symlink_outside_run(tmp_path):
    run = write_run(tmp_path, "run-a")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    (run / "escape.mp4").symlink_to(outside)

    with pytest.raises(MediaError):
        resolve_media(tmp_path / "data", tmp_path, "run-a", "escape.mp4")


def test_resolve_media_missing_task_raises_task_not_found(tmp_path):
    with pytest.raises(TaskNotFound):
        resolve_media(tmp_path / "data", tmp_path, "missing", "master.mp4")


def test_resolve_media_rejects_allowed_symlink_to_disallowed_target(tmp_path):
    run = write_run(tmp_path, "run-a")
    (run / "alias.mp4").symlink_to(run / "report.json")

    with pytest.raises(MediaError):
        resolve_media(tmp_path / "data", tmp_path, "run-a", "alias.mp4")


def test_load_task_master_metadata_survives_missing_clip(tmp_path):
    run = write_detail_run(tmp_path)
    report = update_report(run)
    report["master"]["clip_path"] = "missing.mp4"
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")

    master = load_task(tmp_path / "data", tmp_path, "run-a")["master"]

    assert master == {
        "url": None,
        "poster_url": "/api/film-tasks/run-a/media/master.jpg",
        "duration_s": 8.25,
        "passed": True,
        "status_note": "master note",
        "sources": [],
    }


def test_load_task_master_metadata_survives_outside_clip(tmp_path):
    run = write_detail_run(tmp_path)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    report = update_report(run)
    report["master"]["clip_path"] = str(outside)
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")

    master = load_task(tmp_path / "data", tmp_path, "run-a")["master"]

    assert master["url"] is None
    assert master["sources"] == []
    assert master["poster_url"] == "/api/film-tasks/run-a/media/master.jpg"
    assert master["duration_s"] == 8.25
    assert master["passed"] is True
    assert master["status_note"] == "master note"


def test_load_task_selected_attempt_field_aligns_assets_and_reviews(tmp_path):
    run = write_detail_run(tmp_path)
    shot_dir = run / "shot-001"
    (shot_dir / "attempt-02.mp4").write_bytes(b"mp4-2")
    (shot_dir / "attempt-02.jpg").write_bytes(b"jpg-2")
    report = update_report(run)
    shot = report["shots"][0]
    shot.pop("selected_attempt")
    assert shot["selected"]["attempt"] == 1
    shot["attempts"].append(
        {
            "attempt": 2,
            "seed": 456,
            "task": "video-task-2",
            "clip": "data/agent-film/run-a/shot-001/attempt-02.mp4",
            "contact_sheet": "data/agent-film/run-a/shot-001/attempt-02.jpg",
            "review": {
                "accepted": False,
                "score": 12,
                "issues": ["unselected attempt review"],
            },
            "accepted": False,
        }
    )
    (run / "report.json").write_text(json.dumps(report), encoding="utf-8")

    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    selected_shot = detail["shots"][0]
    assert selected_shot["selected"]["clip_url"] == (
        "/api/film-tasks/run-a/media/shot-001/attempt-01.mp4"
    )
    assert selected_shot["selected"]["contact_sheet_url"] == (
        "/api/film-tasks/run-a/media/shot-001/attempt-01.jpg"
    )
    assert selected_shot["review"] == {
        "accepted": True,
        "score": 87.5,
        "issues": ["current issue"],
    }
    assert selected_shot["selected"]["review"] == selected_shot["review"]
    summary = list_tasks(tmp_path / "data", tmp_path)["tasks"][0]
    assert summary["average_score"] == 87.5


def write_transcript(run: Path, calls: list[dict]) -> dict:
    """Write a minimal agent transcript with the given calls."""
    payload = {"generated_at": "2026-12-18T14:16:28", "calls": calls}
    (run / "agent_transcript.json").write_text(
        json.dumps(payload, ensure_ascii=False), encoding="utf-8"
    )
    return payload


def transcript_calls() -> list[dict]:
    """Two call-shaped records exercising every serialized summary field."""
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
            "assistant_texts": [
                {"message_seq": 1, "ordinal": 0, "text": "thinking"}
            ],
            "tool_calls": [
                {
                    "message_seq": 1,
                    "ordinal": 0,
                    "name": "skill",
                    "input": {"id": "prompt-writing"},
                },
                {
                    "message_seq": 1,
                    "ordinal": 1,
                    "name": "read",
                    "input": {"file": "world.json"},
                },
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
            "assistant_texts": [
                {"message_seq": 2, "ordinal": 0, "text": "reply"}
            ],
            "tool_calls": [],
            "final_text": "镜头设计",
        },
    ]


def test_list_calls_summarizes_transcript_calls(tmp_path):
    run = write_run(tmp_path, "run-a", master=False)
    write_transcript(run, transcript_calls())

    result = list_calls(tmp_path / "data", tmp_path, "run-a")

    assert result["available"] is True
    assert result["count"] == 2
    assert result["source"] == "agent_transcript.json"
    assert result["note"] is not None
    summaries = result["calls"]
    assert [summary["index"] for summary in summaries] == [1, 2]

    first, second = summaries
    assert first["kind"] == "plan_scene"
    assert first["shot_id"] is None
    assert first["title"] == "Scene plan"
    assert first["agent"] == "director"
    assert first["model"] == "model-a"
    assert first["session_id"] == "ses_1"
    assert first["time_created"] == 100
    assert first["tool_names"] == ["skill", "read"]
    assert first["user_chars"] == 14
    assert first["final_chars"] == 14
    assert "user_text" not in first
    assert "assistant_texts" not in first
    assert "tool_calls" not in first
    assert "final_text" not in first

    assert second["kind"] == "plan_shot"
    assert second["shot_id"] == "shot_1"
    assert second["tool_names"] == []
    assert second["user_chars"] == 4
    assert second["final_chars"] == 4


def test_get_call_returns_exact_full_call_and_missing_index_none(tmp_path):
    run = write_run(tmp_path, "run-a", master=False)
    calls = transcript_calls()
    write_transcript(run, calls)

    full = get_call(tmp_path / "data", tmp_path, "run-a", 1)

    assert full == calls[0]
    assert full["user_text"] == "plan the scene"
    assert full["assistant_texts"] == calls[0]["assistant_texts"]
    assert full["tool_calls"] == calls[0]["tool_calls"]
    assert full["final_text"] == '{"title": "t"}'
    assert get_call(tmp_path / "data", tmp_path, "run-a", 2) == calls[1]
    assert get_call(tmp_path / "data", tmp_path, "run-a", 99) is None


def test_list_calls_missing_transcript_is_unavailable(tmp_path):
    write_run(tmp_path, "run-a", master=False)

    result = list_calls(tmp_path / "data", tmp_path, "run-a")

    assert result["available"] is False
    assert result["count"] == 0
    assert result["calls"] == []
    assert result["note"]
    assert get_call(tmp_path / "data", tmp_path, "run-a", 1) is None

    detail = load_task(tmp_path / "data", tmp_path, "run-a")
    assert detail["calls"]["available"] is False
    assert detail["calls"]["count"] == 0
    assert detail["calls"]["note"]


@pytest.mark.parametrize(
    "payload",
    ["{not json", "[]", '{"calls": {"index": 1}}'],
)
def test_list_calls_malformed_transcript_is_unavailable_with_note(tmp_path, payload):
    run = write_run(tmp_path, "run-a", master=False)
    (run / "agent_transcript.json").write_text(payload, encoding="utf-8")

    result = list_calls(tmp_path / "data", tmp_path, "run-a")

    assert result["available"] is False
    assert result["count"] == 0
    assert result["calls"] == []
    assert result["source"] == "agent_transcript.json"
    assert result["note"]
    assert get_call(tmp_path / "data", tmp_path, "run-a", 1) is None

    detail = load_task(tmp_path / "data", tmp_path, "run-a")
    assert detail["calls"]["available"] is False
    assert detail["calls"]["note"]


def test_load_task_calls_block_matches_list_without_call_bodies(tmp_path):
    run = write_detail_run(tmp_path)
    write_transcript(run, transcript_calls())

    listed = list_calls(tmp_path / "data", tmp_path, "run-a")
    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert detail["calls"] == {
        key: listed[key] for key in ("available", "count", "source", "note")
    }
    assert detail["calls"]["available"] is True
    assert detail["calls"]["count"] == 2
    assert detail["calls"]["source"] == "agent_transcript.json"
    assert "calls" not in detail["calls"]
    assert "user_text" not in detail["calls"]
    assert "tool_calls" not in detail["calls"]
    assert "final_text" not in detail["calls"]


def test_calls_note_flags_video_path_review(tmp_path):
    run = write_detail_run(tmp_path)
    write_transcript(run, transcript_calls())

    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    note = detail["calls"]["note"]
    assert note
    assert "video_path" in note
    assert "早于" in note
    assert list_calls(tmp_path / "data", tmp_path, "run-a")["note"] == note

    update_report(run, review_method="legacy")
    legacy = list_calls(tmp_path / "data", tmp_path, "run-a")
    assert legacy["available"] is True
    assert legacy["note"] is None


@pytest.mark.parametrize("entry", [None, "call", 3, [], ["index", 1]])
def test_list_calls_non_object_call_entry_is_unavailable(tmp_path, entry):
    run = write_run(tmp_path, "run-a", master=False)
    write_transcript(run, [{"index": 1, "user_text": "hello"}, entry])

    result = list_calls(tmp_path / "data", tmp_path, "run-a")

    assert result["available"] is False
    assert result["count"] == 0
    assert result["calls"] == []
    assert result["source"] == "agent_transcript.json"
    assert result["note"]
    assert get_call(tmp_path / "data", tmp_path, "run-a", 1) is None

    detail = load_task(tmp_path / "data", tmp_path, "run-a")
    assert detail["calls"]["available"] is False
    assert detail["calls"]["count"] == 0
    assert detail["calls"]["note"]


def test_get_call_looks_up_by_transcript_index_not_list_position(tmp_path):
    run = write_run(tmp_path, "run-a", master=False)
    calls = transcript_calls()
    calls[0]["index"] = 5
    calls[1]["index"] = 2
    reordered = calls + [
        {**calls[1], "index": 9, "kind": "review_shot", "shot_id": "shot_9"}
    ]
    write_transcript(run, reordered)

    summaries = list_calls(tmp_path / "data", tmp_path, "run-a")["calls"]

    assert [summary["index"] for summary in summaries] == [5, 2, 9]
    assert get_call(tmp_path / "data", tmp_path, "run-a", 5) == reordered[0]
    assert get_call(tmp_path / "data", tmp_path, "run-a", 2) == reordered[1]
    assert get_call(tmp_path / "data", tmp_path, "run-a", 9) == reordered[2]
    assert get_call(tmp_path / "data", tmp_path, "run-a", 1) is None
    assert get_call(tmp_path / "data", tmp_path, "run-a", 3) is None


@pytest.mark.parametrize("index", [0, -1, -5, True, False, "2", "abc", 2.0, None])
def test_get_call_rejects_non_positive_and_non_integer_indices(tmp_path, index):
    run = write_run(tmp_path, "run-a", master=False)
    write_transcript(run, transcript_calls())

    assert get_call(tmp_path / "data", tmp_path, "run-a", index) is None


def test_get_call_cannot_return_zero_or_negative_transcript_indices(tmp_path):
    run = write_run(tmp_path, "run-a", master=False)
    calls = transcript_calls()
    calls[0]["index"] = 0
    calls[1]["index"] = -1
    write_transcript(run, calls)

    assert get_call(tmp_path / "data", tmp_path, "run-a", 0) is None
    assert get_call(tmp_path / "data", tmp_path, "run-a", -1) is None


def test_list_calls_missing_task_raises_task_not_found(tmp_path):
    with pytest.raises(TaskNotFound):
        list_calls(tmp_path / "data", tmp_path, "missing")


def test_load_task_preserves_review_accepted_tri_state(tmp_path):
    shots = [
        {"shot_id": "planning", "status": "planning"},
        {"shot_id": "running", "status": "running"},
        {"shot_id": "failed", "status": "failed"},
        {"shot_id": "rejected", "status": "rejected"},
        {"shot_id": "explicit", "status": "needs_retake", "accepted": False},
        {"shot_id": "accepted", "status": "accepted", "accepted": True},
    ]
    write_run(tmp_path, "run-a", shots=shots, master=False)

    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert [shot["accepted"] for shot in detail["shots"]] == [
        None,
        None,
        None,
        False,
        False,
        True,
    ]
    assert all(shot["attempts"] == [] for shot in detail["shots"][:4])


def test_optional_script_symlink_outside_run_falls_back_to_report(tmp_path):
    run = write_run(tmp_path, "run-a", master=False)
    outside = tmp_path / "outside.env"
    outside.write_text("SECRET=must-not-leak", encoding="utf-8")
    (run / "script.txt").symlink_to(outside)

    detail = load_task(tmp_path / "data", tmp_path, "run-a")
    summary = list_tasks(tmp_path / "data", tmp_path)["tasks"][0]

    assert detail["script"] == "第一场 夜。"
    assert detail["script_source"] == "report"
    assert summary["script_excerpt"] == "第一场 夜。"
    assert "must-not-leak" not in json.dumps(detail)
    assert "must-not-leak" not in json.dumps(summary)


def test_optional_json_symlinks_outside_run_use_safe_fallbacks(tmp_path):
    run = write_detail_run(tmp_path)
    outside_plan = tmp_path / "outside-plan.json"
    outside_plan.write_text(
        json.dumps({"title": "outside", "characters": [], "scenes": []}),
        encoding="utf-8",
    )
    outside_prompts = tmp_path / "outside-prompts.json"
    outside_prompts.write_text(
        json.dumps({"shots": [{"shot_id": "shot_1", "h3_prompt_zh": "outside"}]}),
        encoding="utf-8",
    )
    (run / "scene_plan.json").symlink_to(outside_plan)
    (run / "video_model_prompts.json").symlink_to(outside_prompts)

    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert detail["scene_plan"]["title"] == "Report scene plan"
    assert detail["shots"][0]["prompt_zh"] is None


def test_transcript_symlink_outside_run_is_unavailable(tmp_path):
    run = write_run(tmp_path, "run-a", master=False)
    outside = tmp_path / "outside-transcript.json"
    outside.write_text(
        json.dumps({"calls": [{"index": 1, "final_text": "must-not-leak"}]}),
        encoding="utf-8",
    )
    (run / "agent_transcript.json").symlink_to(outside)

    listed = list_calls(tmp_path / "data", tmp_path, "run-a")
    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert listed["available"] is False
    assert listed["calls"] == []
    assert detail["calls"]["available"] is False
    assert get_call(tmp_path / "data", tmp_path, "run-a", 1) is None
    assert "must-not-leak" not in json.dumps(listed)
    assert "must-not-leak" not in json.dumps(detail)


def test_list_discovery_rejects_run_and_report_symlinks_outside_root(tmp_path):
    write_run(tmp_path, "valid", master=False)
    root = tmp_path / "data" / "agent-film"
    outside_run = tmp_path / "outside-run"
    outside_run.mkdir()
    (outside_run / "report.json").write_text(
        json.dumps({"title": "outside run", "shots": []}), encoding="utf-8"
    )
    (root / "escape-run").symlink_to(outside_run, target_is_directory=True)
    report_link_run = write_run(tmp_path, "report-link", master=False)
    (report_link_run / "report.json").unlink()
    (report_link_run / "report.json").symlink_to(outside_run / "report.json")

    result = list_tasks(tmp_path / "data", tmp_path)

    assert [task["id"] for task in result["tasks"]] == ["valid"]
    assert {error["id"] for error in result["errors"]} == {
        "escape-run",
        "report-link",
    }


@pytest.mark.parametrize("invalid_index", [None, 0, -1, True, 1.0, "1", 1])
def test_invalid_or_duplicate_transcript_own_index_is_unavailable(
    tmp_path, invalid_index
):
    run = write_run(tmp_path, "run-a", master=False)
    write_transcript(
        run,
        [
            {"index": 1, "kind": "valid", "final_text": "valid"},
            {"index": invalid_index, "kind": "invalid", "final_text": "invalid"},
        ],
    )

    listed = list_calls(tmp_path / "data", tmp_path, "run-a")
    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert listed["available"] is False
    assert listed["count"] == 0
    assert listed["calls"] == []
    assert listed["note"]
    assert detail["calls"]["available"] is False
    assert detail["calls"]["count"] == 0
    assert get_call(tmp_path / "data", tmp_path, "run-a", 1) is None


def test_resolve_asset_contains_symlink_loops_and_malformed_paths(tmp_path):
    run = write_run(tmp_path, "run-a")
    (run / "loop-a.mp4").symlink_to("loop-b.mp4")
    (run / "loop-b.mp4").symlink_to("loop-a.mp4")

    assert resolve_asset(run, "loop-a.mp4", tmp_path) is None
    assert resolve_asset(run, "bad\0path.mp4", tmp_path) is None


def test_list_cover_uses_selected_attempt_from_selected_record(tmp_path):
    run = write_run(tmp_path, "run-a", master=False)
    shot_dir = run / "shot-001"
    shot_dir.mkdir()
    (shot_dir / "attempt-01.jpg").write_bytes(b"first")
    (shot_dir / "attempt-02.jpg").write_bytes(b"second")
    shots = [
        {
            "shot_id": "shot_1",
            "status": "accepted",
            "selected": {"attempt": 2},
            "attempts": [
                {
                    "attempt": 1,
                    "accepted": True,
                    "contact_sheet": "shot-001/attempt-01.jpg",
                },
                {
                    "attempt": 2,
                    "accepted": True,
                    "contact_sheet": "shot-001/attempt-02.jpg",
                },
            ],
        }
    ]
    update_report(run, shots=shots)

    task = list_tasks(tmp_path / "data", tmp_path)["tasks"][0]

    assert task["cover_url"] == (
        "/api/film-tasks/run-a/media/shot-001/attempt-02.jpg"
    )


@pytest.mark.parametrize("number", ["NaN", "Infinity", "-Infinity", "1e999"])
def test_non_finite_report_numbers_are_isolated_from_valid_tasks(tmp_path, number):
    write_run(tmp_path, "valid", master=False)
    broken = write_run(tmp_path, "broken", master=False)
    report_path = broken / "report.json"
    original = report_path.read_text(encoding="utf-8")
    marker = '"created_at": 1.0'
    assert marker in original
    report_path.write_text(original.replace(marker, f'"created_at": {number}'))

    result = list_tasks(tmp_path / "data", tmp_path)

    assert [task["id"] for task in result["tasks"]] == ["valid"]
    assert [error["id"] for error in result["errors"]] == ["broken"]
    with pytest.raises(TaskError):
        load_task(tmp_path / "data", tmp_path, "broken")


def test_non_finite_numeric_strings_and_overflowed_scores_are_normalized(tmp_path):
    shots = [
        {"shot_id": "shot_1", "status": "accepted", "review": {"score": 10**400}}
    ]
    run = write_run(tmp_path, "run-a", shots=shots, master=False)
    update_report(run, created_at="1e999")

    summary = list_tasks(tmp_path / "data", tmp_path)["tasks"][0]
    detail = load_task(tmp_path / "data", tmp_path, "run-a")

    assert summary["created_at"] == 0.0
    assert summary["average_score"] is None
    assert detail["created_at"] == 0.0


def test_non_finite_transcript_numbers_are_unavailable(tmp_path):
    run = write_run(tmp_path, "run-a", master=False)
    (run / "agent_transcript.json").write_text(
        '{"calls": [{"index": 1, "time_created": NaN}]}', encoding="utf-8"
    )

    listed = list_calls(tmp_path / "data", tmp_path, "run-a")

    assert listed["available"] is False
    assert listed["calls"] == []
    assert get_call(tmp_path / "data", tmp_path, "run-a", 1) is None
