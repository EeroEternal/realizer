from __future__ import annotations

import asyncio
import json
from pathlib import Path

import pytest

from realizer.config import Settings
from realizer.project_service import ProjectService
from realizer.project_store import ProjectStore
from realizer.projects import ProjectNotFound


def _write_task(root: Path) -> Path:
    task = root / "data" / "agent-film" / "legacy-task"
    (task / "shot-001").mkdir(parents=True)
    (task / "shot-002").mkdir(parents=True)
    (task / "shot-001" / "attempt-01.mp4").write_bytes(b"one")
    (task / "shot-001" / "attempt-01.jpg").write_bytes(b"sheet1")
    (task / "shot-001" / "selected-last.jpg").write_bytes(b"frame1")
    (task / "shot-002" / "attempt-01.mp4").write_bytes(b"two")
    (task / "shot-002" / "attempt-01.jpg").write_bytes(b"sheet2")
    (task / "shot-002" / "selected-last.jpg").write_bytes(b"frame2")
    (task / "master.mp4").write_bytes(b"master")
    (task / "master.jpg").write_bytes(b"master-sheet")
    (task / "script.txt").write_text("第一场：夜。", encoding="utf-8")
    report = {
        "title": "旧任务",
        "status": "needs_retake",
        "script": "第一场：夜。",
        "scene_plan": {
            "title": "旧任务",
            "logline": "一个夜晚。",
            "characters": [{"id": "wang_miao", "name": "王邈"}],
            "scenes": [
                {
                    "heading": "出租屋·夜",
                    "location": "出租屋",
                    "time_of_day": "night",
                    "weather": "",
                    "style": "realistic",
                    "objects": ["电脑"],
                }
            ],
        },
        "shots": [
            {
                "shot_id": "shot_1",
                "scene_index": 0,
                "beat": "她坐在桌前。",
                "characters": ["wang_miao"],
                "duration": 8,
                "continuity": "hard_cut",
                "from_shot": None,
                "status": "accepted",
                "plan": {
                    "prompt": "shot one prompt",
                    "mode": "t2v",
                    "duration": 8,
                    "hard_cut": True,
                    "rationale": "one",
                },
                "storyboard_prompt": "storyboard one",
                "attempts": [
                    {
                        "attempt": 1,
                        "seed": 1102,
                        "clip": "shot-001/attempt-01.mp4",
                        "contact_sheet": "shot-001/attempt-01.jpg",
                        "technical": {"passed": True},
                        "technical_pass": True,
                        "review": {"accepted": True, "score": 80, "issues": []},
                        "accepted": True,
                    }
                ],
                "selected_attempt": 1,
                "last_frame": "shot-001/selected-last.jpg",
            },
            {
                "shot_id": "shot_2",
                "scene_index": 0,
                "beat": "她抬起头。",
                "characters": ["wang_miao"],
                "duration": 8,
                "continuity": "continue_previous",
                "from_shot": None,
                "status": "rejected",
                "plan": {
                    "prompt": "shot two prompt",
                    "mode": "i2v",
                    "duration": 8,
                    "hard_cut": False,
                    "rationale": "two",
                },
                "storyboard_prompt": "storyboard two",
                "attempts": [
                    {
                        "attempt": 1,
                        "seed": 1202,
                        "clip": "shot-002/attempt-01.mp4",
                        "contact_sheet": "shot-002/attempt-01.jpg",
                        "technical": {"passed": True},
                        "technical_pass": True,
                        "review": {"accepted": False, "score": 40, "issues": ["bad"]},
                        "accepted": False,
                    }
                ],
                "selected_attempt": 1,
                "last_frame": "shot-002/selected-last.jpg",
            },
        ],
        "master": {
            "clip_path": "master.mp4",
            "contact_sheet_path": "master.jpg",
            "video_duration_s": 16.0,
            "passed": True,
        },
    }
    (task / "report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return task


def test_import_task_copies_project_media_and_state(tmp_path: Path):
    _write_task(tmp_path)
    settings = Settings(data_dir=str(tmp_path / "data"))
    store = ProjectStore(settings)
    service = ProjectService(settings, store=store)
    project = service.import_task("legacy-task")

    assert project.id != "legacy-task"
    assert project.title.endswith("（导入）")
    assert project.script == "第一场：夜。"
    assert project.status == "scene_ready"
    assert project.scene_plan is not None
    assert project.scene_plan.characters[0].id == "wang_miao"
    assert [shot.id for shot in project.shots] == ["shot_1", "shot_2"]
    assert project.shots[0].plan is not None
    assert project.shots[0].plan.prompt == "shot one prompt"
    assert project.shots[1].plan.effective_continuity == "continue_previous"
    assert project.shots[1].plan.first_frame_source == "shot_1"
    assert project.shots[1].plan.first_frame_attempt == 1
    assert project.shots[0].selected_attempt == 1
    assert project.shots[0].selected_frame == "shots/shot_1/attempt-01-last.jpg"
    assert project.shots[1].status == "reviewed"
    assert project.master is not None
    assert project.master.clip == "master.mp4"

    project_dir = store.project_dir(project.id)
    assert (project_dir / "shots" / "shot_1" / "attempt-01.mp4").read_bytes() == b"one"
    assert (project_dir / "shots" / "shot_1" / "attempt-01-last.jpg").read_bytes() == b"frame1"
    assert (project_dir / "shots" / "shot_2" / "attempt-01.mp4").read_bytes() == b"two"
    assert (project_dir / "master.mp4").read_bytes() == b"master"
    assert (project_dir / "master.jpg").read_bytes() == b"master-sheet"

    source = tmp_path / "data" / "agent-film" / "legacy-task"
    assert not (source / "project.json").exists()
    assert json.loads((source / "report.json").read_text(encoding="utf-8"))["title"] == "旧任务"


def test_import_task_missing_report_raises(tmp_path: Path):
    settings = Settings(data_dir=str(tmp_path / "data"))
    store = ProjectStore(settings)
    service = ProjectService(settings, store=store)
    with pytest.raises(ProjectNotFound):
        service.import_task("missing-task")


def test_delete_project_removes_studio_directory_but_not_source_task(tmp_path: Path):
    _write_task(tmp_path)
    settings = Settings(data_dir=str(tmp_path / "data"))
    store = ProjectStore(settings)
    service = ProjectService(settings, store=store)
    project = service.import_task("legacy-task")
    asyncio.run(service.delete_project(project.id))
    assert not store.project_dir(project.id).exists()
    source = tmp_path / "data" / "agent-film" / "legacy-task"
    assert (source / "report.json").is_file()
    with pytest.raises(ProjectNotFound):
        store.delete_project("legacy-task")


def test_cancel_orphaned_job_marks_it_failed(tmp_path: Path):
    settings = Settings(data_dir=str(tmp_path / "data"))
    store = ProjectStore(settings)
    service = ProjectService(settings, store=store)
    project = store.create_project("Cancel test", "script")
    from realizer.projects import ProjectJob

    project.active_job = ProjectJob(id="orphan", kind="plan_scene")
    store.save(project)
    result = asyncio.run(service.cancel_job(project.id))
    assert result.active_job is None
    assert result.last_job is not None and result.last_job.status == "failed"
