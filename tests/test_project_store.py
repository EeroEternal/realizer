from __future__ import annotations

import json
import re
import threading

import pytest

from realizer import taskboard
from realizer.config import Settings
from realizer.project_store import ProjectStore
from realizer.projects import (
    Project,
    ProjectAttempt,
    ProjectError,
    ProjectMaster,
    ProjectNotFound,
    ProjectScene,
    ProjectScenePlan,
    ProjectShot,
    ShotPromptPlan,
)
from realizer.scene import PlanCharacter


def make_store(tmp_path, *, data_dir: str | None = None) -> ProjectStore:
    settings = Settings(data_dir=data_dir or str(tmp_path / "data"))
    return ProjectStore(settings, repo_root=tmp_path)


def make_project(project_id: str = "project-1") -> Project:
    return Project(
        id=project_id,
        title="第六周",
        script="第一场 夜。\n\n王邈坐在出租屋里。",
        status="complete",
        created_at=100.0,
        updated_at=200.0,
        scene_plan=ProjectScenePlan(
            title="第六周",
            logline="A quiet night.",
            characters=[PlanCharacter(id="wang_miao", name="王邈")],
            scenes=[
                ProjectScene(
                    heading="出租屋 - 夜",
                    location="出租屋",
                    time_of_day="night",
                    weather="clear",
                    style="cinematic",
                    objects=["desk"],
                )
            ],
        ),
        shots=[
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="王邈读邮件。",
                characters=["wang_miao"],
                duration=6,
                plan=ShotPromptPlan(
                    prompt="A quiet apartment at night.",
                    mode="t2v",
                    duration=6,
                    ratio="16:9",
                    resolution="768P",
                    hard_cut=True,
                    rationale="establish the room",
                    effective_continuity="hard_cut",
                ),
                storyboard_prompt="storyboard prompt",
                selected_attempt=1,
                status="accepted",
                state_revision=2,
                attempts=[
                    ProjectAttempt(
                        attempt=1,
                        seed=123,
                        clip="shots/shot_1/attempt-01.mp4",
                        contact_sheet="shots/shot_1/attempt-01.jpg",
                        state_revision=2,
                        technical={"passed": True, "video_duration_s": 6.0},
                        technical_pass=True,
                        review={"accepted": True, "score": 88.0},
                        accepted=True,
                    )
                ],
            )
        ],
        master=ProjectMaster(
            clip="master.mp4",
            contact_sheet="master.jpg",
            technical={
                "passed": True,
                "video_duration_s": 6.0,
                "notes": ["ok"],
            },
            created_at=300.0,
        ),
    )


def write_project_media(store: ProjectStore, project: Project) -> None:
    directory = store.project_dir(project.id)
    (directory / "shots" / "shot_1").mkdir(parents=True)
    (directory / "shots" / "shot_1" / "attempt-01.mp4").write_bytes(b"clip")
    (directory / "shots" / "shot_1" / "attempt-01.jpg").write_bytes(b"jpg")
    (directory / "master.mp4").write_bytes(b"master")
    (directory / "master.jpg").write_bytes(b"master-jpg")


def test_create_load_save_list_round_trip(tmp_path):
    store = make_store(tmp_path)

    project = store.create_project("My Film", "INT. ROOM - NIGHT")
    assert project.status == "draft"
    assert project.title == "My Film"
    assert project.script == "INT. ROOM - NIGHT"
    assert project.created_at > 0
    assert re.fullmatch(r"[A-Za-z0-9._-]+", project.id)
    assert store.project_dir(project.id).parent == (
        tmp_path / "data" / "agent-film"
    ).resolve()

    loaded = store.load(project.id)
    assert loaded.model_dump() == project.model_dump()

    project.title = "Renamed"
    project.updated_at = project.updated_at + 10
    store.save(project)
    reloaded = store.load(project.id)
    assert reloaded.title == "Renamed"
    assert reloaded.updated_at == project.updated_at
    assert reloaded.model_dump() == project.model_dump()
    temp_files = [
        path
        for path in store.project_dir(project.id).iterdir()
        if path.name.endswith(".tmp")
    ]
    assert temp_files == []


def test_project_ids_are_unique(tmp_path):
    store = make_store(tmp_path)

    first = store.create_project("Same title", "script")
    second = store.create_project("Same title", "script")

    assert first.id != second.id
    assert store.load(first.id).id == first.id
    assert store.load(second.id).id == second.id


def test_save_is_atomic_and_preserves_old_file_on_failure(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    project = store.create_project("Atomic", "script")
    project_path = store.project_dir(project.id) / "project.json"
    before = project_path.read_text(encoding="utf-8")

    project.title = "Broken"

    def fail_replace(src, dst):
        raise OSError("simulated disk failure")

    monkeypatch.setattr("realizer.project_store.os.replace", fail_replace)

    with pytest.raises(OSError):
        store.save(project)

    assert project_path.read_text(encoding="utf-8") == before
    assert [
        path.name
        for path in store.project_dir(project.id).iterdir()
        if path.name.endswith(".tmp")
    ] == []


def test_load_missing_and_corrupt_project_raise_project_errors(tmp_path):
    store = make_store(tmp_path)

    with pytest.raises(ProjectNotFound):
        store.load("missing-project")

    with pytest.raises(ProjectError):
        store.project_dir("../escape")

    with pytest.raises(ProjectError):
        store.load("../escape")

    project = store.create_project("Corrupt", "script")
    project_path = store.project_dir(project.id) / "project.json"

    project_path.write_text("{not json", encoding="utf-8")
    with pytest.raises(ProjectError):
        store.load(project.id)

    project_path.write_text(json.dumps({"id": project.id}), encoding="utf-8")
    with pytest.raises(ProjectError):
        store.load(project.id)


def test_data_root_is_repository_relative_unless_absolute(tmp_path):
    relative_store = ProjectStore(Settings(data_dir="data"), repo_root=tmp_path)
    relative_project = relative_store.create_project("Relative", "script")
    assert relative_store.project_dir(relative_project.id) == (
        tmp_path / "data" / "agent-film" / relative_project.id
    ).resolve()

    absolute_data = tmp_path / "absolute-data"
    absolute_store = ProjectStore(
        Settings(data_dir=str(absolute_data)), repo_root=tmp_path / "repo"
    )
    absolute_project = absolute_store.create_project("Absolute", "script")
    assert absolute_store.project_dir(absolute_project.id) == (
        absolute_data / "agent-film" / absolute_project.id
    ).resolve()


def test_media_path_is_confined_and_suffix_restricted(tmp_path):
    store = make_store(tmp_path)
    project = store.create_project("Media", "script")
    directory = store.project_dir(project.id)
    shot_dir = directory / "shots" / "shot_1"
    shot_dir.mkdir(parents=True)
    (shot_dir / "attempt-01.mp4").write_bytes(b"clip")
    (shot_dir / "attempt-01.jpg").write_bytes(b"jpg")

    assert store.media_path(project.id, "shots/shot_1/attempt-01.mp4") == (
        shot_dir / "attempt-01.mp4"
    ).resolve()
    assert store.media_path(project.id, "shots/shot_1/attempt-01.jpg") == (
        shot_dir / "attempt-01.jpg"
    ).resolve()

    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    for relative in (
        "",
        "../outside.mp4",
        "/etc/passwd",
        "shots/../../outside.mp4",
        "..\\outside.mp4",
    ):
        with pytest.raises(ProjectError):
            store.media_path(project.id, relative)

    for relative in ("project.json", "notes.txt", "clip.mkv"):
        with pytest.raises(ProjectError):
            store.media_path(project.id, relative)

    with pytest.raises(ProjectError):
        store.media_path("missing-project", "master.mp4")


def test_media_path_rejects_symlink_escape(tmp_path):
    store = make_store(tmp_path)
    project = store.create_project("Symlink", "script")
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    link = store.project_dir(project.id) / "escaped.mp4"
    try:
        link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")

    with pytest.raises(ProjectError):
        store.media_path(project.id, "escaped.mp4")


def test_archive_preserves_completed_snapshot_and_removes_active_files(tmp_path):
    store = make_store(tmp_path)
    project = store.create_project("Archive", "script")
    directory = store.project_dir(project.id)
    write_project_media(store, project)
    (directory / "shots" / "shot_1" / "attempt-02.mp4").write_bytes(b"old-clip")
    project.master = make_project(project.id).master
    project.status = "complete"
    store.save(project)
    old_project_json = (directory / "project.json").read_bytes()
    (directory / "report.json").write_text(
        json.dumps({"status": "complete"}), encoding="utf-8"
    )

    archive_dir = store.archive(project.id, "edit after completion")

    assert archive_dir is not None
    assert archive_dir.parent == (directory / "archive").resolve()
    assert re.fullmatch(r"\d{8}-\d{6}(-\d+)?", archive_dir.name)
    assert (archive_dir / "project.json").read_bytes() == old_project_json
    assert (archive_dir / "master.mp4").read_bytes() == b"master"
    assert (archive_dir / "master.jpg").read_bytes() == b"master-jpg"
    assert (archive_dir / "report.json").read_bytes() == json.dumps(
        {"status": "complete"}
    ).encode()
    assert (archive_dir / "shots" / "shot_1" / "attempt-01.mp4").read_bytes() == b"clip"
    assert (archive_dir / "shots" / "shot_1" / "attempt-02.mp4").read_bytes() == b"old-clip"

    assert (directory / "project.json").is_file()
    assert not (directory / "report.json").exists()
    assert not (directory / "master.mp4").exists()
    assert not (directory / "master.jpg").exists()

    metadata = json.loads((archive_dir / "archive.json").read_text(encoding="utf-8"))
    assert metadata["project_id"] == project.id
    assert metadata["reason"] == "edit after completion"
    assert metadata["complete"] is True

    assert taskboard.list_tasks(str(tmp_path / "data"), tmp_path)["tasks"] == []


def test_archive_returns_none_when_there_is_nothing_to_archive(tmp_path):
    store = make_store(tmp_path)

    empty_dir = store.project_dir("empty-project")
    empty_dir.mkdir(parents=True)

    assert store.archive("empty-project", "nothing") is None
    assert store.archive("missing-project", "nothing") is None
    with pytest.raises(ProjectError):
        store.archive("../escape", "bad id")


def test_write_report_maps_project_for_task_center(tmp_path):
    store = make_store(tmp_path)
    project = make_project()
    write_project_media(store, project)
    store.save(project)

    report_path = store.write_report(project)

    assert report_path == store.project_dir(project.id) / "report.json"
    report = json.loads(report_path.read_text(encoding="utf-8"))
    assert report["status"] == "complete"
    assert report["review_method"] == "video_path"
    assert report["script"] == project.script
    assert report["title"] == project.title
    assert report["provider"] == store.settings.h3_provider
    assert report["scene_plan"]["scenes"][0]["heading"] == "出租屋 - 夜"
    assert len(report["shots"]) == 1
    shot = report["shots"][0]
    assert shot["shot_id"] == "shot_1"
    assert shot["scene_heading"] == "出租屋 - 夜"
    assert shot["status"] == "accepted"
    assert shot["selected_attempt"] == 1
    assert shot["plan"]["effective_continuity"] == "hard_cut"
    assert shot["attempts"][0]["attempt"] == 1
    assert shot["attempts"][0]["clip"] == "shots/shot_1/attempt-01.mp4"
    assert shot["attempts"][0]["review"]["score"] == 88.0
    assert shot["selected"]["attempt"] == 1
    assert shot["selected"]["clip"] == "shots/shot_1/attempt-01.mp4"
    assert report["master"]["clip_path"] == "master.mp4"
    assert report["master"]["contact_sheet_path"] == "master.jpg"
    assert report["master"]["passed"] is True
    assert report["master"]["video_duration_s"] == 6.0

    listing = taskboard.list_tasks(str(tmp_path / "data"), tmp_path)
    assert listing["errors"] == []
    tasks = {task["id"]: task for task in listing["tasks"]}
    task = tasks[project.id]
    assert task["status"] == "complete"
    assert task["review_method"] == "video_path"
    assert task["shot_count"] == 1
    assert task["accepted_count"] == 1
    assert task["master_url"] == (
        f"/api/film-tasks/{project.id}/media/master.mp4"
    )
    assert task["cover_url"] == (
        f"/api/film-tasks/{project.id}/media/master.jpg"
    )

    detail = taskboard.load_task(str(tmp_path / "data"), tmp_path, project.id)
    assert detail["script"] == project.script
    assert detail["shots"][0]["selected"]["attempt"] == 1
    assert detail["shots"][0]["attempts"][0]["clip_url"] == (
        f"/api/film-tasks/{project.id}/media/shots/shot_1/attempt-01.mp4"
    )
    assert detail["master"]["url"] == (
        f"/api/film-tasks/{project.id}/media/master.mp4"
    )


def test_write_report_requires_a_master(tmp_path):
    store = make_store(tmp_path)
    project = store.create_project("No master", "script")
    report_path = store.project_dir(project.id) / "report.json"

    with pytest.raises(ProjectError):
        store.write_report(project)

    assert not report_path.exists()


def test_list_projects_returns_summaries_and_skips_corrupt_projects(tmp_path):
    store = make_store(tmp_path)
    draft = store.create_project("Draft", "script")
    completed = make_project()
    write_project_media(store, completed)
    store.save(completed)
    draft.updated_at = 500.0
    store.save(draft)
    completed.updated_at = 400.0
    store.save(completed)

    broken = store.root / "broken-project"
    broken.mkdir(parents=True)
    (broken / "project.json").write_text("{not json", encoding="utf-8")

    summaries = store.list_projects()

    assert [summary["id"] for summary in summaries] == [draft.id, completed.id]
    assert set(summaries[0]) == {
        "id",
        "title",
        "status",
        "updated_at",
        "shot_count",
        "accepted_count",
        "cover_url",
    }
    assert summaries[0]["shot_count"] == 0
    assert summaries[0]["accepted_count"] == 0
    assert summaries[0]["cover_url"] is None

    summary = summaries[1]
    assert summary["title"] == completed.title
    assert summary["status"] == "complete"
    assert summary["updated_at"] == 400.0
    assert summary["shot_count"] == 1
    assert summary["accepted_count"] == 1
    assert summary["cover_url"] == (
        f"/api/projects/{completed.id}/media/master.jpg"
    )


def test_archive_keeps_active_files_for_non_complete_project_with_report(tmp_path):
    store = make_store(tmp_path)
    project = store.create_project("Stale report", "script")
    write_project_media(store, project)
    directory = store.project_dir(project.id)
    project.master = ProjectMaster(clip="master.mp4", contact_sheet="master.jpg")
    project.status = "failed"
    store.save(project)
    (directory / "report.json").write_text(
        json.dumps({"status": "complete"}), encoding="utf-8"
    )

    archive_dir = store.archive(project.id, "non-complete")

    assert archive_dir is not None
    assert (archive_dir / "report.json").is_file()
    assert (archive_dir / "master.mp4").is_file()
    assert (directory / "report.json").is_file()
    assert (directory / "master.mp4").is_file()
    assert (directory / "master.jpg").is_file()
    metadata = json.loads((archive_dir / "archive.json").read_text(encoding="utf-8"))
    assert metadata["complete"] is False


def test_archive_keeps_active_files_when_report_status_is_not_complete(tmp_path):
    store = make_store(tmp_path)
    project = store.create_project("Stale status", "script")
    write_project_media(store, project)
    directory = store.project_dir(project.id)
    project.master = ProjectMaster(clip="master.mp4", contact_sheet="master.jpg")
    project.status = "complete"
    store.save(project)
    (directory / "report.json").write_text(
        json.dumps({"status": "running"}), encoding="utf-8"
    )

    archive_dir = store.archive(project.id, "stale report")

    assert archive_dir is not None
    assert (directory / "report.json").is_file()
    assert (directory / "master.mp4").is_file()
    assert (directory / "master.jpg").is_file()
    metadata = json.loads((archive_dir / "archive.json").read_text(encoding="utf-8"))
    assert metadata["complete"] is False


def test_archive_rejects_escaping_symlink_sources(tmp_path):
    store = make_store(tmp_path)
    project = store.create_project("Symlink archive", "script")
    write_project_media(store, project)
    directory = store.project_dir(project.id)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")

    shot_link = directory / "shots" / "shot_1" / "attempt-02.mp4"
    try:
        shot_link.symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")

    with pytest.raises(ProjectError):
        store.archive(project.id, "escaping shot symlink")
    assert not (directory / "archive").exists()

    shot_link.unlink()
    master_link = directory / "master.mp4"
    master_link.unlink()
    master_link.symlink_to(outside)

    with pytest.raises(ProjectError):
        store.archive(project.id, "escaping master symlink")
    assert not (directory / "archive").exists()
    assert (directory / "master.jpg").is_file()


def test_archive_rejects_symlinked_destination(tmp_path):
    store = make_store(tmp_path)
    project = make_project()
    store.save(project)
    write_project_media(store, project)
    directory = store.project_dir(project.id)
    (directory / "report.json").write_text(
        json.dumps({"status": "complete"}), encoding="utf-8"
    )
    outside = tmp_path / "outside-archive"
    outside.mkdir()
    try:
        (directory / "archive").symlink_to(outside, target_is_directory=True)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")

    with pytest.raises(ProjectError, match="archive destination"):
        store.archive(project.id, "unsafe destination")

    assert list(outside.iterdir()) == []
    assert (directory / "master.mp4").read_bytes() == b"master"
    assert (directory / "report.json").is_file()


def test_stale_acceptance_is_not_counted_and_report_keeps_continuity_warning(tmp_path):
    store = make_store(tmp_path)
    project = make_project()
    project.shots[0].stale = True
    project.shots[0].continuity_warning = "Previous frame missing; hard cut used."
    store.save(project)
    write_project_media(store, project)

    summary = store.list_projects()[0]
    report_path = store.write_report(project)
    report = json.loads(report_path.read_text(encoding="utf-8"))

    assert summary["accepted_count"] == 0
    assert report["shots"][0]["accepted"] is False
    assert report["shots"][0]["continuity_warning"] == (
        "Previous frame missing; hard cut used."
    )


def test_write_report_requires_existing_master_clip(tmp_path):
    store = make_store(tmp_path)
    project = make_project()
    store.save(project)
    directory = store.project_dir(project.id)
    report_path = directory / "report.json"
    assert not (directory / "master.mp4").exists()

    with pytest.raises(ProjectError):
        store.write_report(project)

    assert not report_path.exists()


def test_write_report_rejects_master_clip_outside_project(tmp_path):
    store = make_store(tmp_path)
    project = make_project()
    store.save(project)
    directory = store.project_dir(project.id)
    outside = tmp_path / "outside.mp4"
    outside.write_bytes(b"outside")
    try:
        (directory / "master.mp4").symlink_to(outside)
    except (OSError, NotImplementedError):
        pytest.skip("symlinks unavailable")

    with pytest.raises(ProjectError):
        store.write_report(project)

    assert not (directory / "report.json").exists()


def test_create_project_reserves_ids_for_concurrent_creators(tmp_path, monkeypatch):
    store = make_store(tmp_path)
    monkeypatch.setattr(
        "realizer.project_store.time.time", lambda: 1_700_000_000.0
    )
    barrier = threading.Barrier(2)
    original_save = ProjectStore.save

    def synchronized_save(self, project):
        barrier.wait(timeout=5)
        return original_save(self, project)

    monkeypatch.setattr(ProjectStore, "save", synchronized_save)

    results = []
    errors = []

    def create():
        try:
            results.append(store.create_project("Race", "script"))
        except BaseException as exc:  # noqa: BLE001 - surfaced by the assertion
            errors.append(exc)

    threads = [threading.Thread(target=create) for _ in range(2)]
    for thread in threads:
        thread.start()
    for thread in threads:
        thread.join(timeout=10)

    assert errors == []
    assert len(results) == 2
    assert len({project.id for project in results}) == 2
    for project in results:
        assert store.load(project.id).id == project.id
