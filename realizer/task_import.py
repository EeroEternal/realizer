"""Import an existing Agent Film task into an editable Studio project.

The task center treats ``report.json`` as the canonical record. This module
copies that record's editable state and generated media into a new Studio
project so the user can continue editing without touching the source task.
"""

from __future__ import annotations

import json
import shutil
import time
from pathlib import Path
from typing import Any

from . import taskboard
from .project_store import ProjectStore
from .projects import (
    Project,
    ProjectAttempt,
    ProjectError,
    ProjectMaster,
    ProjectNotFound,
    ProjectScene,
    ProjectScenePlan,
    ProjectShot,
    ProjectValidationError,
    ShotPromptPlan,
)


def _copy_asset(
    source_dir: Path,
    target_dir: Path,
    recorded: Any,
    relative: str,
) -> str | None:
    """Copy one recorded task asset into the new project, confined to both roots."""
    if not recorded:
        return None
    source = taskboard.resolve_asset(source_dir, recorded)
    if source is None or not source.is_file():
        return None
    try:
        target = (target_dir / relative).resolve()
        if not target.is_relative_to(target_dir.resolve()):
            raise ProjectValidationError("import media target escapes project")
        target.parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, target)
    except OSError as exc:
        raise ProjectError(f"could not import media {relative!r}: {exc}") from exc
    return relative


def _plan_from_report(shot: dict[str, Any], previous_id: str | None) -> ShotPromptPlan | None:
    raw = shot.get("plan")
    if not isinstance(raw, dict) or not raw.get("prompt"):
        return None
    continuity = (
        raw.get("effective_continuity")
        or shot.get("continuity")
        or shot.get("planned_continuity")
        or "hard_cut"
    )
    if continuity not in {"hard_cut", "continue_previous", "from_shot"}:
        continuity = "hard_cut"
    source: str | None = raw.get("first_frame_source")
    if not source:
        if continuity == "from_shot":
            source = shot.get("from_shot")
        elif continuity == "continue_previous":
            source = previous_id
    mode = raw.get("mode") or "t2v"
    if mode not in {"t2v", "i2v", "r2v"}:
        mode = "t2v"
    return ShotPromptPlan(
        prompt=str(raw.get("prompt")),
        mode=mode,
        duration=int(raw.get("duration") or shot.get("duration") or 6),
        ratio=str(raw.get("ratio") or "16:9"),
        resolution=str(raw.get("resolution") or "768P"),
        hard_cut=bool(raw.get("hard_cut", continuity == "hard_cut")),
        rationale=str(raw.get("rationale") or ""),
        effective_continuity=continuity,
        first_frame_source=source,
        first_frame_attempt=None,
    )


def _status_from_report(shot: dict[str, Any], has_attempts: bool, has_plan: bool) -> str:
    raw = str(shot.get("status") or "")
    if raw == "accepted":
        return "accepted"
    if raw == "failed":
        return "failed"
    if raw in {"rejected", "reviewed", "stopped"}:
        return "reviewed"
    if raw in {"planning", "needs_plan"}:
        return "planned" if has_plan else "needs_plan"
    if has_attempts:
        return "reviewed"
    return "planned" if has_plan else "needs_plan"


def build_imported_project(
    *,
    project_id: str,
    title: str,
    script: str,
    report: dict[str, Any],
    source_dir: Path,
    target_dir: Path,
) -> Project:
    """Convert a task report into a Studio Project and copy its media."""
    scene_raw = report.get("scene_plan")
    if not isinstance(scene_raw, dict):
        scene_raw = {}
    raw_scenes = scene_raw.get("scenes")
    if not isinstance(raw_scenes, list):
        raw_scenes = []
    scenes = [
        ProjectScene(
            heading=str(scene.get("heading") or ""),
            location=str(scene.get("location") or ""),
            time_of_day=str(scene.get("time_of_day") or "night"),
            weather=str(scene.get("weather") or ""),
            style=str(scene.get("style") or ""),
            objects=[str(item) for item in (scene.get("objects") or [])],
        )
        for scene in raw_scenes
        if isinstance(scene, dict)
    ]
    characters = scene_raw.get("characters") if isinstance(scene_raw.get("characters"), list) else []
    scene_plan = (
        ProjectScenePlan(
            title=str(scene_raw.get("title") or title),
            logline=str(scene_raw.get("logline") or ""),
            characters=characters,
            scenes=scenes,
        )
        if scenes
        else None
    )

    raw_shots = report.get("shots") if isinstance(report.get("shots"), list) else []
    selected_by_id: dict[str, int | None] = {}
    for raw in raw_shots:
        if not isinstance(raw, dict):
            continue
        sid = raw.get("shot_id") or raw.get("id")
        if not sid:
            continue
        selected = raw.get("selected_attempt")
        if selected is None and isinstance(raw.get("selected"), dict):
            selected = raw["selected"].get("attempt")
        selected_by_id[str(sid)] = selected

    shots: list[ProjectShot] = []
    previous_id: str | None = None
    for raw in raw_shots:
        if not isinstance(raw, dict):
            continue
        sid = str(raw.get("shot_id") or raw.get("id") or "")
        if not sid:
            continue
        plan = _plan_from_report(raw, previous_id)
        source_id = plan.first_frame_source if plan is not None else None
        if source_id is not None:
            plan.first_frame_attempt = selected_by_id.get(source_id)
        selected = selected_by_id.get(sid)

        attempts: list[ProjectAttempt] = []
        raw_attempts = raw.get("attempts") if isinstance(raw.get("attempts"), list) else []
        for index, raw_attempt in enumerate(raw_attempts, 1):
            if not isinstance(raw_attempt, dict):
                continue
            number = int(raw_attempt.get("attempt") or index)
            clip = _copy_asset(
                source_dir,
                target_dir,
                raw_attempt.get("clip"),
                f"shots/{sid}/attempt-{number:02d}.mp4",
            )
            sheet = _copy_asset(
                source_dir,
                target_dir,
                raw_attempt.get("contact_sheet"),
                f"shots/{sid}/attempt-{number:02d}.jpg",
            )
            attempts.append(
                ProjectAttempt(
                    attempt=number,
                    seed=int(raw_attempt.get("seed") or 0),
                    clip=clip or f"shots/{sid}/attempt-{number:02d}.mp4",
                    contact_sheet=sheet,
                    state_revision=0,
                    technical=raw_attempt.get("technical") if isinstance(raw_attempt.get("technical"), dict) else {},
                    technical_pass=bool(raw_attempt.get("technical_pass")),
                    review=raw_attempt.get("review") if isinstance(raw_attempt.get("review"), dict) else {},
                    accepted=bool(raw_attempt.get("accepted")),
                    error=raw_attempt.get("error"),
                    created_at=float(raw_attempt.get("created_at") or time.time()),
                )
            )

        selected_frame: str | None = None
        if selected is not None:
            selected_frame = _copy_asset(
                source_dir,
                target_dir,
                raw.get("last_frame"),
                f"shots/{sid}/attempt-{int(selected):02d}-last.jpg",
            )

        shot = ProjectShot(
            id=sid,
            scene_index=int(raw.get("scene_index") or 0),
            beat=str(raw.get("beat") or ""),
            characters=[str(item) for item in (raw.get("characters") or [])],
            duration=int(raw.get("duration") or 6),
            dialogue=[str(item) for item in (raw.get("dialogue") or [])],
            screen_text=[str(item) for item in (raw.get("screen_text") or [])],
            shot_design=str(raw.get("shot_design") or ""),
            prompt_brief=str(raw.get("prompt_brief") or ""),
            continuity=raw.get("continuity") or raw.get("planned_continuity") or "hard_cut",
            from_shot=raw.get("from_shot"),
            allow_static=bool(raw.get("allow_static")),
            plan=plan,
            storyboard_prompt=raw.get("storyboard_prompt"),
            continuity_warning=raw.get("continuity_warning"),
            attempts=attempts,
            selected_attempt=selected if selected in {item.attempt for item in attempts} else None,
            selected_frame=selected_frame,
            status=_status_from_report(raw, bool(attempts), plan is not None),
            state_revision=0,
            plan_stale=False,
            stale=False,
        )
        shots.append(shot)
        previous_id = sid

    raw_master = report.get("master") if isinstance(report.get("master"), dict) else {}
    master = None
    if raw_master:
        clip = _copy_asset(source_dir, target_dir, raw_master.get("clip_path"), "master.mp4")
        sheet = _copy_asset(source_dir, target_dir, raw_master.get("contact_sheet_path"), "master.jpg")
        if clip:
            master = ProjectMaster(
                clip=clip,
                contact_sheet=sheet,
                technical={
                    key: value
                    for key, value in raw_master.items()
                    if key not in {"clip_path", "contact_sheet_path"}
                },
                created_at=float(raw_master.get("created_at") or time.time()),
            )

    raw_status = str(report.get("status") or "")
    if raw_status == "complete":
        status = "complete"
    elif raw_status == "failed":
        status = "failed"
    elif scene_plan is not None:
        status = "scene_ready"
    else:
        status = "draft"

    now = time.time()
    return Project(
        id=project_id,
        title=title,
        status=status,
        script=script,
        revision=0,
        created_at=now,
        updated_at=now,
        scene_plan=scene_plan,
        shots=shots,
        master=master,
    )


def import_task(store: ProjectStore, task_id: str) -> Project:
    """Create a new Studio project from an existing task's report and media."""
    source_dir = store.project_dir(task_id)
    report_path = source_dir / "report.json"
    if not report_path.is_file():
        raise ProjectNotFound(f"task not found: {task_id}")
    try:
        report = json.loads(report_path.read_text(encoding="utf-8"))
    except (OSError, ValueError) as exc:
        raise ProjectError(f"could not read task report: {exc}") from exc
    if not isinstance(report, dict):
        raise ProjectError("task report must be a JSON object")

    script = report.get("script")
    if not script:
        script_path = source_dir / "script.txt"
        if script_path.is_file():
            script = script_path.read_text(encoding="utf-8", errors="replace")
    script = str(script or "")
    title = f"{report.get('title') or '导入任务'}（导入）"
    created = store.create_project(title, script)
    target_dir = store.project_dir(created.id)
    try:
        project = build_imported_project(
            project_id=created.id,
            title=created.title,
            script=script,
            report=report,
            source_dir=source_dir,
            target_dir=target_dir,
        )
        store.save(project)
    except BaseException:
        shutil.rmtree(target_dir, ignore_errors=True)
        raise
    return project
