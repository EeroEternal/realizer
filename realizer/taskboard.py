"""Read-only task-center view of Agent Film run directories.

This module discovers runs under ``<data root>/agent-film/<run>`` and turns
their ``report.json`` into list summaries.  It deliberately has no FastAPI
dependency: the server layer maps these helpers onto routes, while the media
paths stay relative and are always resolved inside a task's run directory.
"""

from __future__ import annotations

import json
import logging
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

log = logging.getLogger(__name__)

TASK_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")


class TaskError(RuntimeError):
    """A task id or report is invalid or cannot be read."""


class TaskNotFound(TaskError):
    """The requested task directory or report does not exist."""


def data_root(data_dir: str | Path, repo_root: Path) -> Path:
    """Resolve the data directory without relying on the process CWD."""
    path = Path(data_dir)
    if path.is_absolute():
        return path
    return Path(repo_root) / path


def task_root(data_dir: str | Path, repo_root: Path) -> Path:
    """Directory holding one sub-directory per Agent Film run."""
    return data_root(data_dir, repo_root) / "agent-film"


def validate_task_id(task_id: str) -> str:
    """Return a safe run-directory name or raise :class:`TaskError`."""
    if not isinstance(task_id, str) or task_id in {".", ".."}:
        raise TaskError(f"invalid task id: {task_id!r}")
    if not TASK_ID_RE.match(task_id):
        raise TaskError(f"invalid task id: {task_id!r}")
    return task_id


def media_url(task_id: str, relative: str) -> str:
    """Build the public media URL for a path relative to a run directory."""
    task = quote(str(task_id), safe="")
    path = quote(str(relative).replace("\\", "/"), safe="/")
    return f"/api/film-tasks/{task}/media/{path}"


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _suffix_after(parts: tuple[str, ...], marker: str) -> tuple[str, ...] | None:
    """Return the path parts after the last occurrence of ``marker``."""
    for index in range(len(parts) - 1, -1, -1):
        if parts[index] == marker:
            return parts[index + 1 :]
    return None


def resolve_asset(
    run_dir: Path,
    recorded: str | Path | None,
    repo_root: Path | None = None,
) -> Path | None:
    """Resolve a recorded report asset path to an existing file in ``run_dir``.

    Reports may contain paths relative to the run, paths relative to the data
    root or repository root, and stale absolute paths from the build host.
    The run directory name (or the segment following ``agent-film``) is used
    as an anchor so copied runs keep their media.  Anything resolving outside
    ``run_dir`` is rejected.
    """
    if recorded is None or str(recorded).strip() == "":
        return None
    run_dir = Path(run_dir).resolve()
    data_root_dir = run_dir.parent.parent
    raw = Path(str(recorded))
    parts = raw.parts
    candidates: list[Path] = []

    suffix = _suffix_after(parts, run_dir.name)
    if suffix is not None:
        candidates.append(run_dir.joinpath(*suffix))
    suffix = _suffix_after(parts, "agent-film")
    if suffix is not None and suffix:
        candidates.append(run_dir.joinpath(*suffix[1:]))

    candidates.append(run_dir / raw)
    candidates.append(data_root_dir / raw)
    if repo_root is not None:
        candidates.append(Path(repo_root).resolve() / raw)

    for candidate in candidates:
        try:
            resolved = candidate.resolve()
        except OSError:
            continue
        if resolved.is_file() and _inside(resolved, run_dir):
            return resolved
    return None


def _asset_url(
    run_dir: Path,
    task_id: str,
    recorded: str | Path | None,
    repo_root: Path,
) -> str | None:
    resolved = resolve_asset(run_dir, recorded, repo_root)
    if resolved is None:
        return None
    try:
        relative = resolved.relative_to(run_dir.resolve())
    except ValueError:
        return None
    return media_url(task_id, relative.as_posix())


def _shots(report: dict[str, Any]) -> list[dict[str, Any]]:
    raw = report.get("shots")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("report.json shots must be a list")
    shots = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("report.json shots[] must be objects")
        shots.append(item)
    return shots


def _attempts(shot: dict[str, Any]) -> list[dict[str, Any]]:
    raw = shot.get("attempts")
    if raw is None:
        return []
    if not isinstance(raw, list):
        raise ValueError("shot attempts must be a list")
    attempts = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("shot attempts[] must be objects")
        attempts.append(item)
    return attempts


def _shot_review(shot: dict[str, Any]) -> dict[str, Any] | None:
    review = shot.get("review")
    if isinstance(review, dict):
        return review
    selected = shot.get("selected")
    if isinstance(selected, dict) and isinstance(selected.get("review"), dict):
        return selected["review"]
    attempts = _attempts(shot)
    selected_attempt = shot.get("selected_attempt")
    if selected_attempt is not None:
        for attempt in attempts:
            if attempt.get("attempt") == selected_attempt:
                review = attempt.get("review")
                return review if isinstance(review, dict) else None
        return None
    for attempt in reversed(attempts):
        if isinstance(attempt.get("review"), dict):
            return attempt["review"]
    return None


def _selected_asset(shot: dict[str, Any], key: str) -> str | Path | None:
    selected = shot.get("selected")
    if isinstance(selected, dict) and selected.get(key):
        return selected[key]
    attempts = _attempts(shot)
    selected_attempt = shot.get("selected_attempt")
    if selected_attempt is not None:
        for attempt in attempts:
            if attempt.get("attempt") == selected_attempt:
                return attempt.get(key) or None
        return None
    for attempt in attempts:
        if attempt.get("accepted") and attempt.get(key):
            return attempt[key]
    return None


def _script_text(run_dir: Path, report: dict[str, Any]) -> str:
    script = report.get("script")
    if isinstance(script, str) and script.strip():
        return script
    script_path = run_dir / "script.txt"
    if script_path.is_file():
        try:
            return script_path.read_text(encoding="utf-8")
        except OSError:
            log.warning("failed to read script for task %s", run_dir.name)
    return ""


def _score(review: dict[str, Any] | None) -> float | None:
    if not review:
        return None
    score = review.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    return float(score)


def _created_at(report: dict[str, Any]) -> float:
    value = report.get("created_at")
    if isinstance(value, bool):
        return 0.0
    try:
        return float(value)
    except (TypeError, ValueError):
        return 0.0


def _summary(
    run_dir: Path, task_id: str, report: dict[str, Any], repo_root: Path
) -> dict[str, Any]:
    shots = _shots(report)
    accepted = sum(1 for shot in shots if shot.get("status") == "accepted")
    rejected = sum(1 for shot in shots if shot.get("status") in {"rejected", "failed"})
    scores = [
        score
        for score in (_score(_shot_review(shot)) for shot in shots)
        if score is not None
    ]
    average_score = sum(scores) / len(scores) if scores else None

    master = report.get("master")
    master = master if isinstance(master, dict) else {}
    master_url = _asset_url(run_dir, task_id, master.get("clip_path"), repo_root)
    cover_url = _asset_url(
        run_dir, task_id, master.get("contact_sheet_path"), repo_root
    )
    if cover_url is None:
        for shot in shots:
            covered = _selected_asset(shot, "contact_sheet")
            cover_url = _asset_url(run_dir, task_id, covered, repo_root)
            if cover_url is not None:
                break

    script = _script_text(run_dir, report)
    return {
        "id": task_id,
        "title": report.get("title") or task_id,
        "status": report.get("status") or "unknown",
        "created_at": _created_at(report),
        "provider": report.get("provider"),
        "review_method": report.get("review_method") or "legacy",
        "shot_count": len(shots),
        "accepted_count": accepted,
        "rejected_count": rejected,
        "average_score": average_score,
        "master_url": master_url,
        "cover_url": cover_url,
        "script_excerpt": script.strip()[:180],
    }


def list_tasks(data_dir: str | Path, repo_root: Path) -> dict[str, Any]:
    """Discover run directories and return list summaries sorted newest first."""
    root = task_root(data_dir, repo_root)
    repo = Path(repo_root)
    tasks: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    if not root.is_dir():
        return {"tasks": tasks, "errors": errors}

    for run_dir in sorted(root.iterdir(), key=lambda item: item.name):
        if not run_dir.is_dir():
            continue
        task_id = run_dir.name
        report_path = run_dir / "report.json"
        if not report_path.is_file():
            continue
        try:
            validate_task_id(task_id)
            report = json.loads(report_path.read_text(encoding="utf-8"))
            if not isinstance(report, dict):
                raise ValueError("report.json must contain a JSON object")
            summary = _summary(run_dir, task_id, report, repo)
        except Exception as exc:
            log.warning(
                "skipping task %s: %s: %s", task_id, type(exc).__name__, exc
            )
            errors.append({"id": task_id, "error": f"{type(exc).__name__}: {exc}"})
            continue
        tasks.append(summary)

    tasks.sort(key=lambda task: (task["created_at"], task["id"]), reverse=True)
    return {"tasks": tasks, "errors": errors}
