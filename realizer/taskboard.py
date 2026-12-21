"""Read-only task-center view of Agent Film run directories.

This module discovers runs under ``<data root>/agent-film/<run>`` and turns
their ``report.json`` into list summaries and detail read models.  It has no
FastAPI dependency: the server layer maps these helpers onto routes, while
media paths stay relative and are always resolved inside a task's run directory.
"""

from __future__ import annotations

import json
import logging
import math
import re
from pathlib import Path
from typing import Any
from urllib.parse import quote

log = logging.getLogger(__name__)

TASK_ID_RE = re.compile(r"^[A-Za-z0-9._-]+$")
MEDIA_SUFFIXES = {".mp4", ".webm", ".jpg", ".jpeg", ".png", ".webp", ".gif"}
TRANSCRIPT_NAME = "agent_transcript.json"
CALLS_MISSING_NOTE = "未找到 agent_transcript.json，暂无调用记录。"
CALLS_MALFORMED_NOTE = "agent_transcript.json 无法解析，调用记录不可用。"
CALLS_REVIEW_NOTE = (
    "调用记录可能早于当前 video_path 复核，未包含后续复核调用；"
    "请以结果页的复核结果为准。"
)


class TaskError(RuntimeError):
    """A task id or report is invalid or cannot be read."""


class TaskNotFound(TaskError):
    """The requested task directory or report does not exist."""


class MediaError(TaskError):
    """A requested media path is invalid, missing, or outside its run."""


def _json_float(raw: str) -> float:
    """Parse only finite JSON floats, including overflowed exponent forms."""
    try:
        value = float(raw)
    except (ValueError, OverflowError) as exc:
        raise ValueError(f"invalid JSON number: {raw}") from exc
    if not math.isfinite(value):
        raise ValueError(f"non-finite JSON number: {raw}")
    return value


def _reject_json_constant(raw: str) -> None:
    """Reject Python's non-standard NaN/Infinity JSON extensions."""
    raise ValueError(f"non-finite JSON number: {raw}")


def _json_loads(text: str) -> Any:
    return json.loads(
        text,
        parse_float=_json_float,
        parse_constant=_reject_json_constant,
    )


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


def _read_optional_text(run_dir: Path, name: str) -> str | None:
    """Read a named optional file only when its resolved target stays in-run."""
    try:
        root = Path(run_dir).resolve()
        path = (root / name).resolve()
        if not _inside(path, root) or not path.is_file():
            return None
        return path.read_text(encoding="utf-8")
    except (OSError, RuntimeError, ValueError, UnicodeError):
        log.warning(
            "failed to safely read optional file %s for task %s", name, run_dir.name
        )
        return None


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
    try:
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
    except (OSError, RuntimeError, ValueError):
        return None

    for candidate in candidates:
        try:
            resolved = candidate.resolve()
            if resolved.is_file() and _inside(resolved, run_dir):
                return resolved
        except (OSError, RuntimeError, ValueError):
            continue
    return None


def compat_paths(primary: Path) -> list[Path]:
    """Return existing conventional playback alternatives next to ``primary``."""
    primary = Path(primary)
    if primary.suffix.lower() not in {".mp4", ".webm"}:
        return []
    candidates = [
        primary.with_name(f"{primary.stem}-compat.mp4"),
        primary.with_suffix(".webm"),
    ]
    return [
        candidate
        for candidate in candidates
        if candidate != primary and candidate.is_file()
    ]


def _asset_url(
    run_dir: Path,
    task_id: str,
    recorded: str | Path | None,
    repo_root: Path,
) -> str | None:
    resolved = resolve_asset(run_dir, recorded, repo_root)
    if resolved is None or resolved.suffix.lower() not in MEDIA_SUFFIXES:
        return None
    try:
        relative = resolved.relative_to(run_dir.resolve())
    except ValueError:
        return None
    return media_url(task_id, relative.as_posix())


def _sources(
    run_dir: Path,
    task_id: str,
    recorded: str | Path | None,
    repo_root: Path,
) -> list[dict[str, str]]:
    """Serialize an original media source followed by existing compat files."""
    primary = resolve_asset(run_dir, recorded, repo_root)
    if primary is None or primary.suffix.lower() not in MEDIA_SUFFIXES:
        return []

    sources: list[dict[str, str]] = []
    for path in [primary, *compat_paths(primary)]:
        resolved = resolve_asset(run_dir, path, repo_root)
        if resolved is None or resolved.suffix.lower() not in MEDIA_SUFFIXES:
            continue
        try:
            relative = resolved.relative_to(run_dir.resolve()).as_posix()
        except ValueError:
            continue
        label = "原版"
        if sources:
            media_format = resolved.suffix.lstrip(".").upper()
            label = f"兼容版 · {media_format} · {resolved.name}"
        sources.append({"label": label, "url": media_url(task_id, relative)})
    return sources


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
    has_selected_attempt = shot.get("selected_attempt") is not None or (
        isinstance(selected, dict) and selected.get("attempt") is not None
    )
    attempt = _matching_selected_attempt(shot)
    if attempt is not None:
        review = attempt.get("review")
        return review if isinstance(review, dict) else None
    if has_selected_attempt:
        return None
    for attempt in reversed(attempts):
        if isinstance(attempt.get("review"), dict):
            return attempt["review"]
    return None


def _selected_asset(shot: dict[str, Any], key: str) -> str | Path | None:
    selected = shot.get("selected")
    if isinstance(selected, dict) and selected.get(key):
        return selected[key]
    attempt = _matching_selected_attempt(shot)
    if attempt is None:
        return None
    return attempt.get(key) or None


def _script(run_dir: Path, report: dict[str, Any]) -> tuple[str, str]:
    """Read the optional script file, falling back to the canonical report."""
    script_text = _read_optional_text(run_dir, "script.txt")
    if script_text is not None:
        return script_text, "script.txt"
    script = report.get("script")
    return (script if isinstance(script, str) else ""), "report"


def _scene_plan(run_dir: Path, report: dict[str, Any]) -> dict[str, Any]:
    """Read an optional scene-plan file with report and empty fallbacks."""
    raw: Any = None
    plan_text = _read_optional_text(run_dir, "scene_plan.json")
    if plan_text is not None:
        try:
            raw = _json_loads(plan_text)
        except ValueError:
            log.warning("failed to parse scene plan for task %s", run_dir.name)
    if not isinstance(raw, dict):
        raw = report.get("scene_plan")
    plan: dict[str, Any] = {
        "title": "",
        "logline": "",
        "characters": [],
        "scenes": [],
    }
    if isinstance(raw, dict):
        plan.update(raw)
    return plan


def _score(review: dict[str, Any] | None) -> float | None:
    if not review:
        return None
    score = review.get("score")
    if isinstance(score, bool) or not isinstance(score, (int, float)):
        return None
    try:
        value = float(score)
    except (OverflowError, ValueError):
        return None
    return value if math.isfinite(value) else None


def _created_at(report: dict[str, Any]) -> float:
    value = report.get("created_at")
    if isinstance(value, bool):
        return 0.0
    try:
        number = float(value)
    except (TypeError, ValueError, OverflowError):
        return 0.0
    return number if math.isfinite(number) else 0.0


def _summary(
    run_dir: Path, task_id: str, report: dict[str, Any], repo_root: Path
) -> dict[str, Any]:
    shots = _shots(report)
    accepted = sum(1 for shot in shots if shot.get("status") == "accepted")
    # Preserve the compact list contract; the UI calls this "未通过/失败" and
    # detail presentation separates review rejection from generation failure.
    rejected = sum(
        1 for shot in shots if shot.get("status") in {"rejected", "failed"}
    )
    scores = [
        score
        for score in (_score(_shot_review(shot)) for shot in shots)
        if score is not None
    ]
    try:
        average_score = (
            math.fsum(score / len(scores) for score in scores) if scores else None
        )
    except OverflowError:
        average_score = None
    if average_score is not None and not math.isfinite(average_score):
        average_score = None

    master = report.get("master")
    master = master if isinstance(master, dict) else {}
    master_sources = _sources(
        run_dir, task_id, master.get("clip_path"), repo_root
    )
    master_url = master_sources[0]["url"] if master_sources else None
    cover_url = _asset_url(
        run_dir, task_id, master.get("contact_sheet_path"), repo_root
    )
    if cover_url is None:
        for shot in shots:
            covered = _selected_asset(shot, "contact_sheet")
            cover_url = _asset_url(run_dir, task_id, covered, repo_root)
            if cover_url is not None:
                break

    script, _script_source = _script(run_dir, report)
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
        "master_sources": master_sources,
        "cover_url": cover_url,
        "script_excerpt": script.strip()[:180],
    }


def list_tasks(data_dir: str | Path, repo_root: Path) -> dict[str, Any]:
    """Discover run directories and return list summaries sorted newest first."""
    root = task_root(data_dir, repo_root)
    repo = Path(repo_root)
    tasks: list[dict[str, Any]] = []
    errors: list[dict[str, str]] = []

    try:
        root = root.resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise TaskError("could not resolve task root") from exc
    if not root.is_dir():
        return {"tasks": tasks, "errors": errors}

    for candidate in sorted(root.iterdir(), key=lambda item: item.name):
        task_id = candidate.name
        try:
            validate_task_id(task_id)
            run_dir = candidate.resolve()
            if not _inside(run_dir, root):
                raise TaskError("task run resolves outside the task root")
            if not run_dir.is_dir():
                continue
            report_path = (run_dir / "report.json").resolve()
            if not _inside(report_path, run_dir):
                raise TaskError("task report resolves outside the run")
            if not report_path.is_file():
                continue
            report = _read_report(run_dir)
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


def _require_run(
    data_dir: str | Path, repo_root: Path, task_id: str
) -> Path:
    try:
        validate_task_id(task_id)
    except TaskError as exc:
        raise TaskNotFound(f"task not found: {task_id!r}") from exc
    root = task_root(data_dir, repo_root).resolve()
    run_dir = (root / task_id).resolve()
    report_path = run_dir / "report.json"
    if (
        not _inside(run_dir, root)
        or not run_dir.is_dir()
        or not report_path.is_file()
        or not _inside(report_path.resolve(), run_dir)
    ):
        raise TaskNotFound(f"task not found: {task_id}")
    return run_dir


def _read_report(run_dir: Path) -> dict[str, Any]:
    try:
        report = _json_loads((run_dir / "report.json").read_text(encoding="utf-8"))
    except (OSError, UnicodeError, ValueError) as exc:
        raise TaskError(f"could not read report for task {run_dir.name}") from exc
    if not isinstance(report, dict):
        raise TaskError(f"report.json must contain an object for task {run_dir.name}")
    return report


def _positive_int_index(value: Any) -> int | None:
    """Return ``value`` only when it is a strictly positive, non-bool int.

    Transcript call indices and requested call indices share the declared
    1-based ``int`` contract.  Booleans, numeric strings, floats, and values
    ``<= 0`` are rejected rather than coerced.
    """
    if isinstance(value, bool) or not isinstance(value, int):
        return None
    return value if value > 0 else None


def _read_transcript(
    run_dir: Path,
) -> tuple[list[dict[str, Any]] | None, str | None, str | None]:
    """Return ``(calls, source, note)``; ``calls`` is ``None`` when unavailable.

    The transcript is optional.  Missing, unreadable, or structurally invalid
    files must never fail task detail, so this helper reports unavailability
    instead of raising.  Non-object entries and non-positive, non-integer, or
    duplicate own indices make the whole transcript malformed.
    """
    text = _read_optional_text(run_dir, TRANSCRIPT_NAME)
    if text is None:
        return None, None, CALLS_MISSING_NOTE
    try:
        payload = _json_loads(text)
    except ValueError:
        log.warning("failed to parse agent transcript for task %s", run_dir.name)
        return None, TRANSCRIPT_NAME, CALLS_MALFORMED_NOTE
    if not isinstance(payload, dict) or not isinstance(payload.get("calls"), list):
        log.warning("malformed agent transcript for task %s", run_dir.name)
        return None, TRANSCRIPT_NAME, CALLS_MALFORMED_NOTE
    raw_calls = payload["calls"]
    seen_indices: set[int] = set()
    for call in raw_calls:
        index = (
            _positive_int_index(call.get("index")) if isinstance(call, dict) else None
        )
        if index is None or index in seen_indices:
            log.warning(
                "malformed calls in agent transcript for task %s", run_dir.name
            )
            return None, TRANSCRIPT_NAME, CALLS_MALFORMED_NOTE
        seen_indices.add(index)
    return list(raw_calls), TRANSCRIPT_NAME, None


def _calls_state(
    run_dir: Path, report: dict[str, Any]
) -> tuple[dict[str, Any], list[dict[str, Any]] | None]:
    """Build the compact calls block shared by list and detail read models."""
    calls, source, note = _read_transcript(run_dir)
    if calls is None:
        return (
            {"available": False, "count": 0, "source": source, "note": note},
            None,
        )
    if report.get("review_method") == "video_path":
        note = CALLS_REVIEW_NOTE
    return (
        {"available": True, "count": len(calls), "source": source, "note": note},
        calls,
    )


def _call_summary(call: dict[str, Any]) -> dict[str, Any]:
    """Serialize one transcript call without its full message bodies."""
    raw_tool_calls = call.get("tool_calls")
    tool_calls = raw_tool_calls if isinstance(raw_tool_calls, list) else []
    user_text = call.get("user_text")
    final_text = call.get("final_text")
    return {
        "index": _positive_int_index(call.get("index")),
        "kind": call.get("kind"),
        "shot_id": call.get("shot_id"),
        "title": call.get("title"),
        "agent": call.get("agent"),
        "model": call.get("model"),
        "session_id": call.get("session_id"),
        "time_created": call.get("time_created"),
        "tool_names": [
            item["name"]
            for item in tool_calls
            if isinstance(item, dict) and isinstance(item.get("name"), str)
        ],
        "user_chars": len(user_text) if isinstance(user_text, str) else 0,
        "final_chars": len(final_text) if isinstance(final_text, str) else 0,
    }


def _prompt_translations(run_dir: Path) -> dict[str, str]:
    text = _read_optional_text(run_dir, "video_model_prompts.json")
    if text is None:
        return {}
    try:
        payload = _json_loads(text)
    except ValueError:
        log.warning("failed to parse video model prompts for task %s", run_dir.name)
        return {}
    if not isinstance(payload, dict) or not isinstance(payload.get("shots"), list):
        return {}
    translations: dict[str, str] = {}
    for shot in payload["shots"]:
        if not isinstance(shot, dict):
            continue
        shot_id = shot.get("shot_id")
        prompt = shot.get("h3_prompt_zh")
        if isinstance(shot_id, str) and isinstance(prompt, str) and prompt:
            translations[shot_id] = prompt
    return translations


def _matching_selected_attempt(shot: dict[str, Any]) -> dict[str, Any] | None:
    attempts = _attempts(shot)
    selected = shot.get("selected")
    selected_number = shot.get("selected_attempt")
    if selected_number is None and isinstance(selected, dict):
        selected_number = selected.get("attempt")
    if selected_number is not None:
        for attempt in attempts:
            if attempt.get("attempt") == selected_number:
                return attempt
        return None
    for attempt in attempts:
        if attempt.get("accepted"):
            return attempt
    return None


def _shot_review_6frame(shot: dict[str, Any]) -> dict[str, Any] | None:
    review = shot.get("review_6frame")
    if isinstance(review, dict):
        return review
    selected = shot.get("selected")
    if isinstance(selected, dict) and isinstance(selected.get("review_6frame"), dict):
        return selected["review_6frame"]
    attempt = _matching_selected_attempt(shot)
    if attempt is not None and isinstance(attempt.get("review_6frame"), dict):
        return attempt["review_6frame"]
    return None


def _attempt_detail(
    run_dir: Path,
    task_id: str,
    attempt: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any]:
    technical = attempt.get("technical")
    technical = technical if isinstance(technical, dict) else None
    review = attempt.get("review")
    old_review = attempt.get("review_6frame")
    technical_pass = attempt.get("technical_pass")
    if technical_pass is None and technical is not None:
        technical_pass = technical.get("passed")
    return {
        "attempt": attempt.get("attempt"),
        "seed": attempt.get("seed"),
        "task": attempt.get("task"),
        "clip_url": _asset_url(run_dir, task_id, attempt.get("clip"), repo_root),
        "contact_sheet_url": _asset_url(
            run_dir, task_id, attempt.get("contact_sheet"), repo_root
        ),
        "last_frame_url": _asset_url(
            run_dir, task_id, attempt.get("last_frame"), repo_root
        ),
        "sources": _sources(run_dir, task_id, attempt.get("clip"), repo_root),
        "technical": technical,
        "technical_pass": technical_pass,
        "review": review if isinstance(review, dict) else None,
        "review_6frame": old_review if isinstance(old_review, dict) else None,
        "accepted": attempt.get("accepted"),
        "error": attempt.get("error"),
    }


def _selected_detail(
    run_dir: Path,
    task_id: str,
    shot: dict[str, Any],
    repo_root: Path,
) -> dict[str, Any] | None:
    selected = shot.get("selected")
    selected = selected if isinstance(selected, dict) else {}
    attempt = _matching_selected_attempt(shot)
    if not selected and attempt is None:
        return None
    merged = dict(attempt or {})
    merged.update(selected)
    if not merged.get("last_frame"):
        merged["last_frame"] = shot.get("last_frame")
    detail = _attempt_detail(run_dir, task_id, merged, repo_root)
    detail["review"] = _shot_review(shot)
    detail["review_6frame"] = _shot_review_6frame(shot)
    return detail


def _master_detail(
    run_dir: Path, task_id: str, master: Any, repo_root: Path
) -> dict[str, Any] | None:
    if not isinstance(master, dict) or not master:
        return None
    sources = _sources(run_dir, task_id, master.get("clip_path"), repo_root)
    duration = master.get("video_duration_s")
    if duration is None:
        duration = master.get("duration_s")
    return {
        "url": sources[0]["url"] if sources else None,
        "poster_url": _asset_url(
            run_dir, task_id, master.get("contact_sheet_path"), repo_root
        ),
        "duration_s": duration,
        "passed": master.get("passed"),
        "status_note": master.get("status_note") or master.get("review_note"),
        "sources": sources,
    }


def _plan_detail(
    run_dir: Path, task_id: str, plan: Any, repo_root: Path
) -> dict[str, Any]:
    plan = plan if isinstance(plan, dict) else {}
    detail = {
        key: plan[key]
        for key in (
            "prompt",
            "mode",
            "duration",
            "rationale",
            "resolution",
            "ratio",
            "hard_cut",
            "seed",
        )
        if key in plan
    }
    detail["first_frame"] = _asset_url(
        run_dir, task_id, plan.get("first_frame"), repo_root
    )
    detail["last_frame"] = _asset_url(
        run_dir, task_id, plan.get("last_frame"), repo_root
    )
    return detail


def _shot_detail(
    run_dir: Path,
    task_id: str,
    shot: dict[str, Any],
    index: int,
    repo_root: Path,
    translations: dict[str, str],
) -> dict[str, Any]:
    plan = shot.get("plan")
    plan = plan if isinstance(plan, dict) else {}
    selected_raw = shot.get("selected")
    selected_raw = selected_raw if isinstance(selected_raw, dict) else {}
    selected_attempt = _matching_selected_attempt(shot)
    first_frame = shot.get("first_frame") or plan.get("first_frame")
    last_frame = (
        shot.get("last_frame")
        or selected_raw.get("last_frame")
        or (selected_attempt or {}).get("last_frame")
    )
    duration = shot.get("duration")
    if duration is None:
        duration = plan.get("duration")
    accepted = shot.get("accepted")
    if not isinstance(accepted, bool):
        if shot.get("status") == "accepted":
            accepted = True
        elif shot.get("status") == "rejected":
            accepted = False
        else:
            accepted = None
    prompt_zh = translations.get(shot.get("shot_id"))
    return {
        "shot_id": shot.get("shot_id"),
        "index": index,
        "scene_index": shot.get("scene_index"),
        "scene_heading": shot.get("scene_heading"),
        "beat": shot.get("beat"),
        "duration": duration,
        "continuity": shot.get("continuity"),
        "from_shot": shot.get("from_shot"),
        "characters": shot.get("characters") or [],
        "dialogue": shot.get("dialogue") or [],
        "screen_text": shot.get("screen_text") or [],
        "shot_design": shot.get("shot_design"),
        "prompt_brief": shot.get("prompt_brief"),
        "status": shot.get("status"),
        "plan": _plan_detail(run_dir, task_id, plan, repo_root),
        "storyboard_prompt": shot.get("storyboard_prompt"),
        "prompt_zh": prompt_zh,
        "prompt_zh_label": "参考译文（未发送）" if prompt_zh else None,
        "review": _shot_review(shot),
        "review_6frame": _shot_review_6frame(shot),
        "accepted": accepted,
        "selected_attempt": shot.get("selected_attempt"),
        "attempts": [
            _attempt_detail(run_dir, task_id, attempt, repo_root)
            for attempt in _attempts(shot)
        ],
        "first_frame_url": _asset_url(run_dir, task_id, first_frame, repo_root),
        "last_frame_url": _asset_url(run_dir, task_id, last_frame, repo_root),
        "selected": _selected_detail(run_dir, task_id, shot, repo_root),
    }


def load_task(
    data_dir: str | Path, repo_root: Path, task_id: str
) -> dict[str, Any]:
    """Load one task's full read-only detail model from its canonical report."""
    run_dir = _require_run(data_dir, repo_root, task_id)
    report = _read_report(run_dir)
    try:
        script, script_source = _script(run_dir, report)
        translations = _prompt_translations(run_dir)
        shots = [
            _shot_detail(run_dir, task_id, shot, index, Path(repo_root), translations)
            for index, shot in enumerate(_shots(report), start=1)
        ]
        master = _master_detail(
            run_dir, task_id, report.get("master"), Path(repo_root)
        )
        scene_plan = _scene_plan(run_dir, report)
        calls_block, _calls = _calls_state(run_dir, report)
    except (TypeError, ValueError, OverflowError) as exc:
        raise TaskError(f"invalid report for task {task_id}: {exc}") from exc
    return {
        "id": task_id,
        "title": report.get("title") or task_id,
        "status": report.get("status") or "unknown",
        "created_at": _created_at(report),
        "provider": report.get("provider"),
        "review_method": report.get("review_method") or "legacy",
        "script": script,
        "script_source": script_source,
        "scene_plan": scene_plan,
        "master": master,
        "shots": shots,
        "calls": calls_block,
        "prompt_translation_available": any(
            shot["prompt_zh"] is not None for shot in shots
        ),
    }


def list_calls(
    data_dir: str | Path, repo_root: Path, task_id: str
) -> dict[str, Any]:
    """Return call summaries from an optional ``agent_transcript.json``.

    Unavailable transcripts return ``available: false`` with a note instead of
    raising, so a missing or malformed transcript never breaks task detail.
    """
    run_dir = _require_run(data_dir, repo_root, task_id)
    report = _read_report(run_dir)
    block, calls = _calls_state(run_dir, report)
    block["calls"] = [_call_summary(call) for call in calls or []]
    return block


def get_call(
    data_dir: str | Path, repo_root: Path, task_id: str, index: int
) -> dict[str, Any] | None:
    """Return one exact transcript call by its 1-based index, or ``None``.

    ``index`` must be a strictly positive ``int``; booleans, numeric strings,
    floats, zero, and negative values are rejected rather than coerced.
    Lookup uses each transcript call's ``index`` field, not its list position.
    """
    run_dir = _require_run(data_dir, repo_root, task_id)
    calls, _source, _note = _read_transcript(run_dir)
    if calls is None:
        return None
    wanted = _positive_int_index(index)
    if wanted is None:
        return None
    for call in calls:
        if _positive_int_index(call.get("index")) == wanted:
            return call
    return None


def resolve_media(
    data_dir: str | Path, repo_root: Path, task_id: str, relative: str
) -> Path:
    """Resolve one existing media file strictly inside a task's run directory."""
    run_dir = _require_run(data_dir, repo_root, task_id)
    if not isinstance(relative, str) or not relative:
        raise MediaError("invalid media path")
    raw = Path(relative.replace("\\", "/"))
    if raw.is_absolute() or ".." in raw.parts:
        raise MediaError("media path must be relative and cannot traverse")
    if raw.suffix.lower() not in MEDIA_SUFFIXES:
        raise MediaError("media suffix is not allowed")
    try:
        resolved = (run_dir / raw).resolve()
    except (OSError, RuntimeError, ValueError) as exc:
        raise MediaError("invalid media path") from exc
    if not _inside(resolved, run_dir):
        raise MediaError("media path escapes the task run")
    if resolved.suffix.lower() not in MEDIA_SUFFIXES:
        raise MediaError("resolved media suffix is not allowed")
    if not resolved.is_file():
        raise MediaError("media file does not exist")
    return resolved
