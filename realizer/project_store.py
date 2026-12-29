"""File storage for Studio projects and task-center reports.

Projects live in ``<data root>/agent-film/<project_id>/``.  The data root follows
the task-center convention: an absolute configured path is used as-is, while a
relative path is resolved against the repository root.  ``project.json`` is the
editable source of truth and is always rewritten atomically; ``report.json`` and
the master files are derived snapshots written for the read-only task center.

This module deliberately contains no service, job, Agent or route logic.
"""

from __future__ import annotations

import json
import logging
import os
import re
import shutil
import tempfile
import time
from pathlib import Path
from typing import Any
from urllib.parse import quote

from pydantic import ValidationError

from .config import Settings
from .projects import (
    Project,
    ProjectAttempt,
    ProjectError,
    ProjectNotFound,
    ProjectValidationError,
)
from .reference_views import ensure_project_reference_views
from .taskboard import MEDIA_SUFFIXES, data_root

log = logging.getLogger(__name__)

PROJECT_FILE = "project.json"
REPORT_FILE = "report.json"
MASTER_CLIP = "master.mp4"
MASTER_CONTACT_SHEET = "master.jpg"
ARCHIVE_DIR = "archive"
ARCHIVE_METADATA = "archive.json"
PROJECT_ID_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")
IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp", ".gif"}


def _inside(path: Path, root: Path) -> bool:
    return path == root or root in path.parents


def _atomic_write_json(path: Path, payload: Any) -> None:
    """Write JSON through a same-directory temporary file and ``os.replace``."""
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    try:
        text = json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False)
    except (TypeError, ValueError) as exc:
        raise ProjectError(f"could not serialize project data: {exc}") from exc

    fd, temp_name = tempfile.mkstemp(
        prefix=f".{path.name}.", suffix=".tmp", dir=path.parent
    )
    try:
        with os.fdopen(fd, "w", encoding="utf-8") as handle:
            handle.write(text)
            handle.flush()
            os.fsync(handle.fileno())
        os.replace(temp_name, path)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _atomic_copy(source: Path, destination: Path) -> None:
    """Restore one file without exposing partially copied bytes."""
    destination.parent.mkdir(parents=True, exist_ok=True)
    fd, temp_name = tempfile.mkstemp(
        prefix=f".{destination.name}.", suffix=".tmp", dir=destination.parent
    )
    os.close(fd)
    try:
        shutil.copy2(source, temp_name)
        os.replace(temp_name, destination)
    except BaseException:
        try:
            os.unlink(temp_name)
        except OSError:
            pass
        raise


def _slug(title: str) -> str:
    slug = re.sub(r"[^a-z0-9]+", "-", title.lower()).strip("-")
    return (slug[:40].strip("-") or "project")


class ProjectStore:
    """Read and write Studio project directories under the task-center root."""

    def __init__(self, settings: Settings, repo_root: Path | None = None) -> None:
        self.settings = settings
        self.repo_root = (
            Path(repo_root)
            if repo_root is not None
            else Path(__file__).resolve().parent.parent
        )
        self.data_dir = data_root(settings.data_dir, self.repo_root)
        self.root = self.data_dir / "agent-film"

    # ---------------------------------------------------------------- paths

    def project_dir(self, project_id: str) -> Path:
        """Return the confined directory for ``project_id`` after validation."""
        if not isinstance(project_id, str) or not PROJECT_ID_RE.fullmatch(project_id):
            raise ProjectValidationError(f"invalid project id: {project_id!r}")
        try:
            root = self.root.resolve()
            directory = (root / project_id).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ProjectValidationError(f"invalid project id: {project_id!r}") from exc
        if not _inside(directory, root):
            raise ProjectValidationError(
                f"project id escapes the project root: {project_id!r}"
            )
        return directory

    def media_path(self, project_id: str, relative: str) -> Path:
        """Resolve an allowed video/image path confined to the project directory."""
        directory = self.project_dir(project_id)
        if not directory.is_dir():
            raise ProjectNotFound(f"project not found: {project_id}")
        if not isinstance(relative, str) or not relative.strip():
            raise ProjectValidationError("invalid media path")

        raw = Path(relative.replace("\\", "/"))
        if raw.is_absolute() or ".." in raw.parts:
            raise ProjectValidationError(
                "media path must be relative and cannot traverse"
            )
        try:
            resolved = (directory / raw).resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ProjectValidationError("invalid media path") from exc
        if not _inside(resolved, directory):
            raise ProjectValidationError("media path escapes the project directory")
        if (
            raw.suffix.lower() not in MEDIA_SUFFIXES
            or resolved.suffix.lower() not in MEDIA_SUFFIXES
        ):
            raise ProjectValidationError("media suffix is not allowed")
        return resolved

    # ------------------------------------------------------------ lifecycle

    def create_project(self, title: str, script: str) -> Project:
        """Create and persist a new draft project with a safe unique id."""
        if not isinstance(title, str) or not isinstance(script, str):
            raise ProjectValidationError("title and script must be strings")

        self.root.mkdir(parents=True, exist_ok=True)
        now = time.time()
        sequence = 1
        while True:
            stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
            base = f"{_slug(title or 'project')}-{stamp}"
            project_id = base if sequence == 1 else f"{base}-{sequence}"
            directory = self.project_dir(project_id)
            try:
                # Reserve the directory atomically: concurrent creators cannot
                # both pass an existence check and then write the same project.
                directory.mkdir(parents=False, exist_ok=False)
                break
            except FileExistsError:
                sequence += 1

        project = Project(
            id=project_id,
            title=title.strip() or "Untitled",
            script=script,
            created_at=now,
            updated_at=now,
        )
        try:
            self.save(project)
        except BaseException:
            try:
                directory.rmdir()
            except OSError:
                pass
            raise
        return project

    def delete_project(self, project_id: str) -> None:
        """Delete a Studio project directory, never an original task directory."""
        directory = self.project_dir(project_id)
        if not (directory / PROJECT_FILE).is_file():
            raise ProjectNotFound(f"project not found: {project_id}")
        try:
            shutil.rmtree(directory)
        except OSError as exc:
            raise ProjectError(f"could not delete project {project_id}: {exc}") from exc

    def load(self, project_id: str) -> Project:
        """Read and validate one project document."""
        path = self.project_dir(project_id) / PROJECT_FILE
        if not path.is_file():
            raise ProjectNotFound(f"project not found: {project_id}")

        try:
            text = path.read_text(encoding="utf-8")
        except (OSError, UnicodeError) as exc:
            raise ProjectError(f"could not read project {project_id}: {exc}") from exc
        try:
            payload = json.loads(text)
        except ValueError as exc:
            raise ProjectError(f"invalid project.json for {project_id}: {exc}") from exc
        try:
            project = Project.model_validate(payload)
        except ValidationError as exc:
            raise ProjectError(f"invalid project.json for {project_id}: {exc}") from exc
        if project.id != project_id:
            raise ProjectError(
                f"project.json id {project.id!r} does not match directory "
                f"{project_id!r}"
            )
        ensure_project_reference_views(project)
        return project

    def save(self, project: Project) -> None:
        """Atomically persist ``project`` as ``project.json``."""
        if not isinstance(project, Project):
            raise ProjectValidationError("save expects a Project")
        directory = self.project_dir(project.id)
        directory.mkdir(parents=True, exist_ok=True)
        _atomic_write_json(directory / PROJECT_FILE, project.model_dump(mode="json"))

    def list_projects(self) -> list[dict[str, Any]]:
        """Return newest-updated summaries, skipping missing/corrupt projects."""
        try:
            root = self.root.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ProjectError("could not resolve project root") from exc
        if not root.is_dir():
            return []

        summaries: list[dict[str, Any]] = []
        for candidate in sorted(root.iterdir(), key=lambda item: item.name):
            if not candidate.is_dir():
                continue
            try:
                project = self.load(candidate.name)
            except (ProjectError, OSError, ValueError) as exc:
                log.warning(
                    "skipping project %s: %s: %s",
                    candidate.name,
                    type(exc).__name__,
                    exc,
                )
                continue
            summaries.append(self._summary(project))

        summaries.sort(
            key=lambda summary: (summary["updated_at"], summary["id"]), reverse=True
        )
        return summaries

    def archive(
        self, project_id: str, reason: str, *, withdraw: bool = True
    ) -> Path | None:
        """Copy a project snapshot under ``archive/<timestamp>/``.

        A completed project's active ``report.json`` and master files are removed
        after copying so the task center cannot present a stale completion.  An
        empty or unknown project returns ``None``.
        """
        directory = self.project_dir(project_id)
        if not directory.is_dir():
            return None

        entries = [
            name
            for name in (PROJECT_FILE, MASTER_CLIP, MASTER_CONTACT_SHEET, REPORT_FILE)
            if (directory / name).is_file()
        ]
        shots_dir = directory / "shots"
        has_shots = shots_dir.is_dir() and any(shots_dir.iterdir())
        if not entries and not has_shots:
            return None

        # Validate every archived source before creating the destination so an
        # escaping symlink cannot copy outside content or leave a partial archive.
        for name in entries:
            self._assert_archive_source(directory, directory / name)
        if has_shots:
            self._assert_archive_source(directory, shots_dir)
            for root, dirnames, filenames in os.walk(shots_dir, followlinks=False):
                for child in (*dirnames, *filenames):
                    self._assert_archive_source(directory, Path(root) / child)

        report_status = self._report_status(directory)
        try:
            project_status = self.load(project_id).status
        except ProjectError:
            project_status = None
        complete = project_status == "complete" and report_status == "complete"

        archive_root = directory / ARCHIVE_DIR
        try:
            resolved_archive_root = archive_root.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ProjectValidationError("invalid archive destination") from exc
        if not _inside(resolved_archive_root, directory) or resolved_archive_root == directory:
            raise ProjectValidationError("archive destination escapes the project directory")
        archive_root.mkdir(parents=True, exist_ok=True)
        resolved_archive_root = archive_root.resolve()
        if not _inside(resolved_archive_root, directory) or resolved_archive_root == directory:
            raise ProjectValidationError("archive destination escapes the project directory")
        now = time.time()
        stamp = time.strftime("%Y%m%d-%H%M%S", time.gmtime(now))
        destination = archive_root / stamp
        sequence = 2
        while destination.exists():
            destination = archive_root / f"{stamp}-{sequence}"
            sequence += 1
        destination.mkdir(parents=True)

        for name in entries:
            shutil.copy2(directory / name, destination / name)
        if has_shots:
            shutil.copytree(shots_dir, destination / "shots", symlinks=True)

        _atomic_write_json(
            destination / ARCHIVE_METADATA,
            {
                "project_id": project_id,
                "reason": reason,
                "created_at": now,
                "complete": complete,
            },
        )

        if complete and withdraw:
            self.withdraw_completed(project_id)

        return destination

    def withdraw_completed(self, project_id: str) -> None:
        """Remove the active task-center snapshot after a durable state change."""
        directory = self.project_dir(project_id)
        for name in (REPORT_FILE, MASTER_CLIP, MASTER_CONTACT_SHEET):
            try:
                (directory / name).unlink()
            except FileNotFoundError:
                continue

    def restore_archive_media(self, archive: Path) -> None:
        """Restore a withdrawn or replaced completed master/report atomically."""
        archive = Path(archive)
        directory = archive.parent.parent
        root = self.project_dir(directory.name)
        resolved_archive = archive.resolve()
        archive_root = (root / ARCHIVE_DIR).resolve()
        if archive.parent.name != ARCHIVE_DIR or not _inside(resolved_archive, archive_root):
            raise ProjectValidationError("invalid archive restoration path")
        for name in (MASTER_CLIP, MASTER_CONTACT_SHEET, REPORT_FILE):
            source = archive / name
            if source.is_file():
                self._assert_archive_source(root, source)
                _atomic_copy(source, root / name)
            else:
                (root / name).unlink(missing_ok=True)

    # --------------------------------------------------------------- report

    def write_report(self, project: Project) -> Path:
        """Write a task-center-compatible ``report.json`` for a finished project."""
        if not isinstance(project, Project):
            raise ProjectValidationError("write_report expects a Project")
        if project.master is None:
            raise ProjectValidationError(
                "cannot write a report before a master has been mixed"
            )

        directory = self.project_dir(project.id)
        if self._resolve_asset(directory, project.master.clip) is None:
            raise ProjectValidationError(
                "cannot write a report when the master clip is missing or "
                "outside the project directory"
            )

        path = directory / REPORT_FILE
        _atomic_write_json(path, self._report_payload(project))
        return path

    def report_matches(self, project: Project) -> bool:
        """Return whether the durable report exactly matches this terminal state."""
        path = self.project_dir(project.id) / REPORT_FILE
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            return False
        return payload == self._report_payload(project)

    # ------------------------------------------------------------- internals

    @staticmethod
    def _report_status(directory: Path) -> str | None:
        """Return a persisted report status only when it is a usable string."""
        path = directory / REPORT_FILE
        if not path.is_file():
            return None
        try:
            payload = json.loads(path.read_text(encoding="utf-8"))
        except (OSError, UnicodeError, ValueError):
            return None
        if not isinstance(payload, dict):
            return None
        status = payload.get("status")
        return status if isinstance(status, str) else None

    @staticmethod
    def _assert_archive_source(directory: Path, source: Path) -> None:
        """Refuse an archive source that resolves outside the project."""
        try:
            resolved = source.resolve()
        except (OSError, RuntimeError, ValueError) as exc:
            raise ProjectValidationError(f"invalid archive source: {source}") from exc
        if not _inside(resolved, directory):
            raise ProjectValidationError(
                f"archive source escapes the project directory: {source}"
            )

    @staticmethod
    def _has_current_acceptance(shot) -> bool:
        if (
            shot.selected_attempt is None
            or shot.status != "accepted"
            or shot.stale
        ):
            return False
        return any(
            attempt.attempt == shot.selected_attempt
            and attempt.accepted
            and attempt.state_revision == shot.state_revision
            for attempt in shot.attempts
        )

    def _summary(self, project: Project) -> dict[str, Any]:
        accepted = sum(
            1 for shot in project.shots if self._has_current_acceptance(shot)
        )
        return {
            "id": project.id,
            "title": project.title,
            "status": project.status,
            "updated_at": project.updated_at,
            "shot_count": len(project.shots),
            "accepted_count": accepted,
            "cover_url": self._cover_url(project),
        }

    def _cover_url(self, project: Project) -> str | None:
        directory = self.project_dir(project.id)
        candidates: list[str] = []
        if project.master is not None:
            if project.master.contact_sheet:
                candidates.append(project.master.contact_sheet)
            elif project.master.clip:
                candidates.append(str(Path(project.master.clip).with_suffix(".jpg")))
        for shot in project.shots:
            if shot.selected_attempt is None:
                continue
            for attempt in shot.attempts:
                if (
                    attempt.attempt == shot.selected_attempt
                    and attempt.contact_sheet
                ):
                    candidates.append(attempt.contact_sheet)

        for recorded in candidates:
            resolved = self._resolve_asset(directory, recorded)
            if resolved is None or resolved.suffix.lower() not in IMAGE_SUFFIXES:
                continue
            try:
                relative = resolved.relative_to(directory)
            except ValueError:
                continue
            return self._media_url(project.id, relative.as_posix())
        return None

    def _resolve_asset(self, directory: Path, recorded: str | Path | None) -> Path | None:
        """Resolve a recorded media path that must stay inside the project."""
        if recorded is None or not str(recorded).strip():
            return None
        raw = Path(str(recorded))
        if raw.is_absolute():
            candidates = [raw]
        else:
            candidates = [
                directory / raw,
                self.data_dir / raw,
                self.repo_root / raw,
            ]
        for candidate in candidates:
            try:
                resolved = candidate.resolve()
            except (OSError, RuntimeError, ValueError):
                continue
            if _inside(resolved, directory) and resolved.is_file():
                return resolved
        return None

    @staticmethod
    def _media_url(project_id: str, relative: str) -> str:
        project = quote(project_id, safe="")
        path = quote(relative.replace("\\", "/"), safe="/")
        return f"/api/projects/{project}/media/{path}"

    @staticmethod
    def _attempt_payload(attempt: ProjectAttempt) -> dict[str, Any]:
        return {
            "attempt": attempt.attempt,
            "seed": attempt.seed,
            "clip": attempt.clip,
            "contact_sheet": attempt.contact_sheet,
            "state_revision": attempt.state_revision,
            "technical": attempt.technical,
            "technical_pass": attempt.technical_pass,
            "review": attempt.review,
            "accepted": attempt.accepted,
            "error": attempt.error,
            "created_at": attempt.created_at,
        }

    def _report_payload(self, project: Project) -> dict[str, Any]:
        scenes = (
            project.scene_plan.scenes if project.scene_plan is not None else []
        )
        shots: list[dict[str, Any]] = []
        for shot in project.shots:
            plan = (
                shot.plan.model_dump(mode="json") if shot.plan is not None else None
            )
            attempts = [self._attempt_payload(item) for item in shot.attempts]
            selected = None
            for attempt, payload in zip(shot.attempts, attempts):
                if attempt.attempt == shot.selected_attempt:
                    selected = payload
                    break
            heading = ""
            if 0 <= shot.scene_index < len(scenes):
                heading = scenes[shot.scene_index].heading
            shots.append(
                {
                    "shot_id": shot.id,
                    "scene_index": shot.scene_index,
                    "scene_heading": heading,
                    "beat": shot.beat,
                    "characters": list(shot.characters),
                    "dialogue": list(shot.dialogue),
                    "screen_text": list(shot.screen_text),
                    "shot_design": shot.shot_design,
                    "prompt_brief": shot.prompt_brief,
                    "planned_continuity": shot.continuity,
                    "continuity": (
                        plan["effective_continuity"]
                        if plan is not None
                        else shot.continuity
                    ),
                    "from_shot": shot.from_shot,
                    "duration": shot.duration,
                    "status": shot.status,
                    "plan": plan,
                    "storyboard_prompt": shot.storyboard_prompt,
                    "continuity_warning": shot.continuity_warning,
                    "attempts": attempts,
                    "selected_attempt": shot.selected_attempt,
                    "selected": selected,
                    "accepted": self._has_current_acceptance(shot),
                }
            )

        master = project.master
        assert master is not None  # checked by write_report
        master_payload: dict[str, Any] = dict(master.technical)
        master_payload.update(
            {
                "clip_path": master.clip,
                "contact_sheet_path": master.contact_sheet,
                "created_at": master.created_at,
            }
        )

        return {
            "title": project.title,
            "project_revision": project.revision,
            "provider": self.settings.h3_provider,
            "script": project.script,
            "status": "complete",
            "created_at": project.created_at,
            "updated_at": project.updated_at,
            "review_method": "video_path",
            "scene_plan": (
                project.scene_plan.model_dump(mode="json")
                if project.scene_plan is not None
                else None
            ),
            "shots": shots,
            "master": master_payload,
        }
