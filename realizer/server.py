"""FastAPI surface: sessions, turns, and clip/frame streaming.

Start it with::

    uvicorn realizer.server:app --reload
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any, Literal
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, ConfigDict, Field

from . import taskboard
from .config import Settings
from .film_edit import Finish as EditFinish
from .pricing import active_model, estimate_session_cost, usd_per_second
from .project_service import ProjectService
from .reference_views import (
    DEFAULT_REFERENCE_VIEWS,
    MAX_REFERENCE_IMAGES,
    reference_image_views,
)
from .projects import (
    Project,
    ProjectConflict,
    ProjectError,
    ProjectNotFound,
    ProjectShot,
    ProjectValidationError,
    redact_absolute_paths,
)
from .session import Engine, EngineError

WEB_DIR = Path(__file__).resolve().parent.parent / "web"

TASK_MEDIA_TYPES = {
    ".mp4": "video/mp4",
    ".webm": "video/webm",
    ".jpg": "image/jpeg",
    ".jpeg": "image/jpeg",
    ".png": "image/png",
    ".webp": "image/webp",
    ".gif": "image/gif",
}


class NewSession(BaseModel):
    location: str
    style: str | None = None
    time_of_day: str | None = None
    weather: str | None = None
    auto_advance: bool = False
    prefetch: bool = False
    max_speculative: int = Field(default=1, ge=0, le=4)
    max_shots: int = Field(default=12, ge=1, le=200)


class Act(BaseModel):
    intent: str = Field(min_length=1, max_length=500)


class AutoToggle(BaseModel):
    enabled: bool


class NewProject(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str = ""
    script: str


class ImportTask(BaseModel):
    model_config = ConfigDict(extra="forbid")

    task_id: str = Field(min_length=1, max_length=200)


class ProjectPatch(BaseModel):
    model_config = ConfigDict(extra="forbid")

    base_revision: int
    changes: dict[str, Any]


class ProjectChat(BaseModel):
    model_config = ConfigDict(extra="forbid")

    message: str = Field(min_length=1)


class PlanSceneRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    replace: bool = False


class GenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    seed: int | None = None


class AcceptRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt: int | None = None
    override_review: bool = False


class KeyframeGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    mode: Literal["first_last", "first_only"]


class ReferenceUpload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str
    target: str
    data_url: str


class ReferencePromptUpdate(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str


class ExtractReferenceFrameRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    attempt: int | None = None
    time: float = 0.0
    asset_id: str | None = None
    prompt: str = ""


class ReferenceViewImport(BaseModel):
    model_config = ConfigDict(extra="forbid")

    data_url: str


class ReferenceGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    views: list[str] | None = None


_TECHNICAL_PATH_KEYS = {"clip_path", "contact_sheet_path"}


def _project_http_error(exc: ProjectError) -> HTTPException:
    if isinstance(exc, ProjectNotFound):
        return HTTPException(status_code=404, detail=str(exc))
    if isinstance(exc, ProjectConflict):
        return HTTPException(status_code=409, detail=str(exc))
    if isinstance(exc, ProjectValidationError):
        return HTTPException(status_code=422, detail=str(exc))
    # Unexpected storage errors must not echo internal paths or raw exception text.
    return HTTPException(status_code=500, detail="project operation failed")


def _media_url(project_id: str, relative: str) -> str:
    project = quote(project_id, safe="")
    path = quote(relative.replace("\\", "/"), safe="/")
    return f"/api/projects/{project}/media/{path}"


def _confined_media_url(
    service: ProjectService, project_id: str, recorded: str | None
) -> str | None:
    """Return an API URL only for a present file confined to the project."""
    if not recorded:
        return None
    try:
        path = service.store.media_path(project_id, str(recorded))
        if not path.is_file():
            return None
        relative = path.relative_to(service.store.project_dir(project_id))
    except (ProjectError, ValueError, OSError):
        return None
    return _media_url(project_id, relative.as_posix())


def _decode_reference_data_url(raw: str) -> bytes:
    """Decode the Studio data-URL reference upload format."""
    import base64

    raw_data = raw.strip()
    if "," in raw_data and raw_data.startswith("data:"):
        raw_data = raw_data.split(",", 1)[1]
    try:
        return base64.b64decode(raw_data, validate=True)
    except Exception as exc:
        raise HTTPException(status_code=422, detail="invalid base64 image") from exc


def _actor_reference_urls(
    service: ProjectService, project: Project, refs: dict[str, Any]
) -> dict[str, str | None]:
    """Project the current front views onto the legacy actor URL map."""
    recorded: dict[str, str] = {}
    for actor, views in (refs.get("actor_views") or {}).items():
        front = next(
            (
                view
                for view in views
                if isinstance(view, dict) and view.get("id") == "front"
            ),
            None,
        )
        if front is not None and front.get("image"):
            recorded[actor] = front["image"]

    canonical: dict[str, str] = {}
    if project.scene_plan is not None:
        for character in project.scene_plan.characters:
            if character.name:
                canonical[character.name] = character.id

    for actor, rel in (refs.get("actors") or {}).items():
        if canonical.get(actor, actor) in recorded:
            continue
        recorded[actor] = rel
    return {
        actor: _confined_media_url(service, project.id, rel)
        for actor, rel in recorded.items()
    }


def _actor_view_urls(
    service: ProjectService, project: Project, refs: dict[str, Any]
) -> dict[str, dict[str, str | None]]:
    """Expose every actor view without leaking project filesystem paths."""
    return {
        actor: {
            view["id"]: _confined_media_url(service, project.id, view.get("image"))
            for view in views
            if isinstance(view, dict) and view.get("id")
        }
        for actor, views in (refs.get("actor_views") or {}).items()
    }


def _front_reference_problem(
    service: ProjectService,
    project: Project,
    actor: str,
    views: Any,
) -> str | None:
    """Mirror the authoritative front-reference gate for the Studio UI."""
    front = next((view for view in views if view.id == "front"), None)
    if front is None or not front.image:
        return "front reference image is missing"
    if front.stale:
        return "front reference image is stale"
    try:
        path = service.store.media_path(project.id, front.image)
    except ProjectError as exc:
        return f"front reference image is unavailable: {exc}"
    if not path.is_file():
        return "front reference image file is missing"
    return None


def _shot_has_first_frame_binding(shot: ProjectShot) -> bool:
    return bool(
        (shot.keyframes is not None and shot.keyframes.first_frame)
        or shot.reference_first_frame
        or (shot.plan is not None and shot.plan.first_frame_source is not None)
    )


def _stale_reference_first_frame_reason(
    project: Project, shot: ProjectShot
) -> str | None:
    recorded = shot.reference_first_frame
    if not recorded:
        return None
    for actor, views in project.references.actor_views.items():
        for view in views:
            if view.image == recorded and view.stale:
                return (
                    f"shot {shot.id}'s reference first frame is stale: "
                    f"{actor} ({view.id}); regenerate or import this view, "
                    "or clear the binding"
                )
    return None




def _scene_reference_frames(
    service: ProjectService, project: Project, shot: ProjectShot
) -> list[dict[str, Any]]:
    """Expose the resolved earlier-shot frames used for ref2va, if available."""
    frames: list[dict[str, Any]] = []
    for reference_id in shot.scene_reference_shots:
        source = next((item for item in project.shots if item.id == reference_id), None)
        available = False
        url = None
        reason = None
        if source is None:
            reason = "reference shot not found"
        elif service._accepted_attempt(source) is None:
            reason = "reference shot has no accepted attempt"
        else:
            path = service._selected_frame_path(project.id, source)
            if path is not None and path.is_file():
                try:
                    relative = path.relative_to(service.store.project_dir(project.id))
                except ValueError:
                    reason = "reference frame is outside the project"
                else:
                    url = _confined_media_url(
                        service, project.id, relative.as_posix()
                    )
                    available = url is not None
                    if not available:
                        reason = "reference frame is not available"
            else:
                reason = "reference frame is missing"
        frames.append(
            {
                "shot_id": reference_id,
                "url": url,
                "available": available,
                "reason": reason,
            }
        )
    return frames


def _shot_reference_status(
    service: ProjectService, project: Project, shot: ProjectShot
) -> tuple[list[dict[str, Any]], str | None, str | None]:
    """Return per-actor view state, an effective video mode label, and a UI gate reason."""
    statuses: list[dict[str, Any]] = []
    missing_fronts: list[str] = []
    for actor in dict.fromkeys(shot.characters):
        views = project.references.actor_views.get(actor, ())
        front_problem = _front_reference_problem(service, project, actor, views)
        if front_problem is not None:
            missing_fronts.append(f"{actor} ({front_problem})")
        by_id = {view.id: view for view in views}
        view_count = sum(
            1
            for view_id in DEFAULT_REFERENCE_VIEWS
            if (view := by_id.get(view_id)) is not None
            and view.image
            and not view.stale
            and _confined_media_url(service, project.id, view.image) is not None
        )
        statuses.append(
            {
                "actor": actor,
                "view_count": view_count,
                "missing_views": [
                    view_id
                    for view_id in DEFAULT_REFERENCE_VIEWS
                    if by_id.get(view_id) is None or not by_id[view_id].image
                ],
                "stale_views": [
                    view_id
                    for view_id in DEFAULT_REFERENCE_VIEWS
                    if by_id.get(view_id) is not None and by_id[view_id].stale
                ],
                "front_ready": front_problem is None,
            }
        )

    effective_mode = None
    if shot.plan is not None:
        if _shot_has_first_frame_binding(shot):
            effective_mode = "fl2va"
        elif shot.characters or shot.scene_reference_shots:
            # Missing fronts still disable generation; they never mean a t2va fallback.
            effective_mode = "ref2va"
        else:
            effective_mode = "t2va"

    stale_first_frame_reason = (
        None
        if shot.keyframes is not None
        else _stale_reference_first_frame_reason(project, shot)
    )
    source_less_replan_reason = (
        None
        if shot.keyframes is not None
        else ProjectService._source_less_continuity_error(shot)
    )
    disabled_reason = None
    if shot.plan is None or shot.plan_stale:
        disabled_reason = (
            f"shot {shot.id} needs a current plan; re-plan this shot before generating"
        )
    elif source_less_replan_reason is not None:
        disabled_reason = source_less_replan_reason
    elif effective_mode == "ref2va" and missing_fronts:
        disabled_reason = (
            f"shot {shot.id} requires a current front reference image for: "
            + "; ".join(missing_fronts)
        )
    elif stale_first_frame_reason is not None:
        disabled_reason = stale_first_frame_reason
    elif (shot.characters or shot.scene_reference_shots) and not _shot_has_first_frame_binding(shot):
        reference_count = len(
            reference_image_views(shot, project.references.actor_views)
        ) + len(shot.scene_reference_shots)
        limit = 10 if service.settings.h3_provider == "seedance" else MAX_REFERENCE_IMAGES
        if reference_count > limit:
            disabled_reason = (
                f"shot {shot.id} requires {reference_count} reference images; "
                f"at most {limit} are allowed"
            )
    return statuses, effective_mode, disabled_reason


_WORKFLOW_MEDIA_URL_FIELDS = {
    "path": "url",
    "image_path": "image_url",
    "accepted_path": "accepted_url",
    "first_frame": "first_frame_url",
    "last_frame": "last_frame_url",
    "reference_images": "reference_image_urls",
    "reference_videos": "reference_video_urls",
    "reference_audios": "reference_audio_urls",
    "clip": "clip_url",
    "contact_sheet": "contact_sheet_url",
    "clip_path": "clip_url",
    "contact_sheet_path": "contact_sheet_url",
    "selected_frame": "selected_frame_url",
    "selected_last_frame": "selected_last_frame_url",
}


def _workflow_media_url(
    service: ProjectService, project_id: str, recorded: Any
) -> str | None:
    if not isinstance(recorded, str) or not recorded:
        return None
    relative = recorded
    path = Path(recorded)
    if path.is_absolute():
        try:
            relative = path.resolve().relative_to(
                service.store.project_dir(project_id).resolve()
            ).as_posix()
        except (OSError, RuntimeError, ValueError):
            return None
    return _confined_media_url(service, project_id, relative)


def _workflow_media_payload(
    service: ProjectService, project_id: str, value: Any
) -> Any:
    """Recursively replace additive workflow media paths with confined URLs."""
    if isinstance(value, list):
        return [_workflow_media_payload(service, project_id, item) for item in value]
    if not isinstance(value, dict):
        return value
    result: dict[str, Any] = {}
    for key, item in value.items():
        url_key = _WORKFLOW_MEDIA_URL_FIELDS.get(key)
        if url_key is not None:
            if isinstance(item, list):
                result[url_key] = [
                    _workflow_media_url(service, project_id, recorded)
                    for recorded in item
                ]
            else:
                result[url_key] = _workflow_media_url(service, project_id, item)
            continue
        result[key] = _workflow_media_payload(service, project_id, item)
    return result


def _clean_technical(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    return {key: item for key, item in value.items() if key not in _TECHNICAL_PATH_KEYS}


def _clean_error(value: Any) -> Any:
    """Keep failure messages useful without echoing absolute server paths."""
    if not isinstance(value, str) or not value:
        return value
    return redact_absolute_paths(value)


def _shot_reference_urls(service: ProjectService, project: Project) -> dict[str, str]:
    """Expose resolved earlier-shot first/last frames for keyframe references."""
    urls: dict[str, str] = {}
    root = service.store.project_dir(project.id)
    try:
        assets = service._workflow._shot_reference_assets(project)
    except Exception:
        return urls
    for asset in assets:
        try:
            relative = Path(asset.path).resolve().relative_to(root.resolve())
        except ValueError:
            continue
        url = _confined_media_url(service, project.id, relative.as_posix())
        if url is not None:
            urls[asset.id] = url
    return urls


def _project_detail(service: ProjectService, project: Project) -> dict[str, Any]:
    """Serialize a project with media URLs and no filesystem paths."""
    payload = project.model_dump(mode="json")
    cover_url: str | None = None

    for job_key in ("active_job", "last_job"):
        job = payload.get(job_key)
        if isinstance(job, dict):
            job["error"] = _clean_error(job.get("error"))

    payload["reference_assets"] = [
        _workflow_media_payload(service, project.id, asset)
        for asset in payload.get("reference_assets") or []
    ]
    payload["shot_reference_frames"] = _shot_reference_urls(service, project)
    if payload.get("workflow_pause") is not None:
        payload["workflow_pause"] = _workflow_media_payload(
            service, project.id, payload["workflow_pause"]
        )

    for project_shot, shot in zip(project.shots, payload["shots"], strict=True):
        reference_status, effective_mode, disabled_reason = _shot_reference_status(
            service, project, project_shot
        )
        shot["reference_status"] = reference_status
        shot["effective_mode"] = effective_mode
        shot["generate_disabled_reason"] = disabled_reason
        keyframes = shot.get("keyframes")
        if keyframes is not None:
            shot["keyframes"] = _workflow_media_payload(
                service, project.id, keyframes
            )
        selected = shot.get("selected_attempt")
        selected_frame = shot.pop("selected_frame", None)
        for attempt in shot["attempts"]:
            recorded_clip = attempt.pop("clip", None)
            recorded_sheet = attempt.pop("contact_sheet", None)
            attempt["clip_url"] = _confined_media_url(
                service, project.id, recorded_clip
            )
            attempt["contact_sheet_url"] = _confined_media_url(
                service, project.id, recorded_sheet
            )
            if attempt.get("plan") is not None:
                attempt["plan"] = _workflow_media_payload(
                    service, project.id, attempt["plan"]
                )
            attempt["technical"] = _clean_technical(attempt.get("technical"))
            attempt["error"] = _clean_error(attempt.get("error"))
            if (
                cover_url is None
                and selected is not None
                and attempt.get("attempt") == selected
                and attempt["contact_sheet_url"] is not None
            ):
                cover_url = attempt["contact_sheet_url"]
        shot["selected_last_frame_url"] = (
            _confined_media_url(
                service,
                project.id,
                selected_frame or f"shots/{shot['id']}/selected-last.jpg",
            )
            if selected is not None
            else None
        )
        ref_first = shot.get("reference_first_frame")
        shot["reference_first_frame_url"] = (
            _confined_media_url(service, project.id, ref_first)
            if ref_first
            else None
        )
        shot["scene_reference_frames"] = _scene_reference_frames(
            service, project, project_shot
        )

    refs = payload.get("references") or {}
    payload["references_urls"] = {
        "actors": _actor_reference_urls(service, project, refs),
        "actor_views": _actor_view_urls(service, project, refs),
        "costumes": {
            k: _confined_media_url(service, project.id, rel)
            for k, rel in (refs.get("costumes") or {}).items()
        },
        "scenes": {
            k: _confined_media_url(service, project.id, rel)
            for k, rel in (refs.get("scenes") or {}).items()
        },
    }

    for edit in payload.get("edits") or []:
        recorded_edit = edit.pop("clip", None)
        edit["url"] = _confined_media_url(service, project.id, recorded_edit)

    master = payload.get("master")
    if master is not None:
        recorded_clip = master.pop("clip", None)
        recorded_sheet = master.pop("contact_sheet", None)
        master["url"] = _confined_media_url(service, project.id, recorded_clip)
        master["poster_url"] = _confined_media_url(service, project.id, recorded_sheet)
        master["technical"] = _clean_technical(master.get("technical"))
        if master["poster_url"] is not None:
            cover_url = master["poster_url"]

    payload["cover_url"] = cover_url
    return payload


def create_app(
    settings: Settings | None = None, *, project_service: ProjectService | None = None
) -> FastAPI:
    settings = settings or Settings.from_env()
    engine = Engine(settings)
    service = (
        project_service
        if project_service is not None
        else ProjectService(settings, performance=True)
    )

    @asynccontextmanager
    async def lifespan(app: FastAPI):
        app.state.engine = engine
        # Pick up anything a previous process left in flight before accepting
        # new turns, otherwise a stale shot keeps the session locked.
        await engine.resume_pending()
        loop = engine.spawn(engine.auto_advance_loop())
        try:
            yield
        finally:
            loop.cancel()
            await engine.aclose()

    app = FastAPI(title="Realizer", version="0.1.0", lifespan=lifespan)
    app.state.engine = engine
    app.state.project_service = service

    def _engine() -> Engine:
        return app.state.engine

    def _projects() -> ProjectService:
        return app.state.project_service

    if (WEB_DIR / "studio.html").exists():
        from .film_web import studio_router

        app.include_router(studio_router(settings, engine, WEB_DIR, include_page=False))

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

    @app.get("/studio")
    async def studio() -> FileResponse:
        return FileResponse(WEB_DIR / "studio.html")

    @app.get("/studio.css")
    async def studio_css() -> FileResponse:
        return FileResponse(WEB_DIR / "studio.css", media_type="text/css")

    @app.get("/studio.js")
    async def studio_js() -> FileResponse:
        return FileResponse(WEB_DIR / "studio.js", media_type="text/javascript")

    @app.get("/image-lightbox.js")
    async def image_lightbox_js() -> FileResponse:
        return FileResponse(WEB_DIR / "image-lightbox.js", media_type="text/javascript")

    @app.get("/image-lightbox.css")
    async def image_lightbox_css() -> FileResponse:
        return FileResponse(WEB_DIR / "image-lightbox.css", media_type="text/css")

    @app.get("/studio/{project_id}")
    async def studio_workspace(project_id: str) -> FileResponse:
        return FileResponse(WEB_DIR / "studio.html")

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "h3_provider": settings.h3_provider,
            "h3_model": active_model(settings),
            "h3_resolution": settings.h3_resolution,
            "h3_duration": settings.h3_duration,
            "director": getattr(_engine().director, "name", "unknown"),
            "h3_key_configured": bool(
                settings.sand_api_key
                if settings.h3_provider == "sand"
                else (
                    settings.seedance_api_key or settings.llm_api_key
                    if settings.h3_provider == "seedance"
                    else settings.h3_api_key
                )
            ),
            "llm_key_configured": bool(settings.llm_api_key),
            "budget_usd": settings.budget_usd,
            "usd_per_second": usd_per_second(settings),
        }

    @app.get("/api/projects")
    async def list_projects() -> dict:
        try:
            return {"projects": _projects().list_projects()}
        except ProjectError as exc:
            raise _project_http_error(exc) from exc

    @app.post("/api/projects")
    async def create_project(body: NewProject) -> dict:
        try:
            project = _projects().create_project(body.title, body.script)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.post("/api/projects/import")
    async def import_project(body: ImportTask) -> dict:
        try:
            project = _projects().import_task(body.task_id)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.post("/api/projects/{project_id}/cancel")
    async def cancel_project_job(project_id: str) -> dict:
        try:
            project = await _projects().cancel_job(project_id)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.delete("/api/projects/{project_id}")
    async def delete_project(project_id: str) -> dict:
        try:
            await _projects().delete_project(project_id)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"ok": True}

    @app.get("/api/projects/{project_id}")
    async def get_project(project_id: str) -> dict:
        try:
            project = _projects().get_project(project_id)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.patch("/api/projects/{project_id}")
    async def patch_project(project_id: str, body: ProjectPatch) -> dict:
        try:
            project = _projects().apply_changes(
                project_id, body.changes, body.base_revision
            )
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.post("/api/projects/{project_id}/chat")
    async def chat_project(project_id: str, body: ProjectChat) -> dict:
        try:
            result = await _projects().chat(project_id, body.message)
            result["project"] = _project_detail(
                _projects(), _projects().get_project(project_id)
            )
            return result
        except ProjectError as exc:
            raise _project_http_error(exc) from exc

    @app.post("/api/projects/{project_id}/plan-scene")
    async def plan_scene(project_id: str, body: PlanSceneRequest | None = None) -> dict:
        replace = body.replace if body is not None else False
        try:
            job = _projects().start_plan_scene(project_id, replace=replace)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"job": job.model_dump(mode="json")}

    @app.post("/api/projects/{project_id}/workflow/references")
    async def prepare_project_references(project_id: str) -> dict:
        try:
            job = _projects().start_references(project_id)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"job": job.model_dump(mode="json")}

    @app.patch("/api/projects/{project_id}/workflow/references/{asset_id}")
    async def edit_workflow_reference(
        project_id: str, asset_id: str, body: ReferencePromptUpdate
    ) -> dict:
        try:
            project = _projects().update_workflow_reference_prompt(
                project_id, asset_id, body.prompt
            )
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.delete("/api/projects/{project_id}/workflow/references/{asset_id}")
    async def delete_workflow_reference(project_id: str, asset_id: str) -> dict:
        try:
            project = _projects().delete_workflow_reference(project_id, asset_id)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.post("/api/projects/{project_id}/workflow/references/{asset_id}/retry")
    async def retry_workflow_reference(project_id: str, asset_id: str) -> dict:
        try:
            job = _projects().start_retry_reference(project_id, asset_id)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"job": job.model_dump(mode="json")}

    @app.post("/api/projects/{project_id}/shots/{shot_id}/extract-frame")
    async def extract_reference_frame(
        project_id: str, shot_id: str, body: ExtractReferenceFrameRequest
    ) -> dict:
        try:
            project, asset = _projects().extract_reference_frame(
                project_id,
                shot_id,
                attempt=body.attempt,
                at=body.time,
                asset_id=body.asset_id,
                prompt=body.prompt,
            )
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {
            "project": _project_detail(_projects(), project),
            "asset": asset.model_dump(mode="json"),
        }

    @app.post("/api/projects/{project_id}/shots/{shot_id}/keyframes")
    async def generate_shot_keyframes(
        project_id: str, shot_id: str, body: KeyframeGenerateRequest
    ) -> dict:
        try:
            job = _projects().start_keyframes(project_id, shot_id, body.mode)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"job": job.model_dump(mode="json")}

    @app.patch("/api/projects/{project_id}/shots/{shot_id}/keyframes/{frame}")
    async def edit_shot_keyframe(
        project_id: str,
        shot_id: str,
        frame: Literal["first", "last"],
        body: ReferencePromptUpdate,
    ) -> dict:
        try:
            project = _projects().update_keyframe_prompt(
                project_id, shot_id, frame, body.prompt
            )
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.post("/api/projects/{project_id}/shots/{shot_id}/keyframes/{frame}/retry")
    async def retry_shot_keyframe(
        project_id: str,
        shot_id: str,
        frame: Literal["first", "last"],
    ) -> dict:
        try:
            job = _projects().start_retry_keyframe(project_id, shot_id, frame)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"job": job.model_dump(mode="json")}

    @app.post("/api/projects/{project_id}/shots/{shot_id}/plan")
    async def plan_shot(project_id: str, shot_id: str) -> dict:
        try:
            job = _projects().start_plan_shot(project_id, shot_id)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"job": job.model_dump(mode="json")}

    @app.post("/api/projects/{project_id}/shots/{shot_id}/generate")
    async def generate_shot(
        project_id: str, shot_id: str, body: GenerateRequest | None = None
    ) -> dict:
        seed = body.seed if body is not None else None
        try:
            job = _projects().start_generate(project_id, shot_id, seed=seed)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"job": job.model_dump(mode="json")}

    @app.post("/api/projects/{project_id}/shots/{shot_id}/accept")
    async def accept_shot(
        project_id: str, shot_id: str, body: AcceptRequest | None = None
    ) -> dict:
        attempt = body.attempt if body is not None else None
        override_review = body.override_review if body is not None else False
        try:
            project = await _projects().accept(
                project_id,
                shot_id,
                attempt=attempt,
                override_review=override_review,
            )
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.post("/api/projects/{project_id}/mix")
    async def mix_project(project_id: str) -> dict:
        try:
            job = _projects().start_mix(project_id)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"job": job.model_dump(mode="json")}

    @app.post("/api/projects/{project_id}/references")
    async def upload_project_reference(
        project_id: str, body: ReferenceUpload
    ) -> dict:
        image_bytes = _decode_reference_data_url(body.data_url)
        try:
            project = _projects().save_reference(
                project_id,
                kind=body.kind,
                target=body.target,
                image_bytes=image_bytes,
            )
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.delete("/api/projects/{project_id}/references/{kind}/{target}")
    async def remove_project_reference(
        project_id: str, kind: str, target: str
    ) -> dict:
        try:
            project = _projects().delete_reference(
                project_id, kind=kind, target=target
            )
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.post("/api/projects/{project_id}/references/actors/{actor}/generate")
    async def generate_project_reference_views(
        project_id: str,
        actor: str,
        body: ReferenceGenerateRequest | None = None,
    ) -> dict:
        views = body.views if body is not None else None
        try:
            job = _projects().start_generate_references(project_id, actor, views)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"job": job.model_dump(mode="json")}

    @app.patch(
        "/api/projects/{project_id}/references/actors/{actor}/views/{view}"
    )
    async def update_project_reference_prompt(
        project_id: str,
        actor: str,
        view: str,
        body: ReferencePromptUpdate,
    ) -> dict:
        try:
            project = _projects().update_reference_prompt(
                project_id, actor, view, body.prompt
            )
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.post(
        "/api/projects/{project_id}/references/actors/{actor}/views/{view}/import"
    )
    async def import_project_reference_view(
        project_id: str,
        actor: str,
        view: str,
        body: ReferenceViewImport,
    ) -> dict:
        image_bytes = _decode_reference_data_url(body.data_url)
        try:
            project = _projects().import_reference_view(
                project_id, actor, view, image_bytes
            )
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.delete(
        "/api/projects/{project_id}/references/actors/{actor}/views/{view}"
    )
    async def delete_project_reference_view(
        project_id: str, actor: str, view: str
    ) -> dict:
        try:
            project = _projects().delete_reference_view(project_id, actor, view)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.post("/api/projects/{project_id}/edits")
    async def export_project_edit(project_id: str, body: EditFinish) -> dict:
        try:
            project = await _projects().export_edit(project_id, body)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.get("/api/projects/{project_id}/media/{path:path}")
    async def project_media(project_id: str, path: str) -> FileResponse:
        try:
            media = _projects().store.media_path(project_id, path)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        if not media.is_file():
            raise HTTPException(status_code=404, detail="media not found")
        return FileResponse(
            media,
            media_type=TASK_MEDIA_TYPES.get(
                media.suffix.lower(), "application/octet-stream"
            ),
        )

    @app.post("/api/sessions")
    async def create_session(body: NewSession) -> dict:
        try:
            session = _engine().new_session(
                body.location,
                style=body.style,
                time_of_day=body.time_of_day,
                weather=body.weather,
                auto_advance=body.auto_advance,
                prefetch=body.prefetch,
                max_speculative=body.max_speculative,
                max_shots=body.max_shots,
            )
        except EngineError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"session": session.model_dump(mode="json"), "shots": []}

    @app.get("/api/sessions/{session_id}")
    async def get_session(session_id: str) -> dict:
        try:
            session, shots = _engine().get(session_id)
        except EngineError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {
            "session": session.model_dump(mode="json"),
            "shots": [s.model_dump(mode="json") for s in shots],
            "estimated_cost_usd": estimate_session_cost(shots, settings),
            "budget_usd": settings.budget_usd,
        }

    @app.post("/api/sessions/{session_id}/act")
    async def act(session_id: str, body: Act) -> dict:
        engine = _engine()
        try:
            shot = await engine.act(session_id, body.intent)
        except EngineError as exc:
            status = 404 if "unknown session" in str(exc) else 409
            raise HTTPException(status_code=status, detail=str(exc)) from exc
        if shot.status in {"planned", "submitted", "running"}:
            engine.spawn(engine.run_shot(shot.id), shot.id)
        return {"shot": shot.model_dump(mode="json")}

    @app.post("/api/sessions/{session_id}/auto")
    async def set_auto(session_id: str, body: AutoToggle) -> dict:
        try:
            session = _engine().set_auto_advance(session_id, body.enabled)
        except EngineError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"session": session.model_dump(mode="json")}

    @app.post("/api/sessions/{session_id}/prefetch")
    async def set_prefetch(session_id: str, body: AutoToggle) -> dict:
        try:
            session = _engine().set_prefetch(session_id, body.enabled)
        except EngineError as exc:
            raise HTTPException(status_code=404, detail=str(exc)) from exc
        return {"session": session.model_dump(mode="json")}

    @app.post("/api/shots/{shot_id}/retry")
    async def retry(shot_id: str) -> dict:
        engine = _engine()
        shot = engine.store.get_shot(shot_id)
        if shot is None:
            raise HTTPException(status_code=404, detail="unknown shot")
        if not shot.task_id:
            raise HTTPException(
                status_code=409, detail="this shot was never submitted; send a new intent"
            )
        engine.spawn(engine.retry_shot(shot_id), shot_id)
        return {"ok": True, "shot_id": shot_id}

    @app.get("/api/shots/{shot_id}/clip")
    async def clip(shot_id: str) -> FileResponse:
        shot = _engine().store.get_shot(shot_id)
        if shot is None or not shot.clip_path or not Path(shot.clip_path).exists():
            raise HTTPException(status_code=404, detail="clip not ready")
        return FileResponse(shot.clip_path, media_type="video/mp4")

    @app.get("/api/shots/{shot_id}/frame")
    async def frame(shot_id: str) -> FileResponse:
        shot = _engine().store.get_shot(shot_id)
        if shot is None or not shot.last_frame_path or not Path(shot.last_frame_path).exists():
            raise HTTPException(status_code=404, detail="frame not ready")
        return FileResponse(shot.last_frame_path, media_type="image/jpeg")

    repo_root = WEB_DIR.parent

    def _task_http_error(exc: taskboard.TaskError) -> HTTPException:
        # Task ids, reports, and media path errors are all client-side misses or
        # invalid requests; never echo a resolved filesystem path.
        return HTTPException(status_code=404, detail=str(exc))

    @app.get("/tasks")
    async def task_center() -> FileResponse:
        return FileResponse(WEB_DIR / "tasks.html")

    @app.get("/tasks.css")
    async def task_center_css() -> FileResponse:
        return FileResponse(WEB_DIR / "tasks.css", media_type="text/css")

    @app.get("/tasks.js")
    async def task_center_js() -> FileResponse:
        return FileResponse(WEB_DIR / "tasks.js", media_type="text/javascript")

    @app.get("/tasks/{task_id}")
    async def task_center_detail(task_id: str) -> FileResponse:
        return FileResponse(WEB_DIR / "tasks.html")

    @app.get("/api/film-tasks")
    async def film_tasks() -> dict:
        try:
            return taskboard.list_tasks(settings.data_dir, repo_root)
        except taskboard.TaskError as exc:
            raise _task_http_error(exc) from exc

    @app.get("/api/film-tasks/{task_id}")
    async def film_task(task_id: str) -> dict:
        try:
            return taskboard.load_task(settings.data_dir, repo_root, task_id)
        except taskboard.TaskError as exc:
            raise _task_http_error(exc) from exc

    @app.get("/api/film-tasks/{task_id}/calls")
    async def film_task_calls(task_id: str) -> dict:
        try:
            return taskboard.list_calls(settings.data_dir, repo_root, task_id)
        except taskboard.TaskError as exc:
            raise _task_http_error(exc) from exc

    @app.get("/api/film-tasks/{task_id}/calls/{index}")
    async def film_task_call(task_id: str, index: int) -> dict:
        try:
            call = taskboard.get_call(settings.data_dir, repo_root, task_id, index)
        except taskboard.TaskError as exc:
            raise _task_http_error(exc) from exc
        if call is None:
            raise HTTPException(status_code=404, detail="call not found")
        return call

    @app.get("/api/film-tasks/{task_id}/media/{path:path}")
    async def film_task_media(task_id: str, path: str) -> FileResponse:
        try:
            media = taskboard.resolve_media(
                settings.data_dir, repo_root, task_id, path
            )
        except taskboard.TaskError as exc:
            raise _task_http_error(exc) from exc
        return FileResponse(
            media,
            media_type=TASK_MEDIA_TYPES.get(
                media.suffix.lower(), "application/octet-stream"
            ),
        )

    return app


app = create_app()
