"""FastAPI surface: sessions, turns, and clip/frame streaming.

Start it with::

    uvicorn realizer.server:app --reload
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path
from typing import Any
from urllib.parse import quote

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse, Response
from pydantic import BaseModel, ConfigDict, Field, ValidationError

from . import taskboard
from .config import Settings
from .context_ir.condition_compiler import compile_shot_control
from .context_ir.shot_control import ShotControlPlan
from .film_edit import Finish as EditFinish
from .h3 import BACKEND_CAPABILITIES
from .nle_export import build_nle_zip
from .pricing import active_model, estimate_session_cost, usd_per_second
from .project_service import ProjectService
from .projects import (
    Project,
    ProjectConflict,
    ProjectError,
    ProjectNotFound,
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


class ReferenceUpload(BaseModel):
    model_config = ConfigDict(extra="forbid")

    kind: str
    target: str
    data_url: str


class PrevisRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    bind_frames: bool = False


class CinemaCompileRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan: dict[str, Any]
    provider: str | None = None


class CinemaGenerateRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    plan: dict[str, Any]
    provider: str | None = None
    session_id: str | None = None


class CinemaLspRepairRequest(BaseModel):
    model_config = ConfigDict(extra="forbid")

    checkpoint_key: str = Field(min_length=1, max_length=64)
    start_frame: int = Field(ge=0)
    stop_frame: int = Field(gt=0)
    box: list[float] | None = None
    box_keyframes: list[dict[str, Any]] | None = None
    protected_boxes: list[list[float]] | None = None
    occluded_boxes: list[list[float]] | None = None
    edit_prompt: str | None = None
    prompt_scale: float = Field(default=1.0, gt=0.0, le=4.0)
    person_guide: dict[str, Any] | None = None
    optimize: dict[str, Any] | None = None
    unlock_audio: bool = False
    audio_window: list[int] | None = None
    include_retake: bool = False


def _resolve_cinema_provider(provider: str | None, settings: Settings) -> str:
    if provider and provider != "auto":
        if provider not in BACKEND_CAPABILITIES:
            raise HTTPException(
                status_code=422,
                detail=f"unknown provider: {provider} (expected one of {sorted(BACKEND_CAPABILITIES)})",
            )
        return provider
    mapping = {
        "minimax": "h3",
        "h3": "h3",
        "sand": "sand",
        "omni": "omni",
        "mock": "mock",
    }
    return mapping.get((settings.h3_provider or "").lower(), "h3")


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


def _clean_technical(value: Any) -> Any:
    if not isinstance(value, dict):
        return value
    return {key: item for key, item in value.items() if key not in _TECHNICAL_PATH_KEYS}


def _clean_error(value: Any) -> Any:
    """Keep failure messages useful without echoing absolute server paths."""
    if not isinstance(value, str) or not value:
        return value
    return redact_absolute_paths(value)


def _project_detail(service: ProjectService, project: Project) -> dict[str, Any]:
    """Serialize a project with media URLs and no filesystem paths."""
    payload = project.model_dump(mode="json")
    cover_url: str | None = None

    for job_key in ("active_job", "last_job"):
        job = payload.get(job_key)
        if isinstance(job, dict):
            job["error"] = _clean_error(job.get("error"))

    for shot in payload["shots"]:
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
        ref_last = shot.get("reference_last_frame")
        shot["reference_last_frame_url"] = (
            _confined_media_url(service, project.id, ref_last)
            if ref_last
            else None
        )
        previs_map = shot.get("previs_frames") or {}
        shot["previs_urls"] = {
            label: _confined_media_url(service, project.id, rel)
            for label, rel in previs_map.items()
            if rel
        }

    refs = payload.get("references") or {}
    payload["references_urls"] = {
        group: {
            k: _confined_media_url(service, project.id, rel)
            for k, rel in (refs.get(group) or {}).items()
        }
        for group in ("actors", "costumes", "scenes")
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
        project_service if project_service is not None else ProjectService(settings)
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

    @app.get("/studio/{project_id}")
    async def studio_workspace(project_id: str) -> FileResponse:
        return FileResponse(WEB_DIR / "studio.html")

    @app.get("/cinema")
    async def cinema_studio() -> FileResponse:
        return FileResponse(WEB_DIR / "cinema.html")

    @app.get("/api/cinema/capabilities")
    async def cinema_capabilities() -> dict:
        active_cap = _resolve_cinema_provider(None, settings)
        return {
            "active_provider": active_cap,
            "h3_provider": settings.h3_provider,
            "h3_model": active_model(settings),
            "h3_resolution": settings.h3_resolution,
            "h3_duration": settings.h3_duration,
            "capabilities": BACKEND_CAPABILITIES,
        }

    @app.post("/api/cinema/compile")
    async def cinema_compile(body: CinemaCompileRequest) -> dict:
        provider = _resolve_cinema_provider(body.provider, settings)
        try:
            ir = ShotControlPlan.from_protocol_dict(body.plan)
            compiled = compile_shot_control(ir, provider=provider)
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc
        return {
            "provider": provider,
            "compiled": compiled.model_dump(mode="json"),
        }

    @app.post("/api/cinema/generate")
    async def cinema_generate(body: CinemaGenerateRequest) -> dict:
        provider = _resolve_cinema_provider(body.provider, settings)
        try:
            ir = ShotControlPlan.from_protocol_dict(body.plan)
            compiled = compile_shot_control(ir, provider=provider)
        except (ValidationError, ValueError) as exc:
            raise HTTPException(status_code=422, detail=str(exc)) from exc

        engine = _engine()
        if body.session_id:
            try:
                session, _ = engine.get(body.session_id)
            except EngineError as exc:
                raise HTTPException(status_code=404, detail=str(exc)) from exc
        else:
            session = engine.new_session(
                location=ir.scene_setting or "Cinema Studio",
                style=", ".join(ir.constraints) if ir.constraints else "cinematic",
            )

        try:
            shot = await engine.submit_plan(
                session.id,
                compiled.plan,
                intent=f"[Cinema:{ir.shot_id}] {ir.camera.lens_mm:g}mm {ir.camera.movement}",
            )
        except EngineError as exc:
            raise HTTPException(status_code=409, detail=str(exc)) from exc

        if shot.status == "submitted":
            engine.spawn(engine.run_shot(shot.id), shot.id)
        return {
            "session_id": session.id,
            "provider": provider,
            "shot": shot.model_dump(mode="json"),
            "compiled": compiled.model_dump(mode="json"),
        }

    def _omni_client():
        from .h3 import OmniClient

        return OmniClient(settings)

    @app.get("/api/cinema/lsp/checkpoints")
    async def cinema_lsp_checkpoints() -> dict:
        from .h3 import H3Error

        client = _omni_client()
        try:
            return await client.list_lsp_checkpoints()
        except H3Error as exc:
            raise HTTPException(status_code=exc.http_status or 502, detail=str(exc)) from exc
        finally:
            await client.aclose()

    @app.delete("/api/cinema/lsp/checkpoints/{key}")
    async def cinema_lsp_delete_checkpoint(key: str) -> dict:
        from .h3 import H3Error

        client = _omni_client()
        try:
            return await client.delete_lsp_checkpoint(key)
        except H3Error as exc:
            raise HTTPException(status_code=exc.http_status or 400, detail=str(exc)) from exc
        finally:
            await client.aclose()

    @app.post("/api/cinema/lsp/repair")
    async def cinema_lsp_repair(body: CinemaLspRepairRequest) -> dict:
        from .h3 import H3Error

        if body.stop_frame <= body.start_frame:
            raise HTTPException(status_code=422, detail="stop_frame must be greater than start_frame")
        client = _omni_client()
        try:
            out_path, audit = await client.lsp_repair(
                checkpoint_key=body.checkpoint_key,
                start_frame=body.start_frame,
                stop_frame=body.stop_frame,
                box=body.box,
                box_keyframes=body.box_keyframes,
                protected_boxes=body.protected_boxes,
                occluded_boxes=body.occluded_boxes,
                edit_prompt=body.edit_prompt,
                prompt_scale=body.prompt_scale,
                person_guide=body.person_guide,
                optimize=body.optimize,
                unlock_audio=body.unlock_audio,
                audio_window=body.audio_window,
                include_retake=body.include_retake,
            )
        except H3Error as exc:
            raise HTTPException(status_code=exc.http_status or 502, detail=str(exc)) from exc
        finally:
            await client.aclose()
        clip_id = out_path.stem
        return {
            "clip_id": clip_id,
            "clip_url": f"/api/cinema/lsp/clips/{clip_id}",
            "audit": audit,
        }

    @app.get("/api/cinema/lsp/clips/{clip_id}")
    async def cinema_lsp_clip(clip_id: str) -> FileResponse:
        if not clip_id.startswith("lsp-") or any(ch not in "abcdefghijklmnopqrstuvwxyz0123456789-" for ch in clip_id):
            raise HTTPException(status_code=400, detail="invalid clip_id")
        clip_path = (settings.clips_dir / f"{clip_id}.mp4").resolve()
        if clip_path.parent != settings.clips_dir.resolve() or not clip_path.is_file():
            raise HTTPException(status_code=404, detail="LSP clip not found")
        return FileResponse(clip_path, media_type="video/mp4")

    @app.get("/api/health")
    async def health() -> dict:
        return {
            "h3_provider": settings.h3_provider,
            "h3_model": active_model(settings),
            "h3_resolution": settings.h3_resolution,
            "h3_duration": settings.h3_duration,
            "director": getattr(_engine().director, "name", "unknown"),
            "h3_key_configured": bool(
                settings.sand_api_key if settings.h3_provider == "sand" else settings.h3_api_key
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
            return await _projects().chat(project_id, body.message)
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
        import base64

        raw_data = body.data_url.strip()
        if "," in raw_data and raw_data.startswith("data:"):
            raw_data = raw_data.split(",", 1)[1]
        try:
            image_bytes = base64.b64decode(raw_data, validate=True)
        except Exception as exc:
            raise HTTPException(status_code=422, detail="invalid base64 image") from exc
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

    @app.post("/api/projects/{project_id}/edits")
    async def export_project_edit(project_id: str, body: EditFinish) -> dict:
        try:
            project = await _projects().export_edit(project_id, body)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        except Exception as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.post("/api/projects/{project_id}/shots/{shot_id}/previs")
    async def render_shot_previs(
        project_id: str, shot_id: str, body: PrevisRequest | None = None
    ) -> dict:
        bind_frames = body.bind_frames if body is not None else False
        try:
            project = await _projects().render_previs(
                project_id, shot_id, bind_frames=bind_frames
            )
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        return {"project": _project_detail(_projects(), project)}

    @app.get("/api/projects/{project_id}/export-nle")
    async def export_project_nle(project_id: str) -> Response:
        try:
            project = _projects().get_project(project_id)
            bundle = await asyncio.to_thread(build_nle_zip, project, _projects().store)
        except ProjectError as exc:
            raise _project_http_error(exc) from exc
        filename = f"{project.id}-nle.zip"
        return Response(
            content=bundle,
            media_type="application/zip",
            headers={"Content-Disposition": f'attachment; filename="{filename}"'},
        )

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
