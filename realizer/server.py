"""FastAPI surface: sessions, turns, and clip/frame streaming.

Start it with::

    uvicorn realizer.server:app --reload
"""

from __future__ import annotations

import asyncio
from contextlib import asynccontextmanager
from pathlib import Path

from fastapi import FastAPI, HTTPException
from fastapi.responses import FileResponse
from pydantic import BaseModel, Field

from . import taskboard
from .config import Settings
from .pricing import active_model, estimate_session_cost, usd_per_second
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


def create_app(settings: Settings | None = None) -> FastAPI:
    settings = settings or Settings.from_env()
    engine = Engine(settings)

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

    def _engine() -> Engine:
        return app.state.engine

    @app.get("/")
    async def index() -> FileResponse:
        return FileResponse(WEB_DIR / "index.html")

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
