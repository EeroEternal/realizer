"""Local Film Studio web API. Client drafts contain only screenplay fields."""

from __future__ import annotations

import asyncio
import io
import json
import logging
import secrets
from itertools import pairwise
from pathlib import Path
from typing import Literal
from uuid import UUID, uuid4

import httpx
from fastapi import APIRouter, HTTPException, Request
from fastapi.responses import FileResponse, Response
from pydantic import Field, model_validator

from .config import Settings
from .film_board import compose, draw_board
from .film_edit import Finish
from .film_edit import finish as render_edit
from .film_project import (
    Delivery,
    ProfileId,
    SceneAudio,
    Sound,
    Spec,
    Speech,
    VisualReference,
)
from .film_writer import Beat, Production, Screenplay, write_project


class PreviewVoice(Delivery):
    profile: ProfileId | None = None
    text: str = Field(min_length=1, max_length=120)
    voice: int = Field(ge=0, le=173)


class Idea(Spec):
    idea: str = Field(min_length=1, max_length=4000)
    writer: Literal["cpu", "local"] = "cpu"
    shots: int = Field(default=4, ge=1, le=32)


class WebBeat(Beat):
    acoustics: SceneAudio = Field(default_factory=SceneAudio)
    dialogue: list[Speech] = Field(default_factory=list, max_length=8)
    board: UUID | None = None
    use_board: bool = False


class WebScript(Screenplay):
    shots: list[WebBeat] = Field(min_length=1, max_length=32)


class Options(Spec):
    sound: Sound = Field(default_factory=Sound)
    duration: int = Field(default=5, ge=5, le=14)
    takes: int = Field(default=1, ge=1, le=8)
    retakes: int = Field(default=0, ge=0, le=4)
    provider: Literal["mock", "omni"] = "mock"
    vision: bool = False

    min_identity: float | None = Field(default=None, ge=0, le=100)

    @model_validator(mode="after")
    def check_review(self):
        if self.min_identity is not None and not self.vision:
            raise ValueError("角色一致性检查需要启用本地视觉审片")
        return self


class Automatic(Options, Idea):
    finishing: Finish | None = None
    boards: bool = True
    link_solo: bool = False

    def make_draft(self, script: Screenplay) -> Draft:
        draft = Draft(
            script=script.model_dump(),
            **self.model_dump(include=set(Options.model_fields)),
        )
        if self.link_solo:
            beats = draft.script.shots
            for previous, current in pairwise(beats):
                if (
                    len(previous.cast) == 1
                    and current.cast == previous.cast
                    and current.scene == previous.scene
                    and current.transition == "cut"
                ):
                    current.transition = "continue"
        return draft


class References(Spec):
    portraits: dict[str, UUID] = Field(default_factory=dict)
    costumes: dict[str, UUID] = Field(default_factory=dict)
    scenes: dict[str, UUID] = Field(default_factory=dict)
    min_costume: float | None = Field(default=None, ge=0, le=100)
    min_setting: float | None = Field(default=None, ge=0, le=100)


class Draft(Options):
    script: WebScript
    references: References = Field(default_factory=References)

    @model_validator(mode="after")
    def check_references(self):
        if (self.sound.voices.keys() | self.sound.profiles.keys()) - self.script.actors.keys():
            raise ValueError("声线对应的演员不存在")
        for i, beat in enumerate(self.script.shots, 1):
            if beat.acoustics.effect != "off" and beat.acoustics.offset >= self.duration:
                raise ValueError(f"第 {i} 镜音效起点越界")
            if len({line.start for line in beat.dialogue}) != len(beat.dialogue):
                raise ValueError(f"第 {i} 镜台词起点重复")
            for line in beat.dialogue:
                if line.actor not in beat.cast or line.start >= self.duration:
                    raise ValueError(f"第 {i} 镜的发言人未出镜或起点超出镜头")
        refs = self.references
        if (refs.portraits.keys() | refs.costumes.keys()) - self.script.actors.keys():
            raise ValueError("请检查参考图对应的演员")
        if refs.scenes.keys() - self.script.scenes.keys():
            raise ValueError("请检查参考图对应的场景")
        if refs.min_costume is not None and not (self.vision and refs.costumes):
            raise ValueError("服装门槛需要视觉审片和服装参考图")
        if refs.min_setting is not None and not (self.vision and refs.scenes):
            raise ValueError("场景门槛需要视觉审片和场景参考图")
        return self

    def project(self):
        for beat in self.script.shots:
            if beat.use_board and (beat.board is None or beat.transition != "cut"):
                raise HTTPException(422, "只有独立切入的镜头可以指定分镜首帧")
        try:
            project = self.script.compile(
                Production(
                    shots=len(self.script.shots),
                    duration=self.duration,
                    takes=self.takes,
                    retakes=self.retakes,
                )
            )
            project.sound = self.sound
            for shot, beat in zip(project.shots, self.script.shots, strict=True):
                shot.dialogue = beat.dialogue
                shot.acoustics = beat.acoustics
            seen = set(self.references.portraits)
            for shot in project.shots:
                if len(shot.cast) == 1:
                    actor = next(iter(shot.cast))
                    if actor in seen:
                        shot.min_identity = self.min_identity
                    seen.add(actor)
            if self.min_identity is not None and not any(
                shot.min_identity is not None for shot in project.shots
            ):
                raise ValueError("单人镜头需要固定演员图，或让同一演员至少两次单独出镜")
            return project
        except ValueError as exc:
            raise HTTPException(422, str(exc)) from exc


class Revision(Spec):
    shot: int = Field(ge=1)
    take: int | None = Field(default=None, ge=1)


def local_settings(settings: Settings, cpu=False):
    return settings.model_copy(
        update={
            "llm_api_key": "",
            "llm_reasoning_effort": "",
            "llm_timeout": 240,
            "llm_base_url": f"http://127.0.0.1:{18085 if cpu else 18084}/v1",
            "llm_model": "realizer-writer" if cpu else settings.studio_vision_model,
        }
    )


def revision_plan(project, report, change: Revision):
    shots = report["shots"]
    if report["status"] != "complete" or change.shot > len(shots):
        raise HTTPException(409, "需要已完成的版本和有效镜头")
    redo = {change.shot}
    if change.take is not None:
        shot = shots[change.shot - 1]
        if change.take > len(shot["takes"]) or not shot["takes"][change.take - 1].get(
            "eligible"
        ):
            raise HTTPException(422, "只能选用已通过审片的候选")
        chosen = shot["takes"][change.take - 1]
        for take in shot["takes"]:
            if take.get("eligible"):
                take["status"] = "alternate"
        chosen["status"] = "selected"
        shot["selected"] = chosen["name"]
    references = {}
    for i, anchor in enumerate(project.anchor_shots(), 1):
        cast = project.shots[i - 1].cast
        if anchor in redo or any(references.get(actor) in redo for actor in cast):
            redo.add(i)
        if report.get("vision_model") and len(cast) == 1:
            actor = next(iter(cast))
            if not project.actors[actor].portraits:
                references.setdefault(actor, i)
    if change.take is not None:
        redo.remove(change.shot)
    return {i: shot for i, shot in enumerate(shots) if i + 1 not in redo}


def studio_router(
    settings: Settings, engine, web: Path, *, include_page: bool = True
) -> APIRouter:
    router = APIRouter()
    root = Path(settings.data_dir).resolve() / "studio"
    active = set()

    if include_page:
        @router.get("/studio")
        async def page():
            return FileResponse(web / "studio.html")

        @router.get("/studio/{file}")
        async def assets(
            file: Literal["studio.css", "studio.js", "umbrella.png", "demo.json"],
        ):
            return FileResponse(web / file)

    @router.post("/api/studio/write")
    async def write(request: Idea):
        try:
            script, _ = await write_project(
                request.idea,
                Production(shots=request.shots),
                local_settings(settings, request.writer == "cpu"),
                structured=True,
            )
        except (ValueError, RuntimeError) as exc:
            raise HTTPException(502, str(exc)) from exc
        return script

    boards = root / "boards"

    def locate(board: UUID):
        for ext in (".png", ".jpg"):
            path = boards / (board.hex + ext)
            if path.is_file():
                return path
        raise HTTPException(404, "分镜图不存在，请重新导入")

    def store(data: bytes, ext: str):
        boards.mkdir(parents=True, exist_ok=True)
        board = uuid4()
        (boards / (board.hex + ext)).write_bytes(data)
        return {"board": board}

    @router.get("/api/studio/boards/{board}")
    async def image(board: UUID):
        return FileResponse(locate(board))

    def require_pillow():
        try:
            from PIL import Image
        except ImportError as exc:
            raise HTTPException(503, "请先安装 studio 可选依赖") from exc
        return Image

    @router.post("/api/studio/boards")
    async def upload(request: Request):
        Image = require_pillow()

        data = bytearray()
        async for chunk in request.stream():
            if len(data) + len(chunk) > 8 * 1024**2:
                raise HTTPException(413, "图片不能超过 8 MiB")
            data.extend(chunk)

        def validate():
            try:
                with Image.open(io.BytesIO(data), formats=["JPEG", "PNG"]) as im:
                    if im.width * im.height > 16000000 or getattr(
                        im, "is_animated", False
                    ):
                        raise HTTPException(422, "请选择不超过 1600 万像素的静态图片")
                    im.load()
                    return store(data, ".png" if im.format == "PNG" else ".jpg")
            except (OSError, ValueError, Image.DecompressionBombError) as exc:
                raise HTTPException(422, "请选择有效的 PNG 或 JPEG 图片") from exc

        return await asyncio.to_thread(validate)

    @router.post("/api/studio/boards/generate/{shot}")
    async def generate(shot: int, draft: Draft):
        draft.project()
        if not 1 <= shot <= len(draft.script.shots):
            raise HTTPException(422, "镜头编号无效")
        require_pillow()
        beat = draft.script.shots[shot - 1]
        try:
            layout = await compose(local_settings(settings, True), beat, draft.script)
        except (httpx.HTTPError, RuntimeError, ValueError, KeyError, IndexError) as exc:
            raise HTTPException(502, "构图失败，请检查本机 18085 编剧服务") from exc
        data = await asyncio.to_thread(draw_board, layout, len(beat.cast))
        return store(data, ".png")

    @router.post("/api/studio/draft")
    async def validate_draft(draft: Draft):
        with_boards(draft)
        for beat in draft.script.shots:
            if beat.board:
                locate(beat.board)
        return draft

    def with_boards(draft: Draft):
        project = draft.project()
        refs = draft.references
        for name, asset in refs.portraits.items():
            project.actors[name].portraits = [locate(asset)]
        for name, asset in refs.costumes.items():
            project.actors[name].costume_reference = VisualReference(
                image=locate(asset), minimum=refs.min_costume
            )
        for name, asset in refs.scenes.items():
            project.scene_references[name] = VisualReference(
                image=locate(asset), minimum=refs.min_setting
            )
        for shot, beat in zip(project.shots, draft.script.shots, strict=True):
            if beat.use_board:
                shot.first_frame = locate(beat.board)
        return project

    @router.post("/api/studio/project")
    async def compile_draft(draft: Draft):
        return with_boards(draft).model_dump(mode="json", exclude_defaults=True)

    def read(job: UUID, filename: str):
        path = root / job.hex / filename
        if not path.is_file():
            raise HTTPException(404, "找不到制作记录")
        return json.loads(path.read_bytes())

    def start(request: Draft | Automatic, project=None, reuse=None, review_of=None, dub_of=None):
        try:
            from .film import produce, save
        except ImportError as exc:
            raise HTTPException(503, "请先安装 studio 可选依赖") from exc

        if request.sound.profiles:
            from .film_sound import profiles
            if set(request.sound.profiles.values()) - profiles().keys():
                raise HTTPException(422, "找不到已授权的本机参考声线，请换用预设或检查录音")
        if active:
            raise HTTPException(409, "已有影片正在制作，请稍后再试")
        job = uuid4()
        folder = root / job.hex
        folder.mkdir(parents=True)
        automatic = isinstance(request, Automatic)
        save(
            folder / ("idea.json" if automatic else "draft.json"),
            request.model_dump(mode="json"),
        )
        if dub_of:
            save(folder / "dub.json", {"dub_of": dub_of.hex})
        if review_of:
            save(folder / "review.json", {"review_of": review_of.hex})
        save(folder / "state.json", {"status": "queued"})
        config = local_settings(settings) if request.vision else settings.model_copy()
        config.h3_provider = request.provider
        active.add(job)

        def progress(stage):
            save(folder / "state.json", {"status": "queued", "stage": stage})

        async def run():
            try:
                film = project
                if automatic:
                    progress("正在编剧")
                    limits = Production(
                        **request.model_dump(include=set(Production.model_fields))
                    )
                    script, _ = await write_project(
                        request.idea,
                        limits,
                        local_settings(settings, request.writer == "cpu"),
                        structured=True,
                        recurring=request.min_identity is not None,
                    )
                    draft = request.make_draft(script)
                    save(folder / "draft.json", draft.model_dump(mode="json"))
                    film = draft.project()
                    if request.boards:
                        for i, beat in enumerate(draft.script.shots, 1):
                            progress(f"正在绘制分镜 {i}/{request.shots}")
                            beat.board = (await generate(i, draft))["board"]
                            save(folder / "draft.json", draft.model_dump(mode="json"))
                progress("配音与混音" if dub_of else "复审与合成" if review_of else "拍摄与合成")
                film.seed = secrets.randbelow(2**31)
                await produce(
                    film, folder / "film", config, vision=request.vision, reuse=reuse
                )
                state = {"status": "complete"}
                if automatic and request.finishing:
                    progress("正在导出导演剪辑版")
                    version, export = prepare_edit(job, request.finishing)
                    await export()
                    state["director_edit"] = version.hex
                save(folder / "state.json", state)
            except Exception as exc:
                logging.getLogger(__name__).exception("Studio job %s failed", job.hex)
                save(
                    folder / "state.json",
                    {
                        "status": "failed",
                        "error": str(exc) or type(exc).__name__,
                        "stage": read(job, "state.json").get("stage"),
                    },
                )
            finally:
                active.discard(job)

        engine.spawn(run())
        return {"id": job.hex}

    @router.post("/api/studio/auto")
    async def automatic_film(request: Automatic):
        if request.min_identity is not None and request.shots < 2:
            raise HTTPException(422, "严格一致性检查至少需要两个镜头")
        return start(request)

    @router.post("/api/studio/jobs")
    async def create(draft: Draft):
        return start(draft, with_boards(draft))

    def can_finish(report):
        shots = report["shots"]
        return (
            report["status"] == "failed"
            and len(shots) == len(report["project"]["shots"])
            and all(shot.get("selected") for shot in shots[:-1])
            and bool(shots[-1]["takes"])
            and all(take.get("path") for take in shots[-1]["takes"])
            and (
                shots[-1].get("selected") is not None
                or shots[-1]["takes"][-1]["status"] == "reviewing"
            )
        )

    def keep_review_models(report):
        for shot in report["shots"]:
            for take in shot["takes"]:
                if take.get("review") == "vision":
                    take.setdefault("review_model", report.get("vision_model"))
        return report

    @router.post("/api/studio/jobs/{job}/still/{shot}")
    async def pin_still(job: UUID, shot: int):
        report = read(job, "film/report.json")
        if not 1 <= shot <= len(report["shots"]):
            raise HTTPException(404, "镜头不存在")
        value = report["shots"][shot - 1].get("last_frame")
        if not value:
            raise HTTPException(409, "尚无入选画面")
        path = Path(value).resolve()
        if not path.is_relative_to(root / job.hex) or not path.is_file() or path.suffix != ".jpg":
            raise HTTPException(404, "末帧不可用")
        return store(path.read_bytes(), ".jpg")

    @router.get("/api/studio/voices")
    def voice_profiles():
        from .film_sound import profiles
        return sorted(profiles())

    @router.post("/api/studio/voice")
    def voice_preview(body: PreviewVoice):
        from .film_sound import perform, write_wave

        try:
            stream = io.BytesIO()
            write_wave(stream, perform(body, body.voice, body.profile), 16000)
            return Response(stream.getvalue(), media_type="audio/wav")
        except (ValueError, ImportError) as exc:
            raise HTTPException(422, str(exc)) from exc

    @router.post("/api/studio/jobs/{job}/edits")
    async def edit_master(job: UUID, options: Finish):
        if read(job, "state.json")["status"] != "complete":
            raise HTTPException(409, "请先完成原片制作")
        if active:
            raise HTTPException(409, "当前有制作任务，请稍后再试")
        version, export = prepare_edit(job, options)
        engine.spawn(export())
        return {"id": version.hex}

    def prepare_edit(job, options):
        from .film import save

        report = read(job, "film/report.json")
        version = uuid4()
        folder = root / job.hex / "edits" / version.hex
        folder.mkdir(parents=True)
        state = {"id": version.hex, "status": "running", "settings": options.model_dump()}
        save(folder / "edit.json", state)
        active.add(version)

        async def export():
            try:
                result = await asyncio.to_thread(
                    render_edit, root / job.hex / "film/master.mp4", folder, report, options
                )
                state.update(result, status="complete")
            except Exception as exc:
                logging.getLogger(__name__).exception("Edit export failed")
                state.update(status="failed", error=str(exc))
            finally:
                active.discard(version)
                save(folder / "edit.json", state)

        return version, export

    def edit_state(job, version):
        state = read(job, f"edits/{version.hex}/edit.json")
        if state["status"] == "running" and version not in active:
            state.update(status="failed", error="导出已中断，请重新导出")
        return state

    @router.get("/api/studio/jobs/{job}/edits/{version}")
    async def export_status(job: UUID, version: UUID):
        return edit_state(job, version)

    @router.get("/api/studio/jobs/{job}/edits/{version}/{file}")
    async def export_file(job: UUID, version: UUID, file: Literal["film.mp4", "dialogue.srt"],
                          download: bool = False):
        path = root / job.hex / "edits" / version.hex / file
        if edit_state(job, version)["status"] != "complete" or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, filename=file if download else None)

    @router.post("/api/studio/jobs/{job}/dub")
    async def dub(job: UUID, draft: Draft):
        original = Draft.model_validate(read(job, "draft.json"))
        exclude = {"sound": True, "script": {"shots": {"__all__": {"dialogue", "acoustics"}}}}
        if original.model_dump(exclude=exclude) != draft.model_dump(exclude=exclude):
            raise HTTPException(422, "重新配音只能修改声音和台词")
        report = keep_review_models(read(job, "film/report.json"))
        if report["status"] != "complete":
            raise HTTPException(409, "请打开已完成的影片")
        reuse = dict(enumerate(report["shots"]))
        return start(draft, with_boards(draft), reuse, dub_of=job)

    @router.post("/api/studio/jobs/{job}/review")
    async def review_version(job: UUID, draft: Draft):
        original = Draft.model_validate(read(job, "draft.json"))
        if draft.script != original.script or draft.duration != original.duration:
            raise HTTPException(422, "复审仅能更改参考图和审片设置，请重新打开原制作记录")
        if not draft.vision:
            raise HTTPException(422, "复审需要开启视觉审片")
        report = read(job, "film/report.json")
        if report["status"] != "complete":
            raise HTTPException(409, "请选择已完成的影片")
        draft.provider = original.provider
        draft.takes = 1
        draft.retakes = 0
        project = with_boards(draft)
        for shot, record in zip(project.shots, report["shots"], strict=True):
            winner = next(t for t in record["takes"] if t["name"] == record["selected"])
            path = Path(winner["path"]).resolve()
            if not path.is_relative_to(root) or not path.is_file() or path.suffix != ".mp4":
                raise HTTPException(409, "原始片段不可用")
            shot.sources = [path]
        return start(draft, project, review_of=job)

    @router.post("/api/studio/jobs/{job}/finish")
    async def finish(job: UUID):
        report = keep_review_models(read(job, "film/report.json"))
        if not can_finish(report):
            raise HTTPException(409, "尚无可恢复的完整素材")
        draft = Draft.model_validate(read(job, "draft.json"))
        project = with_boards(draft)
        reuse = {
            i: shot for i, shot in enumerate(report["shots"]) if shot.get("selected")
        }
        if len(reuse) < len(project.shots):
            # Regrade only the interrupted final shot, without submitting another video.
            last = project.shots[-1]
            last.retakes = 0
            last.sources = []
            for take in report["shots"][-1]["takes"]:
                path = Path(take["path"]).resolve()
                if (
                    not path.is_relative_to(root)
                    or not path.is_file()
                    or path.suffix != ".mp4"
                ):
                    raise HTTPException(409, "原始片段不可用")
                last.sources.append(path)
        return start(draft, project, reuse)

    @router.post("/api/studio/jobs/{job}/revise")
    async def revise(job: UUID, change: Revision):
        draft = Draft.model_validate(read(job, "draft.json"))
        project = with_boards(draft)
        return start(
            draft,
            project,
            revision_plan(
                project, keep_review_models(read(job, "film/report.json")), change
            ),
        )

    @router.get("/api/studio/jobs/{job}")
    async def status(job: UUID):
        state = read(job, "state.json")
        if job not in active and state["status"] == "queued":
            state.update(status="failed", error="制作进程已停止，请检查已有素材")
        shots = []
        if (root / job.hex / "film/report.json").exists():
            report = read(job, "film/report.json")
            if state["status"] == "failed":
                state["can_finish"] = can_finish(report)
            for shot in report["shots"]:
                takes = []
                for take in shot["takes"]:
                    takes.append(
                        {
                            **{
                                k: take.get(k)
                                for k in (
                                    "status",
                                    "score",
                                    "eligible",
                                    "notes",
                                    "error",
                                    "seed",
                                    "scores",
                                    "review",
                                    "review_model",
                                )
                            },
                            "ready": bool(take.get("path")),
                        }
                    )
                shots.append(
                    {
                        "takes": takes,
                        "selected": shot.get("selected"),
                        "reused": shot.get("reused", False),
                    }
                )
            if state["status"] == "queued":
                state["status"] = "running"
        folder = root / job.hex
        if (folder / "dub.json").is_file():
            state.update(read(job, "dub.json"))
        if state["status"] == "complete":
            exports = sorted((folder / "edits").glob("*/edit.json"),
                             key=lambda f: f.stat().st_mtime, reverse=True)
            state["edits"] = [edit_state(job, UUID(f.parent.name)) for f in exports[:10]]
            state["sound"] = report.get("timeline", {}).get("sound")
        if (folder / "review.json").is_file():
            state.update(read(job, "review.json"))
        draft = read(job, "draft.json") if (folder / "draft.json").exists() else None
        return {
            **state,
            "shots": shots,
            "draft": draft,
            "automatic": (folder / "idea.json").exists(),
        }

    @router.get("/api/studio/jobs/{job}/audio/{file}")
    async def audio(job: UUID, file: Literal["effects.wav", "score.wav", "dialogue.wav", "dialogue.srt"]):
        path = root / job.hex / "film" / file
        if read(job, "state.json")["status"] != "complete" or not path.is_file():
            raise HTTPException(404)
        return FileResponse(path, filename=file)

    @router.get("/api/studio/jobs/{job}/master")
    async def master(job: UUID, download: bool = False):
        if read(job, "state.json")["status"] != "complete":
            raise HTTPException(409, "成片尚未完成")
        return FileResponse(
            root / job.hex / "film/master.mp4",
            media_type="video/mp4",
            filename="realizer.mp4" if download else None,
        )

    @router.get("/api/studio/jobs/{job}/clips/{shot}/{take}")
    async def clip(job: UUID, shot: int, take: int):
        report = read(job, "film/report.json")
        if shot < 1 or take < 1:
            raise HTTPException(404)
        try:
            path = Path(report["shots"][shot - 1]["takes"][take - 1]["path"]).resolve()
        except (IndexError, KeyError) as exc:
            raise HTTPException(404) from exc
        if not path.is_relative_to(root) or not path.is_file() or path.suffix != ".mp4":
            raise HTTPException(404)
        return FileResponse(path, media_type="video/mp4")

    return router
