"""Agent-driven screenplay film pipeline.

Input is a screenplay text file.  The agent first plans characters, scenes and
shots (``plan_scene``), then plans each shot's H3 prompt
(``plan_shot``).  For every shot the configured video backend generates one
take; technical inspection and an agent visual review decide acceptance.  A
rejected shot is retried up to ``max_retries`` times (with prompt revision when
the reviewer asks for it).  Accepted clips are chained through their last frames
and finally mixed into ``master.mp4``.

This module is intentionally separate from the interactive ``Engine`` (one
world, one shot per turn) and reuses the Film Studio utilities for technical
inspection and final audio/video mixing.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import time
from dataclasses import asdict
from pathlib import Path
from typing import Any, Sequence

from .agent import AgentDirector, AgentError
from .config import Settings
from .film_mix import mix
from .film_project import Project as FilmProject
from .film_project import Shot as FilmShot
from .h3 import H3Error, build_h3, clamp_plan
from .media import MediaError, extract_last_frame
from .scene import PlanShot, ScriptPlan, ShotReview
from .studio import ShotQualityReport, inspect_clip
from .world import Character, DirectorDecision, ShotPlan, WorldState

log = logging.getLogger(__name__)


class AgentFilmError(RuntimeError):
    pass


def save_json(path: Path, payload: Any) -> None:
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(
        json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    tmp.replace(path)


def _combine_feedback(current: str | None, extra: str) -> str:
    current = (current or "").strip()
    extra = extra.strip()
    if current and extra:
        return current + "\n" + extra
    return current or extra


def _technical_payload(report: ShotQualityReport) -> dict[str, Any]:
    data = asdict(report)
    return {
        "name": data["name"],
        "passed": data["passed"],
        "video_duration_s": data["video_duration_s"],
        "audio_duration_s": data["audio_duration_s"],
        "av_sync_drift_s": data["av_sync_drift_s"],
        "mean_luma": data["mean_luma"],
        "motion_score": data["motion_score"],
        "seam_psnr_db": data["seam_psnr_db"],
        "notes": data["notes"],
        "lighting": data["lighting"],
        "has_audio": data["audio_duration_s"] > 0,
    }


def _technical_pass(
    report: ShotQualityReport, plan: ShotPlan, settings: Settings
) -> bool:
    ok = bool(report.passed)
    if plan.first_frame and settings.h3_provider != "mock":
        if report.seam_psnr_db is None:
            ok = False
        else:
            ok = ok and report.seam_psnr_db >= settings.seam_psnr_warn
    return ok


def _review_policy(score_threshold: float) -> dict[str, Any]:
    return {
        "accept_score_min": score_threshold,
        "verify_audio_content": False,
        "verify_screen_text_exact": False,
        "technical_gate_mandatory": True,
        "note": (
            "Accept only when the technical gate passed and the visual take "
            "matches the shot brief. Ignore unreadable small screen text and "
            "audio/dialogue content in this version; those are post-production."
        ),
    }


async def _create_task(client: Any, plan: ShotPlan, *, seed: int, provider: str) -> str:
    if provider in {"mock", "omni"}:
        return await client.create(plan, seed=seed)
    return await client.create(plan)


class AgentFilmRunner:
    """Plan, generate, review and assemble a film from a screenplay."""

    def __init__(
        self,
        settings: Settings,
        out: Path,
        *,
        director: Any | None = None,
        h3: Any | None = None,
        max_retries: int = 2,
        score_threshold: float = 60.0,
        base_seed: int = 1101,
        max_shots: int = 10,
        style: str | None = None,
    ) -> None:
        self.settings = settings
        self.out = Path(out)
        self.director = director
        self.h3 = h3
        self.max_retries = max(0, int(max_retries))
        self.score_threshold = float(score_threshold)
        self.base_seed = int(base_seed)
        self.max_shots = int(max_shots)
        self.style = style
        self._h3_owned = h3 is None
        self.report: dict[str, Any] = {}

    def _save_report(self) -> None:
        save_json(self.out / "report.json", self.report)

    @staticmethod
    def _save_shot(shot_dir: Path, record: dict[str, Any]) -> None:
        save_json(shot_dir / "shot.json", record)

    def _characters(self, plan: ScriptPlan) -> dict[str, Character]:
        characters: dict[str, Character] = {}
        for item in plan.characters:
            parts = [f"{item.name}（{item.gender or '未指定性别'}，{item.age or '年龄未指定'}）"]
            if item.appearance:
                parts.append(item.appearance)
            if item.costume:
                parts.append(f"服装：{item.costume}")
            if item.notes:
                parts.append(item.notes)
            characters[item.id] = Character(id=item.id, description="；".join(parts))
        return characters

    async def _plan_for_shot(
        self,
        world: WorldState,
        shot: PlanShot,
        intent: str,
        shot_context: dict[str, Any],
        first_frame: Path | None,
    ) -> Any:
        """Call plan_shot and enforce the shot-list continuity."""
        assert self.director is not None
        feedback = shot_context.get("prompt_feedback")
        last_exc: BaseException | None = None
        for attempt in range(2):
            ctx = dict(shot_context)
            ctx["prompt_feedback"] = feedback
            try:
                decision: DirectorDecision = await self.director.plan_shot(
                    world, intent, context={"shot_context": ctx}
                )
            except Exception as exc:
                last_exc = exc
                if attempt == 1:
                    break
                feedback = _combine_feedback(
                    feedback,
                    "The previous plan reply failed: "
                    f"{exc}. Return only valid JSON and follow the shot context.",
                )
                continue
            plan: ShotPlan = clamp_plan(decision.plan, self.settings)
            mismatch: str | None = None
            if first_frame is not None:
                if plan.mode != "i2v" or plan.first_frame is None:
                    mismatch = (
                        "Continuity mismatch: this shot must use mode i2v with the "
                        "supplied first frame. Do not set hard_cut true."
                    )
            else:
                if plan.mode != "t2v":
                    mismatch = (
                        "Continuity mismatch: this shot must use mode t2v with no "
                        "first frame. Do not use i2v or reference assets."
                    )
            if mismatch:
                last_exc = AgentFilmError(mismatch)
                if attempt == 1:
                    break
                feedback = _combine_feedback(feedback, mismatch)
                continue
            if first_frame is not None:
                plan.mode = "i2v"
                plan.first_frame = str(first_frame)
                plan.hard_cut = False
            else:
                plan.mode = "t2v"
                plan.first_frame = None
                plan.hard_cut = True
            decision.plan = plan
            shot_context["prompt_feedback"] = feedback
            return decision, plan
        raise AgentFilmError(f"plan_shot failed for {shot.id}: {last_exc}") from last_exc

    async def _generate_and_review(
        self,
        *,
        shot: PlanShot,
        shot_context: dict[str, Any],
        plan: ShotPlan,
        storyboard_prompt: str,
        attempt_no: int,
        seed: int,
        shot_dir: Path,
        policy: dict[str, Any],
    ) -> tuple[dict[str, Any], ShotQualityReport]:
        assert self.h3 is not None
        assert self.director is not None
        provider = self.settings.h3_provider
        task = await _create_task(self.h3, plan, seed=seed, provider=provider)
        info = await self.h3.wait(task)
        if info.status != "succeeded" or not info.url:
            raise H3Error(info.error or f"task {task}: {info.status}")
        clip = await self.h3.download(info.url, shot_dir / f"attempt-{attempt_no:02}.mp4")
        try:
            report = await asyncio.to_thread(
                inspect_clip,
                clip,
                name=f"attempt-{attempt_no:02}",
                contact_sheet_out=shot_dir / f"attempt-{attempt_no:02}.jpg",
                anchor_first_frame=plan.first_frame,
                min_seam_psnr=self.settings.seam_psnr_warn,
                allow_silent=True,
                allow_static=shot.allow_static,
            )
        except Exception as exc:
            raise MediaError(f"inspection failed for attempt {attempt_no}: {exc}") from exc
        technical = _technical_payload(report)
        technical_pass = _technical_pass(report, plan, self.settings)
        contact_sheet = Path(report.contact_sheet_path) if report.contact_sheet_path else None
        if contact_sheet is None:
            raise AgentFilmError("inspect_clip returned no contact sheet")
        first_frame = Path(plan.first_frame) if plan.first_frame else None
        review: ShotReview = await self.director.review_shot(
            video_path=clip,
            shot_context=shot_context,
            plan_prompt=plan.prompt,
            storyboard_prompt=storyboard_prompt,
            technical=technical,
            contact_sheet=contact_sheet,
            first_frame=first_frame,
            policy=policy,
            attempt=attempt_no,
        )
        accepted = bool(
            technical_pass
            and review.accepted
            and review.score >= self.score_threshold
        )
        attempt = {
            "attempt": attempt_no,
            "seed": seed,
            "task": task,
            "clip": str(clip),
            "contact_sheet": str(contact_sheet),
            "plan": plan.model_dump(mode="json"),
            "storyboard_prompt": storyboard_prompt,
            "prompt_feedback": shot_context.get("prompt_feedback"),
            "technical": technical,
            "technical_pass": technical_pass,
            "review": review.model_dump(mode="json"),
            "accepted": accepted,
        }
        return attempt, report

    async def run(self, script: str, *, title: str | None = None) -> dict[str, Any]:
        if not script.strip():
            raise AgentFilmError("screenplay is empty")
        if self.out.exists():
            raise AgentFilmError(f"output directory already exists: {self.out}")
        self.out.mkdir(parents=True, exist_ok=False)
        (self.out / "script.txt").write_text(script, encoding="utf-8")
        self.report = {
            "title": title or "Untitled",
            "provider": self.settings.h3_provider,
            "script": script,
            "status": "planning",
            "created_at": time.time(),
            "shots": [],
            "scene_plan": None,
        }
        self._save_report()
        try:
            if self.director is None:
                self.director = AgentDirector(self.settings)
            constraints = {
                "max_shots": self.max_shots,
                "min_duration_s": 4,
                "max_duration_s": 12,
                "style": self.style or "",
                "acceptance": (
                    "visual + technical; exact on-screen text and dialogue "
                    "audio are handled in post-production"
                ),
            }
            plan: ScriptPlan = await self.director.plan_scene(
                script, constraints=constraints
            )
            self.report["title"] = title or plan.title or "Untitled"
            self.report["scene_plan"] = plan.model_dump(mode="json")
            save_json(self.out / "scene_plan.json", self.report["scene_plan"])
            self.report["status"] = "running"
            self._save_report()
            if self.h3 is None:
                self.h3 = build_h3(self.settings)
            selected_reports, selected_shots = await self._produce(plan)
            film = FilmProject(
                title=self.report["title"],
                seed=self.base_seed,
                shots=selected_shots,
            )
            master = self.out / "master.mp4"
            try:
                timeline = await asyncio.to_thread(
                    mix, film, selected_reports, master
                )
            except Exception as exc:
                raise AgentFilmError(f"master mix failed: {exc}") from exc
            try:
                final = await asyncio.to_thread(
                    inspect_clip,
                    master,
                    name="master",
                    contact_sheet_out=self.out / "master.jpg",
                    allow_static=True,
                )
            except Exception as exc:
                raise AgentFilmError(f"master inspection failed: {exc}") from exc
            self.report["timeline"] = timeline
            self.report["master"] = asdict(final)
            if not final.passed or abs(
                final.video_duration_s - timeline["frames"] / 24
            ) > 1 / 24:
                raise AgentFilmError("master validation failed")
            self.report["status"] = "complete"
            self._save_report()
            return self.report
        except Exception as exc:
            self.report["status"] = "failed"
            self.report["error"] = f"{type(exc).__name__}: {exc}"
            self._save_report()
            raise
        finally:
            if self.h3 is not None and self._h3_owned:
                try:
                    await self.h3.aclose()
                except Exception:
                    log.exception("failed to close H3 client")

    async def _produce(
        self, plan: ScriptPlan
    ) -> tuple[list[ShotQualityReport], list[FilmShot]]:
        assert self.director is not None
        characters = self._characters(plan)
        last_frames: dict[str, Path] = {}
        last_clips: dict[str, Path] = {}
        previous_shot_id: str | None = None
        selected_reports: list[ShotQualityReport] = []
        selected_shots: list[FilmShot] = []
        carry_narrative = ""
        shot_index = 0
        policy = _review_policy(self.score_threshold)
        self.report["scenes"] = [
            {
                "heading": scene.heading,
                "location": scene.location,
                "shots": [shot.id for shot in scene.shots],
            }
            for scene in plan.scenes
        ]
        for scene_index, scene in enumerate(plan.scenes):
            world = WorldState(
                location=scene.location or "unspecified location",
                time_of_day=scene.time_of_day or "night",
                weather=scene.weather or "clear",
                objects=list(scene.objects),
                narrative=carry_narrative,
            )
            world.continuity.style = (
                self.style or scene.style or world.continuity.style
            )
            world.characters = list(characters.values())
            for shot in scene.shots:
                shot_index += 1
                if shot.continuity == "hard_cut":
                    first_frame: Path | None = None
                    base_clip: Path | None = None
                elif shot.continuity == "continue_previous":
                    first_frame = (
                        last_frames.get(previous_shot_id)
                        if previous_shot_id
                        else None
                    )
                    base_clip = (
                        last_clips.get(previous_shot_id)
                        if previous_shot_id
                        else None
                    )
                else:
                    ref = shot.from_shot
                    if ref not in last_frames:
                        raise AgentFilmError(
                            f"shot {shot.id} cannot continue from {ref!r}: "
                            "that shot has no accepted last frame"
                        )
                    first_frame = last_frames[ref]
                    base_clip = last_clips[ref]
                effective_continuity = shot.continuity
                continuity_note = None
                if shot.continuity == "continue_previous" and first_frame is None:
                    effective_continuity = "hard_cut"
                    continuity_note = (
                        "No previous accepted frame; treated as a hard cut."
                    )
                world.continuity.last_frame = (
                    str(first_frame) if first_frame is not None else None
                )
                world.continuity.last_clip = (
                    str(base_clip) if base_clip is not None else None
                )
                shot_context: dict[str, Any] = {
                    "shot_id": shot.id,
                    "scene_heading": scene.heading,
                    "beat": shot.beat,
                    "characters": list(shot.characters),
                    "duration": shot.duration,
                    "dialogue": list(shot.dialogue),
                    "screen_text": list(shot.screen_text),
                    "shot_design": shot.shot_design,
                    "prompt_brief": shot.prompt_brief,
                    "continuity": effective_continuity,
                    "from_shot": shot.from_shot,
                    "prompt_feedback": None,
                }
                if continuity_note:
                    shot_context["continuity_note"] = continuity_note
                intent = shot.prompt_brief.strip() or shot.beat
                shot_dir = self.out / f"shot-{shot_index:03}"
                shot_dir.mkdir()
                shot_record: dict[str, Any] = {
                    "shot_id": shot.id,
                    "scene_index": scene_index,
                    "scene_heading": scene.heading,
                    "beat": shot.beat,
                    "characters": list(shot.characters),
                    "dialogue": list(shot.dialogue),
                    "screen_text": list(shot.screen_text),
                    "shot_design": shot.shot_design,
                    "prompt_brief": shot.prompt_brief,
                    "planned_continuity": shot.continuity,
                    "continuity": effective_continuity,
                    "from_shot": shot.from_shot,
                    "first_frame": str(first_frame) if first_frame else None,
                    "status": "planning",
                    "plan": None,
                    "storyboard_prompt": None,
                    "attempts": [],
                }
                if continuity_note:
                    shot_record["continuity_note"] = continuity_note
                self.report["shots"].append(shot_record)
                self._save_report()
                self._save_shot(shot_dir, shot_record)
                log.info(
                    "shot %s/%s: %s (%s)",
                    shot_index,
                    sum(len(item.shots) for item in plan.scenes),
                    shot.id,
                    effective_continuity,
                )
                try:
                    decision, current_plan = await self._plan_for_shot(
                        world, shot, intent, shot_context, first_frame
                    )
                    current_storyboard = (
                        decision.storyboard_prompt or current_plan.prompt
                    )
                    shot_record["plan"] = current_plan.model_dump(mode="json")
                    shot_record["storyboard_prompt"] = current_storyboard
                    self._save_report()
                    self._save_shot(shot_dir, shot_record)
                    selected: tuple[dict[str, Any], ShotQualityReport] | None = None
                    pending_feedback: str | None = None
                    for attempt_no in range(1, self.max_retries + 2):
                        if attempt_no > 1 and pending_feedback is not None:
                            shot_context["prompt_feedback"] = pending_feedback
                            decision, current_plan = await self._plan_for_shot(
                                world, shot, intent, shot_context, first_frame
                            )
                            current_storyboard = (
                                decision.storyboard_prompt or current_plan.prompt
                            )
                            shot_record["plan"] = current_plan.model_dump(mode="json")
                            shot_record["storyboard_prompt"] = current_storyboard
                            pending_feedback = None
                            self._save_report()
                            self._save_shot(shot_dir, shot_record)
                        seed = self.base_seed + (shot_index - 1) * 100 + attempt_no
                        attempt_base = {
                            "attempt": attempt_no,
                            "seed": seed,
                            "plan": current_plan.model_dump(mode="json"),
                            "storyboard_prompt": current_storyboard,
                            "clip": None,
                            "contact_sheet": None,
                            "technical": None,
                            "technical_pass": False,
                            "review": None,
                            "accepted": False,
                        }
                        try:
                            attempt, report_obj = await self._generate_and_review(
                                shot=shot,
                                shot_context=shot_context,
                                plan=current_plan,
                                storyboard_prompt=current_storyboard,
                                attempt_no=attempt_no,
                                seed=seed,
                                shot_dir=shot_dir,
                                policy=policy,
                            )
                        except H3Error as exc:
                            attempt = {
                                **attempt_base,
                                "error": str(exc),
                                "uncertain": bool(getattr(exc, "uncertain", False)),
                            }
                            shot_record["attempts"].append(attempt)
                            self._save_report()
                            self._save_shot(shot_dir, shot_record)
                            if getattr(exc, "uncertain", False):
                                raise AgentFilmError(
                                    f"shot {shot.id}: H3 task uncertain; "
                                    "stopping to avoid duplicate generation"
                                ) from exc
                            if attempt_no > self.max_retries:
                                raise AgentFilmError(
                                    f"shot {shot.id}: H3 failed after "
                                    f"{attempt_no} attempts: {exc}"
                                ) from exc
                            pending_feedback = None
                            continue
                        except MediaError as exc:
                            attempt = {**attempt_base, "error": str(exc)}
                            shot_record["attempts"].append(attempt)
                            self._save_report()
                            self._save_shot(shot_dir, shot_record)
                            if attempt_no > self.max_retries:
                                raise AgentFilmError(
                                    f"shot {shot.id}: inspection failed after "
                                    f"{attempt_no} attempts: {exc}"
                                ) from exc
                            pending_feedback = None
                            continue
                        shot_record["attempts"].append(attempt)
                        self._save_report()
                        self._save_shot(shot_dir, shot_record)
                        if attempt["accepted"]:
                            selected = (attempt, report_obj)
                            break
                        if attempt_no > self.max_retries:
                            review = attempt.get("review") or {}
                            raise AgentFilmError(
                                f"shot {shot.id}: no accepted take after "
                                f"{attempt_no} attempts; "
                                f"review={review.get('issues')}"
                            )
                        review = attempt.get("review") or {}
                        if review.get("needs_prompt_revision"):
                            pending_feedback = (
                                review.get("prompt_feedback")
                                or "; ".join(review.get("issues") or [])
                                or "Revise the prompt to address the review issues."
                            )
                        else:
                            pending_feedback = None
                    if selected is None:
                        raise AgentFilmError(f"shot {shot.id}: no selected take")
                    selected_attempt, selected_report = selected
                    clip_path = Path(selected_attempt["clip"])
                    last_frame = await asyncio.to_thread(
                        extract_last_frame, clip_path, shot_dir / "selected-last.jpg"
                    )
                    shot_record["status"] = "accepted"
                    shot_record["plan"] = selected_attempt["plan"]
                    shot_record["storyboard_prompt"] = selected_attempt[
                        "storyboard_prompt"
                    ]
                    shot_record["last_frame"] = str(last_frame)
                    shot_record["selected_attempt"] = selected_attempt["attempt"]
                    shot_record["selected"] = {
                        "attempt": selected_attempt["attempt"],
                        "seed": selected_attempt["seed"],
                        "clip": str(clip_path),
                        "last_frame": str(last_frame),
                        "plan": selected_attempt["plan"],
                        "storyboard_prompt": selected_attempt["storyboard_prompt"],
                    }
                    last_frames[shot.id] = last_frame
                    last_clips[shot.id] = clip_path
                    previous_shot_id = shot.id
                    selected_reports.append(selected_report)
                    selected_shots.append(
                        FilmShot(
                            prompt=selected_attempt["plan"]["prompt"],
                            duration=selected_attempt["plan"]["duration"],
                            original_db=0,
                        )
                    )
                    decision.patch.apply(world)
                    world.touch()
                    world.continuity.last_frame = str(last_frame)
                    world.continuity.last_clip = str(clip_path)
                    carry_narrative = world.narrative
                    self._save_report()
                    self._save_shot(shot_dir, shot_record)
                except Exception as exc:
                    shot_record["status"] = "failed"
                    shot_record["error"] = f"{type(exc).__name__}: {exc}"
                    self._save_report()
                    self._save_shot(shot_dir, shot_record)
                    raise
        return selected_reports, selected_shots


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description=(
            "Agent-driven screenplay film pipeline: plan_scene, plan_shot, "
            "generate, review/retry, and mix."
        )
    )
    parser.add_argument("script", type=Path, help="screenplay text file")
    parser.add_argument(
        "--out",
        type=Path,
        help="new output directory (default: data/agent-film/<stem>-<timestamp>)",
    )
    parser.add_argument(
        "--provider",
        choices=["mock", "omni", "minimax", "sand"],
        default=None,
        help="override REALIZER_H3_PROVIDER",
    )
    parser.add_argument("--retries", type=int, default=2)
    parser.add_argument("--score", type=float, default=60.0)
    parser.add_argument("--seed", type=int, default=1101)
    parser.add_argument("--max-shots", type=int, default=10)
    parser.add_argument("--style", default=None)
    parser.add_argument("--title", default=None)
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    script_path: Path = args.script
    if not script_path.is_file():
        print(f"script not found: {script_path}")
        return 2
    script = script_path.read_text(encoding="utf-8")
    if not script.strip():
        print("script is empty")
        return 2
    settings = Settings.from_env()
    if args.provider:
        settings = settings.model_copy(update={"h3_provider": args.provider})
    out = args.out
    if out is None:
        out = (
            Path("data")
            / "agent-film"
            / f"{script_path.stem}-{time.strftime('%Y%m%d-%H%M%S')}"
        )
    runner = AgentFilmRunner(
        settings,
        out,
        max_retries=args.retries,
        score_threshold=args.score,
        base_seed=args.seed,
        max_shots=args.max_shots,
        style=args.style,
    )
    try:
        report = asyncio.run(runner.run(script, title=args.title))
    except Exception as exc:
        print(f"failed: {exc}")
        if (out / "report.json").is_file():
            print(f"report: {out / 'report.json'}")
        return 1
    print(f"status: {report['status']}")
    print(f"shots: {len(report['shots'])}")
    print(f"master: {out / 'master.mp4'}")
    print(f"report: {out / 'report.json'}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
