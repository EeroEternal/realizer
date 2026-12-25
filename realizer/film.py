"""Film Studio V2. An explicit, offline-by-default production entry point.

Integrates Issue #11's full closed-loop filmmaking stack:
- Pre-shoot 4-department crew audit (`table_read`)
- Persistent cross-shot `FilmMemory` (character & scene anchors)
- Physical `CameraTrajectory` & `LightingPlan` export per shot
- Backend-agnostic Context IR compilation (`t2va` / `fl2va` / `ref2va` + L3 blend)
- Multi-signal QA (`inspect_clip`, dense optical-flow flicker, cross-cut color, vision)
- Structured condition repair (`plan_structured_repair`), `BudgetLedger`, and before/after proofs
"""

from __future__ import annotations

import argparse
import asyncio
import inspect
import json
import subprocess
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from .cinematography import LightingPlan
from .config import Settings
from .context_ir import compile_project_shot, validate_shot_timing
from .feedback import (
    analyze_take,
    build_before_after_comparison,
    plan_structured_repair,
)
from .film_crew_audit import table_read
from .film_edit import Finish, finish as finish_master
from .film_mix import mix
from .film_previs_bob import find_bob
from .film_previs_bob import render as render_bob_previs
from .film_project import Project, Shot
from .film_review import DIRECTIONS, FrameIssue, build_review_record, grade, review_frames
from .film_wardrobe import inspect_wardrobe
from .film_writer import Production, write_project
from .h3 import H3Error, MockH3, OmniClient, clamp_plan
from .media import MediaError, extract_last_frame, ffmpeg_path
from .memory import FilmMemory
from .studio import ShotQualityReport, inspect_clip
from .world import ShotPlan


def save(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def _extract_first_frame(video_path: Path, out_path: Path) -> Path | None:
    """Extract true frame 0 from a real video clip for cross-cut color continuity checks."""
    if not video_path.is_file() or video_path.suffix.lower() not in {".mp4", ".mov", ".mkv", ".webm"}:
        return None
    if video_path.stat().st_size <= 1024:
        return None
    proc = subprocess.run(
        [
            ffmpeg_path(),
            "-y",
            "-v",
            "error",
            "-i",
            str(video_path),
            "-vf",
            "select=eq(n\\,0)",
            "-frames:v",
            "1",
            str(out_path),
        ],
        capture_output=True,
        check=False,
    )
    return out_path if proc.returncode == 0 and out_path.is_file() else None


def preview(shot: Shot, folder: Path, executable: str, *, engine: str = "auto") -> Path:
    payload = {
        "out": str(folder.resolve()),
        **shot.model_dump(mode="json", include={"camera", "cast", "duration"}),
    }
    job = folder / "previs.json"
    save(job, payload)
    use_bob = engine == "bob" or (
        engine == "auto" and "bob" in Path(executable).name.lower()
    )
    if use_bob:
        return render_bob_previs(payload, executable)
    script = Path(__file__).with_name("film_previs.py")
    if "python" in Path(executable).name.lower():
        cmd = [executable, str(script), str(job)]
    else:
        cmd = [
            executable,
            "-b",
            "--factory-startup",
            "--python-exit-code",
            "1",
            "-P",
            str(script),
            "--",
            str(job),
        ]
    with (folder / "blender.log").open("w") as log:
        subprocess.run(cmd, check=True, stdout=log, stderr=subprocess.STDOUT)
    return folder / "start.png"


async def choose(
    project: Project,
    shot: Shot,
    client: MockH3 | OmniClient,
    plan: ShotPlan,
    folder: Path,
    settings: Settings,
    vision: bool,
    record: dict,
    checkpoint: Callable[[], None],
    wardrobes: dict[str, Path],
    solo: dict[str, Path],
    *,
    shot_index: int = 1,
    memory: FilmMemory | None = None,
    lighting_plan: LightingPlan | None = None,
    prev_scene_frame: Path | None = None,
    flow_qa: bool = True,
    max_warp_error: float = 12.0,
    max_luma_spike: float = 14.0,
    enable_ref2va: bool = True,
    max_per_actor: int | None = None,
) -> ShotQualityReport:
    """Generate each seed once. Only rejected, completed takes trigger structured repair retakes."""
    batch = len(shot.sources) or shot.takes
    best = None
    best_score = -1.0
    for idx in range(batch + shot.retakes):
        if idx >= batch and best is not None:
            break
        name = f"take-{idx + 1:02}"
        take: dict = {"name": name}
        current = plan
        revised_source: dict | None = None
        if idx >= batch:
            rejected = record["takes"][:batch] if idx == batch else record["takes"][-1:]
            source = max(rejected, key=lambda t: t.get("score", -1))
            revised_source = source
            raw_issues = (source.get("review_record") or {}).get("frame_issues") or []
            parsed_issues = [FrameIssue.model_validate(fi) for fi in raw_issues]
            correction = source.get("correction")
            if correction or parsed_issues:
                current, repair_decision = plan_structured_repair(
                    plan,
                    parsed_issues,
                    correction_hint=correction,
                    provider=settings.h3_provider,
                    memory=memory,
                    actor_names=list(shot.cast.keys()),
                    scene_id=shot.scene,
                    max_retakes=shot.retakes,
                    retakes_used=idx - batch,
                    enable_ref2va=enable_ref2va,
                    max_per_actor=max_per_actor,
                )
                if repair_decision.action != "none":
                    take["revised_from"] = source["name"]
                    take["repair"] = repair_decision.model_dump(mode="json")
        record["takes"].append(take)
        if shot.sources:
            clip = shot.sources[idx]
        else:
            seed = record["seed_base"] + idx
            take.update(
                seed=seed,
                status="submitting",
                prompt=current.prompt,
                effective_params={
                    "mode": current.mode,
                    "duration": current.duration,
                    "flow_shift": (
                        current.flow_shift
                        if current.flow_shift is not None
                        else (settings.omni_flow_shift if settings.h3_provider == "omni" else None)
                    ),
                    "text_embed_scale": current.text_embed_scale,
                    "prompt_blend_mode": current.prompt_blend_mode,
                    "reference_count": len(current.reference_images),
                },
            )
            checkpoint()
            try:
                task = await client.create(current, seed=seed)
                take.update(task=task, status="submitted")
                checkpoint()
                info = await client.wait(task)
                if info.audit is not None:
                    take["audit"] = info.audit
                if info.status != "succeeded" or not info.url:
                    raise H3Error(info.error or f"task {task}: {info.status}")
                clip = await client.download(info.url, folder / f"{name}.mp4")
            except H3Error as exc:
                take.update(status="uncertain" if exc.uncertain else "failed", error=str(exc))
                raise
        take.update(path=str(clip), status="reviewing")
        sheet = folder / f"{name}.jpg"
        samples = [] if any(role.wardrobe for role in shot.cast.values()) else None
        try:
            report = await asyncio.to_thread(
                inspect_clip,
                clip,
                name=name,
                contact_sheet_out=sheet,
                anchor_first_frame=current.first_frame,
                min_seam_psnr=settings.seam_psnr_warn,
                allow_silent=True,
                allow_static=shot.allow_static,
                samples_out=samples,
            )
        except (MediaError, OSError, subprocess.CalledProcessError, ValueError) as exc:
            take.update(status="rejected", error=str(exc))
            checkpoint()
            continue
        take["inspection"] = asdict(report)
        failures: list[str] = []
        if shot.max_luma_jump is not None and report.passed:
            jump = report.lighting["max_luma_jump"]
            if jump > shot.max_luma_jump:
                take["correction"] = "lighting"
                failures.append(f"luma jump {jump} above {shot.max_luma_jump}")
        if samples is not None and report.passed:
            take["wardrobe"] = {}
            for number, (actor, role) in enumerate(shot.cast.items(), 1):
                if role.wardrobe:
                    result = inspect_wardrobe(
                        samples,
                        role.wardrobe,
                        folder / f"{name}-costume-{number}.png",
                        wardrobes.get(actor),
                    )
                    take["wardrobe"][actor] = result
                    if not result["passed"]:
                        take["correction"] = "wardrobe"
                        failures.append(
                            f"{actor}: wardrobe match {result['score']} below {role.wardrobe.min_match}"
                        )
        del samples

        opening_frame = (
            await asyncio.to_thread(_extract_first_frame, Path(clip), folder / f"{name}-first.png")
            if prev_scene_frame is not None and report.passed
            else None
        )
        enforce = bool(current.first_frame and (shot.sources or settings.h3_provider != "mock"))
        diagnosis = await asyncio.to_thread(
            analyze_take,
            Path(clip),
            report,
            lighting_plan=lighting_plan,
            prev_scene_frame=prev_scene_frame,
            curr_opening_frame=opening_frame,
            run_flow_qa=flow_qa and not shot.sources,
            max_warp_error=max_warp_error,
            max_luma_spike=max_luma_spike,
            require_seam=enforce,
            seam_db=settings.seam_psnr_warn,
            enforce_flow_gate=bool(flow_qa and settings.h3_provider != "mock" and not shot.sources),
        )
        if diagnosis.flow_qa is not None:
            take["flow_qa"] = diagnosis.flow_qa
        if diagnosis.color_check is not None:
            take["color_continuity"] = diagnosis.color_check
        if diagnosis.suppressed_planned_transitions:
            take["planned_lighting_matches"] = diagnosis.suppressed_planned_transitions
        if diagnosis.failure_notes:
            failures.extend(diagnosis.failure_notes)
        if diagnosis.primary_correction and "correction" not in take:
            take["correction"] = diagnosis.primary_correction

        anchor = Path(current.first_frame) if current.first_frame else None
        review = (
            await review_frames(settings, project, shot, sheet, anchor, solo, current.prompt)
            if vision and report.passed and not failures
            else None
        )
        if review and review.correction in DIRECTIONS:
            take["correction"] = review.correction
        if review and shot.min_identity is not None:
            if review.identity is None or review.identity < shot.min_identity:
                take["correction"] = "identity"
            if review.identity is None:
                failures.append("insufficient facial detail for identity review")
            elif review.identity < shot.min_identity:
                failures.append(f"identity {review.identity} below {shot.min_identity}")
        if review:
            costumes, scene = project.visual_targets(shot)
            for key, refs, fix in (
                ("costume", costumes.values(), "wardrobe"),
                ("setting", [scene] if scene else [], "setting"),
            ):
                minimum = max((r.minimum for r in refs if r.minimum is not None), default=None)
                value = getattr(review, key)
                if minimum is not None and (value is None or value < minimum):
                    take["correction"] = fix
                    failures.append(f"{key} {value if value is not None else 'unverified'} below {minimum:g}")

        graded = grade(
            report,
            review,
            require_seam=enforce,
            seam_db=settings.seam_psnr_warn,
            color_check=diagnosis.color_check,
        )
        take.update(graded)
        take["review"] = "vision" if review else "technical"
        if review:
            take["review_model"] = settings.llm_model
        if failures:
            take["eligible"] = False
            take["notes"].extend(failures)
        if not take["eligible"] or take["score"] < shot.threshold:
            take["eligible"] = False
            take["status"] = "rejected"
            if take["score"] < shot.threshold:
                take["notes"].append(f"below threshold {shot.threshold}")
        else:
            take["status"] = "alternate"
            if take["score"] > best_score:
                best, best_score = (report, take), take["score"]

        before_after = (
            build_before_after_comparison(revised_source, take)
            if revised_source is not None
            else None
        )
        take["review_record"] = build_review_record(
            {"eligible": take["eligible"], "score": take["score"], "scores": take["scores"], "notes": take["notes"]},
            shot_index=shot_index,
            total_frames=max(
                1,
                int(round(max(report.video_duration_s, float(current.duration or shot.duration)) * 24)),
            ),
            frame_issues=diagnosis.frame_issues,
            max_retakes=shot.retakes,
            retakes_used=max(0, idx - batch + (1 if idx >= batch else 0)),
            before_after=before_after,
        )
        checkpoint()
    if best is None:
        raise MediaError(f"{folder.name}: no eligible take, see report.json")
    winner, selected = best
    selected["status"] = "selected"
    record["selected"] = selected["name"]
    for actor, evidence in selected.get("wardrobe", {}).items():
        wardrobes.setdefault(actor, Path(evidence["strip"]))
    if vision and len(shot.cast) == 1 and winner.contact_sheet_path:
        solo.setdefault(next(iter(shot.cast)), Path(winner.contact_sheet_path))
    return winner


async def produce(
    project: Project,
    output: Path,
    settings: Settings,
    *,
    vision: bool = False,
    blender: str | None = None,
    bob: str | None = None,
    reuse: dict[int, dict] | None = None,
    strict_audit: bool = False,
    enable_ref2va: bool = True,
    enable_l3_schedule: bool | None = None,
    flow_qa: bool = True,
    max_warp_error: float = 12.0,
    max_luma_spike: float = 14.0,
    finish_settings: Finish | None = None,
) -> Path:
    provider = settings.h3_provider
    if provider not in ("mock", "omni"):
        raise ValueError("Film Studio V2 supports mock and omni only")
    if blender and bob:
        raise ValueError("choose --bob or --blender, not both")
    if not vision and any(shot.min_identity is not None for shot in project.shots):
        raise ValueError("min_identity requires --vision or --local-vision")
    if not vision:
        for shot in project.shots:
            costumes, scene = project.visual_targets(shot)
            if any(r.minimum is not None for r in [*costumes.values(), scene] if r):
                raise ValueError("fixed reference thresholds require visual review")
    if vision and not settings.llm_vision:
        raise ValueError("vision disabled by settings")
    if vision and not settings.llm_api_key and settings.llm_base_url == Settings().llm_base_url:
        raise ValueError("set REALIZER_LLM_API_KEY or configure a local vision model")
    if not (blender or bob) and any(shot.use_previs for shot in project.shots):
        raise ValueError("use_previs needs --bob or --blender")

    for idx, shot in enumerate(project.shots, 1):
        if shot.sources:
            continue
        eff_dur = clamp_plan(ShotPlan(prompt=shot.prompt, duration=shot.duration), settings).duration
        if eff_dur is not None:
            validate_shot_timing(shot, idx, int(eff_dur))

    audit_report = table_read(project)
    if strict_audit and not audit_report.passed:
        raise ValueError(f"pre-shoot table read failed: {audit_report.summary}")

    output = output.resolve()
    output.mkdir(parents=True, exist_ok=False)
    settings = settings.model_copy(update={"data_dir": str(output / "cache")})
    memory = FilmMemory.from_project(project)
    memory.save(output / "memory.json")

    report = {
        "provider": provider,
        "steps": settings.omni_steps if provider == "omni" else None,
        "flow_shift": settings.omni_flow_shift if provider == "omni" else None,
        "vision_model": settings.llm_model if vision else None,
        "table_read": audit_report.model_dump(mode="json"),
        "memory": memory.summary(),
        "project": project.model_dump(mode="json"),
        "shots": [],
        "status": "running",
    }

    def checkpoint():
        save(output / "report.json", report)

    client = MockH3(settings, delay=0) if provider == "mock" else OmniClient(settings)
    picks = []
    wardrobes: dict[str, Path] = {}
    solo: dict[str, Path] = {}
    anchors = project.anchor_shots()
    state = project.story
    report["story"] = state.model_dump()
    try:
        for i, shot in enumerate(project.shots):
            folder = output / f"shot-{i + 1:03}"
            folder.mkdir()
            if bob:
                stage = preview(shot, folder, bob, engine="bob")
            elif blender:
                stage = preview(shot, folder, blender, engine="blender")
            else:
                stage = None
            source = anchors[i]
            anchor = Path(report["shots"][source - 1]["last_frame"]) if source else shot.first_frame
            if shot.portrait_of is not None:
                anchor = project.actors[shot.portrait_of].portraits[0]
            if shot.use_previs:
                anchor = stage

            use_sched = (
                enable_l3_schedule
                if enable_l3_schedule is not None
                else bool(provider == "omni" and (shot.lighting or shot.subtext or shot.dialogue))
            )
            eff_max_per_actor = 2 if provider == "omni" else 3
            film_ctx = compile_project_shot(
                project,
                i + 1,
                state=state,
                anchor_frame=anchor,
                memory=memory,
                provider=provider,
                settings=settings,
                enable_ref2va=enable_ref2va,
                enable_l3_schedule=use_sched,
                max_per_actor=eff_max_per_actor,
            )
            film_ctx.camera_trajectory.save(folder / "camera_trajectory.json")
            film_ctx.lighting_plan.save(folder / "lighting_plan.json")
            plan = film_ctx.compiled.plan

            prev_scene_frame_str = memory.scenes.latest_frame(shot.scene) if shot.scene else None
            prev_scene_frame = (
                Path(prev_scene_frame_str)
                if prev_scene_frame_str and Path(prev_scene_frame_str).is_file()
                else None
            )

            record = {
                "scene": shot.scene,
                "anchor_shot": source,
                "story_before": state.model_dump(),
                "context_ir": film_ctx.metadata(),
                "plan": plan.model_dump(mode="json"),
                "seed_base": project.seed + 12 * i,
                "takes": [],
                "previs": str(stage) if stage else None,
            }
            if vision:
                record["solo_references"] = {
                    n: str(solo[n])
                    for n in shot.cast
                    if n in solo and not project.actors[n].portraits
                }
            report["shots"].append(record)
            if reuse and i in reuse:
                # Rebuild the timeline from server-owned, already graded takes.
                prior = reuse[i]
                record.update(
                    takes=prior["takes"],
                    selected=prior["selected"],
                    reused=True,
                    seed_base=prior["seed_base"],
                )
                winner = next(t for t in record["takes"] if t["name"] == record["selected"])
                if not winner["eligible"]:
                    raise MediaError("cannot reuse a rejected take")
                pick = ShotQualityReport(**winner["inspection"])
                if vision and len(shot.cast) == 1 and pick.contact_sheet_path:
                    solo.setdefault(next(iter(shot.cast)), Path(pick.contact_sheet_path))
                for actor, evidence in winner.get("wardrobe", {}).items():
                    wardrobes.setdefault(actor, Path(evidence["strip"]))
            else:
                choose_kwargs = {
                    "shot_index": i + 1,
                    "memory": memory,
                    "lighting_plan": film_ctx.lighting_plan,
                    "prev_scene_frame": prev_scene_frame,
                    "flow_qa": flow_qa,
                    "max_warp_error": max_warp_error,
                    "max_luma_spike": max_luma_spike,
                    "enable_ref2va": enable_ref2va,
                    "max_per_actor": eff_max_per_actor,
                }
                sig = inspect.signature(choose)
                accepts_kwargs = any(
                    p.kind == inspect.Parameter.VAR_KEYWORD or p.name == "shot_index"
                    for p in sig.parameters.values()
                )
                pick = await (
                    choose(
                        project,
                        shot,
                        client,
                        plan,
                        folder,
                        settings,
                        vision,
                        record,
                        checkpoint,
                        wardrobes,
                        solo,
                        **choose_kwargs,
                    )
                    if accepts_kwargs
                    else choose(
                        project,
                        shot,
                        client,
                        plan,
                        folder,
                        settings,
                        vision,
                        record,
                        checkpoint,
                        wardrobes,
                        solo,
                    )
                )
            previous = await asyncio.to_thread(
                extract_last_frame, pick.clip_path, folder / "selected-last.jpg"
            )
            record["last_frame"] = str(previous)

            # Update persistent cross-shot Character & Scene Memory from the accepted take.
            selected_take = next(
                (t for t in record["takes"] if t["name"] == record.get("selected")), {}
            )
            id_score = (selected_take.get("scores") or {}).get("identity")
            is_solo = len(shot.cast) == 1
            for actor_name in shot.cast:
                wardrobe_strip = (selected_take.get("wardrobe") or {}).get(actor_name, {}).get("strip")
                memory.characters.record_approved_shot(
                    actor_name,
                    shot_index=i + 1,
                    scene=shot.scene,
                    keyframe=previous,
                    contact_sheet=pick.contact_sheet_path,
                    wardrobe_strip=wardrobe_strip,
                    axis_side=shot.axis_side,
                    gaze=shot.gaze,
                    lighting=shot.lighting,
                    identity_score=id_score if isinstance(id_score, (int, float)) else None,
                    is_solo=is_solo,
                )
            if shot.scene:
                memory.scenes.record_approved_shot(
                    shot.scene,
                    shot_index=i + 1,
                    last_frame=previous,
                    mean_luma=pick.mean_luma,
                    lighting=shot.lighting,
                )
            memory.save(output / "memory.json")
            report["memory"] = memory.summary()

            state = state.advance(shot.updates)
            report["story"] = state.model_dump()
            record["story_after"] = report["story"]
            picks.append(pick)
            checkpoint()
        master = output / "master.mp4"
        report["timeline"] = await asyncio.to_thread(mix, project, picks, master)
        final = await asyncio.to_thread(
            inspect_clip,
            master,
            name="master",
            contact_sheet_out=output / "master.jpg",
            allow_static=True,
        )
        report["master"] = asdict(final)
        if not final.passed or abs(final.video_duration_s - report["timeline"]["frames"] / 24) > 1 / 24:
            raise MediaError("master validation failed")
        if finish_settings is not None:
            final_dir = output / "final"
            final_dir.mkdir(exist_ok=True)
            finished = await asyncio.to_thread(finish_master, master, final_dir, report, finish_settings)
            report["finish"] = finished
        report["status"] = "complete"
        return master
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        checkpoint()
        await client.aclose()


def main() -> int:
    cli = argparse.ArgumentParser(description=__doc__)
    source = cli.add_mutually_exclusive_group(required=True)
    source.add_argument("project", type=Path, nargs="?")
    source.add_argument("--idea", help="write a new project from a premise")
    cli.add_argument(
        "--writer",
        choices=["local", "cpu", "configured"],
        help="local port 18084 (default), CPU port 18085 or configured LLM",
    )
    cli.add_argument("--shots", type=int, help="number of scripted shots (default 4)")
    cli.add_argument("--duration", type=int, help="seconds per generated shot")
    cli.add_argument("--takes", type=int, help="initial candidates per shot (default 1)")
    cli.add_argument("--retakes", type=int, help="maximum extra attempts per shot (default 1)")
    cli.add_argument("--out", type=Path, required=True, help="new output directory")
    cli.add_argument("--provider", choices=["mock", "omni"], default="mock")
    cli.add_argument(
        "--strict-audit",
        action="store_true",
        help="fail before rendering if pre-shoot 4-department table read reports errors",
    )
    cli.add_argument(
        "--no-flow-qa",
        action="store_true",
        help="disable dense optical-flow flicker QA during take selection",
    )
    cli.add_argument(
        "--finish",
        action="store_true",
        help="automatically run P0 cinema finishing (smart trim, J/L cuts, film grade, titles)",
    )
    reviewers = cli.add_mutually_exclusive_group()
    reviewers.add_argument(
        "--local-vision", action="store_true", help="review via realizer-vision on loopback port 18084"
    )
    reviewers.add_argument(
        "--vision", action="store_true", help="send references and sheets to configured LLM"
    )
    previs_exec = cli.add_mutually_exclusive_group()
    previs_exec.add_argument(
        "--bob",
        nargs="?",
        const="auto",
        help="Bob executable for 3D previs (auto-detected if omitted)",
    )
    previs_exec.add_argument("--blender", help="Blender executable or Python with bpy installed")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--previs-only", action="store_true")
    mode.add_argument(
        "--plan-only", action="store_true", help="validate and export story without filming"
    )
    args = cli.parse_args()
    limits = {
        key: getattr(args, key) for key in Production.model_fields if getattr(args, key) is not None
    }
    if args.idea is not None:
        if args.out.exists():
            cli.error("output directory already exists")
        try:
            budget = Production(**limits)
            if args.writer == "configured":
                writer = Settings.from_env()
                if not writer.llm_api_key and writer.llm_base_url == Settings().llm_base_url:
                    cli.error("configure an LLM endpoint or API key for --writer configured")
            else:
                cpu = args.writer == "cpu"
                writer = Settings(
                    llm_base_url=f"http://127.0.0.1:{18085 if cpu else 18084}/v1",
                    llm_model="realizer-writer" if cpu else "realizer-vision",
                    llm_timeout=240,
                )
            script, project = asyncio.run(
                write_project(
                    args.idea, budget, writer, structured=args.writer in (None, "local", "cpu")
                )
            )
        except (ValueError, RuntimeError) as exc:
            cli.error(str(exc))
        args.out.mkdir(parents=True, exist_ok=False)
        save(
            args.out / "brief.json",
            {"idea": args.idea, "writer": writer.llm_model, "limits": budget.model_dump()},
        )
        save(args.out / "screenplay.json", script.model_dump(mode="json"))
        save(args.out / "project.json", project.model_dump(mode="json", exclude_defaults=True))
        outline = project.outline()
        save(args.out / "outline.json", outline)
        print(args.out / "project.json")
        print(
            f"Maximum video requests: {sum(s['max_generations'] for s in outline['shots'])}", flush=True
        )
        if args.plan_only:
            return 0
        args.out = args.out / "film"
    else:
        if args.writer or limits:
            cli.error("writer and shot options require --idea")
        project = Project.load(args.project)
    if args.plan_only:
        args.out.mkdir(parents=True, exist_ok=False)
        save(args.out / "outline.json", project.outline())
        if args.strict_audit:
            save(args.out / "table_read.json", table_read(project).model_dump(mode="json"))
        print(args.out / "outline.json")
    elif args.previs_only:
        args.out.mkdir(parents=True, exist_ok=False)
        if args.bob:
            executable, engine = args.bob, "bob"
        elif args.blender:
            executable, engine = args.blender, "blender"
        else:
            try:
                executable, engine = find_bob(), "bob"
            except FileNotFoundError:
                executable, engine = "blender", "blender"
        for i, shot in enumerate(project.shots, 1):
            folder = args.out / f"shot-{i:03}"
            folder.mkdir()
            print(preview(shot, folder, executable, engine=engine))
    else:
        settings = Settings.from_env() if args.vision or args.provider == "omni" else Settings()
        if args.local_vision:
            settings = settings.model_copy(
                update={
                    "llm_base_url": "http://127.0.0.1:18084/v1",
                    "llm_model": "realizer-vision",
                    "llm_api_key": "",
                    "llm_reasoning_effort": "",
                    "llm_timeout": 180,
                }
            )
        settings.h3_provider = args.provider
        finish_cfg = (
            Finish(smart_trim=True, j_l_cut_s=-0.4, film_grain=6.0, halation=True)
            if args.finish
            else None
        )
        print(
            asyncio.run(
                produce(
                    project,
                    args.out,
                    settings,
                    vision=args.vision or args.local_vision,
                    blender=args.blender,
                    bob=args.bob,
                    strict_audit=args.strict_audit,
                    flow_qa=not args.no_flow_qa,
                    finish_settings=finish_cfg,
                )
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
