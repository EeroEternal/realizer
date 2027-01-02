"""Film Studio V2. An explicit, offline-by-default production entry point."""

from __future__ import annotations

import argparse
import asyncio
import hashlib
import json
import subprocess
from collections.abc import Callable
from dataclasses import asdict
from pathlib import Path

from .config import Settings
from .context_ir import compile_project_shot
from .feedback import (
    BudgetGuard,
    FailureDiagnosis,
    analyze_take_failure,
    apply_repair_to_plan,
    build_repair_plan,
    build_strategy_policy,
    compute_strategy_diff,
    strategy_signature,
    summarize_before_after,
)
from .film_crew_audit import table_read
from .film_mix import mix
from .film_previs_bob import find_bob, join_previews
from .film_previs_bob import render as render_bob_previs
from .film_previs_world import WorldShot, prepare_world, record_shot
from .film_project import PrevisWorld, Project, Shot
from .film_review import (
    DIRECTIONS,
    FrameIssue,
    build_review_record,
    color_continuity_check,
    grade,
    optical_flow_flicker_check,
    review_frames,
)
from .film_router import production_route
from .film_wardrobe import inspect_wardrobe
from .film_writer import Production, write_project
from .h3 import (
    H3Client,
    H3Error,
    MockH3,
    OmniClient,
    SandArkClient,
    is_local_sand,
)
from .media import MediaError, extract_first_frame, extract_last_frame
from .memory import FilmMemory
from .studio import ShotQualityReport, inspect_clip
from .world import ShotPlan


def save(path: Path, payload: dict) -> None:
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(payload, ensure_ascii=False, indent=2, allow_nan=False), encoding="utf8")
    tmp.replace(path)


def preview(shot: Shot, folder: Path, executable: str, *, engine: str = "auto",
            world_shot: WorldShot | None = None, video: bool = False, fps: int = 24, fast: bool = False) -> Path:
    payload = {
        "out": str(folder.resolve()),
        **shot.model_dump(mode="json", include={"camera", "cast", "duration"}),
    }
    job = folder / "previs.json"
    use_bob = engine == "bob" or (
        engine == "auto" and "bob" in Path(executable).name.lower()
    )
    for name, role in payload["cast"].items():
        if world_shot:
            role.update(world_shot.cast[name])
        elif role["start"] is None:
            role["start"] = [0, 0, 0]
    if use_bob:
        payload.update(stage=world_shot.stage if world_shot else {}, video=video, fps=fps, fast=fast)
    save(job, payload)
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


async def _evaluate_take(
    *,
    project: Project,
    shot: Shot,
    plan: ShotPlan,
    folder: Path,
    settings: Settings,
    vision: bool,
    take: dict,
    clip: Path,
    name: str,
    shot_index: int,
    total_frames: int,
    prev_scene_frame: Path | None,
    wardrobes: dict[str, Path],
    solo: dict[str, Path],
    auto_flow_qa: bool,
    repair_source: dict | None,
    active_repair: object | None,
    retakes_used_for_record: int,
) -> ShotQualityReport | None:
    """Inspect, run QA probes, grade, diagnose, and package one completed take."""
    take.update(path=str(clip), status="reviewing")
    sheet = folder / f"{name}.jpg"
    local_model = project.actors[next(iter(shot.cast))].identity_model if len(shot.cast) == 1 else None
    samples = [] if local_model or any(role.wardrobe for role in shot.cast.values()) else None
    try:
        report = await asyncio.to_thread(
            inspect_clip,
            clip,
            name=name,
            contact_sheet_out=sheet,
            anchor_first_frame=plan.first_frame,
            min_seam_psnr=settings.seam_psnr_warn,
            allow_silent=True,
            allow_static=shot.allow_static,
            samples_out=samples,
        )
    except (MediaError, OSError, subprocess.CalledProcessError, ValueError) as exc:
        take.update(status="rejected", error=str(exc))
        return None
    take["inspection"] = asdict(report)
    failures = []
    if shot.max_luma_jump is not None and report.passed:
        jump = report.lighting["max_luma_jump"]
        if jump > shot.max_luma_jump:
            take["correction"] = "lighting"
            failures.append(f"luma jump {jump} above {shot.max_luma_jump}")
    flow_res = None
    if (
        (shot.max_warp_error is not None or auto_flow_qa)
        and report.passed
        and Path(clip).is_file()
        and Path(clip).stat().st_size > 1000
    ):
        warp_limit = shot.max_warp_error if shot.max_warp_error is not None else 12.0
        flow_res = await asyncio.to_thread(
            optical_flow_flicker_check,
            Path(clip),
            max_warp_error=warp_limit,
        )
        take["optical_flow"] = {
            "passed": flow_res["passed"],
            "mean_warp_error": flow_res["mean_warp_error"],
            "max_luma_spike": flow_res["max_luma_spike"],
            "method": flow_res["method"],
            "issue_count": len(flow_res["frame_issues"]),
        }
        if not flow_res["passed"]:
            first_fi = flow_res["frame_issues"][0] if flow_res["frame_issues"] else None
            take.setdefault("correction", (first_fi.correction if first_fi else None) or "physics")
            failures.append(
                f"optical flow flicker: warp_err={flow_res['mean_warp_error']} "
                f"(limit {warp_limit}), luma_spike={flow_res['max_luma_spike']}"
            )
    color_res = None
    if (
        prev_scene_frame is not None
        and report.passed
        and (shot.check_color_continuity or settings.h3_provider == "omni")
    ):
        if Path(clip).is_file() and Path(clip).stat().st_size > 1000:
            try:
                first_still = folder / f"{name}-first.jpg"
                await asyncio.to_thread(extract_first_frame, clip, first_still)
                color_res = await asyncio.to_thread(
                    color_continuity_check, prev_scene_frame, first_still
                )
                take["color_continuity"] = color_res
                if shot.check_color_continuity and not color_res["passed"]:
                    take.setdefault("correction", "color_match")
                    failures.extend(color_res["notes"])
            except Exception as exc:
                color_res = {
                    "passed": False,
                    "unverified": True,
                    "error": str(exc),
                    "correction": "color_match",
                    "notes": [f"color continuity check failed: {exc}"],
                }
                take["color_continuity"] = color_res
                if shot.check_color_continuity:
                    take.setdefault("correction", "color_match")
                    failures.append(f"color continuity unverified: {exc}")
        elif shot.check_color_continuity:
            color_res = {
                "passed": False,
                "unverified": True,
                "error": f"clip unavailable for color continuity check: {clip}",
                "correction": "color_match",
                "notes": [f"color continuity unverified: clip unavailable ({clip})"],
            }
            take["color_continuity"] = color_res
            take.setdefault("correction", "color_match")
            failures.append(f"color continuity unverified: clip unavailable ({clip})")
    if shot.max_face_ratio_error is not None and report.passed:
        from .film_face_shape import check_shape

        portrait = project.actors[next(iter(shot.cast))].portraits[0]
        shape = await asyncio.to_thread(check_shape, portrait, clip, shot.max_face_ratio_error)
        take["face_shape"] = shape
        if shape["status"] == "fail":
            failures.append(shape["frame_issues"][0]["evidence"])
            take.setdefault("correction", "identity")
        elif shape["status"] == "unverified":
            # A profile shot supplies no evidence of a distorted face.
            take.setdefault("warnings", []).append("insufficient frontal coverage for face shape QA")
    if settings.gemini_director and not settings.gemini_movie_model:
        raise ValueError("Gemini director requires a review model")
    if settings.gemini_movie_model and report.passed:
        from .film_gemini import review_take

        verdict = await asyncio.to_thread(
            review_take, clip, shot.prompt, settings.gemini_movie_model
        )
        take["gemini_movie"] = verdict
        if settings.gemini_director and verdict["status"] == "unverified":
            raise MediaError("Gemini review unavailable. Resume to review the same clip.")
        if verdict["status"] != "no_findings":
            take.setdefault("warnings", []).append(f"Gemini movie QA: {verdict['status']}")
    if shot.profile_walk_qa and report.passed:
        from .film_motion_qa import inspect_walk

        expected = "manual"
        if shot.camera.path == "track":
            expected = "right" if shot.camera.travel_m > 0 else "left"
        walk = await asyncio.to_thread(inspect_walk, clip, expected)
        take["profile_walk_qa"] = walk
        if walk["status"] != "clear":
            take.setdefault("warnings", []).append(f"profile walk QA: {walk['status']}")
    if shot.acting_qa and report.passed:
        from .film_acting_qa import inspect_acting

        acting = await asyncio.to_thread(
            inspect_acting, clip, shot.acting_qa, has_audio=report.audio_duration_s > 0
        )
        take["acting_qa"] = acting
        if acting["status"] == "fail":
            failures.append(acting["frame_issues"][0]["evidence"])
            take.setdefault("correction", "acting")
        elif acting["status"] == "review":
            take.setdefault("warnings", []).append(
                f"review estimated audio lag of {acting['audio_lag_ms']} ms"
            )
        elif acting["status"] == "unverified":
            take.setdefault("warnings", []).append("insufficient evidence for acting QA")
    if local_model and samples and report.passed:
        from .film_identity import check_identity

        result = await asyncio.to_thread(check_identity, local_model, samples)
        take["local_identity"] = result
        if shot.min_local_identity is not None and (
            result["score"] is None or result["score"] < shot.min_local_identity
        ):
            failures.append("local actor appearance is unclear or below threshold")
            take["correction"] = "identity"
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
    director_issues = []
    if settings.gemini_director and report.passed:
        from .film_director_qa import director_issues as collect_issues

        director_issues = collect_issues(take, total_frames)
        if director_issues:
            failures.extend(issue.evidence for issue in director_issues)
            take.setdefault("correction", director_issues[0].correction)
    del samples
    anchor = Path(plan.first_frame) if plan.first_frame else None
    review = (
        await review_frames(settings, project, shot, sheet, anchor, solo, plan.prompt)
        if vision and report.passed and not failures
        else None
    )
    enforce = bool(anchor and (shot.sources or settings.h3_provider != "mock"))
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
        color_check=color_res if shot.check_color_continuity else None,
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

    diagnosis = analyze_take_failure(
        shot_index=shot_index,
        take_name=name,
        report=report,
        graded=graded,
        total_frames=total_frames,
        eligible=bool(take["eligible"]),
        flow_check=flow_res,
        shape_check=take.get("face_shape"),
        acting_check=take.get("acting_qa"),
        director_issues=director_issues,
        color_check=color_res,
        wardrobe_results=take.get("wardrobe"),
        vision=review,
        failures=failures,
        explicit_correction=take.get("correction"),
        max_luma_jump=shot.max_luma_jump,
        seam_psnr_threshold=settings.seam_psnr_warn if enforce else None,
    )
    take["diagnosis"] = diagnosis.model_dump(mode="json")
    before_after = None
    if repair_source is not None:
        before_after = summarize_before_after(
            repair_source,
            take,
            cause=getattr(active_repair, "primary_cause", None),
        )
        take["before_after"] = before_after
    take["review_record"] = build_review_record(
        {"eligible": take["eligible"], "score": take["score"], "scores": take["scores"], "notes": take["notes"]},
        shot_index=shot_index,
        total_frames=total_frames,
        frame_issues=diagnosis.frame_issues,
        max_retakes=shot.retakes,
        retakes_used=retakes_used_for_record,
        before_after=before_after,
    )
    return report


async def choose(
    project: Project,
    shot: Shot,
    client: MockH3 | OmniClient | H3Client,
    plan: ShotPlan,
    folder: Path,
    settings: Settings,
    vision: bool,
    record: dict,
    checkpoint: Callable[[], None],
    wardrobes: dict[str, Path],
    solo: dict[str, Path],
    shot_index: int = 1,
    memory: FilmMemory | None = None,
    auto_flow_qa: bool = False,
    policy=None,
    budget_guard: BudgetGuard | None = None,
    shot_ir=None,
) -> ShotQualityReport:
    """Generate each seed once. Only rejected, completed takes trigger additional attempts."""
    batch = len(shot.sources) or shot.takes
    best = None
    best_score = -1.0
    total_frames = int((plan.duration or shot.duration) * 24)
    prev_scene_frame = memory.scenes.previous_frame_for_scene(shot.scene) if memory else None
    last_plan_used = plan
    last_seed_used = record["seed_base"]

    # Reconcile any pre-existing takes carried over from an interrupted run before resubmitting.
    completed_statuses = {"rejected", "alternate", "selected"}
    for prior_take in record["takes"]:
        st = prior_take.get("status")
        if st in ("submitting", "submitted", "uncertain"):
            task_id = prior_take.get("task")
            if not task_id or not hasattr(client, "query"):
                raise H3Error(
                    f"{folder.name} {prior_take.get('name')}: unreconciled {st} submission; "
                    "resolve before resuming to avoid duplicate GPU work",
                    uncertain=True,
                )
            try:
                info = await client.query(task_id)
            except H3Error as exc:
                raise H3Error(
                    f"{folder.name} {prior_take.get('name')}: cannot reconcile {st} task {task_id} ({exc}); "
                    "refusing to resubmit",
                    uncertain=True,
                ) from exc
            if info.audit is not None:
                prior_take["audit"] = info.audit
            if info.status == "succeeded" and info.url:
                clip = await client.download(info.url, folder / f"{prior_take['name']}.mp4")
                done_before = sum(1 for t in record["takes"] if t is not prior_take and t.get("status") in completed_statuses)
                rep = await _evaluate_take(
                    project=project,
                    shot=shot,
                    plan=plan,
                    folder=folder,
                    settings=settings,
                    vision=vision,
                    take=prior_take,
                    clip=clip,
                    name=prior_take["name"],
                    shot_index=shot_index,
                    total_frames=total_frames,
                    prev_scene_frame=prev_scene_frame,
                    wardrobes=wardrobes,
                    solo=solo,
                    auto_flow_qa=auto_flow_qa,
                    repair_source=None,
                    active_repair=None,
                    retakes_used_for_record=max(0, done_before - batch + (1 if done_before >= batch else 0)),
                )
                if rep is not None and prior_take.get("eligible") and prior_take.get("score", -1) > best_score:
                    best, best_score = (rep, prior_take), prior_take["score"]
                checkpoint()
            elif info.status in ("failed", "cancelled", "expired"):
                prior_take.update(status="failed", error=info.error or f"task {task_id}: {info.status}")
                checkpoint()
            else:
                raise H3Error(
                    f"{folder.name} {prior_take.get('name')}: task {task_id} is still {info.status}; "
                    "wait or reconcile before resuming",
                    uncertain=True,
                )
        elif st == "reviewing":
            clip_str = prior_take.get("path")
            clip = Path(clip_str) if clip_str else (folder / f"{prior_take['name']}.mp4")
            if not clip.is_file():
                task_id = prior_take.get("task")
                if not task_id or not hasattr(client, "query"):
                    raise H3Error(
                        f"{folder.name} {prior_take.get('name')}: interrupted reviewing take is missing its "
                        f"downloaded clip ({clip}); refusing to resubmit blindly",
                        uncertain=True,
                    )
                try:
                    info = await client.query(task_id)
                except H3Error as exc:
                    raise H3Error(
                        f"{folder.name} {prior_take.get('name')}: interrupted reviewing take missing clip and "
                        f"cannot reconcile task {task_id} ({exc}); refusing to resubmit",
                        uncertain=True,
                    ) from exc
                if info.audit is not None:
                    prior_take["audit"] = info.audit
                if info.status == "succeeded" and info.url:
                    clip = await client.download(info.url, folder / f"{prior_take['name']}.mp4")
                elif info.status in ("failed", "cancelled", "expired"):
                    prior_take.update(status="failed", error=info.error or f"task {task_id}: {info.status}")
                    checkpoint()
                    continue
                else:
                    raise H3Error(
                        f"{folder.name} {prior_take.get('name')}: task {task_id} is still {info.status}; "
                        "wait or reconcile before resuming",
                        uncertain=True,
                    )
            done_before = sum(1 for t in record["takes"] if t is not prior_take and t.get("status") in completed_statuses)
            rep = await _evaluate_take(
                project=project,
                shot=shot,
                plan=plan,
                folder=folder,
                settings=settings,
                vision=vision,
                take=prior_take,
                clip=clip,
                name=prior_take["name"],
                shot_index=shot_index,
                total_frames=total_frames,
                prev_scene_frame=prev_scene_frame,
                wardrobes=wardrobes,
                solo=solo,
                auto_flow_qa=auto_flow_qa,
                repair_source=None,
                active_repair=None,
                retakes_used_for_record=max(0, done_before - batch + (1 if done_before >= batch else 0)),
            )
            if rep is not None and prior_take.get("eligible") and prior_take.get("score", -1) > best_score:
                best, best_score = (rep, prior_take), prior_take["score"]
            checkpoint()
        elif st in ("alternate", "selected") and prior_take.get("eligible") and prior_take.get("inspection"):
            take_pos = sum(1 for t in record["takes"] if t is not prior_take and t.get("status") in completed_statuses)
            still_valid = await asyncio.to_thread(
                _revalidate_take_under_current_gates,
                shot_index - 1,
                shot,
                record,
                prior_take,
                provider=settings.h3_provider,
                seam_psnr_warn=settings.seam_psnr_warn,
                auto_flow_qa=auto_flow_qa,
                take_pos=take_pos,
                anchor_override=bool(plan.first_frame),
            )
            if not still_valid:
                checkpoint()
                continue
            prior_rep = ShotQualityReport(**prior_take["inspection"])
            if prior_take.get("score", -1) > best_score:
                best, best_score = (prior_rep, prior_take), prior_take["score"]

    completed_attempts = sum(1 for t in record["takes"] if t.get("status") in completed_statuses)
    next_take_idx = len(record["takes"])
    while completed_attempts < batch + shot.retakes:
        if completed_attempts >= batch and best is not None:
            break
        if shot.sources and next_take_idx >= len(shot.sources):
            break
        name = f"take-{next_take_idx + 1:02}"
        take = {"name": name}
        current = plan
        repair_source: dict | None = None
        active_repair = None
        chosen_seed = record["seed_base"] + next_take_idx
        if budget_guard is not None:
            ok_b, b_reason = budget_guard.check_next_generation(is_retake=completed_attempts >= batch)
            if not ok_b:
                record["stop_reason"] = b_reason
                break
        if completed_attempts >= batch:
            completed_takes = [t for t in record["takes"] if t.get("status") in completed_statuses]
            rejected = completed_takes[:batch] if completed_attempts == batch else completed_takes[-1:]
            source = max(rejected, key=lambda t: t.get("score", -1))
            repair_source = source
            raw_diag = source.get("diagnosis")
            if raw_diag:
                diag = FailureDiagnosis.model_validate(raw_diag)
            else:
                diag = FailureDiagnosis(
                    shot_index=shot_index,
                    take_name=source.get("name", "take-01"),
                    passed=False,
                    primary_cause=source.get("correction"),
                    causes=[source["correction"]] if source.get("correction") else [],
                )
            retakes_used = completed_attempts - batch
            if policy is not None and policy.name != "rule":
                eff_budget = budget_guard or BudgetGuard(
                    max_retakes=shot.retakes,
                    max_total_requests=batch + shot.retakes + 1,
                    retakes_used=retakes_used,
                    requests_used=completed_attempts,
                )
                proposal = await policy.plan_retake(
                    base_plan=plan,
                    last_plan=last_plan_used,
                    last_seed=last_seed_used,
                    next_seed=chosen_seed,
                    diagnosis=diag,
                    history=completed_takes,
                    provider=settings.h3_provider,
                    budget=eff_budget,
                    shot_ir=shot_ir,
                )
                if proposal.stop_recommended:
                    record["stop_reason"] = proposal.stop_reason
                    break
                current = proposal.plan
                if proposal.seed is not None:
                    chosen_seed = proposal.seed
                take["revised_from"] = source["name"]
                take["strategy_source"] = proposal.source
                take["policy_version"] = proposal.policy_version
                take["signature"] = proposal.signature
                take["strategy_diff"] = proposal.diff.model_dump(mode="json") if proposal.diff else None
                take["rationale"] = proposal.rationale
                take["llm_cost_usd"] = proposal.llm_cost_usd
                take["fallback_triggered"] = proposal.fallback_triggered
            else:
                active_repair = build_repair_plan(
                    diag,
                    plan,
                    provider=settings.h3_provider,
                    max_retakes=shot.retakes,
                    retakes_used=retakes_used,
                )
                if active_repair.action == "retake_with_repair" and (
                    active_repair.direction or active_repair.param_adjustments
                ):
                    if settings.gemini_director:
                        from .film_director_qa import preserve_cues

                        active_repair = preserve_cues(active_repair, source, take)
                    current = apply_repair_to_plan(plan, active_repair)
                    take["revised_from"] = source["name"]
                    take["repair_plan"] = active_repair.model_dump(mode="json")
                    take["strategy_diff"] = compute_strategy_diff(
                        last_plan_used,
                        current,
                        before_seed=last_seed_used,
                        after_seed=chosen_seed,
                        expected_improvement=active_repair.rationale,
                    ).model_dump(mode="json")
                    take["signature"] = strategy_signature(current)
        else:
            take["signature"] = strategy_signature(current)
            take["strategy_source"] = current.strategy_source or (policy.name if policy else "rule")
            if current.policy_version:
                take["policy_version"] = current.policy_version
        take["effective_plan"] = current.model_dump(mode="json")
        last_plan_used = current
        last_seed_used = chosen_seed
        record["takes"].append(take)
        if shot.sources:
            clip = shot.sources[next_take_idx]
        else:
            seed = chosen_seed
            take.update(seed=seed, status="submitting", prompt=current.prompt)
            checkpoint()
            try:
                if settings.h3_provider in ("h3", "sand"):
                    take["seed_applied"] = False
                    task = await client.create(current)
                else:
                    task = await client.create(current, seed=seed)
                take.update(task=task, status="submitted")
                checkpoint()
                info = await client.wait(task)
                if info.audit is not None:
                    take["audit"] = info.audit
                if budget_guard is not None:
                    e2e_s = 0.0
                    if info.audit and isinstance(info.audit.get("effective_params"), dict):
                        raw_e2e = info.audit["effective_params"].get("e2e_seconds")
                        if raw_e2e is not None:
                            try:
                                e2e_s = float(raw_e2e)
                            except (TypeError, ValueError):
                                e2e_s = 0.0
                    budget_guard.record_generation(is_retake=completed_attempts >= batch, gpu_seconds=e2e_s)
                if info.status != "succeeded" or not info.url:
                    raise H3Error(info.error or f"task {task}: {info.status}")
                clip = await client.download(info.url, folder / f"{name}.mp4")
            except H3Error as exc:
                take.update(status="uncertain" if exc.uncertain else "failed", error=str(exc))
                raise
        rep = await _evaluate_take(
            project=project,
            shot=shot,
            plan=plan,
            folder=folder,
            settings=settings,
            vision=vision,
            take=take,
            clip=clip,
            name=name,
            shot_index=shot_index,
            total_frames=total_frames,
            prev_scene_frame=prev_scene_frame,
            wardrobes=wardrobes,
            solo=solo,
            auto_flow_qa=auto_flow_qa,
            repair_source=repair_source,
            active_repair=active_repair,
            retakes_used_for_record=max(0, completed_attempts - batch + (1 if completed_attempts >= batch else 0)),
        )
        if rep is not None and take.get("eligible") and take.get("score", -1) > best_score:
            best, best_score = (rep, take), take["score"]
        next_take_idx += 1
        completed_attempts += 1
        checkpoint()
    if best is None:
        raise MediaError(f"{folder.name}: no eligible take, see report.json")
    winner, selected = best
    selected["status"] = "selected"
    record["selected"] = selected["name"]
    if selected.get("before_after"):
        record["before_after"] = selected["before_after"]
    for actor, evidence in selected.get("wardrobe", {}).items():
        wardrobes.setdefault(actor, Path(evidence["strip"]))
    if vision and len(shot.cast) == 1 and winner.contact_sheet_path:
        solo.setdefault(next(iter(shot.cast)), Path(winner.contact_sheet_path))
    return winner


def _shot_matches_prior(
    idx: int,
    prior_project: dict,
    curr_project: dict,
    prior_rec: dict,
    expected_seed_base: int,
) -> bool:
    """Verify shot spec, referenced actor/scene definitions, and seed_base match prior run."""
    prior_shots = prior_project.get("shots") or []
    curr_shots = curr_project.get("shots") or []
    if idx >= len(prior_shots) or idx >= len(curr_shots):
        return False
    if prior_shots[idx] != curr_shots[idx]:
        return False
    if prior_rec.get("seed_base") != expected_seed_base:
        return False
    prior_actors = prior_project.get("actors") or {}
    curr_actors = curr_project.get("actors") or {}
    for actor_name in (curr_shots[idx].get("cast") or {}):
        if prior_actors.get(actor_name) != curr_actors.get(actor_name):
            return False
    scene_id = curr_shots[idx].get("scene")
    if scene_id is not None:
        if (prior_project.get("scenes") or {}).get(scene_id) != (curr_project.get("scenes") or {}).get(scene_id):
            return False
        if (prior_project.get("scene_references") or {}).get(scene_id) != (
            curr_project.get("scene_references") or {}
        ).get(scene_id):
            return False
    return True


def _reject_revalidated_take(
    take: dict,
    *,
    shot_index: int,
    shot: Shot,
    total_frames: int,
    cause: str,
    note: str,
    frame_issues: list[FrameIssue],
    metrics: dict[str, float | None],
    retakes_used: int,
) -> None:
    """Consistently mark a revalidation-failed take rejected across status, diagnosis, and review_record."""
    notes = list(take.get("notes") or [])
    notes.append(note)
    take["eligible"] = False
    take["status"] = "rejected"
    take["correction"] = cause
    take["notes"] = notes
    take["diagnosis"] = FailureDiagnosis(
        shot_index=shot_index,
        take_name=take.get("name", "take-01"),
        passed=False,
        primary_cause=cause,
        causes=[cause],
        frame_issues=frame_issues,
        metrics=metrics,
        summary=f"Shot {shot_index} {take.get('name', 'take-01')}: failed revalidation ({cause})",
    ).model_dump(mode="json")
    take["review_record"] = build_review_record(
        {
            "eligible": False,
            "score": take.get("score"),
            "scores": take.get("scores", {}),
            "notes": notes,
        },
        shot_index=shot_index,
        total_frames=total_frames,
        frame_issues=frame_issues,
        max_retakes=shot.retakes,
        retakes_used=retakes_used,
        before_after=take.get("before_after"),
    )


def _revalidate_take_under_current_gates(
    idx: int,
    shot: Shot,
    rec: dict,
    take: dict,
    *,
    provider: str,
    seam_psnr_warn: float,
    auto_flow_qa: bool,
    take_pos: int = 0,
    anchor_override: bool | None = None,
) -> bool:
    """Enforce current clip-availability, seam_psnr_warn, and auto_flow_qa gates on any eligible take.

    Returns True if the take still satisfies all requested QA gates; otherwise downgrades the
    take in-place to ``rejected`` with consistent ``diagnosis`` and ``review_record``.
    """
    insp = take.get("inspection") or {}
    total_frames = int(((rec.get("plan") or {}).get("duration") or shot.duration) * 24)
    last_f = max(0, total_frames - 1)
    batch = len(shot.sources) or shot.takes
    retakes_used = max(0, take_pos - batch + (1 if take_pos >= batch else 0))

    clip_path_str = insp.get("clip_path")
    clip_path = Path(clip_path_str) if clip_path_str else None
    if clip_path is None or not clip_path.is_file():
        issue = FrameIssue(
            start_frame=0,
            end_frame=last_f,
            dimension="continuity",
            evidence=f"Clip file missing on disk: {clip_path_str}",
            repair_action="Regenerate take cleanly.",
            correction="continuity",
        )
        _reject_revalidated_take(
            take,
            shot_index=idx + 1,
            shot=shot,
            total_frames=total_frames,
            cause="continuity",
            note=f"revalidation failed: clip missing on disk ({clip_path_str})",
            frame_issues=[issue],
            metrics={"score": take.get("score"), "seam_psnr_db": insp.get("seam_psnr_db")},
            retakes_used=retakes_used,
        )
        return False

    anchor_used = (
        anchor_override
        if anchor_override is not None
        else bool((rec.get("plan") or {}).get("first_frame"))
    )
    enforce_seam = anchor_used and (bool(shot.sources) or provider != "mock")
    if enforce_seam:
        seam = insp.get("seam_psnr_db")
        if seam is None or float(seam) < seam_psnr_warn:
            issue = FrameIssue(
                start_frame=0,
                end_frame=min(12, last_f),
                dimension="continuity",
                evidence=f"Opening seam PSNR {seam} dB < {seam_psnr_warn:.1f} dB",
                repair_action="Anchor first frame tightly with blend-mode scheduling (base_weight=0.65).",
                correction="continuity",
            )
            _reject_revalidated_take(
                take,
                shot_index=idx + 1,
                shot=shot,
                total_frames=total_frames,
                cause="continuity",
                note=f"revalidation failed: seam PSNR {seam} below threshold {seam_psnr_warn}",
                frame_issues=[issue],
                metrics={"score": take.get("score"), "seam_psnr_db": float(seam) if seam is not None else None},
                retakes_used=retakes_used,
            )
            return False

    if (auto_flow_qa or shot.max_warp_error is not None) and clip_path.stat().st_size > 1000:
        warp_limit = shot.max_warp_error if shot.max_warp_error is not None else 12.0
        existing_flow = take.get("optical_flow")
        if existing_flow is None:
            flow_res = optical_flow_flicker_check(clip_path, max_warp_error=warp_limit)
            take["optical_flow"] = {
                "passed": flow_res["passed"],
                "mean_warp_error": flow_res["mean_warp_error"],
                "max_luma_spike": flow_res["max_luma_spike"],
                "method": flow_res["method"],
                "issue_count": len(flow_res["frame_issues"]),
            }
            if not flow_res["passed"]:
                first_fi = flow_res["frame_issues"][0] if flow_res["frame_issues"] else None
                cause = (first_fi.correction if first_fi else None) or "physics"
                _reject_revalidated_take(
                    take,
                    shot_index=idx + 1,
                    shot=shot,
                    total_frames=total_frames,
                    cause=cause,
                    note=(
                        f"revalidation failed: optical flow flicker warp_err={flow_res['mean_warp_error']} "
                        f"(limit {warp_limit}), luma_spike={flow_res['max_luma_spike']}"
                    ),
                    frame_issues=flow_res["frame_issues"]
                    or [
                        FrameIssue(
                            start_frame=0,
                            end_frame=last_f,
                            dimension=cause,
                            evidence=f"warp_err={flow_res['mean_warp_error']} > {warp_limit}",
                            repair_action="Stabilize lighting/motion with progressive blend scheduling.",
                            correction=cause,
                        )
                    ],
                    metrics={
                        "score": take.get("score"),
                        "mean_warp_error": flow_res["mean_warp_error"],
                        "max_luma_spike": flow_res["max_luma_spike"],
                    },
                    retakes_used=retakes_used,
                )
                return False
        else:
            mean_we = existing_flow.get("mean_warp_error")
            if not existing_flow.get("passed") or (mean_we is not None and float(mean_we) > warp_limit):
                cause = take.get("correction") if take.get("correction") in DIRECTIONS else "physics"
                issue = FrameIssue(
                    start_frame=0,
                    end_frame=last_f,
                    dimension=cause,
                    evidence=f"Optical flow warp_err={mean_we} exceeds limit {warp_limit}",
                    repair_action="Stabilize motion with blend conditioning and flow_shift=5.5.",
                    correction=cause,
                )
                _reject_revalidated_take(
                    take,
                    shot_index=idx + 1,
                    shot=shot,
                    total_frames=total_frames,
                    cause=cause,
                    note=f"revalidation failed: optical flow warp_err={mean_we} exceeds limit {warp_limit}",
                    frame_issues=[issue],
                    metrics={
                        "score": take.get("score"),
                        "mean_warp_error": float(mean_we) if mean_we is not None else None,
                        "max_luma_spike": existing_flow.get("max_luma_spike"),
                    },
                    retakes_used=retakes_used,
                )
                return False
    return True


def _revalidate_all_eligible_takes(
    idx: int,
    shot: Shot,
    rec: dict,
    *,
    provider: str,
    seam_psnr_warn: float,
    auto_flow_qa: bool,
) -> None:
    """Revalidate every eligible alternate/selected take in a resumed shot record."""
    completed_pos = 0
    for take in rec.get("takes") or []:
        st = take.get("status")
        if st in ("alternate", "selected") and take.get("eligible") and take.get("inspection"):
            _revalidate_take_under_current_gates(
                idx,
                shot,
                rec,
                take,
                provider=provider,
                seam_psnr_warn=seam_psnr_warn,
                auto_flow_qa=auto_flow_qa,
                take_pos=completed_pos,
            )
            completed_pos += 1
        elif st == "rejected":
            completed_pos += 1


def _asset_fingerprint(path_like: str | Path | None) -> dict[str, object] | None:
    """Compute a sanitized, content-based fingerprint for reuse invalidation when assets change."""
    if not path_like:
        return None
    p = Path(str(path_like))
    if not p.is_file():
        return {"name": p.name, "missing": True}
    data = p.read_bytes()
    return {
        "name": p.name,
        "size": len(data),
        "sha256_16": hashlib.sha256(data).hexdigest()[:16],
    }


def _shot_asset_fingerprints(project: Project, shot: Shot) -> dict[str, object]:
    """Fingerprint every referenced visual asset for one shot so asset edits invalidate reuse."""
    fps: dict[str, object] = {}
    if shot.first_frame is not None:
        fps["first_frame"] = _asset_fingerprint(shot.first_frame)
    if shot.last_frame is not None:
        fps["last_frame"] = _asset_fingerprint(shot.last_frame)
    if shot.reference_images:
        fps["reference_images"] = [_asset_fingerprint(r) for r in shot.reference_images]
    actor_fps: dict[str, object] = {}
    for actor_name in sorted(shot.cast):
        actor = project.actors.get(actor_name)
        if actor is None:
            continue
        actor_fps[actor_name] = {
            "portraits": [_asset_fingerprint(p) for p in actor.portraits],
            **({"identity_model": _asset_fingerprint(actor.identity_model)} if actor.identity_model else {}),
            "costume": _asset_fingerprint(actor.costume_reference.image)
            if actor.costume_reference is not None
            else None,
        }
    if actor_fps:
        fps["actors"] = actor_fps
    if shot.scene and shot.scene in project.scene_references:
        fps["scene_ref"] = _asset_fingerprint(project.scene_references[shot.scene].image)
    return fps


def _generation_config(
    settings: Settings,
    *,
    provider: str,
    vision: bool,
    previs_engine: str | None = None,
    lora: str | None = None,
    policy_mode: str = "rule",
) -> dict:
    """Capture all generation parameters that affect rendered video output."""
    return {
        "provider": provider,
        "h3_model": settings.h3_model,
        **({"gemini_director": settings.gemini_movie_model} if settings.gemini_director else {}),
        **({"routes": list(settings.film_backends), "sand_model": settings.sand_model,
            "sand_enhance_prompt": settings.sand_enhance_prompt,
            "local_steps": settings.omni_steps, "local_shift": settings.omni_flow_shift}
           if provider == "auto" else {}),
        "lora": lora,
        "policy_mode": policy_mode,
        "h3_resolution": settings.h3_resolution,
        "h3_ratio": settings.h3_ratio,
        "h3_duration": settings.h3_duration,
        "h3_max_duration": settings.h3_max_duration,
        "h3_audio": bool(settings.h3_audio),
        "steps": settings.omni_steps if provider == "omni" else None,
        "flow_shift": settings.omni_flow_shift if provider == "omni" else None,
        "vision_model": settings.llm_model if vision else None,
        "previs_engine": previs_engine,
    }


_UNCONFIRMED_STATUSES = ("submitting", "submitted", "uncertain", "running", "reviewing")


def _has_unconfirmed_take(rec: dict) -> bool:
    """Return True if a shot record holds any unconfirmed/in-flight task that must not be dropped."""
    for take in rec.get("takes") or []:
        if take.get("status") in _UNCONFIRMED_STATUSES:
            return True
    return False


def _extract_unconfirmed_ledger(shots: list[dict]) -> dict[str, dict]:
    """Extract only unconfirmed/pending takes into a dedicated ledger separated from reusable shots."""
    ledger: dict[str, dict] = {}
    for idx, rec in enumerate(shots):
        if not isinstance(rec, dict):
            continue
        pending = [t for t in (rec.get("takes") or []) if t.get("status") in _UNCONFIRMED_STATUSES]
        if pending:
            ledger[str(idx)] = {
                "shot_index": idx + 1,
                **({"backend": rec["backend"]} if rec.get("backend") else {}),
                "seed_base": rec.get("seed_base"),
                "takes": json.loads(json.dumps(pending)),
            }
    return ledger


def _extract_failed_samples(shots: list[dict]) -> list[dict]:
    """Collect rejected/failed takes separately from approved memory for offline evaluation."""
    samples: list[dict] = []
    for idx, rec in enumerate(shots):
        if not isinstance(rec, dict):
            continue
        for take in rec.get("takes") or []:
            if take.get("status") in ("rejected", "failed"):
                samples.append(
                    {
                        "shot_index": idx + 1,
                        "scene": rec.get("scene"),
                        "take_name": take.get("name"),
                        "seed": take.get("seed"),
                        "status": take.get("status"),
                        "score": take.get("score"),
                        "strategy_source": take.get("strategy_source"),
                        "signature": take.get("signature"),
                        "strategy_diff": take.get("strategy_diff"),
                        "repair_plan": take.get("repair_plan"),
                        "diagnosis": take.get("diagnosis"),
                        "audit": take.get("audit"),
                        "error": take.get("error"),
                    }
                )
    return samples


def _gen_config_matches(prior_cfg: dict | None, expected_cfg: dict) -> bool:
    """Compare generation_config while staying compatible with legacy pre-Phase-3 reports."""
    if not isinstance(prior_cfg, dict):
        return "gemini_director" not in expected_cfg
    if prior_cfg.get("gemini_director") != expected_cfg.get("gemini_director"):
        return False
    for k, exp_v in expected_cfg.items():
        if k in prior_cfg:
            if prior_cfg[k] != exp_v:
                return False
        elif k in ("lora", "policy_mode"):
            # Legacy report omitted lora/policy_mode; only match when current run uses defaults.
            default_v = None if k == "lora" else "rule"
            if exp_v != default_v:
                return False
        else:
            return False
    return True


def _plan_matches_settings(shot: Shot, prior_rec: dict, settings: Settings) -> bool:
    """Verify a prior shot's clamped plan (duration, resolution, ratio) still matches current settings."""
    from .h3 import clamp_plan
    from .world import ShotPlan

    prior_plan = prior_rec.get("plan")
    if not isinstance(prior_plan, dict):
        return True
    mode = prior_plan.get("mode") if prior_plan.get("mode") in ("t2v", "i2v", "r2v") else "t2v"
    expected = clamp_plan(
        ShotPlan(
            prompt=shot.prompt,
            mode=mode,
            duration=shot.duration,
        ),
        settings,
    )
    if prior_plan.get("duration") is not None and int(prior_plan["duration"]) != int(expected.duration):
        return False
    if prior_plan.get("resolution") is not None and prior_plan["resolution"] != expected.resolution:
        return False
    if prior_plan.get("ratio") is not None and prior_plan["ratio"] != expected.ratio:
        return False
    return True


def _load_resumed_state(
    output: Path,
    project: Project,
    settings: Settings,
    *,
    vision: bool,
    auto_flow_qa: bool,
    previs_engine: str | None = None,
    lora: str | None = None,
    policy_mode: str = "rule",
) -> tuple[dict[int, dict], dict[int, dict], dict[int, dict]]:
    """Validate and load reusable completed prefix, first incomplete shot, and any later unconfirmed tasks.

    Reads both `report.json` and the separate `unconfirmed_tasks.json` ledger so unknown-status
    tasks are ALWAYS reconciled even if earlier shots or global settings were invalidated.
    """
    report_path = output / "report.json"
    unconfirmed_path = output / "unconfirmed_tasks.json"
    separate_unconfirmed: dict[int, dict] = {}
    if unconfirmed_path.is_file():
        try:
            raw_ledger = json.loads(unconfirmed_path.read_text(encoding="utf8"))
            if isinstance(raw_ledger, dict):
                for k_str, entry in raw_ledger.items():
                    j = int(k_str)
                    if 0 <= j < len(project.shots) and isinstance(entry, dict) and _has_unconfirmed_take(entry):
                        separate_unconfirmed[j] = json.loads(json.dumps(entry))
        except (OSError, ValueError, TypeError):
            pass

    if not report_path.is_file():
        return {}, {}, separate_unconfirmed
    prior = json.loads(report_path.read_text(encoding="utf8"))
    provider = settings.h3_provider
    expected_steps = settings.omni_steps if provider == "omni" else None
    expected_shift = settings.omni_flow_shift if provider == "omni" else None
    expected_vision = settings.llm_model if vision else None
    expected_gen_cfg = _generation_config(
        settings,
        provider=provider,
        vision=vision,
        previs_engine=previs_engine,
        lora=lora,
        policy_mode=policy_mode,
    )

    prior_shots_list = prior.get("shots") or []

    def _collect_unconfirmed_from(start_idx: int) -> dict[int, dict]:
        tail: dict[int, dict] = {}
        for j in range(start_idx, min(len(prior_shots_list), len(project.shots))):
            later_rec = prior_shots_list[j]
            if isinstance(later_rec, dict) and _has_unconfirmed_take(later_rec):
                tail[j] = json.loads(json.dumps(later_rec))
        for j, sep_rec in separate_unconfirmed.items():
            if j >= start_idx and j not in tail:
                tail[j] = json.loads(json.dumps(sep_rec))
        for pending in tail.values():
            pending.setdefault("backend", prior.get("provider") or provider)
        return tail

    prior_gen_cfg = prior.get("generation_config")
    if (
        prior.get("provider") != provider
        or prior.get("steps") != expected_steps
        or prior.get("flow_shift") != expected_shift
        or prior.get("vision_model") != expected_vision
        or not _gen_config_matches(prior_gen_cfg, expected_gen_cfg)
    ):
        return {}, {}, _collect_unconfirmed_from(0)

    prior_project = prior.get("project") or {}
    # Older reports predate Bob roll and stage layouts. Missing defaults must
    # not invalidate otherwise reusable takes or trigger new provider requests.
    for number, prior_shot in enumerate(prior_project.get("shots", [])):
        if "prop_moves" not in prior_shot and number < len(project.shots):
            # Pre-world reports materialized an omitted start as the origin.
            # Keep Bob-generated anchors conservative: inherited poses may differ.
            if previs_engine != "bob" or not prior_shot.get("use_previs"):
                for actor, role in project.shots[number].cast.items():
                    old = prior_shot.get("cast", {}).get(actor, {})
                    if role.start is None and old.get("start") == [0, 0, 0]:
                        old["start"] = None
        prior_shot.setdefault("prop_moves", {})
        prior_shot.setdefault("prop_drops", {})
        for role in prior_shot.get("cast", {}).values():
            role.setdefault("gait", "walk")
            role.setdefault("carry", None)
            role.setdefault("carry_pose", None)
        if isinstance(prior_shot.get("camera"), dict):
            prior_shot["camera"].setdefault("roll_deg", 0)
    for prior_scene in prior_project.get("scenes", {}).values():
        prior_scene.setdefault("previs_set", {"layout": "auto", "props": {}})
        for prop in prior_scene["previs_set"].get("props", {}).values():
            prop.setdefault("handle", False)
    for actor in prior_project.get("actors", {}).values():
        actor.setdefault("previs_rig", None)
    if prior_project.get("previs_initial"):
        prior_project["previs_initial"].setdefault("rigs", {})
        for scene in prior_project["previs_initial"].get("scenes", {}).values():
            for prop in scene.get("props", {}).values():
                prop.setdefault("handle", False)
    curr_project = project.model_dump(mode="json")
    if (
        prior_project.get("previs_initial") != curr_project.get("previs_initial")
        or prior_project.get("seed") != curr_project.get("seed")
        or prior_project.get("story") != curr_project.get("story")
    ):
        return {}, {}, _collect_unconfirmed_from(0)

    resumed_completed: dict[int, dict] = {}
    resumed_incomplete: dict[int, dict] = {}
    break_idx = len(prior_shots_list)
    for idx, rec in enumerate(prior_shots_list):
        if idx >= len(project.shots):
            break
        expected_seed = project.seed + 12 * idx
        prior_fps = rec.get("asset_fingerprints")
        curr_fps = _shot_asset_fingerprints(project, project.shots[idx])
        assets_ok = True if prior_fps is None else (prior_fps == curr_fps)
        if (
            not _shot_matches_prior(idx, prior_project, curr_project, rec, expected_seed)
            or (provider == "auto" and rec.get("backend") != production_route(
                project.shots[idx], settings.film_backends))
            or not _plan_matches_settings(project.shots[idx], rec, settings.model_copy(
                update={"h3_provider": rec["backend"]}) if provider == "auto" else settings)
            or not assets_ok
        ):
            break_idx = idx
            break
        rec_copy = json.loads(json.dumps(rec))
        selected_name = rec_copy.get("selected")
        takes = rec_copy.get("takes") or []
        if not selected_name:
            if takes:
                _revalidate_all_eligible_takes(
                    idx,
                    project.shots[idx],
                    rec_copy,
                    provider=rec_copy.get("backend", provider),
                    seam_psnr_warn=settings.seam_psnr_warn,
                    auto_flow_qa=auto_flow_qa,
                )
                resumed_incomplete[idx] = rec_copy
            break_idx = idx + 1
            break
        winner = next((t for t in takes if t.get("name") == selected_name), None)
        if not winner or not winner.get("eligible") or not winner.get("inspection"):
            if takes:
                rec_copy.pop("selected", None)
                _revalidate_all_eligible_takes(
                    idx,
                    project.shots[idx],
                    rec_copy,
                    provider=rec_copy.get("backend", provider),
                    seam_psnr_warn=settings.seam_psnr_warn,
                    auto_flow_qa=auto_flow_qa,
                )
                resumed_incomplete[idx] = rec_copy
            break_idx = idx + 1
            break
        clip_path_str = winner["inspection"].get("clip_path")
        clip_path = Path(clip_path_str) if clip_path_str else None
        if clip_path is None or not clip_path.is_file():
            # Preserve any unconfirmed/pending takes on this shot (and scan later shots below).
            if _has_unconfirmed_take(rec_copy):
                rec_copy.pop("selected", None)
                winner["eligible"] = False
                winner["status"] = "rejected"
                resumed_incomplete[idx] = rec_copy
            break_idx = idx + 1
            break
        _revalidate_all_eligible_takes(
            idx,
            project.shots[idx],
            rec_copy,
            provider=rec_copy.get("backend", provider),
            seam_psnr_warn=settings.seam_psnr_warn,
            auto_flow_qa=auto_flow_qa,
        )
        if not winner.get("eligible"):
            rec_copy.pop("selected", None)
            resumed_incomplete[idx] = rec_copy
            break_idx = idx + 1
            break
        resumed_completed[idx] = rec_copy

    unconfirmed_tail = _collect_unconfirmed_from(break_idx)
    return resumed_completed, resumed_incomplete, unconfirmed_tail


async def produce(
    project: Project,
    output: Path,
    settings: Settings,
    *,
    vision: bool = False,
    blender: str | None = None,
    bob: str | None = None,
    previs_video: bool = False,
    previs_fps: int = 24,
    previs_fast: bool = False,
    reuse: dict[int, dict] | None = None,
    strict_audit: bool = False,
    resume: bool = False,
    auto_flow_qa: bool = False,
    policy_mode: str = "rule",
    dry_run: bool = False,
    lora: str | None = None,
    max_gpu_seconds: float | None = None,
    max_total_requests: int | None = None,
    llm_policy_fn=None,
) -> Path:
    provider = settings.h3_provider
    if provider not in ("mock", "omni", "auto"):
        raise ValueError("use --route to explicitly enable external film backends")
    routes = [production_route(s, settings.film_backends) if provider == "auto" else provider
              for s in project.shots]
    if not dry_run:
        required = {p for p, s in zip(routes, project.shots) if not s.sources}
        if "h3" in required and not settings.h3_api_key:
            raise ValueError("MiniMax API key missing for selected shots")
        if "sand" in required and not settings.sand_api_key and not is_local_sand(settings):
            raise ValueError("Sand API key missing for selected shots")
    if previs_video and not bob:
        raise ValueError("previs video requires Bob")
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

    for shot in project.shots:
        if shot.min_local_identity is not None and (
            len(shot.cast) != 1 or not project.actors[next(iter(shot.cast))].identity_model
        ):
            raise ValueError("min_local_identity needs a solo shot and a fitted actor")
    audit_report = table_read(project)
    if strict_audit and not audit_report.passed:
        raise ValueError(f"pre-shoot table read failed: {audit_report.summary}")

    previs_engine = "bob" if bob else ("blender" if blender else None)
    output = output.resolve()
    resumed_reuse: dict[int, dict] = dict(reuse or {})
    resumed_incomplete: dict[int, dict] = {}
    preserved_prior: dict[int, dict] = {}
    if resume and output.exists():
        completed_prefix, incomplete_map, unconfirmed_tail = await asyncio.to_thread(
            _load_resumed_state,
            output,
            project,
            settings,
            vision=vision,
            auto_flow_qa=auto_flow_qa,
            previs_engine=previs_engine,
            lora=lora,
            policy_mode=policy_mode,
        )
        for idx, rec in {**incomplete_map, **unconfirmed_tail}.items():
            if _has_unconfirmed_take(rec) and rec.get("backend", provider) != routes[idx]:
                raise ValueError("resolve the pending task on its original backend before rerouting")
        for idx, rec in completed_prefix.items():
            resumed_reuse.setdefault(idx, rec)
        resumed_incomplete.update(incomplete_map)
        for idx, rec in unconfirmed_tail.items():
            resumed_incomplete.setdefault(idx, rec)
        for idx, rec in completed_prefix.items():
            preserved_prior[idx] = json.loads(json.dumps(rec))
        for idx, rec in incomplete_map.items():
            preserved_prior[idx] = json.loads(json.dumps(rec))
        for idx, rec in unconfirmed_tail.items():
            preserved_prior.setdefault(idx, json.loads(json.dumps(rec)))
        output.mkdir(parents=True, exist_ok=True)
    else:
        output.mkdir(parents=True, exist_ok=False)

    memory_path = output / "memory.json"
    unconfirmed_path = output / "unconfirmed_tasks.json"
    failed_samples_path = output / "failed_samples.json"
    # Always rebuild FilmMemory from the current project and verified selections so
    # stale or invalidated shots from an earlier run can never leak into memory.
    memory = FilmMemory.from_project(project)
    strategy_policy = build_strategy_policy(
        policy_mode, settings, llm_fn=llm_policy_fn
    )
    run_budget = (
        BudgetGuard(
            max_retakes=sum(s.retakes for s in project.shots),
            max_total_requests=max_total_requests
            if max_total_requests is not None
            else max(1, sum((len(s.sources) or s.takes) + s.retakes for s in project.shots)),
            max_gpu_seconds=max_gpu_seconds if max_gpu_seconds is not None else 3600.0,
        )
        if (max_gpu_seconds is not None or max_total_requests is not None or policy_mode != "rule")
        else None
    )

    settings = settings.model_copy(update={"data_dir": str(output / "cache")})
    report = {
        "provider": provider,
        "policy_mode": policy_mode,
        "lora": lora,
        "steps": settings.omni_steps if provider == "omni" else None,
        "flow_shift": settings.omni_flow_shift if provider == "omni" else None,
        "vision_model": settings.llm_model if vision else None,
        "generation_config": _generation_config(
            settings,
            provider=provider,
            vision=vision,
            previs_engine=previs_engine,
            lora=lora,
            policy_mode=policy_mode,
        ),
        "auto_flow_qa": bool(auto_flow_qa),
        "seam_psnr_warn": float(settings.seam_psnr_warn),
        "resumed": bool(resume and (resumed_reuse or resumed_incomplete)),
        "dry_run": bool(dry_run),
        "table_read": audit_report.model_dump(mode="json"),
        "project": project.model_dump(mode="json"),
        "shots": [],
        "status": "dry_run" if dry_run else "running",
    }

    def checkpoint():
        # Preserve unprocessed prior shot selections and pending-task history until
        # recovery reaches them so a second interruption mid-resume loses nothing.
        persisted_shots = list(report["shots"])
        if preserved_prior:
            next_idx = len(persisted_shots)
            for p_idx in sorted(preserved_prior):
                if p_idx >= next_idx:
                    persisted_shots.append(preserved_prior[p_idx])
        save(output / "report.json", {**report, "shots": persisted_shots})
        # Persist unconfirmed tasks and failed samples separately from reusable shots & memory.
        unconfirmed_ledger = _extract_unconfirmed_ledger(persisted_shots)
        if unconfirmed_ledger:
            save(unconfirmed_path, unconfirmed_ledger)
        elif unconfirmed_path.is_file():
            unconfirmed_path.unlink(missing_ok=True)
        failed = _extract_failed_samples(persisted_shots)
        if failed:
            save(failed_samples_path, {"failed_samples": failed})
        memory.save(memory_path)

    if dry_run:
        state = project.story
        anchors = project.anchor_shots()
        planned_shots: list[dict] = []
        dry_budget = run_budget or BudgetGuard(
            max_retakes=sum(s.retakes for s in project.shots),
            max_total_requests=max(1, sum((len(s.sources) or s.takes) + s.retakes for s in project.shots)),
        )
        for i, shot in enumerate(project.shots):
            backend = routes[i]
            shot_settings = settings.model_copy(update={"h3_provider": backend})
            source = anchors[i]
            anchor = shot.first_frame
            if shot.portrait_of is not None:
                anchor = project.actors[shot.portrait_of].portraits[0]
            ir, compiled = compile_project_shot(
                project,
                i + 1,
                provider=backend,
                settings=shot_settings,
                state=state,
                memory=memory,
                anchor_frame=anchor,
                last_frame=shot.last_frame,
                prefer_ref2va=bool(shot.use_ref2va or shot.reference_images or
                                   any(project.actors[name].identity_model for name in shot.cast)),
                prefer_schedule=shot.prefer_schedule,
                preserve_prompt=True,
            )
            proposal = await strategy_policy.plan_initial(
                base_plan=compiled.plan,
                shot_ir=ir,
                provider=backend,
                seed=project.seed + 12 * i,
                budget=dry_budget,
                dry_run=True,
            )
            planned_shots.append(
                {
                    "shot_index": i + 1,
                    "scene": shot.scene,
                    "anchor_shot": source,
                    "backend": backend,
                    "seed_base": project.seed + 12 * i,
                    "asset_fingerprints": _shot_asset_fingerprints(project, shot),
                    "context_ir": ir.model_dump(mode="json"),
                    "compiled_adaptations": compiled.dropped_or_adapted,
                    "fallback_reasons": proposal.fallback_reasons,
                    "proposal": proposal.model_dump(mode="json"),
                    "plan": proposal.plan.model_dump(mode="json"),
                }
            )
            state = state.advance(shot.updates)
        report["shots"] = planned_shots
        report["budget_estimate"] = dry_budget.model_dump(mode="json")
        dry_plan_path = output / "dry_run_plan.json"
        save(dry_plan_path, report)
        checkpoint()
        return dry_plan_path

    clients = {}
    picks = []
    wardrobes, solo = {}, {}
    anchors = project.anchor_shots()
    state = project.story
    report["story"] = state.model_dump()
    try:
        if bob:
            world, steps = prepare_world(project, output, bob, save, previs_fps)
            report["previs_state"] = str(output / "world" / "state.json")
        for i, shot in enumerate(project.shots):
            backend = routes[i]
            shot_settings = settings.model_copy(update={"h3_provider": backend})
            folder = output / f"shot-{i + 1:03}"
            folder.mkdir(exist_ok=resume)
            if bob:
                stage = preview(shot, folder, bob, engine="bob", world_shot=steps[i],
                                video=previs_video, fps=previs_fps, fast=previs_fast)
                record_shot(world, steps[i], folder, save)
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
            ir, compiled = compile_project_shot(
                project,
                i + 1,
                provider=backend,
                settings=shot_settings,
                state=state,
                memory=memory,
                anchor_frame=anchor,
                last_frame=shot.last_frame,
                prefer_ref2va=bool(shot.use_ref2va or shot.reference_images or
                                   any(project.actors[name].identity_model for name in shot.cast)),
                prefer_schedule=shot.prefer_schedule,
                preserve_prompt=True,
            )
            plan = compiled.plan
            initial_proposal = None
            if policy_mode != "rule":
                eff_b = run_budget or BudgetGuard(
                    max_retakes=shot.retakes,
                    max_total_requests=(len(shot.sources) or shot.takes) + shot.retakes + 1,
                )
                initial_proposal = await strategy_policy.plan_initial(
                    base_plan=plan,
                    shot_ir=ir,
                    provider=backend,
                    seed=project.seed + 12 * i,
                    budget=eff_b,
                )
                plan = initial_proposal.plan
            record = {
                "scene": shot.scene,
                "anchor_shot": source,
                "backend": backend,
                "story_before": state.model_dump(),
                "asset_fingerprints": _shot_asset_fingerprints(project, shot),
                "context_ir": ir.model_dump(mode="json"),
                "compiled_adaptations": compiled.dropped_or_adapted,
                "fallback_reasons": (
                    initial_proposal.fallback_reasons if initial_proposal is not None else compiled.fallback_reasons
                ),
                "plan": plan.model_dump(mode="json"),
                "seed_base": project.seed + 12 * i,
                "takes": [],
                "previs": str(stage) if stage else None,
            }
            if previs_video:
                record["previs_video"] = str(folder / "previs.mp4")
            if initial_proposal is not None:
                record["initial_proposal"] = initial_proposal.model_dump(mode="json")
            if vision:
                record["solo_references"] = {n: str(solo[n]) for n in shot.cast if n in solo and not project.actors[n].portraits}
            report["shots"].append(record)
            if resumed_reuse and i in resumed_reuse:
                # Rebuild the timeline from server-owned or resumed, already graded takes.
                prior = resumed_reuse[i]
                record.update(
                    takes=prior["takes"],
                    selected=prior["selected"],
                    reused=True,
                    seed_base=prior["seed_base"],
                )
                if prior.get("before_after"):
                    record["before_after"] = prior["before_after"]
                winner = next(t for t in record["takes"] if t["name"] == record["selected"])
                if not winner["eligible"]:
                    raise MediaError("cannot reuse a rejected take")
                pick = ShotQualityReport(**winner["inspection"])
                if vision and len(shot.cast) == 1 and pick.contact_sheet_path:
                    solo.setdefault(next(iter(shot.cast)), Path(pick.contact_sheet_path))
                for actor, evidence in winner.get("wardrobe", {}).items():
                    wardrobes.setdefault(actor, Path(evidence["strip"]))
            else:
                if i in resumed_incomplete:
                    prior_inc = resumed_incomplete[i]
                    record["takes"] = [dict(t) for t in (prior_inc.get("takes") or [])]
                    if prior_inc.get("seed_base") is not None:
                        record["seed_base"] = prior_inc["seed_base"]
                choose_kwargs: dict[str, object] = {}
                if policy_mode != "rule":
                    choose_kwargs["policy"] = strategy_policy
                    choose_kwargs["shot_ir"] = ir
                if run_budget is not None:
                    choose_kwargs["budget_guard"] = run_budget
                if backend not in clients:
                    factory = {"h3": H3Client, "sand": SandArkClient, "omni": OmniClient}
                    clients[backend] = (MockH3(shot_settings, delay=0) if backend == "mock"
                                        else factory[backend](shot_settings))
                pick = await choose(
                    project,
                    shot,
                    clients[backend],
                    plan,
                    folder,
                    shot_settings,
                    vision,
                    record,
                    checkpoint,
                    wardrobes,
                    solo,
                    i + 1,
                    memory,
                    auto_flow_qa,
                    **choose_kwargs,
                )
            previous = await asyncio.to_thread(
                extract_last_frame, pick.clip_path, folder / "selected-last.jpg"
            )
            record["last_frame"] = str(previous)
            winner_take = next(t for t in record["takes"] if t["name"] == record["selected"])
            winner_wardrobes = {
                actor: Path(ev["strip"])
                for actor, ev in winner_take.get("wardrobe", {}).items()
                if ev.get("strip")
            }
            memory.record_approved_shot(
                i + 1,
                shot,
                contact_sheet=Path(pick.contact_sheet_path) if pick.contact_sheet_path else None,
                last_frame=Path(previous),
                wardrobe_strips=winner_wardrobes or None,
            )
            state = state.advance(shot.updates)
            report["story"] = state.model_dump()
            record["story_after"] = report["story"]
            picks.append(pick)
            checkpoint()
        if previs_video:
            join_previews(output, len(project.shots))
            report["previs_video"] = str(output / "previs.mp4")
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
        report["status"] = "complete"
        return master
    except Exception as exc:
        report.update(status="failed", error=str(exc))
        raise
    finally:
        checkpoint()
        await asyncio.gather(*(client.aclose() for client in clients.values()))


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
    cli.add_argument("--out", type=Path, required=True, help="new output directory (or existing dir with --resume)")
    backends = cli.add_mutually_exclusive_group()
    backends.add_argument("--provider", choices=["mock", "omni"], default="mock")
    backends.add_argument("--route", nargs="+", choices=["h3", "omni", "sand"],
                          help="allow these backends for per-shot routing; external APIs bill on submit")
    cli.add_argument("--resume", action="store_true", help="resume an interrupted film run from report.json & memory.json")
    cli.add_argument("--strict-audit", action="store_true", help="abort before shooting if pre-shoot table_read reports errors")
    cli.add_argument("--flow-qa", action="store_true", help="enable motion-compensated optical-flow flicker gate on all generated takes")
    cli.add_argument("--policy", choices=["default", "rule", "llm"], default="rule", help="diffusion strategy policy: default (Group A), rule (Group B), or llm (Group C)")
    cli.add_argument("--dry-run", action="store_true", help="output validated strategy plans & budget without submitting generations")
    cli.add_argument("--max-gpu-seconds", type=float, default=None, help="hard ceiling on cumulative GPU seconds")
    cli.add_argument(
        "--gemini-movie-check", action="store_true",
        help="send silent visual previews and shot prompts to Gemini for advisory review",
    )
    cli.add_argument(
        "--gemini-director", action="store_true",
        help="send silent previews and briefs to Gemini, reject major findings and repair within the shot retake budget",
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
    cli.add_argument("--previs-state", type=Path, help="start Bob from a previous world/state.json")
    cli.add_argument("--previs-video", action="store_true", help="also render Bob MP4s for each shot and the full timeline")
    cli.add_argument("--previs-fps", type=int, help="Bob video frames per second (1-120, default 24)")
    cli.add_argument("--previs-fast", action="store_true", help="use Bob rasterization for the MP4")
    mode = cli.add_mutually_exclusive_group()
    mode.add_argument("--previs-only", action="store_true")
    mode.add_argument(
        "--plan-only", action="store_true", help="validate and export story without filming"
    )
    args = cli.parse_args()
    if (args.previs_fast or args.previs_fps is not None) and not args.previs_video:
        cli.error("--previs-fast and --previs-fps require --previs-video")
    if args.previs_video or args.previs_state:
        if args.blender or args.plan_only or args.dry_run:
            cli.error("--previs-video and --previs-state require Bob rendering")
        if args.previs_fps is not None and not 1 <= args.previs_fps <= 120:
            cli.error("--previs-fps must be between 1 and 120")
        args.bob = args.bob or "auto"
    initial = PrevisWorld.model_validate_json(args.previs_state.read_bytes()) if args.previs_state else None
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
        if initial is not None:
            project.previs_initial = initial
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
        if initial is not None:
            project.previs_initial = initial
    if args.plan_only:
        args.out.mkdir(parents=True, exist_ok=False)
        save(args.out / "outline.json", project.outline())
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
        if engine == "bob":
            world, steps = prepare_world(project, args.out, executable, save, args.previs_fps or 24)
        for i, shot in enumerate(project.shots, 1):
            folder = args.out / f"shot-{i:03}"
            folder.mkdir()
            print(preview(shot, folder, executable, engine=engine, world_shot=steps[i - 1] if engine == "bob" else None,
                          video=args.previs_video, fps=args.previs_fps or 24, fast=args.previs_fast))
            if engine == "bob":
                record_shot(world, steps[i - 1], folder, save)
        if args.previs_video:
            join_previews(args.out, len(project.shots))
            print(args.out / "previs.mp4")
    else:
        settings = Settings.from_env() if args.vision or args.route or args.provider == "omni" else Settings()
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
        settings.h3_provider = "auto" if args.route else args.provider
        settings.film_backends = tuple(args.route or ())
        if args.gemini_movie_check or args.gemini_director:
            from .film_gemini import configured_model

            settings.gemini_movie_model = configured_model()
            settings.gemini_director = args.gemini_director
        print(
            asyncio.run(
                produce(
                    project,
                    args.out,
                    settings,
                    vision=args.vision or args.local_vision,
                    blender=args.blender,
                    bob=args.bob,
                    previs_video=args.previs_video,
                    previs_fps=args.previs_fps or 24,
                    previs_fast=args.previs_fast,
                    strict_audit=args.strict_audit,
                    resume=args.resume,
                    auto_flow_qa=args.flow_qa,
                    policy_mode=args.policy,
                    dry_run=args.dry_run,
                    max_gpu_seconds=args.max_gpu_seconds,
                )
            )
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
