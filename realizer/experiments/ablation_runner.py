"""Issue #18 Controlled Experiment & Ablation Runner.

Implements the exact Issue #18 experiment protocol:
- 3 scenes (station_turn, lighthouse_beam, cafe_dialogue) x 4 paired seeds x 3 strategies
  (A: default H3, B: fixed rule #17, C: LLM autonomous) = 36 first-take videos (+ equal-budget retakes).
- Pre-declared thresholds, primary metrics, cost ceilings, and degradation limits.
- Identical evaluator across all groups, reporting first-take and equal-budget retake results separately.
- Shuffled anonymous blind evaluation pack + paired comparison + strictly sanitized asset-ID-only logs.
- Additional ablation matrices for Phase 4 (layer sensitivity), Phase 5 (text vs denoise-schedule vs
  video-timeline vs timeline+region), and routing modes (t2v, fl2v, ref2va).
"""

from __future__ import annotations

import argparse
import asyncio
import csv
import json
import platform
import random
import time
from pathlib import Path
from typing import Any, Literal

from pydantic import Field

from ..config import Settings
from ..context_ir.shot_control import (
    BudgetPolicy,
    RegionControl,
    ShotControlPlan,
    TimelineBeat,
)
from ..context_ir.spatiotemporal import compile_video_timeline
from ..feedback.director_policy import (
    BudgetGuard,
    RetakeLoopController,
    build_strategy_policy,
)
from ..feedback.failure_analyzer import FailureDiagnosis, analyze_take_failure
from ..film_project import Spec
from ..film_review import grade, optical_flow_flicker_check
from ..h3 import H3Error, MockH3, OmniClient, clamp_plan
from ..memory.experience_store import ExperienceStore, sanitize_asset_ids
from ..studio import inspect_clip
from ..world import ShotPlan

DEFAULT_SEEDS: tuple[int, ...] = (101, 202, 303, 404)

ISSUE18_SCENES: dict[str, dict[str, Any]] = {
    "station_turn": {
        "label": "雨夜车站转头",
        "duration_s": 6,
        "fps": 24,
        "base_prompt": (
            "[Push in] 85mm cinema lens, lone female courier in dark charcoal raincoat standing on a wet "
            "midnight tram platform, warm golden tram headlights approaching in the rainy background, "
            "she looks along the platform for 2 seconds, hears the tram bell and turns her head 35 degrees "
            "toward the light, then looks calmly toward camera, black raincoat and identity stay stable, "
            "subtle analog film grain, ambient rain and distant tram bell"
        ),
        "early_prompt": (
            "[Push in] 85mm medium close-up composition, female courier in black raincoat on screen left, "
            "rainy midnight tram platform depth, steady camera position"
        ),
        "late_prompt": (
            "subtle 35mm analog film grain, fine rain streaks, crisp black fabric texture, "
            "warm golden tram headlight sweeping across wet background tracks"
        ),
        "constraints": ["保持演员 A 的身份和黑色风衣", "保持摄影机位置"],
        "video_timeline": [
            {"seconds": [0.0, 2.0], "subject": "actor_A", "action": "looks toward the rainy platform"},
            {"seconds": [2.0, 4.0], "subject": "actor_A", "action": "hears tram bell and turns head 35 degrees"},
            {"seconds": [4.0, 6.0], "subject": "actor_A", "action": "looks calmly toward the camera"},
        ],
        "regions": [
            {
                "mask_id": "background_track",
                "condition": "warm golden tram headlights sweeping across rainy background tracks",
                "box": [0.45, 0.15, 0.98, 0.80],
                "exclude": ["actor_A"],
                "exclude_boxes": [[0.12, 0.15, 0.48, 0.95]],
                "feather": 0.08,
                "strength": 0.30,
                "seconds": [2.0, 6.0],
            }
        ],
    },
    "lighthouse_beam": {
        "label": "灯塔扫光",
        "duration_s": 5,
        "fps": 24,
        "base_prompt": (
            "[Static] 35mm wide cinema lens, dark stormy ocean horizon at night with a solitary stone lighthouse "
            "on a rocky headland, the lantern room ignites into warm amber light and sweeps a bright volumetric "
            "beam across the dark waves toward the camera, subtle analog film grain, ocean surf and night wind"
        ),
        "early_prompt": (
            "[Static] 35mm wide locked composition, level ocean horizon, dark stone lighthouse silhouette "
            "on rocky promontory at night, stable framing and sea swell"
        ),
        "late_prompt": (
            "subtle 35mm analog film grain, warm amber lighthouse lantern beam sweeping cleanly across misty "
            "night air and dark ocean waves, subtle natural lens flare, rich shadow detail"
        ),
        "constraints": ["保持地平线水平与机位锁定", "保持灯塔石质结构完整"],
        "video_timeline": [
            {"seconds": [0.0, 1.5], "subject": "lighthouse", "action": "dark silhouette against stormy night waves"},
            {"seconds": [1.5, 3.5], "subject": "lantern", "action": "warm amber beam ignites and sweeps right"},
            {"seconds": [3.5, 5.0], "subject": "beam", "action": "volumetric beam illuminates dark ocean surf"},
        ],
        "regions": [
            {
                "mask_id": "lantern_beam_sky",
                "condition": "warm amber volumetric lighthouse beam sweeping across misty sky",
                "box": [0.30, 0.05, 0.95, 0.55],
                "exclude": ["rocky_foreground"],
                "exclude_boxes": [[0.0, 0.65, 0.55, 1.0]],
                "feather": 0.10,
                "strength": 0.25,
                "seconds": [1.5, 5.0],
            }
        ],
    },
    "cafe_dialogue": {
        "label": "人物对白",
        "duration_s": 5,
        "fps": 24,
        "base_prompt": (
            "[Static] 85mm shallow depth of field close-up inside a quiet rainy night cafe, a young woman in a "
            "dark wool coat sitting by a rain-streaked window with warm tungsten lamp light, she listens intently, "
            "blinks naturally and speaks a calm quiet line with subtle composed expression, soft street bokeh, "
            "subtle analog film grain, quiet cafe room tone and rain on glass"
        ),
        "early_prompt": (
            "[Static] 85mm close-up portrait framing, subject positioned slightly screen left looking gently "
            "toward screen right, rain-streaked cafe window behind, warm tungsten key light"
        ),
        "late_prompt": (
            "subtle 35mm analog film grain, natural eye focus and gentle blink, subtle realistic lip motion and "
            "composed micro-expression, soft warm skin tone, delicate raindrop reflections on glass"
        ),
        "constraints": ["保持人脸身份与深色羊毛大衣稳定", "保持暖色钨丝灯光照与浅景深"],
        "video_timeline": [
            {"seconds": [0.0, 1.8], "subject": "woman", "action": "listens intently with steady gentle eye contact"},
            {"seconds": [1.8, 3.6], "subject": "woman", "action": "blinks naturally and speaks a calm quiet line"},
            {"seconds": [3.6, 5.0], "subject": "woman", "action": "holds composed subtle expression"},
        ],
        "regions": [
            {
                "mask_id": "rain_window_bg",
                "condition": "soft raindrop reflections and warm street bokeh on glass window",
                "box": [0.55, 0.05, 0.98, 0.90],
                "exclude": ["woman"],
                "exclude_boxes": [[0.10, 0.10, 0.58, 0.98]],
                "feather": 0.08,
                "strength": 0.22,
                "seconds": [0.0, 5.0],
            }
        ],
    },
    "alley_umbrella": {
        "label": "雨巷撑伞（Holdout）",
        "duration_s": 5,
        "fps": 24,
        "base_prompt": (
            "[Tracking] 50mm cinema lens, narrow rainy midnight alley with soft cyan and amber shopfront "
            "reflections on wet cobblestones, a woman in a navy trench coat opens a clear umbrella and "
            "takes two calm steps forward past rain puddles, steady face and wardrobe, subtle analog film grain"
        ),
        "early_prompt": (
            "[Tracking] 50mm medium shot in rainy midnight alley, woman in navy trench coat on wet cobblestones, "
            "balanced framing and calm forward tracking motion"
        ),
        "late_prompt": (
            "subtle 35mm analog film grain, fine rain streaks on clear umbrella canopy, soft cyan and amber "
            "puddle reflections, crisp navy trench coat fabric detail"
        ),
        "constraints": ["保持女性身份与藏蓝色风衣", "保持雨巷稳定构图与自然反射"],
        "video_timeline": [
            {"seconds": [0.0, 1.8], "subject": "woman", "action": "raises and opens clear umbrella in rainy alley"},
            {"seconds": [1.8, 3.6], "subject": "woman", "action": "takes calm steps forward past puddles"},
            {"seconds": [3.6, 5.0], "subject": "woman", "action": "continues steadily under warm shopfront glow"},
        ],
        "regions": [],
    },
    "harbor_ferry": {
        "label": "暮色渡轮（Holdout）",
        "duration_s": 5,
        "fps": 24,
        "base_prompt": (
            "[Static] 35mm wide cinema lens, quiet dusk harbor with thin sea mist over dark blue water, "
            "a vintage passenger ferry with warm glowing cabin windows glides slowly from left to right "
            "leaving gentle wake ripples, locked horizon, subtle analog film grain, calm harbor waves"
        ),
        "early_prompt": (
            "[Static] 35mm wide locked harbor horizon at dusk, vintage passenger ferry gliding smoothly "
            "from left to right across dark blue water"
        ),
        "late_prompt": (
            "subtle 35mm analog film grain, warm cabin window reflections rippling on dark water, "
            "soft sea mist atmosphere, clean ferry hull silhouette"
        ),
        "constraints": ["保持地平线水平与机位锁定", "保持渡轮船体与暖色窗灯连贯"],
        "video_timeline": [
            {"seconds": [0.0, 2.0], "subject": "ferry", "action": "enters left harbor water smoothly"},
            {"seconds": [2.0, 5.0], "subject": "ferry", "action": "glides across center leaving soft wake ripples"},
        ],
        "regions": [],
    },
}


class ExperimentThresholds(Spec):
    """Pre-declared acceptance & degradation thresholds fixed BEFORE running experiments."""

    min_pass_score: float = 65.0
    max_warp_error: float = 12.0
    max_luma_spike: float = 14.0
    min_seam_psnr_db: float = 25.0
    max_action_onset_error_s: float = 0.50
    max_crosstalk_ratio: float = 0.35
    max_gpu_seconds_per_shot: float = 180.0
    max_llm_cost_per_shot_usd: float = 0.05
    min_pass_rate_gain_over_rule: float = 0.05
    max_allowed_flicker_regression: float = 1.0


def build_scene_control_plan(
    scene_id: str,
    *,
    first_frame: str | None = None,
    last_frame: str | None = None,
    reference_images: list[str] | None = None,
    max_retakes: int = 2,
) -> ShotControlPlan:
    spec = ISSUE18_SCENES[scene_id]
    beats = [
        TimelineBeat(
            time=tuple(ev["seconds"]),
            action=ev["action"],
            subject=ev.get("subject"),
        )
        for ev in spec["video_timeline"]
    ]
    regions = [
        RegionControl(
            mask_id=r["mask_id"],
            condition=r["condition"],
            box=tuple(r["box"]),
            exclude=list(r.get("exclude") or []),
            feather=float(r.get("feather", 0.08)),
            strength=float(r.get("strength", 0.25)),
            seconds=tuple(r["seconds"]) if r.get("seconds") else None,
        )
        for r in spec["regions"]
    ]
    return ShotControlPlan(
        shot_id=f"EXP_{scene_id}",
        duration=int(spec["duration_s"]),
        fps=int(spec["fps"]),
        scene_setting=spec["label"],
        constraints=list(spec["constraints"]),
        timeline=beats,
        regions=regions,
        budget=BudgetPolicy(max_retakes=max_retakes),
        first_frame=first_frame,
        last_frame=last_frame,
        reference_images=list(reference_images or []),
        preferred_mode="r2v" if reference_images else ("i2v" if (first_frame or last_frame) else "t2v"),
    )


def build_base_shot_plan(
    scene_id: str,
    *,
    route: Literal["t2v", "fl2v", "ref2va"] = "t2v",
    first_frame: str | None = None,
    last_frame: str | None = None,
    reference_images: list[str] | None = None,
    include_rule_schedule: bool = False,
) -> ShotPlan:
    spec = ISSUE18_SCENES[scene_id]
    mode: Literal["t2v", "i2v", "r2v"] = "t2v"
    ff = lf = None
    refs: list[str] = []
    if route == "fl2v" and (first_frame or last_frame):
        mode = "i2v"
        ff = first_frame
        lf = last_frame
    elif route == "ref2va" and reference_images:
        mode = "r2v"
        refs = list(reference_images)

    schedule = []
    blend_mode = None
    base_weight = None
    if include_rule_schedule:
        schedule = [
            {"start": 0.0, "end": 0.45, "weight": 1.0, "prompt": spec["early_prompt"]},
            {"start": 0.45, "end": 1.0, "weight": 1.0, "prompt": spec["late_prompt"]},
        ]
        blend_mode = "blend"
        base_weight = 0.5

    return ShotPlan(
        prompt=spec["base_prompt"],
        mode=mode,
        first_frame=ff,
        last_frame=lf,
        reference_images=refs,
        duration=int(spec["duration_s"]),
        prompt_schedule=schedule,
        prompt_blend_mode=blend_mode,
        prompt_base_weight=base_weight,
        hard_cut=ff is None,
    )


def build_round1_matrix(
    *,
    scenes: tuple[str, ...] = ("station_turn", "lighthouse_beam", "cafe_dialogue"),
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    groups: tuple[str, ...] = ("A_default", "B_fixed_rule", "C_llm_autonomous"),
    route: Literal["t2v", "fl2v", "ref2va"] = "t2v",
    anchors_dir: Path | None = None,
    max_retakes: int = 2,
) -> list[dict[str, Any]]:
    """Build the canonical 3 scenes x 4 seeds x 3 strategies = 36 first-take experiment matrix."""
    group_to_policy = {
        "A_default": "default",
        "B_fixed_rule": "rule",
        "C_llm_autonomous": "llm",
    }
    matrix: list[dict[str, Any]] = []
    for scene_id in scenes:
        ff = None
        if route == "fl2v" and anchors_dir is not None:
            cand = anchors_dir / f"{scene_id}_anchor.png"
            if cand.is_file():
                ff = str(cand)
        refs: list[str] = []
        if route == "ref2va" and anchors_dir is not None:
            cand = anchors_dir / f"{scene_id}_anchor.png"
            if cand.is_file():
                refs = [str(cand)]
        for seed in seeds:
            for group in groups:
                policy_mode = group_to_policy[group]
                matrix.append(
                    {
                        "run_id": f"{scene_id}__s{seed}__{group}",
                        "scene_id": scene_id,
                        "scene_label": ISSUE18_SCENES[scene_id]["label"],
                        "seed": seed,
                        "group": group,
                        "policy_mode": policy_mode,
                        "route": route,
                        "first_frame": ff,
                        "reference_images": refs,
                        "max_retakes": max_retakes,
                        "diffusion_only": True,
                    }
                )
    return matrix


def build_spatiotemporal_matrix(
    *,
    scene_id: str = "station_turn",
    seeds: tuple[int, ...] = (101, 202),
) -> list[dict[str, Any]]:
    """Phase 5 ablation: text-only vs denoise-schedule vs video-timeline vs timeline+region."""
    spec = ISSUE18_SCENES[scene_id]
    compiled_tl = compile_video_timeline(
        spec["video_timeline"], duration_s=float(spec["duration_s"]), fps=int(spec["fps"])
    )
    configs = [
        ("P5_text_only", False, False, False),
        ("P5_denoise_schedule", True, False, False),
        ("P5_video_timeline", False, True, False),
        ("P5_timeline_and_region", True, True, True),
    ]
    rows: list[dict[str, Any]] = []
    for seed in seeds:
        for variant, use_sched, use_tl, use_reg in configs:
            plan = build_base_shot_plan(scene_id, include_rule_schedule=use_sched).model_copy(
                update={
                    "enable_video_timeline": use_tl,
                    "video_timeline": compiled_tl if use_tl else [],
                    "enable_spatial_regions": use_reg,
                    "spatial_regions": list(spec["regions"]) if use_reg else [],
                    "prompt_blend_curve": "cosine" if use_sched else None,
                    "flow_shift": 5.5 if (use_sched or use_tl or use_reg) else None,
                }
            )
            rows.append(
                {
                    "run_id": f"{scene_id}__s{seed}__{variant}",
                    "scene_id": scene_id,
                    "seed": seed,
                    "variant": variant,
                    "plan": plan.model_dump(mode="json"),
                }
            )
    return rows


def build_blind_pack(
    entries: list[dict[str, Any]],
    out_dir: Path,
    *,
    shuffle_seed: int = 20261226,
) -> dict[str, Any]:
    """Generate a shuffled anonymous blind evaluation pack (manifest, hidden key, CSV sheet)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(shuffle_seed)
    items = list(entries)
    rng.shuffle(items)

    manifest: list[dict[str, Any]] = []
    key: list[dict[str, Any]] = []
    for idx, item in enumerate(items, 1):
        blind_id = f"BLIND_{idx:03d}"
        manifest.append(
            {
                "blind_id": blind_id,
                "scene_id": item["scene_id"],
                "clip_name": f"{blind_id}.mp4",
                "asset_ids": sanitize_asset_ids(item.get("asset_ids")),
            }
        )
        key.append(
            {
                "blind_id": blind_id,
                "run_id": item["run_id"],
                "scene_id": item["scene_id"],
                "seed": item["seed"],
                "group": item["group"],
                "first_take_score": item.get("first_take_score"),
                "final_score": item.get("final_score"),
                "approved": item.get("approved"),
            }
        )

    (out_dir / "blind_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "blind_key.json").write_text(
        json.dumps(key, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    with (out_dir / "blind_rating_sheet.csv").open("w", newline="", encoding="utf-8") as fh:
        writer = csv.writer(fh)
        writer.writerow(
            [
                "blind_id",
                "scene_id",
                "action_timing_1_5",
                "identity_stability_1_5",
                "flicker_cleanliness_1_5",
                "region_isolation_1_5",
                "overall_preference_1_5",
                "notes",
            ]
        )
        for m in manifest:
            writer.writerow([m["blind_id"], m["scene_id"], "", "", "", "", "", ""])

    return {
        "count": len(manifest),
        "manifest_path": str(out_dir / "blind_manifest.json"),
        "key_path": str(out_dir / "blind_key.json"),
        "rating_sheet_path": str(out_dir / "blind_rating_sheet.csv"),
    }


def summarize_paired_results(
    runs: list[dict[str, Any]],
    *,
    thresholds: ExperimentThresholds | None = None,
) -> dict[str, Any]:
    """Summarize first-take and equal-budget retake results by strategy group + paired comparisons."""
    th = thresholds or ExperimentThresholds()
    by_group: dict[str, list[dict[str, Any]]] = {}
    for r in runs:
        by_group.setdefault(str(r["group"]), []).append(r)

    group_stats: dict[str, dict[str, Any]] = {}
    for g, items in sorted(by_group.items()):
        n = max(1, len(items))
        ft_pass = sum(1 for x in items if x.get("first_take_eligible"))
        final_pass = sum(1 for x in items if x.get("approved"))
        ft_scores = [float(x["first_take_score"]) for x in items if x.get("first_take_score") is not None]
        fn_scores = [float(x["final_score"]) for x in items if x.get("final_score") is not None]
        warps = [float(x["final_warp_error"]) for x in items if x.get("final_warp_error") is not None]
        lumas = [float(x["final_luma_spike"]) for x in items if x.get("final_luma_spike") is not None]
        seams = [float(x["final_seam_psnr_db"]) for x in items if x.get("final_seam_psnr_db") is not None]
        gpu_s = sum(float(x.get("total_gpu_seconds", 0.0)) for x in items)
        llm_usd = sum(float(x.get("total_llm_cost_usd", 0.0)) for x in items)
        prompt_toks = sum(int(x.get("total_llm_prompt_tokens", 0)) for x in items)
        comp_toks = sum(int(x.get("total_llm_completion_tokens", 0)) for x in items)
        reason_toks = sum(int(x.get("total_llm_reasoning_tokens", 0)) for x in items)
        total_toks = sum(int(x.get("total_llm_total_tokens", 0)) for x in items)
        direct_calls = sum(int(x.get("llm_direct_calls", 0)) for x in items)
        fb_calls = sum(int(x.get("llm_fallback_calls", 0)) for x in items)
        retakes = sum(int(x.get("retakes_used", 0)) for x in items)
        group_stats[g] = {
            "runs": len(items),
            "first_take_pass_count": ft_pass,
            "first_take_pass_rate": round(ft_pass / n, 4),
            "final_pass_count": final_pass,
            "final_pass_rate": round(final_pass / n, 4),
            "mean_first_take_score": round(sum(ft_scores) / len(ft_scores), 2) if ft_scores else None,
            "mean_final_score": round(sum(fn_scores) / len(fn_scores), 2) if fn_scores else None,
            "mean_warp_error": round(sum(warps) / len(warps), 3) if warps else None,
            "mean_luma_spike": round(sum(lumas) / len(lumas), 3) if lumas else None,
            "mean_seam_psnr_db": round(sum(seams) / len(seams), 2) if seams else None,
            "avg_retakes": round(retakes / n, 3),
            "total_gpu_seconds": round(gpu_s, 3),
            "gpu_seconds_per_approved": round(gpu_s / max(1, final_pass), 3),
            "total_llm_cost_usd": round(llm_usd, 6),
            "total_llm_prompt_tokens": prompt_toks,
            "total_llm_completion_tokens": comp_toks,
            "total_llm_reasoning_tokens": reason_toks,
            "total_llm_total_tokens": total_toks,
            "llm_direct_calls": direct_calls,
            "llm_fallback_calls": fb_calls,
        }

    # Paired head-to-head comparison on matching (scene_id, seed)
    paired_by_key: dict[tuple[str, int], dict[str, dict[str, Any]]] = {}
    for r in runs:
        paired_by_key.setdefault((str(r["scene_id"]), int(r["seed"])), {})[str(r["group"])] = r

    c_vs_b = {"c_wins": 0, "b_wins": 0, "ties": 0, "pairs": 0}
    c_vs_a = {"c_wins": 0, "a_wins": 0, "ties": 0, "pairs": 0}
    for pair in paired_by_key.values():
        if "C_llm_autonomous" in pair and "B_fixed_rule" in pair:
            c_vs_b["pairs"] += 1
            sc = float(pair["C_llm_autonomous"].get("final_score") or 0.0)
            sb = float(pair["B_fixed_rule"].get("final_score") or 0.0)
            if sc > sb + 1e-3:
                c_vs_b["c_wins"] += 1
            elif sb > sc + 1e-3:
                c_vs_b["b_wins"] += 1
            else:
                c_vs_b["ties"] += 1
        if "C_llm_autonomous" in pair and "A_default" in pair:
            c_vs_a["pairs"] += 1
            sc = float(pair["C_llm_autonomous"].get("final_score") or 0.0)
            sa = float(pair["A_default"].get("final_score") or 0.0)
            if sc > sa + 1e-3:
                c_vs_a["c_wins"] += 1
            elif sa > sc + 1e-3:
                c_vs_a["a_wins"] += 1
            else:
                c_vs_a["ties"] += 1

    release_gate = {
        "thresholds": th.model_dump(mode="json"),
        "c_beats_b_pass_rate": False,
        "within_cost_ceiling": True,
        "recommendation": "keep_experimental",
    }
    if "C_llm_autonomous" in group_stats and "B_fixed_rule" in group_stats:
        c_st = group_stats["C_llm_autonomous"]
        b_st = group_stats["B_fixed_rule"]
        gain = c_st["final_pass_count"] / c_st["runs"] - b_st["final_pass_count"] / b_st["runs"]
        c_runs = by_group["C_llm_autonomous"]
        compared = c_runs + by_group["B_fixed_rule"]
        # One overspent shot must not be hidden by averaging over cheaper shots.
        cost_ok = all(
            r.get("total_gpu_seconds") is not None
            and r.get("total_llm_cost_usd") is not None
            and float(r["total_gpu_seconds"]) <= th.max_gpu_seconds_per_shot
            and float(r["total_llm_cost_usd"]) <= th.max_llm_cost_per_shot_usd
            for r in c_runs
        )
        complete = c_vs_b["pairs"] == c_st["runs"] == b_st["runs"] and all(
            not r.get("dry_run") and r.get("final_score") is not None for r in compared
        )
        release_gate["complete_bc_pairs"] = complete
        warp_delta = (
            round(c_st["mean_warp_error"] - b_st["mean_warp_error"], 3)
            if (c_st["mean_warp_error"] is not None and b_st["mean_warp_error"] is not None)
            else None
        )
        luma_delta = (
            round(c_st["mean_luma_spike"] - b_st["mean_luma_spike"], 3)
            if (c_st["mean_luma_spike"] is not None and b_st["mean_luma_spike"] is not None)
            else None
        )
        warp_ok = all(r.get("final_warp_error") is not None for r in compared) and (
            warp_delta is not None and warp_delta <= th.max_allowed_flicker_regression
        )
        luma_ok = all(r.get("final_luma_spike") is not None for r in compared) and (
            luma_delta is not None and luma_delta <= th.max_allowed_flicker_regression
        )
        flicker_ok = bool(warp_ok and luma_ok)
        release_gate["c_beats_b_pass_rate"] = gain >= th.min_pass_rate_gain_over_rule
        release_gate["within_cost_ceiling"] = cost_ok
        release_gate["warp_error_delta_vs_b"] = warp_delta
        release_gate["luma_spike_delta_vs_b"] = luma_delta
        release_gate["no_warp_error_regression"] = warp_ok
        release_gate["no_luma_spike_regression"] = luma_ok
        release_gate["no_flicker_regression"] = flicker_ok
        if complete and release_gate["c_beats_b_pass_rate"] and cost_ok and flicker_ok:
            release_gate["recommendation"] = "ready_for_holdout_validation"

    return {
        "group_stats": group_stats,
        "paired_c_vs_b": c_vs_b,
        "paired_c_vs_a": c_vs_a,
        "release_gate": release_gate,
    }


async def run_ablation_suite(
    out_dir: Path,
    *,
    provider: Literal["mock", "omni"] = "mock",
    settings: Settings | None = None,
    scenes: tuple[str, ...] = ("station_turn", "lighthouse_beam", "cafe_dialogue"),
    seeds: tuple[int, ...] = DEFAULT_SEEDS,
    groups: tuple[str, ...] = ("A_default", "B_fixed_rule", "C_llm_autonomous"),
    route: Literal["t2v", "fl2v", "ref2va"] = "t2v",
    anchors_dir: Path | None = None,
    max_retakes: int = 2,
    dry_run: bool = False,
    allow_prompt_rewrite: bool = False,
    thresholds: ExperimentThresholds | None = None,
    llm_policy_fn=None,
    experience_store: ExperienceStore | None = None,
) -> dict[str, Any]:
    """Execute or dry-run the controlled Issue #18 ablation suite and write sanitized artifacts."""
    out_dir = out_dir.resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    th = thresholds or ExperimentThresholds()
    cfg = (settings or Settings()).model_copy(
        update={"h3_provider": provider, "data_dir": str(out_dir / "cache")}
    )
    matrix = build_round1_matrix(
        scenes=scenes,
        seeds=seeds,
        groups=groups,
        route=route,
        anchors_dir=anchors_dir,
        max_retakes=max_retakes,
    )

    if not dry_run and route != "t2v":
        missing = [row["scene_id"] for row in matrix if not (row["first_frame"] or row["reference_images"])]
        if missing:
            raise ValueError(f"{route} requires anchor images for {sorted(set(missing))}")

    client = None if dry_run else (MockH3(cfg, delay=0) if provider == "mock" else OmniClient(cfg))
    live_caps = None
    engine_meta: dict[str, Any] = {
        "hardware": platform.machine(),
        "provider": provider,
        "model": cfg.h3_model,
        "lora": "none",
        "engine_version": "mock" if provider == "mock" else "fast_h3_standalone",
    }
    if client is not None and isinstance(client, OmniClient):
        caps_info = await client.fetch_capabilities()
        live_caps = caps_info.get("capabilities")
        engine_meta["model"] = caps_info.get("model") or cfg.h3_model
        engine_meta["lora"] = caps_info.get("lora") or "none"
        engine_meta["world_size"] = caps_info.get("world_size")

    run_records: list[dict[str, Any]] = []
    failed_archive: list[dict[str, Any]] = []

    try:
        for idx, row in enumerate(matrix, 1):
            scene_id = row["scene_id"]
            seed = int(row["seed"])
            group = row["group"]
            policy_mode = row["policy_mode"]
            shot_ir = build_scene_control_plan(
                scene_id,
                first_frame=row["first_frame"],
                reference_images=row["reference_images"],
                max_retakes=max_retakes,
            )
            base_plan = build_base_shot_plan(
                scene_id,
                route=route,
                first_frame=row["first_frame"],
                reference_images=row["reference_images"],
                include_rule_schedule=(group == "B_fixed_rule"),
            )
            base_plan = clamp_plan(base_plan, cfg)
            budget = BudgetGuard(
                max_retakes=max_retakes,
                max_total_requests=1 + max_retakes,
                max_gpu_seconds=th.max_gpu_seconds_per_shot,
                max_llm_cost_usd=th.max_llm_cost_per_shot_usd,
            )
            policy = build_strategy_policy(
                policy_mode,
                cfg,
                allow_prompt_rewrite=allow_prompt_rewrite,
                llm_fn=llm_policy_fn,
            )
            controller = RetakeLoopController(
                policy,
                provider=provider,
                budget=budget,
                capabilities=live_caps,
            )

            exp_hints = None
            if experience_store is not None and policy_mode == "llm":
                exp_hints = experience_store.retrieve(
                    scene_type=scene_id,
                    failure_cause="lighting",
                    provider=provider,
                    model=str(engine_meta["model"]),
                    lora=str(engine_meta["lora"]),
                    budget=budget,
                    base_plan=base_plan,
                    capabilities=live_caps,
                )

            run_folder = out_dir / "clips" / row["run_id"]
            if not dry_run:
                run_folder.mkdir(parents=True, exist_ok=True)

            async def _gen_and_eval(attempt_num: int, plan: ShotPlan, use_seed: int) -> dict[str, Any]:
                t0 = time.perf_counter()
                assert client is not None
                task_id = await client.create(plan, seed=use_seed)
                info = await client.wait(task_id)
                if info.status != "succeeded" or not info.url:
                    raise H3Error(info.error or f"task {task_id} failed")
                clip_path = await client.download(info.url, run_folder / f"take-{attempt_num:02d}.mp4")
                wall_s = time.perf_counter() - t0
                e2e_s = wall_s
                if info.audit and isinstance(info.audit.get("effective_params"), dict):
                    raw_e2e = info.audit["effective_params"].get("e2e_seconds")
                    if raw_e2e is not None:
                        try:
                            e2e_s = float(raw_e2e)
                        except (TypeError, ValueError):
                            pass

                rep = await asyncio.to_thread(
                    inspect_clip,
                    clip_path,
                    name=f"take-{attempt_num:02d}",
                    contact_sheet_out=run_folder / f"take-{attempt_num:02d}.jpg",
                    anchor_first_frame=plan.first_frame,
                    min_seam_psnr=th.min_seam_psnr_db,
                    allow_silent=True,
                    allow_static=(provider == "mock"),
                )
                flow_res = await asyncio.to_thread(
                    optical_flow_flicker_check,
                    clip_path,
                    max_warp_error=th.max_warp_error,
                    max_luma_spike=th.max_luma_spike,
                )
                enforce_seam = bool(plan.first_frame and provider != "mock")
                graded = grade(rep, None, require_seam=enforce_seam, seam_db=th.min_seam_psnr_db)
                eligible = (
                    bool(graded["eligible"])
                    and bool(flow_res["passed"])
                    and float(graded["score"]) >= th.min_pass_score
                )
                diag = analyze_take_failure(
                    shot_index=idx,
                    take_name=f"take-{attempt_num:02d}",
                    report=rep,
                    graded=graded,
                    total_frames=int((plan.duration or shot_ir.duration) * shot_ir.fps),
                    eligible=eligible,
                    flow_check=flow_res,
                    seam_psnr_threshold=th.min_seam_psnr_db if enforce_seam else None,
                    preserve_constraints=shot_ir.constraints,
                )
                return {
                    "eligible": eligible,
                    "score": float(graded["score"]),
                    "gpu_seconds": round(e2e_s, 3),
                    "diagnosis": diag,
                    "audit": info.audit,
                    "clip_path": str(clip_path),
                }

            result = await controller.run_shot(
                shot_index=idx,
                base_plan=base_plan,
                seed_base=seed,
                generate_and_review=None if dry_run else _gen_and_eval,
                shot_ir=shot_ir,
                experience_hints=exp_hints,
                dry_run=dry_run,
            )

            attempts = result.get("attempts") or []
            ft = attempts[0] if attempts else {}
            final_a = (
                next((a for a in attempts if a["name"] == result.get("approved_take")), None)
                or (attempts[-1] if attempts else {})
            )
            final_metrics = ((final_a.get("diagnosis") or {}).get("metrics") or {}) if final_a else {}

            rec = {
                "run_id": row["run_id"],
                "scene_id": scene_id,
                "seed": seed,
                "group": group,
                "policy_mode": policy_mode,
                "route": route,
                "dry_run": dry_run,
                "status": result["status"],
                "stop_reason": result.get("stop_reason"),
                "approved": result["status"] == "approved",
                "first_take_eligible": bool(ft.get("eligible")) if ft else False,
                "first_take_score": ft.get("score") if ft else None,
                "final_score": final_a.get("score") if final_a else None,
                "final_warp_error": final_metrics.get("mean_warp_error"),
                "final_luma_spike": final_metrics.get("max_luma_spike"),
                "final_seam_psnr_db": final_metrics.get("seam_psnr_db"),
                "attempts_count": len(attempts),
                "retakes_used": max(0, len(attempts) - 1),
                "total_gpu_seconds": result["budget"]["gpu_seconds_used"],
                "total_llm_cost_usd": result["budget"]["llm_cost_usd_used"],
                "total_llm_prompt_tokens": result["budget"].get("llm_prompt_tokens_used", 0),
                "total_llm_completion_tokens": result["budget"].get("llm_completion_tokens_used", 0),
                "total_llm_reasoning_tokens": result["budget"].get("llm_reasoning_tokens_used", 0),
                "total_llm_total_tokens": result["budget"].get("llm_total_tokens_used", 0),
                "llm_direct_calls": sum(1 for a in attempts if a.get("source") == "llm" and not a.get("fallback_triggered")),
                "llm_fallback_calls": sum(1 for a in attempts if a.get("fallback_triggered")),
                "asset_ids": sanitize_asset_ids(
                    [x for x in [row["first_frame"], *row["reference_images"]] if x]
                ),
                "initial_proposal": result.get("initial_proposal"),
                "attempts": attempts,
            }
            if not dry_run:
                # Preserve each completed shot if a later GPU request fails.
                pending = run_folder / "result.json.tmp"
                pending.write_text(json.dumps(rec, ensure_ascii=False, indent=2), encoding="utf-8")
                pending.replace(run_folder / "result.json")
            run_records.append(rec)
            for fs in result.get("failed_samples") or []:
                failed_archive.append({"run_id": row["run_id"], "group": group, "scene_id": scene_id, **fs})

            # Ingest retake transitions into ExperienceStore (both wins and regressions!)
            if experience_store is not None and len(attempts) >= 2:
                prev_a, last_a = attempts[-2], attempts[-1]
                prev_cause = ((prev_a.get("diagnosis") or {}).get("primary_cause")) or "physics"
                ba = last_a.get("before_after") or {}
                score_d = ba.get("score_delta")
                outcome: Literal["improved", "no_change", "regressed", "failed"]
                if last_a.get("eligible") or (score_d is not None and score_d > 0.5):
                    outcome = "improved"
                elif score_d is not None and score_d < -0.5:
                    outcome = "regressed"
                else:
                    outcome = "no_change"
                diff_params = ((last_a.get("diff") or {}).get("changed_params")) or {}
                adjustments = {k: v["after"] for k, v in diff_params.items() if isinstance(v, dict) and "after" in v}
                experience_store.record(
                    scene_type=scene_id,
                    failure_cause=prev_cause,
                    provider=provider,
                    model=str(engine_meta["model"]),
                    lora=str(engine_meta["lora"]),
                    param_adjustments=adjustments,
                    outcome=outcome,
                    score_delta=score_d,
                    warp_error_delta=ba.get("warp_error_delta"),
                    seam_psnr_delta=ba.get("seam_psnr_delta"),
                    gpu_seconds=float(last_a.get("gpu_seconds") or 0.0),
                    llm_cost_usd=float(last_a.get("llm_cost_usd") or 0.0),
                    hardware=str(engine_meta["hardware"]),
                    engine_version=str(engine_meta["engine_version"]),
                    seed=last_a.get("seed"),
                    asset_ids=rec["asset_ids"],
                )
    finally:
        if client is not None:
            await client.aclose()

    summary = summarize_paired_results(run_records, thresholds=th)
    blind_pack = build_blind_pack(run_records, out_dir / "blind_pack")
    report = {
        "schema_version": 1,
        "dry_run": dry_run,
        "route": route,
        "allow_prompt_rewrite": allow_prompt_rewrite,
        "engine_meta": engine_meta,
        "llm_model": cfg.llm_model,
        "max_retakes": max_retakes,
        "thresholds": th.model_dump(mode="json"),
        "matrix_size": len(matrix),
        "summary": summary,
        "blind_pack": blind_pack,
        "failed_samples_count": len(failed_archive),
        "runs": run_records,
    }
    (out_dir / "ablation_report.json").write_text(
        json.dumps(report, ensure_ascii=False, indent=2), encoding="utf-8"
    )
    (out_dir / "failed_samples.json").write_text(
        json.dumps({"failed_samples": failed_archive}, ensure_ascii=False, indent=2),
        encoding="utf-8",
    )
    return report


def main() -> int:
    parser = argparse.ArgumentParser(description="Issue #18 Controlled Ablation Experiment Runner")
    parser.add_argument("--out", type=Path, required=True, help="Output directory for experiment results")
    parser.add_argument("--provider", choices=["mock", "omni"], default="mock")
    parser.add_argument("--route", choices=["t2v", "fl2v", "ref2va"])
    parser.add_argument("--anchors-dir", type=Path, default=None)
    parser.add_argument("--max-retakes", type=int)
    parser.add_argument("--protocol", choices=["custom", "main", "holdout"], default="custom",
                        help="Use the fixed Issue 18 thresholds, scenes, seeds and one retake for main or holdout")
    parser.add_argument("--dry-run", action="store_true", help="Validate plans and matrix without calling H3")
    parser.add_argument("--allow-prompt-rewrite", action="store_true")
    parser.add_argument("--seeds", type=str)
    args = parser.parse_args()

    seeds = tuple(int(s.strip()) for s in args.seeds.split(",") if s.strip()) if args.seeds else DEFAULT_SEEDS
    scenes = ("station_turn", "lighthouse_beam", "cafe_dialogue")
    thresholds = None
    if args.protocol != "custom":
        if args.max_retakes is not None or args.seeds is not None or args.route or args.allow_prompt_rewrite:
            parser.error("use --protocol custom to override the fixed experimental design")
        args.max_retakes = 1
        args.route = "fl2v" if args.protocol == "main" else "t2v"
        if args.protocol == "holdout":
            scenes = ("alley_umbrella", "harbor_ferry")
            seeds = (505, 606)
        thresholds = ExperimentThresholds(
            min_pass_score=93, max_warp_error=7.5, max_luma_spike=6, min_seam_psnr_db=28,
            max_gpu_seconds_per_shot=240, max_llm_cost_per_shot_usd=0.10,
        )
    settings = Settings.from_env() if args.provider == "omni" else Settings()
    report = asyncio.run(
        run_ablation_suite(
            args.out,
            provider=args.provider,
            settings=settings,
            seeds=seeds,
            route=args.route or "t2v",
            scenes=scenes,
            thresholds=thresholds,
            anchors_dir=args.anchors_dir,
            max_retakes=2 if args.max_retakes is None else args.max_retakes,
            dry_run=args.dry_run,
            allow_prompt_rewrite=args.allow_prompt_rewrite,
        )
    )
    print(json.dumps(report["summary"], ensure_ascii=False, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
