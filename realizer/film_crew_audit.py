"""Pre-Shoot Table Read: virtual 4-department crew audit before burning GPU compute."""

from __future__ import annotations

import re
from typing import Literal

from pydantic import Field

from .film_project import Project, Spec

Department = Literal["dop", "script_supervisor", "editor", "sound_designer"]
Severity = Literal["error", "warning", "info"]

_H3_MOVES = re.compile(
    r"\[\s*(Push in|Pull out|Pan left|Pan right|Tilt up|Tilt down|Tracking shot|Truck left|Truck right|Pedestal up|Pedestal down|Zoom in|Zoom out|Static|Shake|Follow)\s*\]",
    re.IGNORECASE,
)


class AuditIssue(Spec):
    department: Department
    severity: Severity
    shot: int | None = None
    code: str
    message: str
    suggestion: str


class TableReadReport(Spec):
    title: str
    passed: bool
    score: float = Field(ge=0, le=100)
    department_scores: dict[Department, float]
    issues: list[AuditIssue] = Field(default_factory=list)
    summary: str


def _lens_bucket(lens_mm: float) -> str:
    if lens_mm < 35:
        return "wide"
    if lens_mm < 80:
        return "medium"
    return "close"


def table_read(project: Project) -> TableReadReport:
    """Run a deterministic pre-shoot review across DOP, Script Supervisor, Editor, and Sound Designer."""
    issues: list[AuditIssue] = []
    shots = project.shots

    # ------------------------------------------------------------------
    # 1. DOP (Cinematographer): lens variety & H3 single-move discipline
    # ------------------------------------------------------------------
    buckets = [_lens_bucket(s.camera.lens_mm) for s in shots]
    run_len = 1
    for i in range(1, len(buckets)):
        if buckets[i] == buckets[i - 1]:
            run_len += 1
            if run_len == 3:
                issues.append(
                    AuditIssue(
                        department="dop",
                        severity="warning",
                        shot=i + 1,
                        code="repetitive_framing",
                        message=f"Shots {i - 1}–{i + 1} repeat the same '{buckets[i]}' shot size.",
                        suggestion="Insert a contrasting wide/close or insert shot to create visual rhythm.",
                    )
                )
        else:
            run_len = 1

    for idx, shot in enumerate(shots, 1):
        moves = _H3_MOVES.findall(f"{shot.camera.movement} {shot.prompt}")
        if len(set(m.lower() for m in moves)) > 1:
            issues.append(
                AuditIssue(
                    department="dop",
                    severity="error",
                    shot=idx,
                    code="multi_move_conflict",
                    message=f"Shot {idx} combines multiple camera move tags ({', '.join(moves)}), which degrades DiT stability.",
                    suggestion="Keep exactly one motivated camera move per shot.",
                )
            )

    # ------------------------------------------------------------------
    # 2. Script Supervisor: 180-degree axis, eyeline match & identity anchor
    # ------------------------------------------------------------------
    for i in range(1, len(shots)):
        prev_s, curr_s = shots[i - 1], shots[i]
        same_scene = prev_s.scene is not None and prev_s.scene == curr_s.scene
        if not same_scene:
            continue
        # Reciprocal eyeline warning when cutting between two different solo speakers in the same scene
        if (
            len(prev_s.cast) == 1
            and len(curr_s.cast) == 1
            and set(prev_s.cast) != set(curr_s.cast)
            and prev_s.gaze in ("left", "right")
            and curr_s.gaze == prev_s.gaze
        ):
            issues.append(
                AuditIssue(
                    department="script_supervisor",
                    severity="error",
                    shot=i + 1,
                    code="eyeline_conflict",
                    message=f"Shot {i} and Shot {i + 1} cut between two actors both looking '{curr_s.gaze}' (broken eyeline match).",
                    suggestion="Flip one shot's gaze to the opposite direction for reciprocal shot-reverse-shot.",
                )
            )
        # 180-degree axis flip warning when same actor jumps left <-> right on a continuous cut
        if (
            curr_s.continue_previous
            and prev_s.axis_side in ("left", "right")
            and curr_s.axis_side in ("left", "right")
            and prev_s.axis_side != curr_s.axis_side
            and (set(prev_s.cast) & set(curr_s.cast))
        ):
            issues.append(
                AuditIssue(
                    department="script_supervisor",
                    severity="error",
                    shot=i + 1,
                    code="axis_flip",
                    message=f"Shot {i + 1} flips actor from screen {prev_s.axis_side} to {curr_s.axis_side} across a continuous cut (180-degree rule violation).",
                    suggestion="Keep consistent axis_side or introduce a neutral cut/camera move crossing the axis.",
                )
            )

    # Check recurring lead actors across multiple scenes without portrait anchors
    actor_scenes: dict[str, set[str | None]] = {}
    for s in shots:
        for name in s.cast:
            actor_scenes.setdefault(name, set()).add(s.scene)
    for name, sc_set in actor_scenes.items():
        if len(sc_set) >= 2 and not project.actors[name].portraits:
            issues.append(
                AuditIssue(
                    department="script_supervisor",
                    severity="warning",
                    shot=None,
                    code="missing_actor_portrait",
                    message=f"Actor '{name}' appears across {len(sc_set)} scenes without locked portrait references.",
                    suggestion="Generate or attach multi-angle actor portraits before video rendering to prevent face drift.",
                )
            )

    # ------------------------------------------------------------------
    # 3. Editor: pacing variation & J/L-cut audio bridges
    # ------------------------------------------------------------------
    if len(shots) >= 4:
        durations = {
            round(float(s.target_duration if s.target_duration is not None else s.duration), 2)
            for s in shots
        }
        if len(durations) == 1:
            issues.append(
                AuditIssue(
                    department="editor",
                    severity="warning",
                    shot=None,
                    code="uniform_pacing",
                    message=f"All {len(shots)} shots share the exact same duration ({next(iter(durations))}s), which feels mechanical.",
                    suggestion="Set varied target_duration across establishing, reaction, and climax shots.",
                )
            )
        if not any(s.audio_lead_s != 0.0 for s in shots[1:]):
            issues.append(
                AuditIssue(
                    department="editor",
                    severity="info",
                    shot=None,
                    code="no_jl_cuts",
                    message="No J-Cut or L-Cut audio bridges are planned across interior cuts.",
                    suggestion="Add subtle audio_lead_s (-0.4s to -0.8s) on key cuts or enable j_l_cut_s in film_edit.",
                )
            )

    # ------------------------------------------------------------------
    # 4. Sound Designer: scene room tone & dialogue reverb grounding
    # ------------------------------------------------------------------
    scene_shot_counts: dict[str, int] = {}
    scene_has_dialogue: dict[str, bool] = {}
    for s in shots:
        if s.scene:
            scene_shot_counts[s.scene] = scene_shot_counts.get(s.scene, 0) + 1
            if s.dialogue:
                scene_has_dialogue[s.scene] = True

    for sc_id, count in scene_shot_counts.items():
        sc = project.scenes[sc_id]
        if count >= 2 and sc.room_tone == "off":
            issues.append(
                AuditIssue(
                    department="sound_designer",
                    severity="warning",
                    shot=None,
                    code="missing_room_tone",
                    message=f"Scene '{sc_id}' spans {count} shots with room_tone='off', risking audio cliffs at cuts.",
                    suggestion="Assign a matching scene room_tone (room/rain/wind/street/cabin) for acoustic glue.",
                )
            )
        if scene_has_dialogue.get(sc_id) and sc.reverb == "off":
            issues.append(
                AuditIssue(
                    department="sound_designer",
                    severity="info",
                    shot=None,
                    code="dry_dialogue",
                    message=f"Scene '{sc_id}' has spoken dialogue without spatial reverb.",
                    suggestion="Set scene.reverb (small_room/hall/street) so voices sit naturally in the space.",
                )
            )

    # Compute per-department & overall scores
    penalties = {"error": 28.0, "warning": 12.0, "info": 4.0}
    dept_scores: dict[Department, float] = {
        "dop": 100.0,
        "script_supervisor": 100.0,
        "editor": 100.0,
        "sound_designer": 100.0,
    }
    for iss in issues:
        dept_scores[iss.department] = max(0.0, dept_scores[iss.department] - penalties[iss.severity])

    overall = round(sum(dept_scores.values()) / len(dept_scores), 1)
    has_errors = any(iss.severity == "error" for iss in issues)
    passed = not has_errors and overall >= 70.0
    summary = (
        f"Table Read {'PASSED' if passed else 'NEEDS REVISION'} ({overall}/100): "
        f"{sum(i.severity == 'error' for i in issues)} errors, "
        f"{sum(i.severity == 'warning' for i in issues)} warnings, "
        f"{sum(i.severity == 'info' for i in issues)} tips."
    )
    return TableReadReport(
        title=project.title,
        passed=passed,
        score=overall,
        department_scores=dept_scores,
        issues=issues,
        summary=summary,
    )
