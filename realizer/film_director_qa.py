"""Translate structured review signals into local, bounded repair instructions."""

import math

from .film_review import FrameIssue

CUES = {
    "period": (
        "setting",
        "Keep architecture, clothing and street objects faithful to the specified period.",
    ),
    "props": (
        "setting",
        "Keep the entire frame, including the edges, limited to objects belonging in the scene.",
    ),
    "identity": (
        "identity",
        "Maintain the same facial proportions and hairstyle through turns and occlusions.",
    ),
    "motion": (
        "physics",
        "Keep a continuous weight transfer and grounded contact through each movement.",
    ),
    "framing": (
        "framing",
        "Maintain the requested shot size and subject coverage throughout the move.",
    ),
    "continuity": (
        "continuity",
        "Preserve object positions and screen direction through the entire shot.",
    ),
    "foot_edge": (
        "framing",
        "Leave clear ground below both feet throughout the walking shot.",
    ),
    "freeze": (
        "physics",
        "Keep walking continuously through the shot with natural changes of pace.",
    ),
    "stride": (
        "physics",
        "Alternate grounded steps with natural heel strike and toe off.",
    ),
    "jump": (
        "framing",
        "Use a smooth tracking path with gradual acceleration and deceleration.",
    ),
    "direction": (
        "framing",
        "Track in the requested direction without reversing the camera.",
    ),
    "dialogue_lag": (
        "acting",
        "Time lip closures and jaw movement to the spoken syllables while keeping gaze and brows expressive.",
    ),
}


def director_issues(take, frames):
    """Map timestamps to the director timeline. Never copy model text into a prompt."""
    issues = []
    last = max(0, frames - 1)

    def mark(kind, start, end):
        correction, cue = CUES[kind]
        first = min(last, max(0, start))
        issues.append(
            FrameIssue(
                dimension=f"director_{kind}",
                correction=correction,
                start_frame=first,
                end_frame=max(first, min(last, end)),
                evidence=f"Director review flagged {kind} at frame {first}",
                repair_action=cue,
            )
        )

    review = take.get("gemini_movie", {})
    for finding in review.get("findings", []):
        if finding["severity"] == "major":
            rate = frames / review["duration_s"]
            mark(
                finding["category"],
                math.floor(finding["start_s"] * rate),
                math.ceil(finding["end_s"] * rate) - 1,
            )
    walk = take.get("profile_walk_qa", {})
    for item in walk.get("issues", []):
        if item["kind"] in CUES:
            scale = frames / walk["frames"]
            mark(
                item["kind"],
                math.floor(item["start_frame"] * scale),
                math.ceil((item["end_frame"] + 1) * scale) - 1,
            )
    acting = take.get("acting_qa", {})
    if acting.get("mode") == "dialogue" and acting["status"] == "review":
        mark("dialogue_lag", 0, last)
    return issues


def preserve_cues(repair, source, take):
    """Retain fixes in this retake lineage, bounded to three trusted cues."""
    kinds = []
    for issue in source.get("diagnosis", {}).get("frame_issues", []):
        dimension = issue["dimension"]
        if dimension.startswith("director_"):
            kinds.append(dimension.removeprefix("director_"))
    kinds.extend(source.get("director_cues", []))
    selected = list(dict.fromkeys(k for k in kinds if k in CUES))[:3]
    if not selected:
        return repair
    take["director_cues"] = selected
    directions = [repair.direction] if repair.direction else []
    directions.extend(CUES[k][1] for k in selected)
    return repair.model_copy(update={"direction": " ".join(dict.fromkeys(directions))})
