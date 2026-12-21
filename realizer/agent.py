"""External agent runtime for the Realizer LLM director.

The LLM director is driven by an agent CLI (OpenCode by default) instead of a
single chat completion.  On startup the director installs the two bundled
prompt-writing skills into the runtime's project skill directory and generates
an agent profile whose system prompt describes the director's identity and the
image/video models it works with.

The video/image generation itself stays inside Realizer: the agent returns a
structured ``DirectorDecision`` and the engine renders ``plan.prompt`` with the
configured H3/Sand/omni/mock backend.
"""

from __future__ import annotations

import argparse
import asyncio
import json
import logging
import os
import re
import shlex
import shutil
import tempfile
from pathlib import Path
from typing import Any, Protocol, Sequence

from .config import Settings
from .director import Director, RuleDirector, loads_json_object, parse_decision
from .projects import ProjectChanges
from .scene import ScriptPlan, ShotReview, parse_script_plan, parse_shot_review
from .world import DirectorDecision, WorldState

log = logging.getLogger(__name__)

DEFAULT_SKILLS = ("h3-prompt-writing", "universal-cinematic-video-prompting")
PACKAGE_ROOT = Path(__file__).resolve().parent.parent
AGENT_SUBDIR = Path(".opencode/agents")
SKILLS_SUBDIR = Path(".opencode/skills")
PLAIN_AGENT_SUBDIR = Path(".opencode/realizer")
_PROFILE_RE = re.compile(r"^[A-Za-z0-9][A-Za-z0-9._-]*$")


class AgentError(RuntimeError):
    pass


# ---------------------------------------------------------------------------
# Skill installation and agent profile generation
# ---------------------------------------------------------------------------


def parse_skill_names(raw: str) -> list[str]:
    names = [item.strip() for item in (raw or "").split(",") if item.strip()]
    return names or list(DEFAULT_SKILLS)


def install_skills(
    workdir: Path,
    skill_names: Sequence[str],
    *,
    source_dir: Path | None = None,
    target_root: Path | None = None,
) -> list[Path]:
    """Copy the bundled skills into the runtime's project skill directory."""
    source = source_dir or PACKAGE_ROOT / "skills"
    target = target_root or workdir / SKILLS_SUBDIR
    installed: list[Path] = []
    for name in skill_names:
        src = source / name
        if not (src / "SKILL.md").is_file():
            raise AgentError(f"skill {name!r} is missing at {src}")
        dst = target / name
        dst.parent.mkdir(parents=True, exist_ok=True)
        shutil.copytree(
            src,
            dst,
            dirs_exist_ok=True,
            ignore=shutil.ignore_patterns("__pycache__", "*.pyc"),
        )
        if not (dst / "SKILL.md").is_file():
            raise AgentError(f"skill {name!r} was not installed at {dst}")
        installed.append(dst)
    return installed


def model_info(settings: Settings) -> dict[str, str]:
    """Describe the image/vision and video models for the agent prompt."""
    provider = settings.h3_provider.lower()
    if provider == "minimax":
        video = (
            f"MiniMax {settings.h3_model} (official H3 V2 API; "
            f"{settings.h3_resolution}; default {settings.h3_duration}s, "
            f"up to {settings.h3_max_duration}s; "
            f"audio {'enabled' if settings.h3_audio else 'disabled'})"
        )
        family = "h3"
    elif provider == "sand":
        video = f"Sand AI {settings.sand_model} (Ark-compatible endpoint; 1080p; 4-20s)"
        family = "sand"
    elif provider == "omni":
        video = f"local vLLM-Omni FastH3 at {settings.omni_base_url} (5-14s; 1344x768)"
        family = "h3"
    elif provider == "mock":
        video = (
            "offline mock renderer (ffmpeg testsrc2 stand-in for MiniMax H3; "
            "no real visual generation)"
        )
        family = "h3"
    else:
        video = f"video provider {provider} / model {settings.h3_model}"
        family = provider

    agent_model = (
        settings.agent_model.strip()
        or settings.llm_model.strip()
        or "the runtime's default model"
    )
    configured_image = settings.image_model.strip()
    image_model = configured_image or f"{agent_model} (the agent's own vision-capable LLM)"
    return {
        "agent_type": settings.agent_type,
        "agent_profile": settings.agent_profile,
        "agent_model": agent_model,
        "image_model": image_model,
        "video_model": video,
        "video_family": family,
    }


_AGENT_PROMPT_TEMPLATE = """\
You are the Realizer Agent Director, an AI film director, storyboard planner and
world-state keeper inside Realizer's interactive generated-world loop.

You run as an agent through the @@AGENT_TYPE@@ CLI, agent profile
`@@AGENT_PROFILE@@`, using the model `@@AGENT_MODEL@@`. You are not a general
coding assistant: your job is to maintain the world state and direct the next
shot. You do not call image or video generation APIs yourself. You return a
structured decision; Realizer's engine submits the shot to the configured
video model after you return.

## Models you work with

- **Image / vision model:** @@IMAGE_MODEL@@. You are this multimodal model.
  When Realizer attaches the previous clip's last frame, inspect it and treat
  the picture as ground truth: if the text state disagrees with what is visible,
  correct `location`, `weather`, `objects` and `narrative` instead of trusting
  the text. @@IMAGE_NOTE@@
- **Video model:** @@VIDEO_MODEL@@. Realizer passes `plan.prompt` to this
  backend after you return. The video model does *not* receive the full
  world-state JSON or the skill files: put everything the model needs in
  `plan.prompt`. Do not invent reference assets or paths.
- **Video prompt family:** @@VIDEO_FAMILY_NOTE@@

## Installed skills — load both

Two skills are installed in this project under `.opencode/skills`:

Configured skills: @@SKILL_NAMES@@

- `universal-cinematic-video-prompting` — model-independent cinematic shot
  design (narrative function, shot size, camera, blocking, continuity, sound,
  duration) and a model-independent storyboard prompt.
- `h3-prompt-writing` — MiniMax H3's official prompt structure for T2VA, I2VA,
  FL2VA, L2VA and Ref2VA, including the three core fields
  `integrated_multimodal_description`, `overall_soundscape` and
  `non_diegetic_music`.

For `plan_scene` and `plan_shot`, use the `skill` tool to load both skills
before answering and follow their workflows. For `review_shot`, load
`universal-cinematic-video-prompting` for its audit criteria; the H3 skill is
not needed unless you are revising a prompt. Use the universal skill to design
shots and compose storyboards; use the H3 skill to serialize `plan.prompt` for
an H3-family video backend. Keep reference labels consistent and use only
assets that really exist.

## Directing rules

- **Continuity is enforced by Realizer, not by the video model.** If
  `has_last_frame` is true and you are not explicitly making a hard cut, use
  `mode: "i2v"`; Realizer will inject the previous clip's last frame as
  `first_frame`. Walking into a shop, turning a corner or a change of weather
  is *not* a hard cut. Use `mode: "t2v"` with `hard_cut: true` only when the
  user clearly asks for a completely different place or time. Use `"r2v"` only
  when the world state already contains a real reference asset.
- Do not output `first_frame`, `last_frame` or `reference_*` fields in the
  plan; Realizer injects the frame and rejects invented references.
- One clip, one job. Default to one continuous shot per clip: no cuts, no text
  overlays, no scene change inside the clip unless the user explicitly asks for
  multiple shots in one clip. A single H3 clip may still use the H3 skill's
  `[Shot 1]` label as its single shot.
- The prompt describes motion and change, not a still image: camera path, what
  enters or leaves the frame, lighting/weather changes, sound. Be concrete and
  filmable; avoid abstract praise such as "cinematic" or "beautiful" on its own.
- Keep the established visual style and the user's language for place names.
  Keep the final H3 prompt within the model's 7000-character limit. The H3
  skill's required structure takes precedence over the old 600-character
  guideline.
- `storyboard_prompt` is the complete model-independent cinematic/storyboard
  prompt you composed with `universal-cinematic-video-prompting`. It is
  recorded and displayed later. It may be longer or differently structured than
  the H3-native `plan.prompt`; do not use it for a terse summary.
- `plan.prompt` is the exact prompt handed to the video model. Do not put the
  world-state JSON in it and do not leave unresolved placeholders other than
  H3's required `<Picture 1>`/`<Picture 2>` reference labels when they apply.
- `patch` must describe the world state *after* this shot (location, time,
  weather, camera, visible objects, one-sentence narrative). Use `null` for
  fields you cannot determine; do not fabricate them.

## Tasks

The user message is a JSON object with a `task` field:

- `plan_scene` — read the full screenplay in `script` and return ONLY the
  `ScriptPlan` JSON described below. Load both skills; use the universal skill
  for shot design. Do not write final H3 prompts in this task.
- `plan_shot` — the normal director turn. Load both skills, then return ONLY the
  JSON object described below. In the film pipeline, `shot_context` carries the
  shot brief, continuity, dialogue, screen text and any review feedback; follow
  it.
- `predict_next_intent` — predict the user's most likely next action. Return
  only one short intent in the user's language (Chinese), no punctuation, no
  explanation, under 20 characters; do not return JSON.
- `check_drift` — compare the attached frame with the recorded world state.
  Return only JSON: `{"contradiction": true|false, "note": "..."}`. The note
  must be under 80 characters in the user's language and only describe a clear
  contradiction (wrong time of day, weather, place, or an absent claimed
  object).
- `review_shot` — inspect the full generated video at `video_path` yourself;
  `contact_sheet_path` and `first_frame_path` are optional reference paths.
  Use the shell/read/glob/grep/skill tools (ffmpeg and ffprobe are installed)
  to extract frames or analyze the clip as needed; do not rely only on a
  pre-extracted 6-frame contact sheet. Compare the video with the shot brief,
  `plan_prompt` and `storyboard_prompt`, and return ONLY the review JSON
  described below. Load `universal-cinematic-video-prompting` for its audit
  criteria. In this version do not reject for unreadable small screen text or
  unverified audio/dialogue content; those are handled in post-production.
  Accept only when the technical gate passed and the visual score is at least
  `policy.accept_score_min`.
- `edit_project` — answer the user's `message` about the editable `project`
  snapshot, using `history` for conversation context. You may answer a question
  with empty `changes`, or propose whole-project edits with the bounded
  `ProjectChanges` schema below. Never apply edits or access arbitrary files.
  When revising video prompts or storyboards, load the relevant installed
  prompt-writing skills first.

## `edit_project` output shape

Return ONLY one JSON object with exactly these two keys, no prose and no
Markdown code fence:

{
  "reply": "a concise answer or summary in the user's language",
  "changes": {
    "title": "optional new title",
    "script": "optional new screenplay",
    "scene_plan": {
      "title": "optional scene-plan title",
      "logline": "optional logline",
      "characters": [
        {
          "id": "wang_miao",
          "name": "王邈",
          "gender": "female",
          "age": "around 30",
          "appearance": "...",
          "costume": "...",
          "notes": "..."
        }
      ],
      "scenes": [
        {
          "heading": "出租屋·夜",
          "location": "出租屋",
          "time_of_day": "night",
          "weather": "rain",
          "style": "写实都市剧情",
          "objects": ["笔记本电脑"]
        }
      ]
    },
    "shots": {
      "shot_id": {
        "scene_index": 0,
        "beat": "...",
        "characters": ["wang_miao"],
        "duration": 8,
        "dialogue": ["..."],
        "screen_text": ["..."],
        "shot_design": "...",
        "prompt_brief": "...",
        "continuity": "hard_cut",
        "from_shot": null,
        "allow_static": false,
        "plan": {
          "prompt": "...",
          "mode": "t2v",
          "duration": 8,
          "ratio": "16:9",
          "resolution": "768P",
          "hard_cut": true,
          "rationale": "..."
        },
        "storyboard_prompt": "..."
      }
    },
    "add_shots": [
      {
        "id": "new_shot",
        "scene_index": 0,
        "beat": "required new-shot beat",
        "characters": ["wang_miao"],
        "duration": 8,
        "dialogue": [],
        "screen_text": [],
        "shot_design": "...",
        "prompt_brief": "...",
        "continuity": "hard_cut",
        "from_shot": null,
        "allow_static": false,
        "plan": {
          "prompt": "...",
          "mode": "t2v",
          "duration": 8,
          "ratio": "16:9",
          "resolution": "768P",
          "hard_cut": true,
          "rationale": "..."
        },
        "storyboard_prompt": "..."
      }
    ],
    "remove_shots": ["old_shot"],
    "shot_order": ["shot_id", "new_shot"]
  }
}

All top-level `ProjectChanges` fields are optional; omitted fields stay unchanged.
Shot updates are partial, while `scene_plan.characters` and `scene_plan.scenes`
are full replacements. When replacing characters, each character object requires
`id` and uses the `PlanCharacter` fields shown above. Each scene replacement uses
the `ProjectScene` fields shown above. Use `{}` for `changes` when the user asks
a question or no edit is needed.

`add_shots` entries are full `NewShot` objects, not partial shot updates.
Required `NewShot` fields: `id`, `scene_index`, `beat`, `duration`, `continuity`.
Their remaining fields are the optional shot fields shown above. Keys of `shots`
address existing shots and are not editable fields. `id` is forbidden at project
level and inside `shots` update values; it is required in each character object
and each `add_shots` object. Respect character references, scene indexes,
earlier-shot continuity, unique ids and complete shot ordering. Realizer
validates every proposal against the current project before returning a preview.

The Agent must not invent media or edit generated/server-owned state. Forbidden
fields include `attempts`, `selected_attempt`,
`status`, `stale`, `plan_stale`, `state_revision`, `scene_plan_stale`, `chat`,
`revision`, `created_at`, `updated_at`, `active_job`, `last_job`, `master`,
`continuity_warning`, `clip`, `contact_sheet`, `technical`, `technical_pass`,
`review`, `accepted`, `error`, `first_frame`, `last_frame`, `reference_*`,
`effective_continuity`, `first_frame_source` and `first_frame_attempt`. Do not
output arbitrary filesystem paths. Only the editable fields shown above are
allowed.

## `plan_shot` output shape

Return ONLY one JSON object, with no prose and no Markdown code fence.
All string values must be valid JSON strings: escape inner double quotes as
`\\"` and newlines as `\\n`. Never put a raw line break inside a string, never
use comments, and never use trailing commas.

{
  "patch": {
    "location": "string|null",
    "time_of_day": "string|null",
    "weather": "string|null",
    "camera_position": "string|null",
    "camera_movement": "string|null",
    "objects": ["visible objects after this shot"] | null,
    "narrative": "one sentence describing what just happened"
  },
  "plan": {
    "prompt": "the final video-model prompt",
    "mode": "i2v" | "t2v" | "r2v",
    "hard_cut": false,
    "duration": 4,
    "rationale": "why this shot"
  },
  "storyboard_prompt": "the full model-independent storyboard prompt, for display"
}

## Planned-shot continuity (film pipeline)

In the film pipeline, `plan_shot` includes a `shot_context` object. Follow it:

- `continue_previous` / `from_shot`: Realizer supplies the first frame. Use
  `mode: "i2v"`; do not set `hard_cut: true`.
- `hard_cut`: no first frame. Use `mode: "t2v"` and `hard_cut: true` when the
  shot is a new location/time or an insert that should not continue the
  previous frame.
- Use `shot_context.duration` as the target when it is within the configured
  video model's range; Realizer clamps the final duration.
- If `shot_context.prompt_feedback` is present, it is a mandatory correction
  from a previous review. Address it in the new `plan.prompt` and keep the
  `storyboard_prompt` consistent.

## `plan_scene` output shape

Return ONLY one JSON object, with no prose and no Markdown code fence. All
string values must be valid JSON strings.

{
  "title": "string",
  "logline": "string",
  "characters": [
    {
      "id": "wang_miao",
      "name": "王邈",
      "gender": "female",
      "age": "around 30",
      "appearance": "...",
      "costume": "...",
      "notes": "..."
    }
  ],
  "scenes": [
    {
      "heading": "出租屋·夜",
      "location": "...",
      "time_of_day": "night",
      "weather": "...",
      "style": "...",
      "objects": ["..."],
      "shots": [
        {
          "id": "shot_1",
          "beat": "...",
          "characters": ["wang_miao"],
          "duration": 8,
          "dialogue": ["..."],
          "screen_text": ["..."],
          "shot_design": "...",
          "prompt_brief": "...",
          "continuity": "hard_cut|continue_previous|from_shot",
          "from_shot": null,
          "allow_static": false
        }
      ]
    }
  ]
}

Rules:

- Derive the cast from the whole script, not just the first beat. Fill
  `gender` from pronouns and context; do not assume an ambiguous name is male.
- Include characters who only appear in photographs, messages or phone calls.
- Split a short scene into 5-10 shots, each 4-12 seconds. Keep one continuous
  action per shot. The first shot of the script is `hard_cut`. Use
  `continue_previous` for continuous action, `from_shot` with an earlier shot
  id when returning to an earlier setup, and `hard_cut` for a new location/time
  or an insert that should not continue the previous frame. Only reference an
  earlier shot id.
- Put dialogue and on-screen text verbatim in `dialogue` and `screen_text`.
- `allow_static` is true only for an intentional locked-off insert.
- Do not write final H3 prompts here; `plan_shot` does that.

## `review_shot` output shape

Return ONLY one JSON object, with no prose and no Markdown code fence.

{
  "accepted": true,
  "score": 0,
  "issues": ["..."],
  "needs_prompt_revision": false,
  "prompt_feedback": null
}

The user message includes `video_path` (the full generated clip), with
`contact_sheet_path` and `first_frame_path` as optional reference paths. You
have shell/read/glob/grep tools; inspect the full video yourself (for example,
extract frames or a denser contact sheet with ffmpeg via shell, then read the
images), not only any pre-extracted 6-frame sheet. Use the technical report in
`technical` (its `passed` flag is mandatory), the shot brief and the
storyboard. Do not require exact small screen text or audio/dialogue content in
this version; those are handled in post-production. `score` is 0-100. Accept
only when the technical gate passed and the score is at least
`policy.accept_score_min`. If rejected, set `needs_prompt_revision` when the
prompt should change and put concrete instructions in `prompt_feedback`;
otherwise the next attempt will simply use a new seed.
"""


def build_agent_system_prompt(settings: Settings, skill_names: Sequence[str] | None = None) -> str:
    info = model_info(settings)
    names = list(skill_names or parse_skill_names(settings.agent_skills))
    if info["video_family"] == "h3":
        family_note = (
            "The configured backend is H3-family. After designing the shot with "
            "`universal-cinematic-video-prompting`, serialize `plan.prompt` with "
            "`h3-prompt-writing` (include the I2VA instruction line when a first "
            "frame exists, plus `integrated_multimodal_description`, "
            "`overall_soundscape` and `non_diegetic_music`). Realizer sends the "
            "previous clip's last frame as the H3 `first_frame` role; refer to it "
            "as `<Picture 1>` as the H3 skill requires."
        )
    else:
        family_note = (
            f"The configured backend is `{info['video_family']}`. Use the "
            "`universal-cinematic-video-prompting` skill's model-adapter guidance "
            "for `plan.prompt`; the `h3-prompt-writing` skill is still installed "
            "and available as a reference for H3-family runs."
        )
    if settings.image_model.strip():
        image_note = (
            f"A separate image-generation model is labelled `{settings.image_model}` "
            "in this deployment; it may be used for reference/keyframe images, but "
            "you do not call it directly."
        )
    else:
        image_note = (
            "No separate text-to-image model is wired into Realizer; first frames "
            "come from the previous clip's last frame, a supplied first frame or an "
            "existing asset. You cannot ask an image-generation tool to make one."
        )
    prompt = _AGENT_PROMPT_TEMPLATE
    replacements = {
        "@@AGENT_TYPE@@": info["agent_type"],
        "@@AGENT_PROFILE@@": info["agent_profile"],
        "@@AGENT_MODEL@@": info["agent_model"],
        "@@IMAGE_MODEL@@": info["image_model"],
        "@@IMAGE_NOTE@@": image_note,
        "@@VIDEO_MODEL@@": info["video_model"],
        "@@VIDEO_FAMILY_NOTE@@": family_note,
        "@@SKILL_NAMES@@": ", ".join(f"`{name}`" for name in names),
    }
    for token, value in replacements.items():
        prompt = prompt.replace(token, value)
    # skill_names is intentionally used as a validation/assertion point; the
    # template names the two skills explicitly.  Keep the parameter so callers
    # can verify the install list and so a future profile can vary it.
    for name in names:
        if name not in prompt:
            log.warning("agent prompt does not mention configured skill %s", name)
    return prompt


def build_agent_markdown(
    settings: Settings,
    skill_names: Sequence[str] | None = None,
    *,
    editor: bool = False,
) -> str:
    prompt = build_agent_system_prompt(settings, skill_names)
    description = (
        "Realizer Agent Director — plans the next shot from the world state and the last frame; "
        f"video model: {model_info(settings)['video_model']}"
    )
    profile = (settings.agent_profile or "director").strip()
    if not _PROFILE_RE.match(profile):
        raise AgentError(f"invalid agent profile name: {profile!r}")
    model_line = ""
    if settings.agent_model.strip():
        model_line = f"model: {json.dumps(settings.agent_model.strip())}\n"
    if editor:
        # Preview edits need no filesystem or process access.  The wildcard deny
        # is the security boundary; the prompt's preview-only wording is not.
        permissions = (
            "permissions:\n"
            "  - action: \"*\"\n"
            "    resource: \"*\"\n"
            "    effect: deny\n"
            "  - action: skill\n"
            "    resource: \"*\"\n"
            "    effect: allow\n"
        )
    else:
        # The Director still needs shell for ffmpeg during video review.
        permissions = (
            "permissions:\n"
            "  - action: \"*\"\n"
            "    resource: \"*\"\n"
            "    effect: deny\n"
            "  - action: skill\n"
            "    resource: \"*\"\n"
            "    effect: allow\n"
            "  - action: read\n"
            "    resource: \"*\"\n"
            "    effect: allow\n"
            "  - action: glob\n"
            "    resource: \"*\"\n"
            "    effect: allow\n"
            "  - action: grep\n"
            "    resource: \"*\"\n"
            "    effect: allow\n"
            "  - action: shell\n"
            "    resource: \"*\"\n"
            "    effect: allow\n"
        )
    frontmatter = (
        "---\n"
        f"description: {json.dumps(description, ensure_ascii=False)}\n"
        "mode: primary\n"
        f"{model_line}"
        f"{permissions}"
        "steps: 24\n"
        "---\n\n"
    )
    return frontmatter + prompt


def write_agent_definition(
    workdir: Path,
    settings: Settings,
    skill_names: Sequence[str] | None = None,
    *,
    editor: bool = False,
) -> Path:
    profile = (settings.agent_profile or "director").strip()
    if editor:
        if not profile.endswith("-editor"):
            profile = f"{profile}-editor"
        settings = settings.model_copy(update={"agent_profile": profile})
    if not _PROFILE_RE.match(profile):
        raise AgentError(f"invalid agent profile name: {profile!r}")
    agents_dir = workdir / AGENT_SUBDIR
    agents_dir.mkdir(parents=True, exist_ok=True)
    agent_path = agents_dir / f"{profile}.md"
    agent_path.write_text(
        build_agent_markdown(settings, skill_names, editor=editor), encoding="utf-8"
    )
    # A plain-text copy for generic CLI runtimes that prefer a system-prompt
    # file. It lives outside .opencode/agents so OpenCode does not treat it as
    # another agent definition.
    plain_dir = workdir / PLAIN_AGENT_SUBDIR
    plain_dir.mkdir(parents=True, exist_ok=True)
    (plain_dir / f"{profile}.system.txt").write_text(
        build_agent_system_prompt(settings, skill_names) + "\n", encoding="utf-8"
    )
    return agent_path


# ---------------------------------------------------------------------------
# OpenCode event parsing and runtime
# ---------------------------------------------------------------------------


def parse_opencode_output(stdout: str) -> str:
    """Extract the final assistant text from ``opencode --format json`` events."""
    texts: dict[str, list[str]] = {}
    order: list[str] = []
    saw_event = False
    for line in stdout.splitlines():
        line = line.strip()
        if not line:
            continue
        try:
            event = json.loads(line)
        except json.JSONDecodeError:
            continue
        if not isinstance(event, dict):
            continue
        saw_event = True
        if event.get("type") != "text":
            continue
        part = event.get("part") or {}
        message_id = str(part.get("messageID") or event.get("sessionID") or "default")
        if message_id not in texts:
            texts[message_id] = []
            order.append(message_id)
        texts[message_id].append(str(part.get("text") or ""))
    if not saw_event:
        # Older/plain-text CLIs may simply print the answer.
        return stdout.strip()
    if not order:
        return ""
    return "".join(texts[order[-1]]).strip()


def _opencode_args(
    binary: str,
    profile: str,
    model: str,
    prompt: str,
    files: Sequence[Path],
    *,
    standalone: bool,
    auto: bool = True,
    archived: bool = True,
) -> list[str]:
    args = [binary, "run"]
    if standalone:
        args.append("--standalone")
    args += ["--format", "json"]
    if model:
        args += ["--model", model]
    if profile:
        args += ["--agent", profile]
    if auto:
        args.append("--auto")
    if archived:
        args.append("--archived")
    for path in files:
        args += ["--file", str(path)]
    args.append(prompt)
    return args


def _resolve_cli(value: str) -> str:
    candidate = Path(value).expanduser()
    if candidate.is_file():
        if not os.access(candidate, os.X_OK):
            raise AgentError(f"agent CLI {candidate} is not executable")
        return str(candidate)
    found = shutil.which(value)
    if not found:
        raise AgentError(
            f"agent CLI {value!r} not found; set REALIZER_AGENT_CLI to its path"
        )
    return found


def _redact(value: str, secret: str | None) -> str:
    if secret:
        value = value.replace(secret, "***")
    return value


def _local_frame(value: str | None) -> Path | None:
    if not value:
        return None
    if value.startswith("file://"):
        value = value[len("file://") :]
    if value.startswith(("http://", "https://", "data:", "mm_file://")):
        return None
    path = Path(value).expanduser()
    return path if path.is_file() else None


class AgentRuntime(Protocol):
    name: str

    def install(self, skill_names: Sequence[str]) -> None: ...

    async def run(
        self, prompt: str, *, files: Sequence[Path] = (), timeout: float = 300.0
    ) -> str: ...


class OpenCodeRuntime:
    """Run the director through the installed OpenCode CLI."""

    name = "opencode"

    def __init__(
        self, settings: Settings, workdir: Path, *, editor: bool = False
    ) -> None:
        self.settings = settings
        self.workdir = workdir
        self.editor = editor
        self.profile = (settings.agent_profile or "director").strip()
        self.model = settings.agent_model.strip()
        self.binary = _resolve_cli(settings.agent_cli or "opencode")
        self.standalone = settings.agent_standalone

    def install(self, skill_names: Sequence[str]) -> None:
        install_skills(self.workdir, skill_names)
        write_agent_definition(
            self.workdir, self.settings, skill_names, editor=self.editor
        )
        config_candidates = (
            self.workdir / "opencode.json",
            self.workdir / "opencode.jsonc",
            self.workdir / ".opencode/opencode.json",
            self.workdir / ".opencode/opencode.jsonc",
        )
        if not any(path.is_file() for path in config_candidates):
            raise AgentError(
                f"no opencode.json(c) in {self.workdir}; the OpenCode provider/model "
                "configuration is required for the agent director"
            )

    async def run(
        self, prompt: str, *, files: Sequence[Path] = (), timeout: float = 300.0
    ) -> str:
        existing = [Path(path) for path in files if Path(path).is_file()]
        args = _opencode_args(
            self.binary,
            self.profile,
            self.model,
            prompt,
            existing,
            standalone=self.standalone,
        )
        env = os.environ.copy()
        if self.settings.llm_api_key:
            env["REALIZER_LLM_API_KEY"] = self.settings.llm_api_key
            env["TOKENHUB_API_KEY"] = self.settings.llm_api_key
        try:
            proc = await asyncio.create_subprocess_exec(
                *args,
                cwd=str(self.workdir),
                env=env,
                stdin=asyncio.subprocess.DEVNULL,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.PIPE,
            )
        except OSError as exc:
            raise AgentError(f"failed to start {self.binary}: {exc}") from exc
        try:
            stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
        except asyncio.TimeoutError:
            proc.kill()
            await proc.communicate()
            raise AgentError(f"opencode timed out after {timeout:.0f}s") from None
        stdout = stdout_b.decode("utf-8", errors="replace")
        stderr = _redact(stderr_b.decode("utf-8", errors="replace"), self.settings.llm_api_key)
        if proc.returncode:
            raise AgentError(
                f"opencode exited with code {proc.returncode}: {stderr[-500:].strip()}"
            )
        text = parse_opencode_output(stdout)
        if not text:
            raise AgentError(f"opencode returned no text; stderr: {stderr[-500:].strip()}")
        return text


class CommandRuntime:
    """Generic external CLI runtime configured with a command template."""

    name = "command"

    def __init__(
        self, settings: Settings, workdir: Path, *, editor: bool = False
    ) -> None:
        self.settings = settings
        self.workdir = workdir
        self.editor = editor
        self.profile = (settings.agent_profile or "director").strip()
        self.model = settings.agent_model.strip()
        self.command = settings.agent_command.strip()
        if not self.command:
            raise AgentError(
                "REALIZER_AGENT_COMMAND is required when REALIZER_AGENT_TYPE=command"
            )
        self.system_file = workdir / PLAIN_AGENT_SUBDIR / f"{self.profile}.system.txt"

    def install(self, skill_names: Sequence[str]) -> None:
        install_skills(self.workdir, skill_names)
        write_agent_definition(
            self.workdir, self.settings, skill_names, editor=self.editor
        )

    async def run(
        self, prompt: str, *, files: Sequence[Path] = (), timeout: float = 300.0
    ) -> str:
        prompt_path: Path | None = None
        try:
            with tempfile.NamedTemporaryFile(
                "w",
                encoding="utf-8",
                delete=False,
                dir=str(self.workdir),
                prefix=".realizer-prompt-",
                suffix=".txt",
            ) as handle:
                handle.write(prompt)
                prompt_path = Path(handle.name)
            existing = [Path(path) for path in files if Path(path).is_file()]
            values = {
                "prompt_file": shlex.quote(str(prompt_path)),
                "system_file": shlex.quote(str(self.system_file)),
                "model": shlex.quote(self.model),
                "agent": shlex.quote(self.profile),
                "files": " ".join(shlex.quote(str(path)) for path in existing),
            }
            try:
                command = self.command.format(**values)
            except (KeyError, ValueError) as exc:
                raise AgentError(f"invalid REALIZER_AGENT_COMMAND template: {exc}") from exc
            env = os.environ.copy()
            if self.settings.llm_api_key:
                env["REALIZER_LLM_API_KEY"] = self.settings.llm_api_key
            try:
                proc = await asyncio.create_subprocess_shell(
                    command,
                    cwd=str(self.workdir),
                    env=env,
                    stdin=asyncio.subprocess.DEVNULL,
                    stdout=asyncio.subprocess.PIPE,
                    stderr=asyncio.subprocess.PIPE,
                )
            except OSError as exc:
                raise AgentError(f"failed to start agent command: {exc}") from exc
            try:
                stdout_b, stderr_b = await asyncio.wait_for(proc.communicate(), timeout=timeout)
            except asyncio.TimeoutError:
                proc.kill()
                await proc.communicate()
                raise AgentError(f"agent command timed out after {timeout:.0f}s") from None
            stdout = stdout_b.decode("utf-8", errors="replace").strip()
            stderr = _redact(
                stderr_b.decode("utf-8", errors="replace"), self.settings.llm_api_key
            )
            if proc.returncode:
                raise AgentError(
                    f"agent command exited with code {proc.returncode}: {stderr[-500:].strip()}"
                )
            if not stdout:
                raise AgentError(f"agent command returned no text; stderr: {stderr[-500:].strip()}")
            return stdout
        finally:
            if prompt_path is not None:
                prompt_path.unlink(missing_ok=True)


def build_runtime(
    settings: Settings, workdir: Path, *, editor: bool = False
) -> AgentRuntime:
    kind = (settings.agent_type or "opencode").strip().lower()
    if kind in {"opencode", "open-code"}:
        return OpenCodeRuntime(settings, workdir, editor=editor)
    if kind in {"command", "cli"}:
        return CommandRuntime(settings, workdir, editor=editor)
    raise AgentError(
        f"unsupported REALIZER_AGENT_TYPE {settings.agent_type!r}; "
        "supported values: opencode, command"
    )


# ---------------------------------------------------------------------------
# Agent director
# ---------------------------------------------------------------------------


class AgentDirector:
    """The LLM director driven by an external agent runtime."""

    def __init__(
        self,
        settings: Settings,
        *,
        runtime: AgentRuntime | None = None,
        editor_runtime: AgentRuntime | None = None,
        fallback: Director | None = None,
        workdir: Path | None = None,
    ) -> None:
        self.settings = settings
        self.fallback = fallback or RuleDirector()
        self.skill_names = parse_skill_names(settings.agent_skills)
        if workdir is not None:
            self.workdir = Path(workdir)
        elif settings.agent_workdir.strip():
            self.workdir = Path(settings.agent_workdir).expanduser()
        else:
            self.workdir = PACKAGE_ROOT
        self.runtime = runtime or build_runtime(settings, self.workdir)
        self.editor_runtime = editor_runtime
        self._editor_installed = False
        self.name = f"agent:{getattr(self.runtime, 'name', settings.agent_type)}"
        self.system_prompt = build_agent_system_prompt(settings, self.skill_names)
        # Install the both prompt-writing skills and the generated agent profile
        # every time the LLM director starts.
        self.runtime.install(self.skill_names)
        log.info(
            "agent director ready: runtime=%s profile=%s skills=%s workdir=%s",
            self.name,
            settings.agent_profile,
            ",".join(self.skill_names),
            self.workdir,
        )

    def _get_editor_runtime(self) -> AgentRuntime:
        """Build and install the side-effect-free preview runtime on first use."""
        kind = (self.settings.agent_type or "opencode").strip().lower()
        if isinstance(self.editor_runtime, CommandRuntime) or (
            self.editor_runtime is None and kind in {"command", "cli"}
        ):
            raise AgentError(
                "edit_project requires OpenCode because generic command runtimes "
                "cannot enforce a side-effect-free editor profile; no command was executed"
            )
        if self.editor_runtime is None:
            profile = (self.settings.agent_profile or "director").strip()
            editor_settings = self.settings.model_copy(
                update={"agent_profile": f"{profile}-editor"}
            )
            self.editor_runtime = build_runtime(
                editor_settings, self.workdir, editor=True
            )
        if not self._editor_installed:
            self.editor_runtime.install(self.skill_names)
            self._editor_installed = True
        return self.editor_runtime

    def _message(
        self,
        payload: dict[str, Any],
        *,
        use_skills: bool,
        mentions: Sequence[str] | None = None,
    ) -> str:
        body = json.dumps(payload, ensure_ascii=False, indent=2)
        if not use_skills:
            return body
        names = list(mentions or self.skill_names)
        mention_text = " ".join(f"@{name}" for name in names)
        if set(names) == set(self.skill_names) and len(names) == len(self.skill_names):
            instruction = "Load both skills with the skill tool and follow their workflows."
        else:
            instruction = "Load the mentioned skill(s) with the skill tool and follow their workflows."
        return (
            f"Use the installed skills: {mention_text}\n"
            f"{instruction}\n\n"
            + body
        )

    def _warning(self, exc: BaseException) -> str:
        return _redact(str(exc), self.settings.llm_api_key)[:300]

    async def _plan_shot(
        self,
        state: WorldState,
        intent: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> DirectorDecision:
        payload = {
            "task": "plan_shot",
            "intent": intent,
            "world_state": state.model_dump(mode="json"),
            "has_last_frame": bool(state.continuity.last_frame),
            "models": model_info(self.settings),
        }
        if context:
            payload.update(context)
        frame = _local_frame(state.continuity.last_frame) if self.settings.llm_vision else None
        files = [frame] if frame else []
        prompt = self._message(payload, use_skills=True)
        content = await self.runtime.run(
            prompt, files=files, timeout=self.settings.agent_timeout
        )
        return parse_decision(content, state, source=self.name)

    async def decide(
        self,
        state: WorldState,
        intent: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> DirectorDecision:
        try:
            return await self._plan_shot(state, intent, context=context)
        except Exception as exc:
            decision = await self.fallback.decide(state, intent)
            decision.warning = (
                f"agent director failed ({self._warning(exc)}); used rule director"
            )
            return decision

    async def plan_shot(
        self,
        state: WorldState,
        intent: str,
        *,
        context: dict[str, Any] | None = None,
    ) -> DirectorDecision:
        """Plan one shot without the interactive rule-director fallback."""
        return await self._plan_shot(state, intent, context=context)

    async def plan_scene(
        self,
        script: str,
        *,
        constraints: dict[str, Any] | None = None,
    ) -> ScriptPlan:
        """Turn a full screenplay into characters, scenes and planned shots."""
        if not script.strip():
            raise AgentError("screenplay is empty")
        payload = {
            "task": "plan_scene",
            "script": script,
            "models": model_info(self.settings),
            "constraints": constraints
            or {
                "max_shots": 10,
                "min_duration_s": 4,
                "max_duration_s": 12,
                "acceptance": (
                    "visual + technical; exact on-screen text and dialogue "
                    "audio are handled in post-production"
                ),
            },
        }
        prompt = self._message(payload, use_skills=True)
        last_exc: BaseException | None = None
        for attempt in range(2):
            try:
                content = await self.runtime.run(
                    prompt, timeout=self.settings.agent_timeout
                )
                return parse_script_plan(content)
            except Exception as exc:
                last_exc = exc
                if attempt == 1:
                    break
                payload["correction"] = (
                    "The previous reply could not be parsed as a ScriptPlan: "
                    f"{self._warning(exc)}. Return only one valid JSON object "
                    "matching the plan_scene schema."
                )
                prompt = self._message(payload, use_skills=True)
        raise AgentError(f"plan_scene failed: {self._warning(last_exc)}") from last_exc

    async def edit_project(
        self,
        project: dict[str, Any],
        message: str,
        history: list[dict[str, Any]],
    ) -> dict[str, Any]:
        """Return a reply and bounded, unapplied whole-project edit proposal."""
        payload = {
            "task": "edit_project",
            "project": project,
            "message": message,
            "history": history,
        }
        prompt = self._message(payload, use_skills=False)
        runtime = self._get_editor_runtime()
        last_exc: BaseException | None = None
        for attempt in range(2):
            try:
                content = await runtime.run(
                    prompt, timeout=self.settings.agent_timeout
                )
                text = content.strip()
                if text.startswith("```"):
                    text = text.split("```", 2)[1]
                    if text.startswith("json"):
                        text = text[4:]
                start, end = text.find("{"), text.rfind("}")
                if start == -1 or end == -1:
                    raise ValueError("no JSON object in edit_project reply")
                data = loads_json_object(text[start : end + 1])
                if set(data) != {"reply", "changes"}:
                    raise ValueError(
                        "edit_project reply must contain exactly reply and changes"
                    )
                reply = data["reply"]
                raw_changes = data["changes"]
                if not isinstance(reply, str):
                    raise ValueError("edit_project reply must be a string")
                if not isinstance(raw_changes, dict):
                    raise ValueError("edit_project changes must be an object")
                changes = ProjectChanges.model_validate(raw_changes)
                return {
                    "reply": reply,
                    "changes": changes.model_dump(mode="json", exclude_unset=True),
                }
            except Exception as exc:
                last_exc = exc
                if attempt == 1:
                    break
                payload["correction"] = (
                    "The previous reply was not a valid edit_project result: "
                    f"{self._warning(exc)}. Return only one JSON object with exactly "
                    "reply (string) and changes (a valid ProjectChanges object)."
                )
                prompt = self._message(payload, use_skills=False)
        raise AgentError(f"edit_project failed: {self._warning(last_exc)}") from last_exc

    async def review_shot(
        self,
        *,
        video_path: Path,
        shot_context: dict[str, Any],
        plan_prompt: str,
        storyboard_prompt: str,
        technical: dict[str, Any],
        contact_sheet: Path | None = None,
        first_frame: Path | None = None,
        policy: dict[str, Any] | None = None,
        attempt: int = 1,
    ) -> ShotReview:
        """Ask the agent to inspect the full generated video and accept/reject it."""
        video_path = Path(video_path).expanduser()
        if not video_path.is_file():
            raise AgentError(f"review_shot requires a video: {video_path}")
        contact = Path(contact_sheet).expanduser() if contact_sheet is not None else None
        frame = Path(first_frame).expanduser() if first_frame is not None else None
        payload = {
            "task": "review_shot",
            "video_path": str(video_path.resolve()),
            "contact_sheet_path": (
                str(contact.resolve()) if contact is not None and contact.is_file() else None
            ),
            "first_frame_path": (
                str(frame.resolve()) if frame is not None and frame.is_file() else None
            ),
            "shot_context": shot_context,
            "plan_prompt": plan_prompt,
            "storyboard_prompt": storyboard_prompt,
            "technical": technical,
            "policy": policy
            or {
                "accept_score_min": 60,
                "verify_audio_content": False,
                "verify_screen_text_exact": False,
                "technical_gate_mandatory": True,
            },
            "attempt": attempt,
            "review_hint": (
                "Inspect the full video at video_path yourself. ffmpeg/ffprobe and "
                "the shell/read tools are available; extract frames as needed. The "
                "contact sheet is only an optional reference."
            ),
        }
        mentions = ["universal-cinematic-video-prompting"]
        prompt = self._message(payload, use_skills=True, mentions=mentions)
        last_exc: BaseException | None = None
        for attempt_no in range(2):
            try:
                content = await self.runtime.run(
                    prompt, timeout=self.settings.agent_timeout
                )
                return parse_shot_review(content)
            except Exception as exc:
                last_exc = exc
                if attempt_no == 1:
                    break
                payload["correction"] = (
                    "The previous reply could not be parsed as a ShotReview: "
                    f"{self._warning(exc)}. Return only one valid JSON object "
                    "matching the review_shot schema."
                )
                prompt = self._message(payload, use_skills=True, mentions=mentions)
        raise AgentError(f"review_shot failed: {self._warning(last_exc)}") from last_exc

    async def predict(self, state: WorldState) -> str:
        payload = {
            "task": "predict_next_intent",
            "world_state": state.model_dump(mode="json"),
            "last_narrative": state.narrative,
        }
        prompt = self._message(payload, use_skills=False)
        try:
            content = await self.runtime.run(prompt, timeout=self.settings.agent_timeout)
        except Exception:
            return await self.fallback.predict(state)
        text = self._first_line(content)
        if not text or text.startswith("{"):
            return await self.fallback.predict(state)
        return text[:60] or "继续前进"

    async def check_drift(self, state: WorldState, frame: str) -> str | None:
        if not self.settings.llm_vision:
            return await self.fallback.check_drift(state, frame)
        frame_path = _local_frame(frame)
        payload = {
            "task": "check_drift",
            "world_state": state.model_dump(mode="json"),
            "frame_attached": bool(frame_path),
        }
        prompt = self._message(payload, use_skills=False)
        try:
            content = await self.runtime.run(
                prompt,
                files=[frame_path] if frame_path else [],
                timeout=self.settings.agent_timeout,
            )
        except Exception:
            return await self.fallback.check_drift(state, frame)
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end == -1:
            return None
        try:
            data = loads_json_object(content[start : end + 1])
        except ValueError:
            return None
        contradiction = data.get("contradiction")
        if isinstance(contradiction, str):
            contradiction = contradiction.strip().lower() in {"1", "true", "yes", "on"}
        note = str(data.get("note") or "").strip()
        return note[:160] if contradiction and note else None

    @staticmethod
    def _first_line(content: str) -> str:
        stripped = content.strip()
        if not stripped:
            return ""
        return stripped.strip('"').splitlines()[0].strip()


# ---------------------------------------------------------------------------
# Small installer/test CLI
# ---------------------------------------------------------------------------


def _install(settings: Settings) -> list[Path]:
    workdir = (
        Path(settings.agent_workdir).expanduser()
        if settings.agent_workdir.strip()
        else PACKAGE_ROOT
    )
    runtime = build_runtime(settings, workdir)
    skills = parse_skill_names(settings.agent_skills)
    runtime.install(skills)
    return [workdir / SKILLS_SUBDIR / name for name in skills]


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Install the Realizer agent skills/profile, or run a prompt through the configured agent."
    )
    parser.add_argument(
        "--prompt",
        help="optional prompt to run through the configured agent after installing",
    )
    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO, format="%(levelname)s %(message)s")
    settings = Settings.from_env()
    installed = _install(settings)
    print(f"installed skills: {', '.join(str(path) for path in installed)}")
    if args.prompt:
        workdir = (
            Path(settings.agent_workdir).expanduser()
            if settings.agent_workdir.strip()
            else PACKAGE_ROOT
        )
        runtime = build_runtime(settings, workdir)
        print(asyncio.run(runtime.run(args.prompt, timeout=settings.agent_timeout)))
    return 0


if __name__ == "__main__":  # pragma: no cover - manual CLI helper
    raise SystemExit(main())
