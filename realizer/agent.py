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
import contextvars
import json
import logging
import os
import re
import shlex
import shutil
import tempfile
from contextlib import contextmanager
from pathlib import Path
from typing import Any, Iterator, Protocol, Sequence

from PIL import Image

from .config import Settings
from .director import Director, RuleDirector, complete_chat, loads_json_object, parse_decision
from .film_references import (
    ImageReview,
    KeyframePlan,
    ReferencePlan,
    parse_image_review,
    parse_keyframe_plan,
    parse_reference_plan,
)
from .media import extract_first_frame, extract_frame_at, extract_last_frame, to_media_url
from .projects import ProjectChanges
from .scene import (
    PlanShot,
    ScriptPlan,
    ShotReview,
    parse_script_plan,
    parse_shot_review,
)
from .world import DirectorDecision, WorldState

log = logging.getLogger(__name__)
_agent_session_scope: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agent_session_scope", default=None
)
_agent_session_seed: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agent_session_seed", default=None
)
_agent_project_path: contextvars.ContextVar[str | None] = contextvars.ContextVar(
    "agent_project_path", default=None
)


@contextmanager
def agent_session_scope(
    scope: str,
    session_id: str | None = None,
    project_path: str | None = None,
) -> Iterator[None]:
    """Bind all Agent calls in this context to one project/run session."""
    token = _agent_session_scope.set(scope)
    seed_token = _agent_session_seed.set(session_id)
    path_token = _agent_project_path.set(project_path)
    try:
        yield
    finally:
        _agent_session_scope.reset(token)
        _agent_session_seed.reset(seed_token)
        _agent_project_path.reset(path_token)


DEFAULT_SKILLS = ("h3-prompt-writing", "universal-cinematic-video-prompting")
H3_SKILL = "h3-prompt-writing"
SEEDANCE_SKILL = "seedance-2-6-flash"
SEEDREAM_SKILL = "seedream-prompt"
CINEMATIC_IMAGE_SKILL = "cinematic-image-prompt"
UNIVERSAL_SKILL = "universal-cinematic-video-prompting"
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


def effective_skill_names(settings: Settings) -> list[str]:
    """Choose model-specific prompt skills for the active video/image models."""
    names = parse_skill_names(settings.agent_skills)
    if settings.h3_provider.lower() == "seedance":
        names = [name for name in names if name not in {H3_SKILL, SEEDANCE_SKILL}]
        names.insert(0, SEEDANCE_SKILL)
    else:
        names = [name for name in names if name != SEEDANCE_SKILL]
        if H3_SKILL not in names:
            names.insert(0, H3_SKILL)
    if settings.image_model.strip():
        if CINEMATIC_IMAGE_SKILL not in names:
            names.append(CINEMATIC_IMAGE_SKILL)
    else:
        names = [name for name in names if name != CINEMATIC_IMAGE_SKILL]
    if "seedream" in (settings.image_model or "").casefold():
        if SEEDREAM_SKILL not in names:
            names.append(SEEDREAM_SKILL)
    else:
        names = [name for name in names if name != SEEDREAM_SKILL]
    return names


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
            f"up to {settings.h3_max_duration or 15}s; "
            f"audio {'enabled' if settings.h3_audio else 'disabled'})"
        )
        family = "h3"
    elif provider == "sand":
        video = f"Sand AI {settings.sand_model} (Ark-compatible endpoint; 1080p; 4-20s)"
        family = "sand"
    elif provider == "omni":
        video = f"local vLLM-Omni FastH3 at {settings.omni_base_url} (5-14s; 1344x768)"
        family = "h3"
    elif provider == "seedance":
        video = (
            f"TokenHub Seedance {settings.seedance_model} "
            "(Ark-compatible task API; 480p/720p/1080p; up to 30s; "
            "10 reference images, 5 reference videos, 5 reference audios)"
        )
        family = "seedance"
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

## Project file structure

When `project_path` is present, read that `project.json` with the read tool before
answering. It is the authoritative current project state. Only files inside the
project directory are readable; do not read unrelated files.

The project file is a `Project` JSON object with this structure (some optional
fields may be absent):

```json
{
  "id": "project-id",
  "title": "title",
  "status": "draft|scene_ready|...",
  "script": "screenplay text",
  "revision": 123,
  "scene_plan": {
    "title": "...",
    "logline": "...",
    "characters": [
      {"id": "wang_miao", "name": "王邈", "gender": "female",
       "age": "around 30", "appearance": "...", "costume": "...", "notes": "..."}
    ],
    "scenes": [
      {"heading": "...", "location": "...", "time_of_day": "night",
       "weather": "...", "style": "...", "objects": ["..."],
       "shots": [
         {"id": "shot_1", "beat": "...", "characters": ["wang_miao"],
          "duration": 6, "dialogue": [], "screen_text": [],
          "shot_design": "...", "prompt_brief": "...",
          "continuity": "hard_cut|continue_previous|from_shot",
          "from_shot": null, "allow_static": false}
       ]}
    ]
  },
  "reference_plan": {
    "characters": [{"character_id": "wang_miao",
      "views": [{"id": "front", "prompt": "...", "reference_ids": []}]}],
    "scenes": [{"scene_index": 0,
      "images": [{"id": "wide", "prompt": "...", "reference_ids": []}]}]
  },
  "reference_assets": [
    {"id": "character:wang_miao:front", "kind": "character",
     "owner": "wang_miao", "prompt": "...", "references": [],
     "path": "references/...", "review": {}, "attempts": []}
  ],
  "references": {
    "actors": {}, "costumes": {}, "scenes": {},
    "actor_views": {"wang_miao": [{"id": "front", "prompt": "...",
      "image": "references/...", "source": "...", "stale": false}]}
  },
  "shots": [
    {
      "id": "shot_1", "scene_index": 0, "beat": "...",
      "characters": ["wang_miao"], "duration": 6,
      "dialogue": [], "screen_text": [], "shot_design": "...",
      "prompt_brief": "...", "continuity": "hard_cut|continue_previous|from_shot",
      "from_shot": null, "scene_reference_shots": [],
      "allow_static": false,
      "keyframes": {
        "mode": "first_only|first_last",
        "first_prompt": "... or null", "last_prompt": "... or null",
        "reference_image_ids": ["character:wang_miao:front",
          "shot:shot_2:first", "shot:shot_4:last"],
        "first_source": "generated|previous|from_shot|previous_video",
        "last_source": "generated|none",
        "first_review": {}, "last_review": {}, "attempts": []
      },
      "plan": {
        "prompt": "video prompt", "mode": "t2v|i2v|r2v",
        "duration": 6, "ratio": "adaptive|16:9", "resolution": "768P",
        "hard_cut": true, "rationale": "...",
        "effective_continuity": "hard_cut|continue_previous|from_shot",
        "first_frame_source": "shot_2 or null", "first_frame_attempt": 7
      },
      "storyboard_prompt": "...",
      "attempts": [
        {"attempt": 1, "accepted": false, "clip": "shots/...",
         "contact_sheet": "shots/...", "plan": {}, "technical": {},
         "technical_pass": true, "review": {}, "storyboard_prompt": "..."}
      ],
      "selected_attempt": null, "selected_frame": null,
      "status": "needs_plan|accepted|reviewed|...",
      "workflow_status": "needs_keyframes|keyframes_reviewed|prompt_ready|accepted|...",
      "stale": false, "plan_stale": false, "state_revision": 9,
      "workflow_gate": null
    }
  ],
  "workflow_status": "running|awaiting_user|paused|complete",
  "workflow_gate": null,
  "workflow_pause": null,
  "chat": [{"role": "user|assistant", "content": "...", "at": 1.0}],
  "active_job": null,
  "last_job": null,
  "master": null,
  "agent_session_id": "ses_..."
}
```

Editable fields are the paths in `edit_contract`; server-owned fields
(`attempts`, `selected_attempt`, `selected_frame`, `status`, `stale`,
`plan_stale`, `state_revision`, `workflow_gate`, `workflow_pause`,
`active_job`, `last_job`, `master`, `agent_session_id`, etc.) are read-only.
Use the file to inspect the current shot/design/reference state; do not ask the
user to paste state that is already in this file.

## Installed skills

Configured skills: @@SKILL_NAMES@@

@@SKILL_SECTION@@

For `plan_scene` and `plan_shot`, use the `skill` tool to load the installed
skills relevant to the active video model before answering and follow their
workflows. For `review_shot`, load `universal-cinematic-video-prompting` for
its audit criteria; the model-specific prompt skill is not needed unless you
are revising a prompt. Use the universal skill to design shots and compose
storyboards; use the active model skill to serialize `plan.prompt` for the
configured video backend.

When an image model is configured, load `cinematic-image-prompt` before
writing any `plan_references`, `plan_keyframes` or `revise_image_prompt` image
prompt. It defines the model-neutral scene, camera, light, material and
continuity method. When the configured image model is Seedream, also load
`seedream-prompt` for its Seedream-specific reference, text, edit and repair
rules. Keep reference labels consistent and use only assets that really exist.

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
  multiple shots in one clip. A single clip may still use the active model
  skill's single-shot labeling.
- The prompt describes motion and change, not a still image: camera path, what
  enters or leaves the frame, lighting/weather changes, sound. Be concrete and
  filmable; avoid abstract praise such as "cinematic" or "beautiful" on its own.
- Keep the established visual style and the user's language for place names.
  Keep the final `plan.prompt` within the active model's limit (H3: 7000
  characters) and follow the active model skill's required structure.
- `storyboard_prompt` is the complete model-independent cinematic/storyboard
  prompt you composed with `universal-cinematic-video-prompting`. It is
  recorded and displayed later. It may be longer or differently structured than
  the model-native `plan.prompt`; do not use it for a terse summary.
- `plan.prompt` is the exact prompt handed to the video model. Do not put the
  world-state JSON in it and do not leave unresolved placeholders other than
  the active model skill's required reference labels when they apply.
- `patch` must describe the world state *after* this shot (location, time,
  weather, camera, visible objects, one-sentence narrative). Use `null` for
  fields you cannot determine; do not fabricate them.

## Tasks

The user message is a JSON object with a `task` field:

- `plan_scene` — read the full screenplay in `script` and return ONLY the
  `ScriptPlan` JSON described below. Load the relevant installed skills; use
  the universal skill for shot design. Do not write final video prompts in this
  task.
- `plan_references` — read the `script_plan` and return ONLY the
  `ReferencePlan` JSON described below: the character reference views and scene
  reference images this film needs. Decide the number of views/images per
  character and scene from the story; do not use a fixed count. Every character
  in the script plan needs at least one view and every scene needs at least one
  image. Reference images by their global id
  (`character:<character_id>:<view_id>` / `scene:<scene_index>:<image_id>`);
  `reference_ids` may only point at images earlier in the plan. Give every
  image a complete prompt (subject, composition, lighting, style and the
  elements that must stay consistent); do not rely on the image model to guess
  the screenplay.
- `plan_keyframes` — plan the image prompts for one shot's first and last
  frame before the video prompt is written. `shot` is the shot design and
  `references` is the catalog of accepted reference images (global id, kind,
  owner and file path). Load and follow `cinematic-image-prompt` before writing
  these image prompts; for Seedream also load and follow `seedream-prompt`.
  Choose the reference images this shot needs and return
  ONLY the `KeyframePlan` JSON described below. `first_frame_source` says
  whether the first frame is generated (for example `"generated"` or
  `"hard_cut"`) or reused from an earlier accepted shot (`"previous"`,
  `"from_shot"`); when it is reused, `first_frame_prompt` MUST be `null`, and
  `last_frame_prompt` is always required. Do not put the shot's own first frame
  into `reference_image_ids`; Realizer adds it as a reference when generating
  the last frame.
- **Keyframes are generated and reviewed before the video prompt.**
  `plan_keyframes` runs first, then Realizer generates the first/last frames,
  then `plan_shot` runs with those reviewed frames. `plan_shot` must use them:
  the first frame is the start and the last frame is the end of the action, so
  `plan.prompt` describes the motion, camera and change between them and must
  not ask for actions the fixed frames cannot support. If the frames conflict
  with the shot design, adapt the prompt to the frames instead of redesigning
  the frames.
- `revise_image_prompt` — rewrite a clean image prompt from a base prompt and
  reviewer feedback. Use the base prompt and feedback as constraints; do not
  append a raw `Review feedback` block. Return ONLY
  `{"prompt": "complete standalone prompt"}` with no prose.
- `review_image` — inspect the candidate image attached to this message and
  return ONLY the `ImageReview` JSON described below. The message carries the
  image prompt, the candidate `image_path`, any `reference_image_paths` it was
  generated from, the shot/character/scene `context`, the image `kind`
  (`character`, `scene`, `first_frame`, `last_frame`) and the attempt number.
  Judge the candidate against the context and the review criteria for its
  kind; accept only when it matches the design and the score is at least
  `policy.accept_score_min`. Use `feedback` for concrete instructions to fix
  the next generation. Do not call image-generation tools yourself.
- `plan_shot` — the normal director turn. Load the relevant installed skills,
  then return ONLY the JSON object described below. In the film pipeline,
  `shot_context` carries the shot brief, continuity, dialogue, screen text and
  any review feedback; follow it. `shot_context.previous_shots` carries every
  earlier shot's plan prompt, storyboard prompt, keyframe prompts, reference ids
  and selected review; use the whole sequence to preserve character, costume,
  prop, lighting, spatial and action continuity. `previous_shot` is the most
  recent entry for convenience.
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
  When `project_path` is provided, you MUST read that project.json with the read
  tool before answering; it is the authoritative current project state. Only
  that project file is readable; do not read other files. When revising video
  prompts or storyboards, load the relevant installed prompt-writing skills
  first.

  Field contract: the video prompt is `shots.<shot_id>.plan.prompt`; the
  storyboard prompt is `shots.<shot_id>.storyboard_prompt`; the first and last
  keyframe prompts are `shots.<shot_id>.keyframes.first_prompt` and
  `shots.<shot_id>.keyframes.last_prompt`. `shot_design`, `prompt_brief`,
  `beat`, `continuity`, `characters`, `dialogue`, `duration` and
  `scene_reference_shots` are editable design fields. You may change any field
  allowed by `ProjectChanges`; the user's request and the current project file
  decide what needs to change. When you change design fields for a shot that
  already has `plan.prompt` or `storyboard_prompt`, also update those prompt
  fields in the same edit so the video prompt continues to match the shot
  design; do not leave the old video prompt behind. Keyframe prompts can
  only be edited when keyframes already exist; a reused first frame and a
  first-only shot have no editable corresponding prompt. The keyframe reference
  list is `shots.<shot_id>.keyframes.reference_image_ids`; reference assets use
  their global ids. To use an earlier shot's first frame as a keyframe position
  reference, include that shot id in `scene_reference_shots` and use the id
  `shot:<shot_id>:first` (or `shot:<shot_id>:last`) in
  `keyframes.reference_image_ids`. Available reference
  asset ids are listed in `project.reference_assets[].id`; do not invent ids.
  When the user names a reference to delete, remove that exact id; preserve the other character
  references unless the user explicitly asks to remove them. Editing keyframe
  references or prompts never regenerates
  the image; the user retries the frame separately. You may change
  `shots.<shot_id>.keyframes.mode` between `first_only` and `first_last` when
  the user asks to switch keyframe mode; this changes the requirement, not the
  existing image files. Return a preview; never claim it is applied. In
  `reply`, describe the result as a proposed preview and ask the user to apply
  it; do not say "已修改", "已切换" or "已应用".

  Reference frame extraction tool: you may create a new reference asset from a
  generated shot video. Run this shell command from the project workdir:

  ```text
  python3 /home/dlb/realizer/tools/extract_reference_frame.py \
    --project-id <project_id> --shot-id <shot_id> --attempt <attempt> \
    --time <seconds> --asset-id frame:<shot_id>:<label> --prompt "<purpose>"
  ```

  `--attempt` may be omitted to use the selected or latest attempt. Use the
  `frame:<shot_id>:<label>` namespace for the new asset id; `shot:<shot_id>:first`
  and `shot:<shot_id>:last` are reserved for synthetic shot-frame references. The command
  extracts one full-resolution frame, saves it inside the project, adds a new
  `ReferenceAsset`, and prints its JSON including `id`. Use that id in
  `shots.<shot_id>.keyframes.reference_image_ids` in the same or a later edit.
  Only this extraction command is permitted in the editor profile; do not run
  other shell commands.

  To make a characterless hard-cut shot use `ref2va`, set
  `shots.<shot_id>.scene_reference_shots` to earlier accepted shot ids (for
  example `["shot_2"]`). Realizer resolves those frames as scene reference
  images. Do not set `plan.mode` alone: `plan.mode` is advisory and will not
  route a shot to `ref2va` without real reference inputs.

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
        "scene_reference_shots": ["shot_2"],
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
        "storyboard_prompt": "...",
        "keyframes": {
          "first_prompt": "optional new first-frame prompt",
          "last_prompt": "optional new last-frame prompt",
          "reference_image_ids": ["optional reference asset or shot:<id>:first ids"]
        }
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
        "scene_reference_shots": [],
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

In the film pipeline, `plan_shot` includes a `shot_context` object and a
`keyframe_paths` list containing the already reviewed first and last frames.
Both frames are attached as visual inputs. Follow them and the shot context:

- Every film-pipeline shot uses `mode: "i2v"` and effective video mode `fl2va`.
  Realizer injects both frame paths into the final plan; do not output paths.
- The first attached keyframe is the action's starting image and the last is its
  ending image. Write `plan.prompt` as the motion, camera movement and visual
  change between those exact images. Do not request action that conflicts with
  either fixed frame.
- `continue_previous` / `from_shot`: the first keyframe is reused from the
  referenced shot's generated last keyframe; do not set `hard_cut: true`.
  Compare all earlier shots' `plan_prompt`, `storyboard_prompt` and keyframe
  prompts in `shot_context.previous_shots`; do not invent a different layout,
  costume, prop state, light direction or action history that contradicts any
  earlier shot.
- `hard_cut`: both keyframes were newly generated for this shot. Set
  `hard_cut: true`; the first keyframe still anchors the opening image.
- On a video retake, these keyframes remain fixed. Adapt only the video prompt
  and storyboard to any review feedback; never request replacement keyframes.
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
- Split a short scene into 5-10 shots, each 4-30 seconds, within the active
  video model's duration limit. Keep one continuous
  action per shot. The first shot of the script is `hard_cut`. Use
  `continue_previous` for continuous action, `from_shot` with an earlier shot
  id when returning to an earlier setup, and `hard_cut` for a new location/time
  or an insert that should not continue the previous frame. Only reference an
  earlier shot id.
- Put dialogue and on-screen text verbatim in `dialogue` and `screen_text`.
- `allow_static` is true only for an intentional locked-off insert.
- Do not write final video prompts here; `plan_shot` does that.

## `plan_references` output shape

Return ONLY one JSON object, with no prose and no Markdown code fence.

{
  "characters": [
    {
      "character_id": "wang_miao",
      "views": [
        {
          "id": "front",
          "prompt": "complete image prompt for this view",
          "reference_ids": []
        },
        {
          "id": "side",
          "prompt": "complete image prompt for this view",
          "reference_ids": ["character:wang_miao:front"]
        }
      ]
    }
  ],
  "scenes": [
    {
      "scene_index": 0,
      "images": [
        {
          "id": "wide",
          "prompt": "complete image prompt for this scene image",
          "reference_ids": []
        }
      ]
    }
  ]
}

Rules:

- Global image ids are `character:<character_id>:<view_id>` and
  `scene:<scene_index>:<image_id>`; `id` values are local names such as
  `front`, `side`, `back`, `closeup` or `wide`.
- A character's first view is the base view (normally `front`); later views
  reference it or other already-listed views to keep the same identity. Scene
  images normally reference nothing, but may reference another already-listed
  image of the same scene to keep the same space. Do not reference images
  listed later.
- The reference/plan ids must be unique and every `reference_ids` entry must
  already exist earlier in the plan.
- No fixed counts: use as many views/images as the character and the scene
  actually need.
- Do not invent references outside this plan.

## `plan_keyframes` output shape

Return ONLY one JSON object, with no prose and no Markdown code fence.

{
  "first_frame_prompt": "complete image prompt or null",
  "last_frame_prompt": "complete image prompt",
  "reference_image_ids": ["character:wang_miao:front", "scene:0:wide"]
}

Rules:

- `last_frame_prompt` is always required: it describes the shot's final image,
  matching the shot design, the characters, the scene and the accepted
  reference images.
- `first_frame_prompt` is `null` when `first_frame_source` is `"previous"`,
  `"from_shot"` or `"previous_video"`; the first frame is reused. Otherwise it
  is required and describes the shot's opening image.
- `reference_image_ids` must only contain ids that exist in `references`.
  Select the character references for the characters in the shot and a scene
  reference for its scene, plus any other reference that keeps identity or
  continuity. Its order is the image order sent to the image model. In the
  prompts refer to these images as `图1`, `图2`, ... matching that order. For a
  last frame, Realizer appends this shot's own first frame after the
  selected references as the final image; refer to it as the final `图N`.
  Include each `scene_reference_shots` source as `shot:<id>:first` unless an
  explicit first/last shot reference covers it.
- The two prompts must be consistent with each other (same location, costume,
  lighting and style) because the video model interpolates between the frames.

## `review_image` output shape

Return ONLY one JSON object, with no prose and no Markdown code fence.

{
  "accepted": false,
  "score": 0,
  "issues": ["..."],
  "feedback": "concrete instruction for the next attempt, or null"
}

Rules:

- `score` is 0-100. Accept only when the image is good enough for its kind and
  the score is at least `policy.accept_score_min`; otherwise set
  `accepted: false` and explain what is wrong in `issues`.
- Character references: match the character's appearance, age, gender, costume
  and the requested view; base and additional views must show the same person;
  the subject is complete and clear with no extra people, text or watermark.
- Scene references: match the scene's location, time of day, weather, style
  and listed props; no people who are not required; a plausible spatial
  layout consistent with the film's style.
- First/last keyframes: match the shot design, storyboard and the provided
  character/scene references; keep identity and costume; the first frame is the
  start and the last frame the end of the action; no subtitles, watermarks or
  extra people.
- `feedback` must be actionable and specific (what to change, not just "bad");
  Realizer appends it to the next image prompt.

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
    names = list(skill_names or effective_skill_names(settings))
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
    elif info["video_family"] == "seedance":
        family_note = (
            "The configured backend is Seedance 2.6 Flash. After designing the "
            "shot with `universal-cinematic-video-prompting`, write `plan.prompt` "
            "using `seedance-2-6-flash`: first-frame/last-frame shots use the "
            "`first_frame`/`last_frame` roles and adaptive ratio; character hard "
            "cuts use `reference_image` roles. The model supports at most 10 "
            "reference images, 5 reference videos, 5 reference audios and 30s. "
            "Realizer maps first frames and reference images to the API; do not "
            "invent reference URLs or paths."
        )
    else:
        family_note = (
            f"The configured backend is `{info['video_family']}`. Use the "
            "`universal-cinematic-video-prompting` skill's model-adapter guidance "
            "for `plan.prompt`."
        )
    if settings.image_model.strip():
        image_note = (
            f"A separate image-generation model is labelled `{settings.image_model}` "
            "in this deployment; it may be used for reference/keyframe images, but "
            "you do not call it directly."
            + (
                " Load and follow `cinematic-image-prompt` before writing image prompts."
                if settings.image_model.strip()
                else ""
            )
            + (
                " For Seedream, also load and follow `seedream-prompt`."
                if "seedream" in settings.image_model.casefold()
                else ""
            )
        )
    else:
        image_note = (
            "No separate text-to-image model is wired into Realizer; first frames "
            "come from the previous clip's last frame, a supplied first frame or an "
            "existing asset. You cannot ask an image-generation tool to make one."
        )
    skill_descriptions = {
        UNIVERSAL_SKILL: (
            "`universal-cinematic-video-prompting` — model-independent cinematic "
            "shot design (narrative function, shot size, camera, blocking, "
            "continuity, sound, duration) and a model-independent storyboard prompt."
        ),
        H3_SKILL: (
            "`h3-prompt-writing` — MiniMax H3's official prompt structure for "
            "T2VA, I2VA, FL2VA, L2VA and Ref2VA, including the three core fields "
            "`integrated_multimodal_description`, `overall_soundscape` and "
            "`non_diegetic_music`."
        ),
        SEEDANCE_SKILL: (
            "`seedance-2-6-flash` — Doubao Seedance 2.6 Flash prompt engineering: "
            "task classification, first/last frame, multimodal reference roles, "
            "identity/continuity, sound design, limits and diagnostics."
        ),
        SEEDREAM_SKILL: (
            "`seedream-prompt` — Seedream 5.0/5.5 image prompt rules: natural "
            "language, reference roles, exact quoted text, locked edit regions and "
            "one-change-at-a-time repair."
        ),
        CINEMATIC_IMAGE_SKILL: (
            "`cinematic-image-prompt` — model-neutral cinematic image prompt method: "
            "story moment, witness camera, spatial layers, motivated light, material "
            "truth, reference roles and continuity."
        ),
    }
    skill_lines = [
        skill_descriptions.get(name, f"`{name}` — configured project skill.")
        for name in names
    ]
    if info["video_family"] == "seedance":
        skill_lines.append(
            "The H3 prompt skill is not selected for this Seedance deployment; "
            "use `seedance-2-6-flash` for `plan.prompt`."
        )
    skill_section = "\n".join(f"- {line}" for line in skill_lines)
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
        "@@SKILL_SECTION@@": skill_section,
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
            "  - action: read\n"
            "    resource: \"data/agent-film/*/project.json\"\n"
            "    effect: allow\n"
            "  - action: shell\n"
            "    resource: \"python3 /home/dlb/realizer/tools/extract_reference_frame.py*\"\n"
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
        f"steps: {max(1, int(settings.agent_steps))}\n"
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


def parse_opencode_session_id(stdout: str) -> str | None:
    """Extract the OpenCode session id from JSON event output."""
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
        part = event.get("part") if isinstance(event.get("part"), dict) else {}
        for value in (
            event.get("sessionID"),
            event.get("sessionId"),
            event.get("session_id"),
            part.get("sessionID"),
            part.get("sessionId"),
            part.get("session_id"),
        ):
            if value:
                return str(value)
    return None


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
    session_id: str | None = None,
) -> list[str]:
    args = [binary, "run", prompt]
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
    if session_id:
        args += ["--session", session_id]
    for path in files:
        args += ["--file", str(path)]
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
        self.last_session_id: str | None = None
        self._sessions: dict[str, str] = {}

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
        self,
        prompt: str,
        *,
        files: Sequence[Path] = (),
        timeout: float = 300.0,
        session_id: str | None = None,
    ) -> str:
        existing = [Path(path) for path in files if Path(path).is_file()]
        scope = _agent_session_scope.get() or "default"
        if session_id is None:
            session_id = self._sessions.get(scope) or _agent_session_seed.get()
        args = _opencode_args(
            self.binary,
            self.profile,
            self.model,
            prompt,
            existing,
            standalone=self.standalone,
            session_id=session_id,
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
        self.last_session_id = parse_opencode_session_id(stdout) or session_id
        if self.last_session_id:
            self._sessions[scope] = self.last_session_id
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
        self.skill_names = effective_skill_names(settings)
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

    def session_id(self, project_id: str) -> str | None:
        """Return the current OpenCode session for a project, if one exists."""
        if isinstance(self.runtime, OpenCodeRuntime):
            return self.runtime._sessions.get(project_id)
        return None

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
        if (
            isinstance(self.runtime, OpenCodeRuntime)
            and isinstance(self.editor_runtime, OpenCodeRuntime)
        ):
            # Human edits and system calls must continue the same OpenCode
            # conversation for a project.
            self.editor_runtime._sessions = self.runtime._sessions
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
        project_path = _agent_project_path.get()
        if project_path and isinstance(payload, dict) and "project_path" not in payload:
            payload = {**payload, "project_path": project_path}
        body = json.dumps(payload, ensure_ascii=False, indent=2)
        if not use_skills:
            return body
        names = list(mentions or self.skill_names)
        mention_text = " ".join(f"@{name}" for name in names)
        if set(names) == set(self.skill_names) and len(names) == len(self.skill_names):
            instruction = "Load the installed skills relevant to this task with the skill tool and follow their workflows."
        else:
            instruction = "Load the mentioned skill(s) with the skill tool and follow their workflows."
        return (
            f"Use the installed skills: {mention_text}\n"
            f"{instruction}\n\n"
            + body
        )

    def _warning(self, exc: BaseException) -> str:
        return _redact(str(exc), self.settings.llm_api_key)[:300]

    async def _plan_shot_with_chat(
        self,
        *,
        payload: dict[str, Any],
        state: WorldState,
        files: Sequence[Path],
    ) -> DirectorDecision:
        """Plan from actual multimodal content when OpenCode drops attachments."""
        content: list[dict[str, Any]] = [
            {"type": "text", "text": self._message(payload, use_skills=False)}
        ]
        for path in files:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": to_media_url(str(path))},
                }
            )
        answer = await complete_chat(
            self.settings,
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": content},
            ],
        )
        return parse_decision(answer, state, source=self.name)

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
        keyframe_values: list[str] = []
        if context:
            context = dict(context)
            keyframe_values = [
                str(value) for value in context.get("keyframe_paths") or []
            ]
            if keyframe_values:
                context["keyframe_paths"] = keyframe_values
            payload.update(context)
        keyframes = [_local_frame(value) for value in keyframe_values]
        missing = [
            value for value, keyframe in zip(keyframe_values, keyframes, strict=True)
            if keyframe is None
        ]
        if missing:
            raise AgentError(
                "plan_shot keyframe is not a readable local file: "
                + ", ".join(missing)
            )
        if keyframe_values and not self.settings.llm_vision:
            raise AgentError(
                "plan_shot keyframes require vision; enable llm_vision instead of "
                "continuing with a text-only prompt"
            )
        frame = _local_frame(state.continuity.last_frame) if self.settings.llm_vision else None
        files = [frame] if frame else []
        for keyframe in keyframes:
            if keyframe is not None and keyframe not in files:
                files.append(keyframe)
        if keyframe_values and getattr(self.runtime, "name", "") == "opencode":
            if not self._images_are_readable(files):
                raise AgentError(
                    "plan_shot keyframes must be readable images for direct vision"
                )
            try:
                return await self._plan_shot_with_chat(
                    payload=payload, state=state, files=files
                )
            except Exception as exc:
                raise AgentError(
                    "plan_shot direct vision failed; refusing text-only "
                    f"continuation: {self._warning(exc)}"
                ) from exc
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
                "max_duration_s": 30,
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

    async def plan_references(self, plan: ScriptPlan) -> ReferencePlan:
        """Plan the character views and scene images the film needs."""
        payload = {
            "task": "plan_references",
            "script_plan": plan.model_dump(mode="json"),
            "models": model_info(self.settings),
        }
        prompt = self._message(payload, use_skills=True)
        last_exc: BaseException | None = None
        for attempt in range(2):
            try:
                content = await self.runtime.run(
                    prompt, timeout=self.settings.agent_timeout
                )
                return parse_reference_plan(content)
            except Exception as exc:
                last_exc = exc
                if attempt == 1:
                    break
                payload["correction"] = (
                    "The previous reply could not be parsed as a ReferencePlan: "
                    f"{self._warning(exc)}. Return only one valid JSON object "
                    "matching the plan_references schema."
                )
                prompt = self._message(payload, use_skills=True)
        raise AgentError(f"plan_references failed: {self._warning(last_exc)}") from last_exc

    async def plan_keyframes(
        self,
        *,
        shot: PlanShot,
        shot_context: dict[str, Any],
        references: list[dict[str, Any]],
        first_frame_source: str,
    ) -> KeyframePlan:
        """Plan a shot's first/last-frame prompts before the video prompt."""
        payload = {
            "task": "plan_keyframes",
            "shot": shot.model_dump(mode="json"),
            "shot_context": shot_context,
            "references": references,
            "first_frame_source": first_frame_source,
            "models": model_info(self.settings),
        }
        image_skills = [
            name
            for name in (CINEMATIC_IMAGE_SKILL, SEEDREAM_SKILL)
            if name in self.skill_names
        ]
        prompt = self._message(
            payload,
            use_skills=bool(image_skills),
            mentions=image_skills or None,
        )
        last_exc: BaseException | None = None
        for attempt in range(2):
            try:
                content = await self.runtime.run(
                    prompt, timeout=self.settings.agent_timeout
                )
                return parse_keyframe_plan(content)
            except Exception as exc:
                last_exc = exc
                if attempt == 1:
                    break
                payload["correction"] = (
                    "The previous reply could not be parsed as a KeyframePlan: "
                    f"{self._warning(exc)}. Return only one valid JSON object "
                    "matching the plan_keyframes schema; last_frame_prompt is "
                    "required and first_frame_prompt is null for reused frames."
                )
                prompt = self._message(payload, use_skills=True)
        raise AgentError(f"plan_keyframes failed: {self._warning(last_exc)}") from last_exc

    async def edit_project(
        self,
        project: dict[str, Any],
        message: str,
        history: list[dict[str, Any]],
        *,
        project_id: str | None = None,
        project_path: str | None = None,
    ) -> dict[str, Any]:
        """Return a reply and bounded, unapplied whole-project edit proposal."""
        payload = {
            "task": "edit_project",
            "project": project,
            "project_id": project_id,
            "project_path": project_path,
            "message": message,
            "history": history,
            "edit_contract": {
                "video_prompt": "shots.<shot_id>.plan.prompt",
                "storyboard_prompt": "shots.<shot_id>.storyboard_prompt",
                "keyframe_prompts": {
                    "first": "shots.<shot_id>.keyframes.first_prompt",
                    "last": "shots.<shot_id>.keyframes.last_prompt",
                },
                "keyframe_references": "shots.<shot_id>.keyframes.reference_image_ids",
        "keyframe_mode": "shots.<shot_id>.keyframes.mode",
                "shot_reference_id": "shot:<shot_id>:first|last",
                "reference_catalog": "project.reference_assets[].id",
                "project_file": project_path,
                "design_fields": [
                    "beat",
                    "shot_design",
                    "prompt_brief",
                    "continuity",
                    "characters",
                    "dialogue",
                    "screen_text",
                    "duration",
                    "from_shot",
                    "scene_reference_shots",
                ],
            },
        }
        runtime = self._get_editor_runtime()
        # OpenCodeRuntime keeps one session per active project scope. The session
        # already carries prior turns, so omit the history only when it exists.
        scope = _agent_session_scope.get()
        has_session = (
            isinstance(runtime, OpenCodeRuntime)
            and bool(
                scope
                and (
                    runtime._sessions.get(scope)
                    or _agent_session_seed.get()
                )
            )
        )
        if has_session and payload.get("history"):
            payload["history"] = []
        prompt = self._message(payload, use_skills=False)
        last_exc: BaseException | None = None
        direct_chat = False
        for attempt in range(2):
            try:
                if direct_chat:
                    content = await complete_chat(
                        self.settings,
                        [
                            {"role": "system", "content": self.system_prompt},
                            {"role": "user", "content": prompt},
                        ],
                    )
                else:
                    try:
                        if isinstance(runtime, OpenCodeRuntime):
                            content = await runtime.run(
                                prompt,
                                timeout=self.settings.agent_timeout,
                            )
                        else:
                            content = await runtime.run(
                                prompt, timeout=self.settings.agent_timeout
                            )
                    except AgentError as exc:
                        if "Argument list too long" not in str(exc):
                            raise
                        # OpenCode receives the prompt as a positional command
                        # argument. Large project snapshots can exceed ARG_MAX;
                        # the edit task is text-only, so use the configured chat
                        # model directly for this and subsequent retries.
                        direct_chat = True
                        log.warning(
                            "edit_project prompt exceeded argv limits; "
                            "using direct chat completion"
                        )
                        fallback_prompt = prompt
                        if project_path:
                            try:
                                file_project = json.loads(
                                    Path(project_path).read_text(encoding="utf-8")
                                )
                                fallback_payload = {
                                    **payload,
                                    "project": file_project,
                                }
                                fallback_prompt = self._message(
                                    fallback_payload, use_skills=False
                                )
                            except Exception:
                                log.warning(
                                    "could not load project file for direct chat fallback"
                                )
                        content = await complete_chat(
                            self.settings,
                            [
                                {"role": "system", "content": self.system_prompt},
                                {"role": "user", "content": fallback_prompt},
                            ],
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
                    f"{self._warning(exc)}. Return only one JSON object with "
                    "exactly reply (string) and changes (a valid ProjectChanges "
                    "object)."
                )
                prompt = self._message(payload, use_skills=False)
        raise AgentError(f"edit_project failed: {self._warning(last_exc)}") from last_exc

    async def _review_shot_with_chat(
        self,
        *,
        payload: dict[str, Any],
        video_path: Path,
        contact_sheet: Path | None,
        first_frame: Path | None,
        technical: dict[str, Any],
    ) -> ShotReview:
        """Review extracted full-resolution frames with the multimodal chat LLM.

        OpenCode 1.18.35 does not forward attached images to this deployment's
        tokenhub models. The direct chat path sends a contact sheet plus
        full-resolution first/last frames so small on-screen details can be
        inspected without asking the model to reason about a video file.
        """
        with tempfile.TemporaryDirectory(prefix="realizer-review-") as temp:
            directory = Path(temp)
            files: list[Path] = []
            if contact_sheet is not None and contact_sheet.is_file():
                files.append(contact_sheet)
            if first_frame is not None and first_frame.is_file():
                files.append(first_frame)
            duration = float(technical.get("video_duration_s") or 6.0)
            for name, at in (
                ("first", 0.0),
                ("middle", max(0.0, duration / 2.0)),
                ("last", max(0.0, duration - 0.05)),
            ):
                target = directory / f"{name}.jpg"
                try:
                    if name == "first":
                        extract_first_frame(video_path, target)
                    elif name == "last":
                        extract_last_frame(video_path, target)
                    else:
                        extract_frame_at(video_path, target, at)
                except Exception as exc:
                    log.warning("could not extract %s video frame: %s", name, exc)
                    continue
                files.append(target)
            if not files:
                raise AgentError("no readable frames extracted for review_shot")
            content: list[dict[str, Any]] = [
                {
                    "type": "text",
                    "text": self._message(
                        {
                            **payload,
                            "review_hint": (
                                "Full-resolution first/middle/last frames and a "
                                "contact sheet are attached. Inspect the actual "
                                "frames; do not claim video input was unavailable."
                            ),
                        },
                        use_skills=False,
                    ),
                }
            ]
            for path in files:
                content.append(
                    {
                        "type": "image_url",
                        "image_url": {"url": to_media_url(str(path))},
                    }
                )
            answer = await complete_chat(
                self.settings,
                [
                    {"role": "system", "content": self.system_prompt},
                    {"role": "user", "content": content},
                ],
            )
            return parse_shot_review(answer)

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
        reference_images: list[Path] | None = None,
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
            "reference_image_paths": [
                str(Path(path).expanduser().resolve())
                for path in (reference_images or [])
            ],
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
        if getattr(self.runtime, "name", "") == "opencode" and self.settings.llm_vision:
            review_files = [
                path for path in (contact, frame) if path is not None and path.is_file()
            ]
            try:
                content = await self.runtime.run(
                    prompt,
                    files=review_files,
                    timeout=self.settings.agent_timeout,
                )
                return parse_shot_review(content)
            except Exception as exc:
                log.warning(
                    "OpenCode video review failed; falling back to direct frames: %s",
                    self._warning(exc),
                )
                try:
                    return await self._review_shot_with_chat(
                        payload=payload,
                        video_path=video_path,
                        contact_sheet=contact,
                        first_frame=frame,
                        technical=technical,
                    )
                except Exception as direct_exc:
                    log.warning(
                        "direct video review also failed: %s",
                        self._warning(direct_exc),
                    )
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

    @staticmethod
    def _images_are_readable(paths: Sequence[Path]) -> bool:
        """Return True only when every image can be fully decoded by Pillow."""
        for path in paths:
            try:
                with Image.open(path) as image:
                    image.verify()
            except Exception:
                return False
        return True

    async def _review_image_with_chat(
        self,
        *,
        payload: dict[str, Any],
        files: Sequence[Path],
    ) -> ImageReview:
        """Use the configured chat LLM directly when the agent runtime lacks image input.

        OpenCode 1.18.35 does not forward attached images to openai-compatible
        models in this deployment, even when the model accepts image_url input
        directly. The direct chat path sends the candidate and references as
        image_url parts and returns the same ImageReview contract.
        """
        content: list[dict[str, Any]] = [
            {"type": "text", "text": self._message(payload, use_skills=False)}
        ]
        for path in files:
            content.append(
                {
                    "type": "image_url",
                    "image_url": {"url": to_media_url(str(path))},
                }
            )
        answer = await complete_chat(
            self.settings,
            [
                {"role": "system", "content": self.system_prompt},
                {"role": "user", "content": content},
            ],
        )
        return parse_image_review(answer)

    async def revise_image_prompt(
        self,
        *,
        prompt: str,
        feedback: str,
        kind: str,
        context: dict[str, Any] | None = None,
    ) -> str:
        """Rewrite a clean image prompt using review feedback, without appending it.

        The image model receives only the rewritten prompt. Review feedback stays
        in the attempt history for diagnosis rather than becoming part of the
        final prompt.
        """
        payload = {
            "task": "revise_image_prompt",
            "base_prompt": prompt,
            "review_feedback": feedback,
            "kind": kind,
            "context": context or {},
            "rules": [
                "Return a complete, standalone image prompt for the next attempt.",
                "Use the base prompt and the review feedback; do not append a "
                "verbatim 'Review feedback' block.",
                "Preserve the subject, composition and continuity unless the "
                "feedback explicitly asks to change them.",
                "Return only JSON: {\"prompt\": \"complete rewritten prompt\"}.",
            ],
        }
        image_skills = [
            name
            for name in (CINEMATIC_IMAGE_SKILL, SEEDREAM_SKILL)
            if name in self.skill_names
        ]
        message = self._message(
            payload,
            use_skills=bool(image_skills),
            mentions=image_skills or None,
        )
        last_exc: BaseException | None = None
        for attempt_no in range(2):
            try:
                content = await self.runtime.run(
                    message, timeout=self.settings.agent_timeout
                )
                text = content.strip()
                if text.startswith("```"):
                    lines = text.splitlines()
                    if lines and lines[0].startswith("```"):
                        lines = lines[1:]
                    if lines and lines[-1].strip() == "```":
                        lines = lines[:-1]
                    text = "\n".join(lines).strip()
                if text.startswith("json"):
                    text = text[4:]
                start, end = text.find("{"), text.rfind("}")
                if start == -1 or end == -1:
                    raise ValueError("no JSON object in revise_image_prompt reply")
                data = loads_json_object(text[start : end + 1])
                if not isinstance(data, dict) or set(data) != {"prompt"}:
                    raise ValueError(
                        "revise_image_prompt must return exactly one prompt field"
                    )
                revised = data["prompt"]
                if not isinstance(revised, str) or not revised.strip():
                    raise ValueError("revise_image_prompt returned an empty prompt")
                return revised.strip()
            except Exception as exc:
                last_exc = exc
                if attempt_no == 1:
                    break
                payload["correction"] = (
                    "The previous reply was not a valid rewritten prompt: "
                    f"{self._warning(exc)}. Return only one JSON object with a "
                    "single non-empty prompt field."
                )
                message = self._message(
                    payload,
                    use_skills=bool(image_skills),
                    mentions=image_skills or None,
                )
        raise AgentError(
            f"revise_image_prompt failed: {self._warning(last_exc)}"
        ) from last_exc

    async def review_image(
        self,
        *,
        image_path: Path,
        prompt: str,
        references: Sequence[Path],
        context: dict[str, Any],
        kind: str,
        attempt: int,
        policy: dict[str, Any] | None = None,
    ) -> ImageReview:
        """Ask the agent to inspect one generated image and accept/reject it."""
        candidate = Path(image_path).expanduser()
        if not candidate.is_file():
            raise AgentError(f"review_image requires an image: {candidate}")
        reference_paths = [Path(path).expanduser() for path in references]
        missing = [path for path in reference_paths if not path.is_file()]
        if missing:
            raise AgentError(
                "review_image reference is not a file: "
                + ", ".join(str(path) for path in missing)
            )
        payload = {
            "task": "review_image",
            "image_path": str(candidate.resolve()),
            "prompt": prompt,
            "reference_image_paths": [str(path.resolve()) for path in reference_paths],
            "context": context,
            "kind": kind,
            "attempt": attempt,
            "policy": policy if policy is not None else {"accept_score_min": 60},
        }
        files = [candidate.resolve(), *[path.resolve() for path in reference_paths]]
        if (
            getattr(self.runtime, "name", "") == "opencode"
            and self.settings.llm_vision
            and self._images_are_readable(files)
        ):
            message = self._message(payload, use_skills=False)
            try:
                content = await self.runtime.run(
                    message,
                    files=files,
                    timeout=self.settings.agent_timeout,
                )
                return parse_image_review(content)
            except Exception as exc:
                log.warning(
                    "OpenCode image review failed; falling back to direct vision: %s",
                    self._warning(exc),
                )
        if self.settings.llm_vision and self._images_are_readable(files):
            try:
                return await self._review_image_with_chat(
                    payload=payload, files=files
                )
            except Exception as exc:
                log.warning(
                    "direct image review failed; falling back to agent runtime: %s",
                    self._warning(exc),
                )
        message = self._message(payload, use_skills=False)
        last_exc: BaseException | None = None
        for attempt_no in range(2):
            content = await self.runtime.run(
                message, files=files, timeout=self.settings.agent_timeout
            )
            try:
                return parse_image_review(content)
            except ValueError as exc:
                last_exc = exc
                if attempt_no == 1:
                    break
                payload["correction"] = (
                    "The previous reply could not be parsed as an ImageReview: "
                    f"{self._warning(exc)}. Return only one valid JSON object "
                    "matching the review_image schema."
                )
                message = self._message(payload, use_skills=False)
        raise AgentError(f"review_image failed: {self._warning(last_exc)}") from last_exc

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
    skills = effective_skill_names(settings)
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
