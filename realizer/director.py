"""Agent Director: turns a user intent plus the world state into one shot.

Two implementations:

* ``RuleDirector``  - deterministic keyword mapping, no model required.
* ``LLMDirector``   - an OpenAI-compatible chat model that returns a state
  patch and a shot plan as JSON, falling back to the rule director.

The director never talks to H3 directly; it only produces a ``ShotPlan``.
"""

from __future__ import annotations

import json
from typing import Protocol

import httpx

from .config import Settings
from .h3 import clamp_plan
from .media import MediaError, to_media_url
from .world import DirectorDecision, ShotPlan, StatePatch, WorldState

SYSTEM_PROMPT = """\
You are the Director of an interactive generated world. A separate video model
(MiniMax H3) renders one short clip per turn from your plan. You maintain the
world state and decide the next shot.

Return ONLY a JSON object, no prose, with this shape:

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
    "prompt": "the H3 prompt, English, describes MOTION and what changes",
    "mode": "i2v" | "t2v" | "r2v",
    "hard_cut": false,
    "duration": 4-15,
    "rationale": "why this shot"
  },
  "storyboard_prompt": "the full cinematic/storyboard prompt, for display"
}

Rules:
- You can see the last frame of the previous clip. Treat the picture as
  ground truth: if the text state disagrees with what is visible, correct the
  state (especially `objects`, `location` and `weather`) instead of trusting
  the text. Describe only what is actually in frame plus what the intent adds.
- Default to mode "i2v": the previous clip's last frame becomes the first
  frame, which is what keeps the world continuous. Use "t2v" only together
  with "hard_cut": true, and only when the user asks for a completely
  different place or time. Walking into a shop, turning a corner or a change
  of weather is NOT a hard cut. Use "r2v" only when a reference asset exists.
- The prompt describes motion and change, not a still image: camera path,
  what enters or leaves the frame, lighting or weather change, sound.
- One clip, one job. No cuts, no text overlay, no scene change inside a clip.
- Keep the established style and the user's language for place names.
- Keep the prompt under 600 characters.
"""


PREDICT_PROMPT = """\
You predict what the user will most likely do next in this generated world.
Reply with ONE short intent in the user's language (Chinese), no punctuation,
no explanation, under 20 characters. Prefer continuing the current movement;
only predict a turn or a stop when the world strongly suggests it.
"""


DRIFT_PROMPT = """\
You compare a frame from a generated video with the recorded world state.
Reply with JSON only: {"contradiction": true|false, "note": "..."}.
Set contradiction to true only when the picture clearly disagrees with the
state: wrong time of day, wrong weather, a place that is not where the state
says, or an object the state claims is present but is not visible.
Keep the note under 80 characters, in the user's language.
"""


class Director(Protocol):
    async def decide(self, state: WorldState, intent: str) -> DirectorDecision: ...

    async def predict(self, state: WorldState) -> str: ...

    async def check_drift(self, state: WorldState, frame: str) -> str | None: ...


_MOVES: list[tuple[tuple[str, ...], str, str]] = [
    (
        ("左转", "向左", "左拐", "往左", "turn left", "left"),
        "the camera pans left about 90 degrees, then keeps walking forward",
        "turning left",
    ),
    (
        ("右转", "向右", "右拐", "往右", "turn right", "right"),
        "the camera pans right about 90 degrees, then keeps walking forward",
        "turning right",
    ),
    (
        ("后退", "转身", "回头", "掉头", "turn around", "back"),
        "the camera turns around 180 degrees to face the opposite direction",
        "turning around",
    ),
    (
        ("停下", "停", "观察", "看看", "环顾", "stop", "look"),
        "the camera stops and slowly looks around the surroundings",
        "stopping to look around",
    ),
    (
        ("抬头", "向上", "往上看", "look up", "up"),
        "the camera tilts up toward the sky",
        "looking up",
    ),
    (
        ("低头", "向下", "往下看", "look down", "down"),
        "the camera tilts down toward the ground",
        "looking down",
    ),
    (
        ("前进", "往前走", "向前", "继续", "走", "forward", "ahead", "walk", "go"),
        "the camera moves steadily forward at walking pace",
        "moving forward",
    ),
]

_WEATHER: list[tuple[tuple[str, ...], str]] = [
    (("下雨", "雨", "rain"), "rain, wet reflective ground"),
    (("下雪", "雪", "snow"), "falling snow"),
    (("起雾", "雾", "fog"), "thick fog"),
    (("天晴", "晴", "clear", "sunny"), "clear weather"),
]

_TIME: list[tuple[tuple[str, ...], str]] = [
    (("天亮", "早晨", "清晨", "dawn", "morning", "sunrise"), "dawn"),
    (("中午", "白天", "noon", "day"), "daytime"),
    (("黄昏", "傍晚", "dusk", "sunset"), "dusk"),
    (("深夜", "夜晚", "晚上", "night"), "night"),
]


def compose_prompt(state: WorldState, movement: str) -> str:
    parts = [movement, f"{state.location}, {state.time_of_day}, {state.weather}"]
    if state.objects:
        parts.append("visible: " + ", ".join(state.objects[:6]))
    parts.append(f"style: {state.continuity.style}")
    parts.append("single continuous first-person shot, no cuts, no text overlay")
    return ". ".join(part.strip(" .") for part in parts if part.strip(" ."))


class RuleDirector:
    """Deterministic fallback: keyword intent -> camera move -> shot plan."""

    name = "rule"

    async def predict(self, state: WorldState) -> str:
        return "继续前进"

    async def check_drift(self, state: WorldState, frame: str) -> str | None:
        return None

    async def decide(self, state: WorldState, intent: str) -> DirectorDecision:
        text = intent.lower()
        movement = "the camera holds still with a subtle handheld sway"
        narrative = intent.strip() or "holding position"
        for keywords, move, story in _MOVES:
            if any(keyword in text for keyword in keywords):
                movement, narrative = move, story
                break

        patch = StatePatch(camera_movement=movement, narrative=narrative)
        for keywords, weather in _WEATHER:
            if any(keyword in text for keyword in keywords):
                patch.weather = weather
                break
        for keywords, tod in _TIME:
            if any(keyword in text for keyword in keywords):
                patch.time_of_day = tod
                break

        # Preview the patch so the prompt reflects this turn's weather/time.
        preview = state.model_copy(deep=True)
        patch.apply(preview)
        prompt = compose_prompt(preview, movement)
        if intent.strip() and narrative == intent.strip():
            prompt = f"{intent.strip()}. {prompt}"

        frame = state.continuity.last_frame
        plan = ShotPlan(
            prompt=prompt,
            mode="i2v" if frame else "t2v",
            first_frame=frame,
            rationale="rule-based camera move" + (" from last frame" if frame else ""),
        )
        return DirectorDecision(
            patch=patch,
            plan=plan,
            source=self.name,
            storyboard_prompt=prompt,
        )


async def complete_chat_with_usage(
    settings: Settings,
    messages: list[dict],
    *,
    schema: dict | None = None,
    max_tokens: int | None = None,
) -> tuple[str, dict[str, int]]:
    """Call an OpenAI-compatible chat completions endpoint and return (content, token_usage)."""
    options: dict[str, object] = {}
    if schema is not None:
        options["response_format"] = {
            "type": "json_schema",
            "json_schema": {"name": "screenplay", "schema": schema},
        }
    if max_tokens is not None:
        options["max_tokens"] = int(max_tokens)
    async with httpx.AsyncClient(timeout=settings.llm_timeout) as client:
        response = await client.post(
            settings.llm_base_url.rstrip("/") + "/chat/completions",
            headers={
                **({"Authorization": f"Bearer {settings.llm_api_key}"} if settings.llm_api_key else {}),
                "Content-Type": "application/json",
            },
            json={
                "model": settings.llm_model,
                "messages": messages,
                "temperature": 0.4,
                **options,
                **(
                    {"reasoning_effort": settings.llm_reasoning_effort}
                    if settings.llm_reasoning_effort
                    else {}
                ),
            },
        )
    if response.status_code >= 400:
        raise RuntimeError(f"LLM HTTP {response.status_code}: {response.text[:200]}")
    payload = response.json()
    raw_usage = payload.get("usage") if isinstance(payload, dict) else None
    usage: dict[str, int] = {}
    if isinstance(raw_usage, dict):
        prompt_t = int(raw_usage.get("prompt_tokens") or 0)
        comp_t = int(raw_usage.get("completion_tokens") or 0)
        total_t = int(raw_usage.get("total_tokens") or (prompt_t + comp_t))
        reasoning_t = max(0, total_t - prompt_t - comp_t)
        usage = {
            "prompt_tokens": prompt_t,
            "completion_tokens": comp_t,
            "reasoning_tokens": reasoning_t,
            "total_tokens": total_t,
        }
    choices = payload.get("choices") or []
    if not choices:
        raise ValueError("LLM response contained no choices")
    msg = choices[0].get("message") or {}
    content = msg.get("content")
    if not isinstance(content, str) or not content.strip():
        finish = choices[0].get("finish_reason")
        raise ValueError(
            f"LLM returned empty content (finish_reason={finish}, usage={usage})"
        )
    return content, usage


async def complete_chat(
    settings: Settings, messages: list[dict], *, schema: dict | None = None
) -> str:
    content, _ = await complete_chat_with_usage(settings, messages, schema=schema)
    return content


def _as_bool(value: object) -> bool:
    if isinstance(value, str):
        return value.strip().lower() in {"1", "true", "yes", "on"}
    return bool(value)


def _escape_control_chars_in_strings(text: str) -> str:
    """Escape raw newlines/tabs inside JSON strings.

    Language models occasionally emit a multi-line prompt as a literal newline
    inside a JSON string instead of ``\n``.  This small repair lets the
    director accept that reply without accepting arbitrary invalid JSON.
    """
    out: list[str] = []
    in_string = False
    escaped = False
    for char in text:
        if in_string:
            if escaped:
                out.append(char)
                escaped = False
                continue
            if char == "\\":
                out.append(char)
                escaped = True
                continue
            if char == '"':
                in_string = False
                out.append(char)
                continue
            if char == "\n":
                out.append("\\n")
                continue
            if char == "\r":
                out.append("\\r")
                continue
            if char == "\t":
                out.append("\\t")
                continue
            out.append(char)
        else:
            if char == '"':
                in_string = True
            out.append(char)
    return "".join(out)


def loads_json_object(text: str) -> dict:
    """Load a JSON object, repairing raw newlines inside string literals."""
    try:
        data = json.loads(text)
    except ValueError:
        data = json.loads(_escape_control_chars_in_strings(text))
    if not isinstance(data, dict):
        raise ValueError("director JSON is not an object")
    return data


def parse_decision(content: str, state: WorldState, *, source: str) -> DirectorDecision:
    """Parse a director JSON reply and enforce shot continuity in code."""
    text = content.strip()
    if text.startswith("```"):
        text = text.split("```", 2)[1]
        if text.startswith("json"):
            text = text[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in director reply")
    data = loads_json_object(text[start : end + 1])

    patch = StatePatch.model_validate(data.get("patch") or {})
    plan_data = data.get("plan") or {}

    # Only accept references that are real addresses or assets the world
    # state already knows about; a hallucinated path would fail at the API.
    known = {c.appearance_ref for c in state.characters if c.appearance_ref}

    def _usable(value) -> bool:
        return isinstance(value, str) and (
            value.startswith(("http://", "https://", "data:", "mm_file://"))
            or value in known
        )

    references = {
        key: [v for v in (plan_data.get(key) or []) if _usable(v)]
        for key in ("reference_images", "reference_videos", "reference_audios")
    }

    plan = ShotPlan.model_validate(
        {
            "prompt": plan_data.get("prompt", ""),
            "mode": plan_data.get("mode", "i2v"),
            "hard_cut": _as_bool(plan_data.get("hard_cut", False)),
            "duration": plan_data.get("duration"),
            "ratio": plan_data.get("ratio"),
            "rationale": plan_data.get("rationale", ""),
            **references,
        }
    )
    if not plan.prompt.strip():
        raise ValueError("director returned an empty prompt")

    # Continuity is enforced here, not trusted to the model: a frame we
    # already have must be reused unless the director explicitly asks for
    # a hard cut. Rewriting `location` is not a cut - the model does that
    # on almost every turn.
    frame = state.continuity.last_frame
    if plan.hard_cut:
        plan.mode = "t2v"
        plan.first_frame = None
    elif frame:
        if plan.mode == "r2v" and (
            plan.reference_images or plan.reference_videos or plan.reference_audios
        ):
            pass  # a real reference request wins over frame continuity
        else:
            plan.mode = "i2v"
            plan.first_frame = frame
    else:
        if plan.mode == "i2v":
            plan.mode = "t2v"
        elif plan.mode == "r2v" and not (
            plan.reference_images or plan.reference_videos or plan.reference_audios
        ):
            plan.mode = "t2v"

    raw_storyboard = data.get("storyboard_prompt")
    if isinstance(raw_storyboard, str):
        storyboard_prompt = raw_storyboard.strip() or plan.prompt
    elif raw_storyboard:
        storyboard_prompt = json.dumps(raw_storyboard, ensure_ascii=False)
    else:
        storyboard_prompt = plan.prompt

    return DirectorDecision(
        patch=patch,
        plan=plan,
        source=source,
        storyboard_prompt=storyboard_prompt,
    )


class LLMDirector:
    """OpenAI-compatible director with a rule-based safety net."""

    name = "llm"

    def __init__(self, settings: Settings, fallback: RuleDirector | None = None) -> None:
        self.settings = settings
        self.fallback = fallback or RuleDirector()

    async def decide(self, state: WorldState, intent: str) -> DirectorDecision:
        if not self.settings.llm_api_key:
            decision = await self.fallback.decide(state, intent)
            decision.warning = "no LLM API key configured, used rule director"
            return decision

        user_payload = {
            "intent": intent,
            "world_state": state.model_dump(mode="json"),
            "has_last_frame": bool(state.continuity.last_frame),
        }
        messages = [
            {"role": "system", "content": SYSTEM_PROMPT},
            {"role": "user", "content": json.dumps(user_payload, ensure_ascii=False)},
        ]

        # Give the director eyes: the text state drifts from the picture over a
        # long session, and the model can only correct what it can see.
        frame = state.continuity.last_frame
        vision_messages = None
        if frame and self.settings.llm_vision:
            try:
                image = {
                    "type": "image_url",
                    "image_url": {"url": to_media_url(frame), "detail": "low"},
                }
                vision_messages = [
                    messages[0],
                    {
                        "role": "user",
                        "content": [
                            {"type": "text", "text": messages[1]["content"]},
                            image,
                        ],
                    },
                ]
            except MediaError:
                vision_messages = None

        try:
            if vision_messages is not None:
                try:
                    content = await self._complete(vision_messages)
                except Exception:
                    # A provider without image support must not cost us the
                    # whole LLM director: retry once as plain text.
                    content = await self._complete(messages)
            else:
                content = await self._complete(messages)
            decision = self._parse(content, state)
        except Exception as exc:  # network, quota, malformed JSON, schema
            decision = await self.fallback.decide(state, intent)
            decision.warning = f"LLM director failed ({exc}); used rule director"
            return decision

        decision.source = self.name
        return decision

    async def predict(self, state: WorldState) -> str:
        """Guess the user's next intent, used for speculative prefetching."""
        if not self.settings.llm_api_key:
            return await self.fallback.predict(state)
        payload = {
            "world_state": state.model_dump(mode="json"),
            "last_narrative": state.narrative,
        }
        messages = [
            {"role": "system", "content": PREDICT_PROMPT},
            {"role": "user", "content": json.dumps(payload, ensure_ascii=False)},
        ]
        try:
            content = await self._complete(messages)
        except Exception:
            return await self.fallback.predict(state)
        text = content.strip().strip('"').splitlines()[0].strip() if content.strip() else ""
        return text[:60] or "继续前进"

    async def check_drift(self, state: WorldState, frame: str) -> str | None:
        """Return a short note when the picture contradicts the text state."""
        if not (self.settings.llm_api_key and self.settings.llm_vision):
            return await self.fallback.check_drift(state, frame)
        try:
            image = {
                "type": "image_url",
                "image_url": {"url": to_media_url(frame), "detail": "low"},
            }
        except MediaError:
            return None
        messages = [
            {"role": "system", "content": DRIFT_PROMPT},
            {
                "role": "user",
                "content": [
                    {"type": "text", "text": json.dumps(state.model_dump(mode="json"), ensure_ascii=False)},
                    image,
                ],
            },
        ]
        try:
            content = await self._complete(messages)
        except Exception:
            return None
        start, end = content.find("{"), content.rfind("}")
        if start == -1 or end == -1:
            return None
        try:
            data = loads_json_object(content[start : end + 1])
        except ValueError:
            return None
        note = str(data.get("note") or "").strip()
        return note[:160] if data.get("contradiction") and note else None

    async def _complete(self, messages: list[dict]) -> str:
        return await complete_chat(self.settings, messages)

    def _parse(self, content: str, state: WorldState) -> DirectorDecision:
        return parse_decision(content, state, source=self.name)


def build_director(settings: Settings) -> Director:
    mode = settings.director.lower()
    if mode == "rule":
        return RuleDirector()
    if mode in {"agent", "llm-agent"}:
        from .agent import AgentDirector

        return AgentDirector(settings)
    if mode == "llm":
        return LLMDirector(settings)
    if settings.llm_api_key:
        return LLMDirector(settings)
    return RuleDirector()
