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
    "duration": 4-15,
    "rationale": "why this shot"
  }
}

Rules:
- Default to mode "i2v": the previous clip's last frame becomes the first
  frame, which is what keeps the world continuous. Use "t2v" only when the
  location changes completely. Use "r2v" only when a reference asset exists.
- The prompt describes motion and change, not a still image: camera path,
  what enters or leaves the frame, lighting or weather change, sound.
- One clip, one job. No cuts, no text overlay, no scene change inside a clip.
- Keep the established style and the user's language for place names.
- Keep the prompt under 600 characters.
"""


class Director(Protocol):
    async def decide(self, state: WorldState, intent: str) -> DirectorDecision: ...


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
        return DirectorDecision(patch=patch, plan=plan, source=self.name)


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
        try:
            async with httpx.AsyncClient(timeout=self.settings.llm_timeout) as client:
                response = await client.post(
                    self.settings.llm_base_url.rstrip("/") + "/chat/completions",
                    headers={
                        "Authorization": f"Bearer {self.settings.llm_api_key}",
                        "Content-Type": "application/json",
                    },
                    json={
                        "model": self.settings.llm_model,
                        "messages": messages,
                        "temperature": 0.4,
                    },
                )
            if response.status_code >= 400:
                raise RuntimeError(f"LLM HTTP {response.status_code}: {response.text[:200]}")
            body = response.json()
            content = body["choices"][0]["message"]["content"]
            decision = self._parse(content, state)
        except Exception as exc:  # network, quota, malformed JSON, schema
            decision = await self.fallback.decide(state, intent)
            decision.warning = f"LLM director failed ({exc}); used rule director"
            return decision

        decision.source = self.name
        return decision

    def _parse(self, content: str, state: WorldState) -> DirectorDecision:
        text = content.strip()
        if text.startswith("```"):
            text = text.split("```", 2)[1]
            if text.startswith("json"):
                text = text[4:]
        start, end = text.find("{"), text.rfind("}")
        if start == -1 or end == -1:
            raise ValueError("no JSON object in LLM reply")
        data = json.loads(text[start : end + 1])

        patch = StatePatch.model_validate(data.get("patch") or {})
        plan_data = data.get("plan") or {}
        plan = ShotPlan.model_validate(
            {
                "prompt": plan_data.get("prompt", ""),
                "mode": plan_data.get("mode", "i2v"),
                "duration": plan_data.get("duration"),
                "ratio": plan_data.get("ratio"),
                "rationale": plan_data.get("rationale", ""),
            }
        )
        if not plan.prompt.strip():
            raise ValueError("LLM returned an empty prompt")

        # Continuity is enforced here, not trusted to the model: a frame we
        # already have must be reused unless the location actually changed.
        frame = state.continuity.last_frame
        if plan.mode == "i2v" and not plan.first_frame:
            if not frame:
                plan.mode = "t2v"
            else:
                plan.first_frame = frame
        elif plan.mode == "t2v" and frame and not patch.location:
            plan.mode = "i2v"
            plan.first_frame = frame
        elif plan.mode == "r2v" and not (
            plan.reference_images or plan.reference_videos or plan.reference_audios
        ):
            plan.mode = "i2v" if frame else "t2v"
            plan.first_frame = frame

        return DirectorDecision(patch=patch, plan=plan, source=self.name)


def build_director(settings: Settings) -> Director:
    mode = settings.director.lower()
    if mode == "rule":
        return RuleDirector()
    if mode == "llm":
        return LLMDirector(settings)
    if settings.llm_api_key:
        return LLMDirector(settings)
    return RuleDirector()
