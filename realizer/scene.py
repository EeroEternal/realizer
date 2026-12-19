"""Script-level planning models for the agent-driven film pipeline.

The screenplay is first turned into a ``ScriptPlan`` (characters, scenes and
planned shots), then each shot is planned by the agent and later reviewed
against the generated take.  These models are deliberately independent of the
interactive ``WorldState`` so the film pipeline can keep a shot list with
explicit cut / return-to-shot continuity.
"""

from __future__ import annotations

import re
from typing import Annotated, Any, Literal

from pydantic import BaseModel, ConfigDict, Field, field_validator, model_validator

from .director import loads_json_object

ContinuityMode = Literal["hard_cut", "continue_previous", "from_shot"]
SHOT_ID_PATTERN = r"^[A-Za-z0-9][A-Za-z0-9_-]*$"
ShotId = Annotated[str, Field(pattern=SHOT_ID_PATTERN)]


def extract_json_object(content: str) -> str:
    """Return the JSON object portion of an agent reply."""
    text = content.strip()
    if text.startswith("```"):
        parts = text.split("```", 2)
        if len(parts) >= 2:
            text = parts[1]
            if text.lstrip().startswith("json"):
                text = text.lstrip()[4:]
    start, end = text.find("{"), text.rfind("}")
    if start == -1 or end == -1:
        raise ValueError("no JSON object in agent reply")
    return text[start : end + 1]


def _slug(value: str) -> str:
    value = value.strip().lower()
    slug = re.sub(r"[^0-9a-z_\-\u4e00-\u9fff]+", "_", value).strip("_")
    return slug or "character"


class PlanCharacter(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str = Field(min_length=1)
    name: str = ""
    gender: str = ""
    age: str = ""
    appearance: str = ""
    costume: str = ""
    notes: str = ""

    @model_validator(mode="after")
    def fill_name(self):
        if not self.name:
            self.name = self.id
        return self


class PlanShot(BaseModel):
    id: ShotId
    beat: str = Field(min_length=1)
    characters: list[str] = Field(default_factory=list)
    duration: int = Field(default=6, ge=4, le=15)
    dialogue: list[str] = Field(default_factory=list)
    screen_text: list[str] = Field(default_factory=list)
    shot_design: str = ""
    prompt_brief: str = ""
    continuity: ContinuityMode
    from_shot: ShotId | None = None
    allow_static: bool = False

    @model_validator(mode="after")
    def check_continuity(self):
        if self.continuity == "from_shot":
            if not self.from_shot:
                raise ValueError("shot continuity 'from_shot' requires from_shot")
        else:
            self.from_shot = None
        return self


class PlanScene(BaseModel):
    heading: str = ""
    location: str = ""
    time_of_day: str = "night"
    weather: str = ""
    style: str = ""
    objects: list[str] = Field(default_factory=list)
    shots: list[PlanShot] = Field(min_length=1)

    @model_validator(mode="after")
    def fill_location(self):
        if not self.location:
            self.location = self.heading or "unspecified location"
        return self


class ScriptPlan(BaseModel):
    title: str = "Untitled"
    logline: str = ""
    characters: list[PlanCharacter] = Field(default_factory=list)
    scenes: list[PlanScene] = Field(min_length=1)

    @model_validator(mode="after")
    def check_references(self):
        char_ids = [character.id for character in self.characters]
        if len(set(char_ids)) != len(char_ids):
            raise ValueError("character ids must be unique")
        known = set(char_ids)
        seen_shots: list[str] = []
        seen_aliases: set[str] = set()
        for scene in self.scenes:
            for shot in scene.shots:
                if not shot.id:
                    raise ValueError("shot id must not be empty")
                alias = shot.id.casefold()
                if alias in seen_aliases:
                    raise ValueError(f"duplicate shot id: {shot.id}")
                seen_aliases.add(alias)
                unknown = [name for name in shot.characters if name not in known]
                if unknown:
                    raise ValueError(
                        f"shot {shot.id} references unknown characters: {unknown}"
                    )
                if shot.continuity == "from_shot":
                    if shot.from_shot not in seen_shots:
                        raise ValueError(
                            f"shot {shot.id} from_shot {shot.from_shot!r} must "
                            "reference an earlier shot"
                        )
                seen_shots.append(shot.id)
        return self


class ShotReview(BaseModel):
    accepted: bool
    score: float = Field(default=0.0, ge=0, le=100)
    issues: list[str] = Field(default_factory=list)
    needs_prompt_revision: bool = False
    prompt_feedback: str | None = None

    @field_validator("accepted", "needs_prompt_revision", mode="before")
    @classmethod
    def coerce_bool(cls, value: Any) -> Any:
        if isinstance(value, str):
            return value.strip().lower() in {"1", "true", "yes", "on"}
        return value

    @field_validator("issues", mode="before")
    @classmethod
    def coerce_issues(cls, value: Any) -> Any:
        if value is None:
            return []
        if isinstance(value, str):
            return [value]
        return value


def _normalize_characters(data: dict[str, Any]) -> list[dict[str, Any]]:
    raw = data.get("characters") or []
    if isinstance(raw, dict):
        converted = []
        for key, value in raw.items():
            if isinstance(value, dict):
                item = dict(value)
                item.setdefault("id", key)
            else:
                item = {"id": key, "appearance": str(value)}
            converted.append(item)
        raw = converted
    if not isinstance(raw, list):
        raise ValueError("characters must be a list or object")
    normalized: list[dict[str, Any]] = []
    for value in raw:
        if not isinstance(value, dict):
            raise ValueError("each character must be an object")
        item = dict(value)
        if not item.get("id"):
            name = str(item.get("name") or "").strip()
            if not name:
                raise ValueError("character is missing id and name")
            item["id"] = _slug(name)
        if not item.get("name"):
            item["name"] = str(item["id"])
        if not item.get("appearance") and item.get("description"):
            item["appearance"] = str(item["description"])
        item.pop("description", None)
        normalized.append(item)
    return normalized


def _normalize_plan_data(data: dict[str, Any]) -> dict[str, Any]:
    # Accept a top-level shot list as a shorthand for a one-scene plan.
    if "scenes" not in data and "shots" in data:
        scene = {
            key: data[key]
            for key in (
                "heading",
                "location",
                "time_of_day",
                "weather",
                "style",
                "objects",
                "shots",
            )
            if key in data
        }
        data = {
            "title": data.get("title", "Untitled"),
            "logline": data.get("logline", ""),
            "characters": data.get("characters", []),
            "scenes": [scene],
        }
    if "characters" in data:
        data = dict(data)
        data["characters"] = _normalize_characters(data)
        name_to_id = {
            str(item.get("name")): str(item.get("id"))
            for item in data["characters"]
            if isinstance(item, dict) and item.get("name") and item.get("id")
        }
        for scene in data.get("scenes", []):
            if not isinstance(scene, dict):
                continue
            for shot in scene.get("shots", []) or []:
                if not isinstance(shot, dict):
                    continue
                names = shot.get("characters")
                if isinstance(names, list):
                    shot["characters"] = [name_to_id.get(str(name), name) for name in names]
    return data


def parse_script_plan(content: str) -> ScriptPlan:
    data = loads_json_object(extract_json_object(content))
    if isinstance(data.get("script_plan"), dict) and "scenes" not in data:
        data = data["script_plan"]
    if not isinstance(data, dict):
        raise ValueError("script plan must be a JSON object")
    data = _normalize_plan_data(data)
    return ScriptPlan.model_validate(data)


def parse_shot_review(content: str) -> ShotReview:
    data = loads_json_object(extract_json_object(content))
    if isinstance(data.get("review"), dict) and "accepted" not in data:
        data = data["review"]
    if not isinstance(data, dict):
        raise ValueError("shot review must be a JSON object")
    return ShotReview.model_validate(data)
