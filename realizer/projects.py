"""Pydantic models for frontend-controlled Studio projects.

This module defines the persisted project document and its bounded edit schema.
Change application, storage, jobs, and service orchestration are implemented
separately; generated media state is intentionally absent from change models.
"""

from __future__ import annotations

import time
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator

from .scene import ContinuityMode, PlanCharacter
from .world import ShotMode


class ProjectError(RuntimeError):
    """Base error for Studio project operations."""


class ProjectNotFound(ProjectError):
    """Raised when a requested project does not exist."""


class ProjectConflict(ProjectError):
    """Raised when an operation conflicts with current project state."""


class ProjectValidationError(ProjectError):
    """Raised when a project operation has invalid input or state."""


class ProjectScene(BaseModel):
    heading: str = ""
    location: str = ""
    time_of_day: str = "night"
    weather: str = ""
    style: str = ""
    objects: list[str] = Field(default_factory=list)


class ProjectScenePlan(BaseModel):
    title: str = "Untitled"
    logline: str = ""
    characters: list[PlanCharacter] = Field(default_factory=list)
    scenes: list[ProjectScene] = Field(default_factory=list)


class ShotPromptPlan(BaseModel):
    prompt: str
    mode: ShotMode = "t2v"
    duration: int = 6
    ratio: str = "16:9"
    resolution: str = "768P"
    hard_cut: bool = True
    rationale: str = ""
    effective_continuity: ContinuityMode
    first_frame_source: str | None = None
    first_frame_attempt: int | None = None


class ProjectAttempt(BaseModel):
    attempt: int
    seed: int
    clip: str
    contact_sheet: str | None = None
    state_revision: int = 0
    technical: dict[str, Any] = Field(default_factory=dict)
    technical_pass: bool = False
    review: dict[str, Any] = Field(default_factory=dict)
    accepted: bool = False
    error: str | None = None
    created_at: float = Field(default_factory=time.time)


def _check_shot_continuity(continuity: ContinuityMode, from_shot: str | None) -> None:
    if continuity == "from_shot" and not from_shot:
        raise ValueError("shot continuity 'from_shot' requires from_shot")


class ProjectShot(BaseModel):
    id: str
    scene_index: int
    beat: str
    characters: list[str] = Field(default_factory=list)
    duration: int = 6
    dialogue: list[str] = Field(default_factory=list)
    screen_text: list[str] = Field(default_factory=list)
    shot_design: str = ""
    prompt_brief: str = ""
    continuity: ContinuityMode = "hard_cut"
    from_shot: str | None = None
    allow_static: bool = False
    plan: ShotPromptPlan | None = None
    storyboard_prompt: str | None = None
    attempts: list[ProjectAttempt] = Field(default_factory=list)
    selected_attempt: int | None = None
    status: str = "needs_plan"
    state_revision: int = 0
    plan_stale: bool = False
    stale: bool = False

    @model_validator(mode="after")
    def check_continuity(self):
        _check_shot_continuity(self.continuity, self.from_shot)
        return self


class ChatMessage(BaseModel):
    role: Literal["user", "assistant"]
    content: str
    at: float = Field(default_factory=time.time)


class ProjectJob(BaseModel):
    id: str
    kind: str
    shot_id: str | None = None
    status: Literal["queued", "running", "succeeded", "failed"] = "queued"
    started_at: float = Field(default_factory=time.time)
    finished_at: float | None = None
    error: str | None = None


class ProjectMaster(BaseModel):
    clip: str
    contact_sheet: str | None = None
    technical: dict[str, Any] = Field(default_factory=dict)
    created_at: float = Field(default_factory=time.time)


class Project(BaseModel):
    id: str
    title: str
    status: str = "draft"
    script: str
    revision: int = 0
    created_at: float = Field(default_factory=time.time)
    updated_at: float = Field(default_factory=time.time)
    scene_plan_stale: bool = False
    scene_plan: ProjectScenePlan | None = None
    shots: list[ProjectShot] = Field(default_factory=list)
    chat: list[ChatMessage] = Field(default_factory=list)
    active_job: ProjectJob | None = None
    last_job: ProjectJob | None = None
    master: ProjectMaster | None = None

    @model_validator(mode="after")
    def check_shot_references(self):
        seen: set[str] = set()
        characters = (
            {character.id for character in self.scene_plan.characters}
            if self.scene_plan is not None
            else set()
        )
        scene_count = len(self.scene_plan.scenes) if self.scene_plan is not None else 0

        for shot in self.shots:
            if shot.id in seen:
                raise ValueError(f"duplicate shot id: {shot.id}")
            if not 0 <= shot.scene_index < scene_count:
                raise ValueError(
                    f"shot {shot.id} scene_index {shot.scene_index} does not "
                    "reference a valid scene"
                )
            unknown = [name for name in shot.characters if name not in characters]
            if unknown:
                raise ValueError(
                    f"shot {shot.id} references unknown characters: {unknown}"
                )
            if shot.from_shot is not None and shot.from_shot not in seen:
                raise ValueError(
                    f"shot {shot.id} from_shot {shot.from_shot!r} must reference "
                    "an earlier shot"
                )
            seen.add(shot.id)
        return self


class ScenePlanChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    logline: str | None = None
    characters: list[PlanCharacter] | None = None
    scenes: list[ProjectScene] | None = None


class ShotPromptChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    prompt: str | None = None
    mode: ShotMode | None = None
    duration: int | None = None
    ratio: str | None = None
    resolution: str | None = None
    hard_cut: bool | None = None
    rationale: str | None = None


class ShotChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    scene_index: int | None = None
    beat: str | None = None
    characters: list[str] | None = None
    duration: int | None = None
    dialogue: list[str] | None = None
    screen_text: list[str] | None = None
    shot_design: str | None = None
    prompt_brief: str | None = None
    continuity: ContinuityMode | None = None
    from_shot: str | None = None
    allow_static: bool | None = None
    plan: ShotPromptChanges | None = None
    storyboard_prompt: str | None = None


class NewShot(BaseModel):
    model_config = ConfigDict(extra="forbid")

    id: str
    scene_index: int
    beat: str
    characters: list[str] = Field(default_factory=list)
    duration: int
    dialogue: list[str] = Field(default_factory=list)
    screen_text: list[str] = Field(default_factory=list)
    shot_design: str = ""
    prompt_brief: str = ""
    continuity: ContinuityMode
    from_shot: str | None = None
    allow_static: bool = False
    plan: ShotPromptChanges | None = None
    storyboard_prompt: str | None = None

    @model_validator(mode="after")
    def check_continuity(self):
        _check_shot_continuity(self.continuity, self.from_shot)
        return self


class ProjectChanges(BaseModel):
    model_config = ConfigDict(extra="forbid")

    title: str | None = None
    script: str | None = None
    scene_plan: ScenePlanChanges | None = None
    shots: dict[str, ShotChanges] = Field(default_factory=dict)
    add_shots: list[NewShot] = Field(default_factory=list)
    remove_shots: list[str] = Field(default_factory=list)
    shot_order: list[str] | None = None
