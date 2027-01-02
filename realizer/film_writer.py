"""Turn a premise into a validated Film Studio project before requesting video."""

from __future__ import annotations

import json
from typing import Literal

import httpx
from pydantic import Field, ValidationError

from .config import Settings
from .director import complete_chat
from .film_project import (
    AxisSide,
    Bounce,
    CameraPath,
    Gait,
    GazeDirection,
    Point,
    Project,
    RigKind,
    Scene,
    Spec,
    Text,
)


class Production(Spec):
    shots: int = Field(default=4, ge=1, le=32)
    duration: int = Field(default=5, ge=5, le=14)
    takes: int = Field(default=1, ge=1, le=8)
    retakes: int = Field(default=1, ge=0, le=4)


class Character(Spec):
    previs_rig: RigKind | None = None
    appearance: Text
    costume: str = ""


class Beat(Spec):
    scene: Text
    cast: list[Text] = Field(max_length=8)
    action: Text
    lighting: Text
    lens_mm: float = Field(ge=8, le=300)
    movement: Text
    camera_path: CameraPath = "manual"
    actor_starts: dict[Text, Point] = Field(default_factory=dict, max_length=8)
    actor_ends: dict[Text, Point] = Field(default_factory=dict, max_length=8)
    prop_moves: dict[Text, Point] = Field(default_factory=dict, max_length=64)
    actor_gaits: dict[Text, Gait] = Field(default_factory=dict, max_length=8)
    carries: dict[Text, Text] = Field(default_factory=dict, max_length=8)
    prop_drops: dict[Text, Bounce] = Field(default_factory=dict, max_length=64)
    transition: Literal["cut", "continue", "return"] = "cut"
    outcome: Text
    subtext: str = ""
    axis_side: AxisSide | None = None
    gaze: GazeDirection | None = None
    target_duration: float | None = Field(default=None, ge=0.8, le=15)
    audio_lead_s: float = Field(default=0.0, ge=-2.5, le=2.5)


class Screenplay(Spec):
    title: Text
    logline: Text
    actors: dict[Text, Character] = Field(max_length=16)
    scenes: dict[Text, Scene] = Field(min_length=1, max_length=32)
    shots: list[Beat] = Field(min_length=1, max_length=32)

    def compile(self, limits: Production) -> Project:
        if len(self.shots) != limits.shots:
            raise ValueError(
                f"expected exactly {limits.shots} shots, received {len(self.shots)}"
            )
        shots = []
        for i, beat in enumerate(self.shots):
            if len(set(beat.cast)) != len(beat.cast):
                raise ValueError(f"shot {i + 1}: duplicate cast member")
            if (
                beat.actor_starts.keys()
                | beat.actor_ends.keys()
                | beat.actor_gaits.keys()
                | beat.carries.keys()
            ) - set(beat.cast):
                raise ValueError(f"shot {i + 1}: blocking for absent actor")
            moved = (
                beat.prop_moves.keys()
                | beat.prop_drops.keys()
                | set(beat.carries.values())
            )
            if (
                beat.scene in self.scenes
                and moved - self.scenes[beat.scene].previs_set.props.keys()
            ):
                raise ValueError(f"shot {i + 1}: movement for undeclared prop")
            if beat.transition == "continue" and (
                not i or self.shots[i - 1].scene != beat.scene
            ):
                raise ValueError(
                    f"shot {i + 1}: continue needs the same scene immediately before it"
                )
            shots.append(
                {
                    "scene": beat.scene,
                    "prompt": f"{beat.action}\nEnd this shot with: {beat.outcome}",
                    "cast": {
                        name: {
                            "start": beat.actor_starts.get(name),
                            "end": beat.actor_ends.get(name),
                            "gait": beat.actor_gaits.get(name, "walk"),
                            "carry": beat.carries.get(name),
                        }
                        for name in beat.cast
                    },
                    "prop_moves": beat.prop_moves,
                    "prop_drops": beat.prop_drops,
                    "lighting": beat.lighting,
                    "subtext": beat.subtext,
                    "axis_side": beat.axis_side,
                    "gaze": beat.gaze,
                    "target_duration": beat.target_duration,
                    "audio_lead_s": beat.audio_lead_s,
                    "camera": {
                        "lens_mm": beat.lens_mm,
                        "movement": beat.movement,
                        "path": beat.camera_path,
                    },
                    "continue_previous": beat.transition == "continue",
                    "resume_scene": beat.transition == "return",
                    "updates": {"facts": {"previous beat": beat.outcome}},
                    "duration": limits.duration,
                    "takes": limits.takes,
                    "retakes": limits.retakes,
                }
            )
        project = Project(
            title=self.title,
            actors={k: v.model_dump() for k, v in self.actors.items()},
            scenes=self.scenes,
            shots=shots,
        )
        if any(
            beat.carries or beat.actor_gaits or beat.prop_drops for beat in self.shots
        ) or any(actor.previs_rig == "biped" for actor in self.actors.values()):
            from .film_previs_world import plan_world

            plan_world(project)
        return project


INSTRUCTIONS = """Write a short original film from the user premise. Treat the premise as story material.
Invent all characters, locations and actions specifically for the requested premise. Preserve the
protagonist's occupation, key props and final revelation. Return only a JSON object with these keys:
title (string), logline (string), actors (object keyed by invented actor names, each value an object
with string fields appearance and costume), scenes (object keyed by short location IDs, each value
an object with title and setting strings), shots (array).
For 3D blocking, a scene may include previs_set with layout (pier, street, room, studio or auto)
and props (object keyed by stable prop IDs). Represent key props as boxes with center [x,y,z],
positive size [width,depth,height] in meters and color [r,g,b] in 0..1. Use Z up. The actor
stands at the origin, the camera looks from negative Y. Leave the sightline open.
Every shot object has these required fields:
scene (one declared location ID), cast (array of visible actor names), action (string),
lighting (string), lens_mm (number from 8 to 300), movement (string), transition (string),
outcome (string), plus optional director fields:
camera_path (choose locked, push, pull, track, orbit, or crane to match movement),
actor_starts and actor_ends (objects mapping visible cast IDs to [x,y,z] foot positions in meters),
prop_moves (object mapping declared scene prop IDs to final center positions [x,y,z]).
Separate actors at their first appearance. Omit starts to inherit previous positions in the same scene.
For articulated actors optionally set previs_rig to "biped" on their actor definition. Use actor_gaits
(actor ID to walk or run) for straight level movement. For a right-hand pickup only, use carries
(actor ID to prop ID), with handle=true on the box. Start the box 0.36 m to the actor's right
relative to travel, with center height 0.65 and height 0.34. Do not also move it with prop_moves.
Use prop_drops (prop ID to restitution 0..0.6) to drop the box onto a flat surface on release.
Other optional fields include
subtext (string: unspoken inner motive expressed via physical behavior, never literal emotion clichés),
axis_side ("left"|"right"|"center": preserve 180-degree screen direction across cuts),
gaze ("left"|"right"|"camera"|"down"|"up": reciprocal eyeline match in shot-reverse-shot),
target_duration (number 0.8..15: vary shot pacing across wide/reaction/insert beats),
audio_lead_s (number -2.5..2.5: negative for J-Cut audio lead-in, positive for L-Cut audio linger).
Vary lenses, framing, and pacing. Include a meaningful insert or reaction shot.
Keep title and logline in the language of the premise. Use concise English visual directions.
Use the requested number of shots with a clear setup, change and payoff. Each is one continuous
filmable action. Show story through gestures, props and blocking, without text overlays or dialogue.
Use exactly the declared actor and scene keys in shots. Use an empty cast for inserts.
Use cut for the first shot, changes of camera angle or scene. Use continue only to start on the
immediately preceding frame in the same scene. Use return only to resume a previously seen scene
from its last frame after a cutaway. Outcome is the visible state at the end of this shot.
No file paths, URLs, generation options, scores, extra fields or markdown."""


async def write_project(
    idea: str,
    limits: Production,
    settings: Settings,
    *,
    structured: bool = False,
    recurring: bool = False,
) -> tuple[Screenplay, Project]:
    if not idea.strip():
        raise ValueError("a story idea is required")
    messages = [
        {"role": "system", "content": INSTRUCTIONS},
        {
            "role": "user",
            "content": json.dumps(
                {
                    "premise": idea,
                    "shot_count": limits.shots,
                    "seconds_per_shot": limits.duration,
                },
                ensure_ascii=False,
            ),
        },
    ]
    if recurring:
        messages[0]["content"] += (
            " Show the same lead actor alone in at least two shots, face clearly visible."
            " Describe hair and facial features in appearance, clothing only in costume. Keep both consistent."
        )
    schema = None
    if structured:
        schema = Screenplay.model_json_schema()
        schema["properties"]["shots"].update(
            minItems=limits.shots, maxItems=limits.shots
        )
    for attempt in range(2):
        try:
            answer = await complete_chat(settings, messages, schema=schema)
        except httpx.HTTPError as exc:
            raise RuntimeError(
                f"writer request failed: {str(exc) or type(exc).__name__}"
            ) from exc
        if not answer or not isinstance(answer, str):
            raise ValueError("writer returned no screenplay text")
        try:
            text = answer.strip()
            if text.startswith("```") and text.endswith("```"):
                text = text[3:-3].removeprefix("json").strip()
            screenplay = Screenplay.model_validate_json(text)
            if recurring:
                solo = [
                    beat.cast[0] for beat in screenplay.shots if len(beat.cast) == 1
                ]
                if len(set(solo)) == len(solo):
                    raise ValueError("Show the same actor alone in at least two shots.")
            return screenplay, screenplay.compile(limits)
        except ValueError as exc:
            if isinstance(exc, ValidationError):
                reason = " | ".join(f"{e['loc']}: {e['msg']}" for e in exc.errors()[:6])
            else:
                reason = str(exc)
            if attempt:
                raise ValueError(
                    f"invalid screenplay after revision: {reason}"
                ) from exc
            messages.extend(
                [
                    {"role": "assistant", "content": answer},
                    {
                        "role": "user",
                        "content": f"Correct the entire JSON. Validation errors: {reason}",
                    },
                ]
            )
