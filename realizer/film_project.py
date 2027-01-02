"""Portable shot lists. Resolve media relative to the JSON document."""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Literal

from pydantic import (
    BaseModel,
    BeforeValidator,
    ConfigDict,
    Field,
    FilePath,
    TypeAdapter,
    ValidationInfo,
    model_validator,
)


def _resolve(value, info: ValidationInfo):
    if not isinstance(value, (str, Path)):
        return value  # Leave invalid types to FilePath validation.
    return str(((info.context or {}).get("base", Path.cwd()) / value).resolve())


Asset = Annotated[FilePath, BeforeValidator(_resolve)]
Point = tuple[float, float, float]
Gain = Annotated[float, Field(ge=-100, le=24)]


class Spec(BaseModel):
    model_config = ConfigDict(extra="forbid", allow_inf_nan=False, str_strip_whitespace=True)


View = Literal["front", "screen_left", "screen_right"]


class ActorProfile(Spec):
    identity_model: Asset | None = None
    appearance: str = Field(min_length=1)
    costume: str = ""
    views: dict[View, Asset] = Field(min_length=1)


class VisualReference(Spec):
    image: Asset
    minimum: float | None = Field(default=None, ge=0, le=100)


RigKind = Literal["marker", "biped"]
Gait = Literal["walk", "run"]
Bounce = Annotated[float, Field(ge=0, le=0.6)]


class Actor(Spec):
    previs_rig: RigKind | None = None
    identity_model: Asset | None = None
    costume_reference: VisualReference | None = None
    appearance: str = Field(min_length=1)
    costume: str = ""
    portraits: list[Asset] = Field(default_factory=list, max_length=4)
    lines: dict[str, Asset] = Field(default_factory=dict)

    @model_validator(mode="before")
    @classmethod
    def from_profile(cls, value, info: ValidationInfo):
        if not isinstance(value, dict) or "profile" not in value:
            return value
        fields = value.copy()
        if "portraits" in fields:
            raise ValueError("choose profile or portraits")
        path = TypeAdapter(Asset).validate_python(fields.pop("profile"), context=info.context)
        try:
            profile = ActorProfile.model_validate_json(path.read_bytes(), context={"base": path.parent})
        except OSError as exc:
            raise ValueError(f"cannot read actor profile {path}") from exc
        views = profile.views.copy()
        first = fields.pop("primary_view", "front" if "front" in views else next(iter(views)))
        if not isinstance(first, str) or first not in views:
            raise ValueError(f"missing profile view {first}")
        portraits = [views.pop(first), *views.values()]
        return {
            "identity_model": profile.identity_model,
            "appearance": profile.appearance,
            "costume": profile.costume,
            "portraits": portraits,
            **fields,
        }


Unit = Annotated[float, Field(ge=0, le=1)]
Box = tuple[Unit, Unit, Unit, Unit]


class Wardrobe(Spec):
    box: Box
    end_box: Box | None = None
    min_match: float | None = Field(default=None, ge=0, le=100)

    @model_validator(mode="after")
    def check_boxes(self):
        for x1, y1, x2, y2 in (self.box, self.end_box or self.box):
            if x1 >= x2 or y1 >= y2:
                raise ValueError("wardrobe box needs positive width and height")
        return self


class Blocking(Spec):
    gait: Gait = "walk"
    carry: str | None = Field(default=None, min_length=1)
    carry_pose: Literal["thigh", "hip"] | None = None
    wardrobe: Wardrobe | None = None
    start: Point | None = None
    end: Point | None = None
    line: str | None = None
    delay_s: float = Field(default=0, ge=0)
    gain_db: Gain = 0

    @model_validator(mode="after")
    def check_carry_pose(self):
        if self.carry_pose and not self.carry:
            raise ValueError("carry_pose requires a carried prop in carry")
        return self


CameraPath = Literal["manual", "locked", "push", "pull", "track", "orbit", "crane"]


class Camera(Spec):
    path: CameraPath = "manual"
    travel_m: float = Field(default=1.2, ge=-50, le=50)
    roll_deg: float = Field(default=0, ge=-180, le=180, description="Bob roll at the last frame, starting level")
    arc_deg: float = Field(default=35, ge=-175, le=175)
    lens_mm: float = Field(default=50, ge=8, le=300)
    start: Point = (0, -6, 1.6)
    end: Point = (0, -4, 1.6)
    target: Point = (0, 0, 1)
    movement: str = "slow dolly in"

    @model_validator(mode="after")
    def check_travel(self):
        if self.travel_m == 0 or (self.travel_m < 0 and self.path != "track"):
            raise ValueError("only track permits negative travel, zero travel is invalid")
        return self

    @model_validator(mode="before")
    @classmethod
    def describe_path(cls, value):
        if not isinstance(value, dict) or "movement" in value:
            return value
        directions = {
            "locked": "fixed camera, no pan or zoom",
            "track": "track right parallel to the subject, background slides left, maintain altitude and distance",
            "push": "slow dolly in toward the subject",
            "pull": "slow dolly away from the subject",
            "orbit": "orbit the subject, keeping the subject centered",
            "crane": "crane upward while keeping the subject in frame",
        }
        path = value.get("path")
        if path == "track":
            try:
                if float(value.get("travel_m", 1.2)) < 0:
                    directions["track"] = (
                        "track left parallel to the subject, background slides right, "
                        "maintain altitude and distance"
                    )
            except (ValueError, TypeError):
                return value
        if path in directions:
            return {**value, "movement": directions[path]}
        return value


class Track(Spec):
    pan: float = Field(default=0, ge=-1, le=1)
    kind: Literal["dialogue", "foley", "ambience", "effects", "music", "reverb"]
    file: Asset
    start_s: float = Field(default=0, ge=0)
    gain_db: Gain = 0


class ColorGrade(Spec):
    scene_match: float = Field(default=0, ge=0, le=1)
    contrast: float = Field(default=1, ge=0.5, le=1.5)
    saturation: float = Field(default=1, ge=0, le=2)
    gamma: float = Field(default=1, ge=0.5, le=2)
    split_tone: float = Field(default=0, ge=-0.3, le=0.3)
    film_grain: float = Field(default=0, ge=0, le=20)
    halation: float = Field(default=0, ge=0, le=1)


Text = Annotated[str, Field(min_length=1)]


RoomTone = Literal["off", "room", "rain", "wind", "street", "cabin"]
ReverbSpace = Literal["off", "small_room", "hall", "street"]
AxisSide = Literal["left", "right", "center"]
GazeDirection = Literal["left", "right", "camera", "down", "up"]


Extent = Annotated[float, Field(gt=0, le=1000)]
Channel = Annotated[float, Field(ge=0, le=1)]


class PrevisProp(Spec):
    handle: bool = False
    center: Point
    size: tuple[Extent, Extent, Extent]
    color: tuple[Channel, Channel, Channel] = (0.6, 0.5, 0.4)


class PrevisSet(Spec):
    layout: Literal["auto", "studio", "pier", "street", "room"] = "auto"
    props: dict[Text, PrevisProp] = Field(default_factory=dict, max_length=64)


class SceneState(Spec):
    layout: Literal["studio", "pier", "street", "room"]
    props: dict[Text, PrevisProp] = Field(default_factory=dict, max_length=64)
    positions: dict[Text, Point] = Field(default_factory=dict)
    actors: dict[Text, Point] = Field(default_factory=dict)


class PrevisWorld(Spec):
    version: Literal[1]
    scenes: dict[Text, SceneState] = Field(default_factory=dict)
    rigs: dict[Text, RigKind] = Field(default_factory=dict)
    actor_slots: dict[Text, Annotated[int, Field(ge=0)]] = Field(default_factory=dict)

    @model_validator(mode="after")
    def check_slots(self):
        slots = list(self.actor_slots.values())
        if len(set(slots)) != len(slots):
            raise ValueError("duplicate actor slot")
        return self


class Scene(Spec):
    previs_set: PrevisSet = Field(default_factory=PrevisSet)
    title: Text
    setting: Text
    room_tone: RoomTone = "off"
    reverb: ReverbSpace = "off"


class Story(Spec):
    facts: dict[Text, Text] = Field(default_factory=dict)
    relationships: dict[Text, dict[Text, Text]] = Field(default_factory=dict)

    def validate_people(self, actors: dict[str, Actor]) -> None:
        for person, others in self.relationships.items():
            if person not in actors or not others:
                raise ValueError(f"unknown actor or empty relationship for {person}")
            for other in others:
                if other == person or other not in actors:
                    raise ValueError(f"invalid relationship {person} -> {other}")

    def check(self, expected: Story, number: int) -> None:
        for key, value in expected.facts.items():
            if self.facts.get(key) != value:
                raise ValueError(f"shot {number} requires {key}={value}, got {self.facts.get(key)!r}")
        for person, others in expected.relationships.items():
            for other, value in others.items():
                if self.relationships.get(person, {}).get(other) != value:
                    raise ValueError(f"shot {number} requires relationship {person} -> {other}={value}")

    def advance(self, updates: Story) -> Story:
        state = self.model_copy(deep=True)
        state.facts.update(updates.facts)
        for person, others in updates.relationships.items():
            state.relationships.setdefault(person, {}).update(others)
        return state


ProfileId = Annotated[str, Field(pattern=r"^[a-zA-Z0-9_-]{1,48}$")]


class Delivery(Spec):
    emotion: Literal["natural", "soft", "urgent", "joy", "sad"] = "natural"
    speed: float = Field(default=1, ge=0.7, le=1.4)


class SceneAudio(Spec):
    ambience: Literal["off", "room", "rain", "wind"] = "off"
    effect: Literal["off", "steps", "tick", "knock", "click"] = "off"
    offset: float = Field(default=0, ge=0, lt=15)
    level: float = Field(default=-10, ge=-45, le=0)
    intensity: Literal["quiet", "normal", "rise"] = "normal"


class Speech(Delivery):
    actor: Text
    text: Text = Field(max_length=120, pattern=r"[一-鿿]")
    start: float = Field(default=0.3, ge=0, lt=15)
    align: bool = False


class NativeLine(Delivery):
    """Spoken in the generated audio, never submitted to the Mandarin speech synthesizer."""

    actor: Text
    text: Text = Field(max_length=120)
    language: Literal["English", "Mandarin"] = "English"
    start: float = Field(default=0.3, ge=0, lt=15)


class Sound(Spec):
    profiles: dict[Text, ProfileId] = Field(default_factory=dict)
    animate_lips: bool = False
    auto_align: bool = False
    voices: dict[Text, Annotated[int, Field(ge=0, le=173)]] = Field(default_factory=dict)
    music: Literal["off", "warm", "mystery", "bright"] = "off"
    music_db: float = Field(default=-16, ge=-45, le=0)
    room_tone_db: float = Field(default=-24, ge=-48, le=-6)
    original_db: float | None = Field(default=-18, ge=-60, le=0)


class Shot(Spec):
    prop_drops: dict[Text, Bounce] = Field(default_factory=dict, max_length=64)
    prop_moves: dict[Text, Point] = Field(default_factory=dict, max_length=64)
    acoustics: SceneAudio = Field(default_factory=SceneAudio)
    native_dialogue: list[NativeLine] = Field(default_factory=list, max_length=8)
    dialogue: list[Speech] = Field(default_factory=list, max_length=8)
    scene: Text | None = None
    resume_scene: bool = False
    requires: Story = Field(default_factory=Story)
    updates: Story = Field(default_factory=Story)
    lighting: str | None = Field(default=None, min_length=1)
    subtext: str = ""
    axis_side: AxisSide | None = None
    gaze: GazeDirection | None = None
    target_duration: float | None = Field(default=None, ge=0.8, le=15)
    audio_lead_s: float = Field(default=0.0, ge=-2.5, le=2.5)
    max_luma_jump: float | None = Field(default=None, ge=0, le=255)
    max_warp_error: float | None = Field(default=None, ge=0.5, le=100.0)
    check_color_continuity: bool = False
    profile_walk_qa: bool = False
    acting_qa: Literal["closed_mouth", "closed_smile", "dialogue"] | None = None
    max_face_ratio_error: float | None = Field(default=None, gt=0, le=1)
    min_local_identity: float | None = Field(default=None, ge=0, le=100)
    min_identity: float | None = Field(default=None, ge=0, le=100)
    prompt: str = Field(min_length=1)
    cast: dict[str, Blocking] = Field(default_factory=dict)
    camera: Camera = Field(default_factory=Camera)
    duration: int = Field(default=5, ge=4, le=15)
    takes: int = Field(default=2, ge=1, le=8)
    retakes: int = Field(default=0, ge=0, le=4)
    threshold: float = Field(default=65, ge=0, le=100)
    sources: list[Asset] = Field(default_factory=list, max_length=12)
    continue_previous: bool = False
    first_frame: Asset | None = None
    last_frame: Asset | None = None
    reference_images: list[Asset] = Field(default_factory=list, max_length=9)
    use_ref2va: bool = False
    prefer_schedule: bool = False
    portrait_of: str | None = None
    use_previs: bool = False
    allow_static: bool = False
    original_db: Gain | None = 0


class Project(Spec):
    previs_initial: PrevisWorld | None = None
    sound: Sound = Field(default_factory=Sound)
    scene_references: dict[Text, VisualReference] = Field(default_factory=dict)
    scenes: dict[Text, Scene] = Field(default_factory=dict)
    story: Story = Field(default_factory=Story)
    duck_music: bool = False
    export_dialogue: bool = False
    color_grade: ColorGrade | None = None
    title: str = Field(min_length=1)
    actors: dict[str, Actor] = Field(default_factory=dict)
    shots: list[Shot] = Field(min_length=1)
    tracks: list[Track] = Field(default_factory=list)
    seed: int = Field(default=1101, ge=0, le=2**32 - 1)

    @classmethod
    def load(cls, path: Path) -> Project:
        return cls.model_validate_json(path.read_bytes(), context={"base": path.resolve().parent})

    @model_validator(mode="after")
    def check_cast(self):
        if (self.sound.voices.keys() | self.sound.profiles.keys()) - self.actors.keys():
            raise ValueError("voice for unknown actor")
        if self.scene_references.keys() - self.scenes.keys():
            raise ValueError("reference for an unknown scene")
        solo = set()
        seen_scenes = set()
        state = self.story
        state.validate_people(self.actors)
        for i, shot in enumerate(self.shots):
            if (self.scenes or shot.scene is not None) and shot.scene not in self.scenes:
                raise ValueError(f"shot {i + 1}: missing or unknown scene {shot.scene!r}")
            if shot.resume_scene and (not shot.scene or shot.scene not in seen_scenes):
                raise ValueError(f"shot {i + 1}: no earlier shot in this scene")
            seen_scenes.add(shot.scene)
            shot.requires.validate_people(self.actors)
            shot.updates.validate_people(self.actors)
            state.check(shot.requires, i + 1)
            state = state.advance(shot.updates)
            if i == 0 and shot.continue_previous:
                raise ValueError("first shot cannot continue a previous shot")
            if (
                sum(
                    [
                        shot.continue_previous,
                        shot.resume_scene,
                        shot.first_frame is not None,
                        shot.portrait_of is not None,
                        shot.use_previs,
                    ]
                )
                > 1
            ):
                raise ValueError(f"shot {i + 1}: only one first-frame source is supported")
            has_frame_anchor = any(
                [
                    shot.continue_previous,
                    shot.resume_scene,
                    shot.first_frame is not None,
                    shot.last_frame is not None,
                    shot.portrait_of is not None,
                    shot.use_previs,
                ]
            )
            if has_frame_anchor and (shot.use_ref2va or shot.reference_images):
                raise ValueError(
                    f"shot {i + 1}: reference_images/use_ref2va cannot be combined with first/last frame anchors"
                )
            if shot.acoustics.effect != "off" and shot.acoustics.offset >= shot.duration:
                raise ValueError("音效起点超出镜头")
            if shot.native_dialogue and (shot.dialogue or shot.original_db is None or any(role.line for role in shot.cast.values())):
                raise ValueError("native dialogue needs audible original audio without a dubbed line")
            lines = shot.dialogue or shot.native_dialogue
            if len({line.start for line in lines}) != len(lines):
                raise ValueError(f"第 {i + 1} 镜台词起点重复")
            for line in lines:
                if line.actor not in shot.cast or line.start >= shot.duration:
                    raise ValueError(f"shot {i+1}: invalid speaker or dialogue start")
            for name, role in shot.cast.items():
                if name not in self.actors:
                    raise ValueError(f"unknown actor {name}")
                if role.line is not None and role.line not in self.actors[name].lines:
                    raise ValueError(f"unknown line {name}/{role.line}")
            if shot.profile_walk_qa and len(shot.cast) != 1:
                raise ValueError("profile_walk_qa requires a solo shot")
            if shot.acting_qa is not None:
                if len(shot.cast) != 1:
                    raise ValueError("acting_qa requires a solo shot")
                if shot.dialogue or any(role.line for role in shot.cast.values()):
                    raise ValueError("acting_qa runs before dubbing and requires an undubbed shot")
                if shot.acting_qa in ("closed_mouth", "closed_smile") and shot.native_dialogue:
                    raise ValueError(f"{shot.acting_qa} conflicts with native dialogue")
            if shot.max_face_ratio_error is not None:
                if len(shot.cast) != 1 or not self.actors[next(iter(shot.cast))].portraits:
                    raise ValueError("max_face_ratio_error requires a solo shot with a frontal portrait")
            if shot.min_identity is not None:
                if len(shot.cast) != 1:
                    raise ValueError("min_identity requires a solo shot")
                actor = next(iter(shot.cast))
                if not self.actors[actor].portraits and actor not in solo:
                    raise ValueError(f"missing identity reference for {actor}")
            if len(shot.cast) == 1:
                solo.update(shot.cast)
            if shot.portrait_of is not None:
                name = shot.portrait_of
                if name not in shot.cast or not self.actors[name].portraits:
                    raise ValueError(f"missing cast portrait for {name}")
            if shot.sources and shot.retakes:
                raise ValueError("imported clips cannot request retakes")
        return self

    def visual_targets(self, shot: Shot):
        costumes = {
            name: self.actors[name].costume_reference
            for name in shot.cast if self.actors[name].costume_reference
        }
        return costumes, self.scene_references.get(shot.scene)

    def anchor_shots(self) -> list[int | None]:
        """One-based source shot numbers for last-frame transitions."""
        latest = {}
        anchors = []
        for number, shot in enumerate(self.shots, 1):
            anchor = number - 1 if shot.continue_previous else None
            if shot.resume_scene:
                anchor = latest[shot.scene]
            anchors.append(anchor)
            if shot.scene:
                latest[shot.scene] = number
        return anchors

    def outline(self) -> dict:
        state = self.story
        shots = []
        for number, (shot, anchor) in enumerate(zip(self.shots, self.anchor_shots()), 1):
            shots.append(
                {
                    "shot": number,
                    "scene": shot.scene,
                    "anchor_shot": anchor,
                    "prompt": self.prompt(shot, state),
                    "updates": shot.updates.model_dump(),
                    "max_generations": 0 if shot.sources else shot.takes + shot.retakes,
                }
            )
            state = state.advance(shot.updates)
        return {"title": self.title, "shots": shots, "planned_final_story": state.model_dump()}

    def prompt(self, shot: Shot, state: Story | None = None) -> str:
        state = self.story if state is None else state
        camera = shot.camera
        parts = [shot.prompt, f"{camera.lens_mm:g}mm lens, {camera.movement}."]
        if shot.scene:
            parts.append(f"Setting: {self.scenes[shot.scene].setting}")
        for key, value in state.facts.items():
            parts.append(f"Story context before this shot: {key} = {value}")
        for person, others in state.relationships.items():
            for other, value in others.items():
                if person in shot.cast or other in shot.cast:
                    parts.append(f"Relationship context: {person} toward {other}: {value}")
        if shot.lighting:
            parts.append(f"Lighting: {shot.lighting}")
        if shot.subtext:
            parts.append(f"Subtext (show through physical behavior, not literal labels): {shot.subtext}")
        if shot.axis_side or shot.gaze:
            spatial = []
            if shot.axis_side:
                spatial.append(f"subject positioned on screen {shot.axis_side} (preserve 180-degree axis)")
            if shot.gaze:
                spatial.append(f"eyeline directed {shot.gaze}")
            parts.append("Spatial blocking: " + "; ".join(spatial) + ".")
        for name, role in shot.cast.items():
            actor = self.actors[name]
            parts.append(f"{name}: {actor.appearance}. {actor.costume}")
            if role.carry_pose:
                pose = (
                    "arm down, the load hanging beside the thigh during the carry."
                    if role.carry_pose == "thigh"
                    else "elbow slightly bent, the handle at belt level and the load "
                    "close to the hip during the carry."
                )
                parts.append(
                    f"{name} holds the {role.carry} by its top handle in the right hand, {pose}"
                )
        for line in shot.native_dialogue:
            parts.append(
                f'At {line.start:g}s, {line.actor} speaks {line.language} ({line.emotion}, {line.speed:g}x). '
                f'Say exactly “{line.text}” with matching lip movements. No on-screen text.'
            )
        for line in shot.dialogue:
            parts.append(f'At {line.start:g}s, {line.actor} speaks Mandarin ({line.emotion}, {line.speed:g}x): “{line.text}”. '
                         'Match visible lip movements to the words. No on-screen text.')
        return "\n".join(parts)
