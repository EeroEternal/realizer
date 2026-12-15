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


class Actor(Spec):
    appearance: str = Field(min_length=1)
    costume: str = ""
    portraits: list[Asset] = Field(default_factory=list, max_length=4)
    lines: dict[str, Asset] = Field(default_factory=dict)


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
    wardrobe: Wardrobe | None = None
    start: Point = (0, 0, 0)
    end: Point | None = None
    line: str | None = None
    delay_s: float = Field(default=0, ge=0)
    gain_db: Gain = 0


class Camera(Spec):
    lens_mm: float = Field(default=50, ge=8, le=300)
    start: Point = (0, -6, 1.6)
    end: Point = (0, -4, 1.6)
    target: Point = (0, 0, 1)
    movement: str = "slow dolly in"


class Track(Spec):
    kind: Literal["dialogue", "foley", "ambience", "effects", "music", "reverb"]
    file: Asset
    start_s: float = Field(default=0, ge=0)
    gain_db: Gain = 0


class ColorGrade(Spec):
    contrast: float = Field(default=1, ge=0.5, le=1.5)
    saturation: float = Field(default=1, ge=0, le=2)
    gamma: float = Field(default=1, ge=0.5, le=2)
    split_tone: float = Field(default=0, ge=-0.3, le=0.3)


class Shot(Spec):
    lighting: str | None = Field(default=None, min_length=1)
    max_luma_jump: float | None = Field(default=None, ge=0, le=255)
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
    portrait_of: str | None = None
    use_previs: bool = False
    allow_static: bool = False
    original_db: Gain | None = 0


class Project(Spec):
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
        solo = set()
        for i, shot in enumerate(self.shots):
            if i == 0 and shot.continue_previous:
                raise ValueError("first shot cannot continue a previous shot")
            if (
                sum(
                    [
                        shot.continue_previous,
                        shot.first_frame is not None,
                        shot.portrait_of is not None,
                        shot.use_previs,
                    ]
                )
                > 1
            ):
                raise ValueError(f"shot {i + 1}: only one first-frame source is supported")
            for name, role in shot.cast.items():
                if name not in self.actors:
                    raise ValueError(f"unknown actor {name}")
                if role.line is not None and role.line not in self.actors[name].lines:
                    raise ValueError(f"unknown line {name}/{role.line}")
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

    def prompt(self, shot: Shot) -> str:
        camera = shot.camera
        parts = [shot.prompt, f"{camera.lens_mm:g}mm lens, {camera.movement}."]
        if shot.lighting:
            parts.append(f"Lighting: {shot.lighting}")
        for name in shot.cast:
            actor = self.actors[name]
            parts.append(f"{name}: {actor.appearance}. {actor.costume}")
        return "\n".join(parts)
