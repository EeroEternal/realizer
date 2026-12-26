"""Cross-shot Character Memory (Issue #11 §4.6).

Stores only director-approved visual assets per character (portraits, costume
references, approved solo keyframes, wardrobe strips, and blocking/gaze state)
so rejected takes never contaminate downstream shots.
"""

from __future__ import annotations

from collections.abc import Sequence
from pathlib import Path
from typing import Any

from pydantic import Field

from ..film_project import Project, Shot, Spec


class CharacterAssetRecord(Spec):
    name: str = Field(min_length=1)
    appearance: str = ""
    costume: str = ""
    portraits: list[str] = Field(default_factory=list)
    costume_reference: str | None = None
    approved_stills: list[str] = Field(default_factory=list)
    approved_wardrobe_strip: str | None = None
    last_axis_side: str | None = None
    last_gaze: str | None = None
    last_shot: int | None = None
    voice_profile: str | None = None


class CharacterMemory:
    """In-memory and serializable character continuity bank for one film run."""

    def __init__(self, records: dict[str, CharacterAssetRecord] | None = None) -> None:
        self.records: dict[str, CharacterAssetRecord] = dict(records or {})

    @classmethod
    def from_project(cls, project: Project) -> CharacterMemory:
        records: dict[str, CharacterAssetRecord] = {}
        for name, actor in project.actors.items():
            records[name] = CharacterAssetRecord(
                name=name,
                appearance=actor.appearance,
                costume=actor.costume,
                portraits=[str(p) for p in actor.portraits],
                costume_reference=str(actor.costume_reference.image)
                if actor.costume_reference is not None
                else None,
                voice_profile=project.sound.profiles.get(name),
            )
        return cls(records)

    def record_approved_shot(
        self,
        shot_index: int,
        shot: Shot,
        *,
        contact_sheet: Path | None = None,
        last_frame: Path | None = None,
        wardrobe_strips: dict[str, Path] | None = None,
    ) -> None:
        """Promote assets from an approved (selected) take into character memory."""
        solo_actor = next(iter(shot.cast)) if len(shot.cast) == 1 else None
        for name in shot.cast:
            rec = self.records.get(name)
            if rec is None:
                rec = CharacterAssetRecord(name=name)
                self.records[name] = rec
            rec.last_shot = shot_index
            if shot.axis_side is not None:
                rec.last_axis_side = shot.axis_side
            if shot.gaze is not None:
                rec.last_gaze = shot.gaze
            if wardrobe_strips and name in wardrobe_strips:
                rec.approved_wardrobe_strip = str(wardrobe_strips[name])
            if solo_actor == name:
                candidate = last_frame or contact_sheet
                if candidate is not None:
                    cand_str = str(candidate)
                    if cand_str not in rec.approved_stills:
                        rec.approved_stills.append(cand_str)

    def references_for_shot(
        self,
        cast_names: Sequence[str],
        *,
        max_refs: int = 9,
        include_approved_stills: bool = True,
        require_exists: bool = True,
    ) -> list[str]:
        """Collect deduplicated reference images for the cast in priority order."""
        refs: list[str] = []
        seen: set[str] = set()

        def _add(path_str: str | None) -> None:
            if not path_str or path_str in seen or len(refs) >= max_refs:
                return
            if require_exists and not Path(path_str).is_file():
                return
            seen.add(path_str)
            refs.append(path_str)

        # Pass 1: primary locked portraits
        for name in cast_names:
            rec = self.records.get(name)
            if not rec:
                continue
            for p in rec.portraits:
                _add(p)
        # Pass 2: costume references
        for name in cast_names:
            rec = self.records.get(name)
            if rec and rec.costume_reference:
                _add(rec.costume_reference)
        # Pass 3: approved solo keyframes (useful when an actor had no initial portrait)
        if include_approved_stills:
            for name in cast_names:
                rec = self.records.get(name)
                if not rec:
                    continue
                if not rec.portraits:
                    for still in reversed(rec.approved_stills):
                        _add(still)
        return refs

    def to_dict(self) -> dict[str, Any]:
        return {name: rec.model_dump(mode="json") for name, rec in self.records.items()}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> CharacterMemory:
        records = {
            name: CharacterAssetRecord.model_validate(data)
            for name, data in (payload or {}).items()
        }
        return cls(records)
