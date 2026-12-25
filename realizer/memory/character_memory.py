"""Cross-shot character asset and state memory (Issue #11 Section 4.6).

Tracks per-character approved portraits, costume references, voice identity,
and approved keyframes from preceding shots so subsequent shots inherit
verified identity anchors without drifting across cuts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Any

from pydantic import Field

from ..film_project import AxisSide, GazeDirection, Project, Spec


class CharacterShotState(Spec):
    """Approved visual and performance state captured at the end of a shot."""

    shot_index: int = Field(ge=1)
    scene: str | None = None
    keyframe: str | None = None
    contact_sheet: str | None = None
    wardrobe_strip: str | None = None
    axis_side: AxisSide | None = None
    gaze: GazeDirection | None = None
    lighting: str | None = None
    identity_score: float | None = Field(default=None, ge=0.0, le=100.0)


class CharacterAsset(Spec):
    """Persistent visual, wardrobe, motion, and voice dossier for one character."""

    name: str = Field(min_length=1)
    appearance: str = ""
    costume: str = ""
    portraits: list[str] = Field(default_factory=list)
    costume_reference: str | None = None
    voice_id: int | None = None
    voice_profile: str | None = None
    approved_keyframes: list[str] = Field(default_factory=list)
    history: list[CharacterShotState] = Field(default_factory=list)

    @property
    def last_state(self) -> CharacterShotState | None:
        return self.history[-1] if self.history else None


class CharacterMemory(Spec):
    """Registry of cross-shot character memory entries."""

    characters: dict[str, CharacterAsset] = Field(default_factory=dict)

    @classmethod
    def from_project(cls, project: Project) -> CharacterMemory:
        entries: dict[str, CharacterAsset] = {}
        for name, actor in project.actors.items():
            entries[name] = CharacterAsset(
                name=name,
                appearance=actor.appearance,
                costume=actor.costume,
                portraits=[str(p) for p in actor.portraits],
                costume_reference=str(actor.costume_reference.image) if actor.costume_reference else None,
                voice_id=project.sound.voices.get(name),
                voice_profile=project.sound.profiles.get(name),
            )
        return cls(characters=entries)

    def get(self, name: str) -> CharacterAsset | None:
        return self.characters.get(name)

    def record_approved_shot(
        self,
        name: str,
        *,
        shot_index: int,
        scene: str | None = None,
        keyframe: str | Path | None = None,
        contact_sheet: str | Path | None = None,
        wardrobe_strip: str | Path | None = None,
        axis_side: AxisSide | None = None,
        gaze: GazeDirection | None = None,
        lighting: str | None = None,
        identity_score: float | None = None,
        is_solo: bool = False,
    ) -> CharacterAsset:
        asset = self.characters.get(name)
        if asset is None:
            asset = CharacterAsset(name=name)
            self.characters[name] = asset

        kf_str = str(keyframe) if keyframe is not None else None
        cs_str = str(contact_sheet) if contact_sheet is not None else None
        ws_str = str(wardrobe_strip) if wardrobe_strip is not None else None

        state = CharacterShotState(
            shot_index=shot_index,
            scene=scene,
            keyframe=kf_str,
            contact_sheet=cs_str,
            wardrobe_strip=ws_str,
            axis_side=axis_side,
            gaze=gaze,
            lighting=lighting,
            identity_score=identity_score,
        )
        asset.history.append(state)
        # Only promote clean solo keyframes into reusable visual identity references
        # so multi-character frames do not confuse Ref2VA subject binding.
        if is_solo and kf_str and kf_str not in asset.approved_keyframes and Path(kf_str).is_file():
            asset.approved_keyframes.append(kf_str)
        return asset

    def select_references(
        self,
        name: str,
        *,
        max_refs: int = 3,
        include_costume: bool = True,
        include_approved_keyframes: bool = True,
        prefer_existing: bool = True,
    ) -> list[str]:
        """Select ordered, deduplicated reference images for Ref2VA / review.

        Priority: locked portraits -> costume reference -> approved solo keyframes
        (most recent first).
        """
        asset = self.characters.get(name)
        if asset is None or max_refs <= 0:
            return []

        candidates: list[str] = list(asset.portraits)
        if include_costume and asset.costume_reference:
            candidates.append(asset.costume_reference)
        if include_approved_keyframes and asset.approved_keyframes:
            candidates.extend(reversed(asset.approved_keyframes))

        selected: list[str] = []
        seen: set[str] = set()
        for path in candidates:
            if not path or path in seen:
                continue
            if prefer_existing and not Path(path).is_file():
                continue
            seen.add(path)
            selected.append(path)
            if len(selected) >= max_refs:
                break
        return selected

    def summary(self) -> dict[str, Any]:
        return {
            name: {
                "portraits": len(asset.portraits),
                "approved_keyframes": len(asset.approved_keyframes),
                "shots_recorded": len(asset.history),
                "last_shot": asset.last_state.shot_index if asset.last_state else None,
                "last_axis_side": asset.last_state.axis_side if asset.last_state else None,
                "last_gaze": asset.last_state.gaze if asset.last_state else None,
            }
            for name, asset in self.characters.items()
        }
