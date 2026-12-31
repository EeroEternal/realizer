"""Unified Cross-Shot Film Memory, Selective Consistency Cache & Long-Term Experience Store."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..film_project import Project, Shot
from .character_memory import CharacterAssetRecord, CharacterMemory
from .consistency_cache import (
    CacheBindingKey,
    CachedEntityFeature,
    ConsistencyFeatureCache,
    evaluate_cross_shot_consistency,
)
from .experience_store import (
    ExperienceStore,
    ExperimentRecord,
    PolicyVersionEntry,
    evaluate_experience_uplift,
    sanitize_asset_ids,
)
from .object_memory import ObjectAnchor, ObjectFeature, ObjectObservation
from .scene_memory import SceneColorProfile, SceneMemory, SceneStateRecord, measure_frame_color


class FilmMemory:
    """Coordinated character + scene memory persisted across shots and resumed runs."""

    def __init__(
        self,
        characters: CharacterMemory | None = None,
        scenes: SceneMemory | None = None,
    ) -> None:
        self.characters = characters or CharacterMemory()
        self.scenes = scenes or SceneMemory()

    @classmethod
    def from_project(cls, project: Project) -> FilmMemory:
        return cls(
            characters=CharacterMemory.from_project(project),
            scenes=SceneMemory.from_project(project),
        )

    def record_approved_shot(
        self,
        shot_index: int,
        shot: Shot,
        *,
        contact_sheet: Path | None = None,
        last_frame: Path | None = None,
        wardrobe_strips: dict[str, Path] | None = None,
    ) -> None:
        self.characters.record_approved_shot(
            shot_index,
            shot,
            contact_sheet=contact_sheet,
            last_frame=last_frame,
            wardrobe_strips=wardrobe_strips,
        )
        self.scenes.record_approved_shot(shot_index, shot, last_frame=last_frame)

    def collect_ref2va_bundle(
        self,
        shot: Shot,
        *,
        max_refs: int = 9,
        require_exists: bool = True,
    ) -> list[str]:
        """Collect up to max_refs deduplicated actor + costume + scene images for Ref2VA."""
        refs = self.characters.references_for_shot(
            list(shot.cast.keys()),
            max_refs=max_refs,
            include_approved_stills=True,
            require_exists=require_exists,
        )
        scene_ref = self.scenes.reference_for_scene(
            shot.scene,
            allow_last_frame_fallback=True,
            require_exists=require_exists,
        )
        if scene_ref and scene_ref not in refs and len(refs) < max_refs:
            refs.append(scene_ref)
        return refs

    def to_dict(self) -> dict[str, Any]:
        return {
            "characters": self.characters.to_dict(),
            "scenes": self.scenes.to_dict(),
        }

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> FilmMemory:
        return cls(
            characters=CharacterMemory.from_dict(payload.get("characters", {})),
            scenes=SceneMemory.from_dict(payload.get("scenes", {})),
        )

    def save(self, path: Path) -> None:
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(self.to_dict(), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf8",
        )
        tmp.replace(path)

    @classmethod
    def load(cls, path: Path) -> FilmMemory:
        return cls.from_dict(json.loads(path.read_text(encoding="utf8")))


__all__ = [
    "CacheBindingKey",
    "CachedEntityFeature",
    "CharacterAssetRecord",
    "CharacterMemory",
    "ConsistencyFeatureCache",
    "ExperienceStore",
    "ExperimentRecord",
    "FilmMemory",
    "ObjectAnchor",
    "ObjectFeature",
    "ObjectObservation",
    "PolicyVersionEntry",
    "SceneColorProfile",
    "SceneMemory",
    "SceneStateRecord",
    "evaluate_cross_shot_consistency",
    "evaluate_experience_uplift",
    "measure_frame_color",
    "sanitize_asset_ids",
]
