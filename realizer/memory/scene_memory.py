"""Cross-shot scene continuity memory & unified FilmMemory store (Issue #11 Section 4.6 & 7)."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from pydantic import Field

from ..film_project import Project, ReverbSpace, RoomTone, Spec
from .character_memory import CharacterMemory


class SceneShotState(Spec):
    """Measured continuity anchor from an approved shot in a scene."""

    shot_index: int = Field(ge=1)
    last_frame: str | None = None
    mean_luma: float | None = None
    color_temp_rb: float | None = None
    lighting: str | None = None


class SceneAsset(Spec):
    """Persistent visual, acoustic, and lighting dossier for one location/scene."""

    scene_id: str = Field(min_length=1)
    title: str = ""
    setting: str = ""
    room_tone: RoomTone = "off"
    reverb: ReverbSpace = "off"
    set_reference: str | None = None
    history: list[SceneShotState] = Field(default_factory=list)

    @property
    def last_state(self) -> SceneShotState | None:
        return self.history[-1] if self.history else None


class SceneMemory(Spec):
    """Tracks per-scene set references, last frames, and exposure/color baselines."""

    scenes: dict[str, SceneAsset] = Field(default_factory=dict)

    @classmethod
    def from_project(cls, project: Project) -> SceneMemory:
        entries: dict[str, SceneAsset] = {}
        for sc_id, sc in project.scenes.items():
            ref = project.scene_references.get(sc_id)
            entries[sc_id] = SceneAsset(
                scene_id=sc_id,
                title=sc.title,
                setting=sc.setting,
                room_tone=sc.room_tone,
                reverb=sc.reverb,
                set_reference=str(ref.image) if ref is not None else None,
            )
        return cls(scenes=entries)

    def get(self, scene_id: str | None) -> SceneAsset | None:
        if not scene_id:
            return None
        return self.scenes.get(scene_id)

    def record_approved_shot(
        self,
        scene_id: str,
        *,
        shot_index: int,
        last_frame: str | Path | None = None,
        mean_luma: float | None = None,
        color_temp_rb: float | None = None,
        lighting: str | None = None,
    ) -> SceneAsset:
        asset = self.scenes.get(scene_id)
        if asset is None:
            asset = SceneAsset(scene_id=scene_id)
            self.scenes[scene_id] = asset

        lf_str = str(last_frame) if last_frame is not None else None
        asset.history.append(
            SceneShotState(
                shot_index=shot_index,
                last_frame=lf_str,
                mean_luma=mean_luma,
                color_temp_rb=color_temp_rb,
                lighting=lighting,
            )
        )
        return asset

    def latest_frame(self, scene_id: str | None) -> str | None:
        asset = self.get(scene_id)
        if asset is None or asset.last_state is None:
            return None
        return asset.last_state.last_frame

    def select_references(self, scene_id: str | None, *, prefer_existing: bool = True) -> list[str]:
        asset = self.get(scene_id)
        if asset is None:
            return []
        refs: list[str] = []
        if asset.set_reference:
            if not prefer_existing or Path(asset.set_reference).is_file():
                refs.append(asset.set_reference)
        return refs


class FilmMemory(Spec):
    """Unified cross-shot memory persisted alongside a Realizer film production."""

    title: str = ""
    characters: CharacterMemory = Field(default_factory=CharacterMemory)
    scenes: SceneMemory = Field(default_factory=SceneMemory)

    @classmethod
    def from_project(cls, project: Project) -> FilmMemory:
        return cls(
            title=project.title,
            characters=CharacterMemory.from_project(project),
            scenes=SceneMemory.from_project(project),
        )

    def bundle_shot_references(
        self,
        actor_names: list[str],
        scene_id: str | None = None,
        *,
        max_total: int = 9,
        max_per_actor: int = 3,
        prefer_existing: bool = True,
    ) -> list[str]:
        """Collect prioritized, deduplicated reference images for Ref2VA.

        Ordering matches MiniMax H3 Ref2VA best practice: lead character(s) first
        (for `@image1` identity binding), followed by costume & scene set references.
        """
        refs: list[str] = []
        seen: set[str] = set()

        def add(path: str) -> None:
            if path and path not in seen and len(refs) < max_total:
                seen.add(path)
                refs.append(path)

        for name in actor_names:
            for path in self.characters.select_references(
                name,
                max_refs=max_per_actor,
                include_costume=True,
                include_approved_keyframes=True,
                prefer_existing=prefer_existing,
            ):
                add(path)
        for path in self.scenes.select_references(scene_id, prefer_existing=prefer_existing):
            add(path)
        return refs

    def save(self, path: Path) -> Path:
        path = Path(path)
        path.parent.mkdir(parents=True, exist_ok=True)
        tmp = path.with_suffix(".tmp")
        tmp.write_text(
            json.dumps(self.model_dump(mode="json"), ensure_ascii=False, indent=2, allow_nan=False),
            encoding="utf-8",
        )
        tmp.replace(path)
        return path

    @classmethod
    def load(cls, path: Path) -> FilmMemory:
        return cls.model_validate_json(Path(path).read_bytes())

    def summary(self) -> dict[str, Any]:
        return {
            "title": self.title,
            "characters": self.characters.summary(),
            "scenes": {
                sc_id: {
                    "has_set_ref": bool(sc.set_reference),
                    "shots_recorded": len(sc.history),
                    "last_shot": sc.last_state.shot_index if sc.last_state else None,
                    "last_luma": sc.last_state.mean_luma if sc.last_state else None,
                }
                for sc_id, sc in self.scenes.scenes.items()
            },
        }
