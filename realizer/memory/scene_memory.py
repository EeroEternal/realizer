"""Cross-shot Scene Memory (Issue #11 §4.5 & §7).

Tracks per-scene set references, approved last frames, lighting cues, and
measured exposure/color-temperature baselines across cuts.
"""

from __future__ import annotations

from pathlib import Path
from typing import Annotated, Any

from pydantic import Field, model_validator, validate_call

from ..film_project import Project, Shot, Spec
from .object_memory import ObjectAnchor, ObjectObservation, select_anchor


class SceneColorProfile(Spec):
    mean_luma: float
    color_temp_rb: float
    shot_index: int = Field(ge=1)


class SceneStateRecord(Spec):
    scene_id: str = Field(min_length=1)
    title: str = ""
    setting: str = ""
    set_reference: str | None = None
    last_frame: str | None = None
    last_shot: int | None = None
    last_lighting: str | None = None
    color_profile: SceneColorProfile | None = None
    approved_shots: list[int] = Field(default_factory=list)
    objects: list[ObjectObservation] = Field(default_factory=list)

    @model_validator(mode="after")
    def check_objects(self) -> SceneStateRecord:
        seen = set()
        for item in self.objects:
            if item.shot_index not in self.approved_shots:
                raise ValueError("object observations require an approved shot in this scene")
            key = (item.object_id, item.time)
            if key in seen:
                raise ValueError("duplicate object observation at the same frame")
            seen.add(key)
        return self


def measure_frame_color(frame_path: Path) -> tuple[float, float] | None:
    """Measure (mean_luma, mean_R_minus_B) for cross-cut color continuity."""
    if not frame_path.is_file():
        return None
    try:
        import numpy as np
        from PIL import Image

        arr = np.asarray(Image.open(frame_path).convert("RGB"), dtype=np.float32)
        r, g, b = arr[:, :, 0], arr[:, :, 1], arr[:, :, 2]
        luma = round(float(np.mean(0.299 * r + 0.587 * g + 0.114 * b)), 2)
        temp = round(float(np.mean(r - b)), 2)
        return luma, temp
    except Exception:
        return None


class SceneMemory:
    """Tracks per-scene visual anchors and lighting/color baselines."""

    def __init__(self, records: dict[str, SceneStateRecord] | None = None) -> None:
        self.records: dict[str, SceneStateRecord] = dict(records or {})

    @classmethod
    def from_project(cls, project: Project) -> SceneMemory:
        records: dict[str, SceneStateRecord] = {}
        for scene_id, sc in project.scenes.items():
            ref = project.scene_references.get(scene_id)
            records[scene_id] = SceneStateRecord(
                scene_id=scene_id,
                title=sc.title,
                setting=sc.setting,
                set_reference=str(ref.image) if ref is not None else None,
            )
        return cls(records)

    def record_approved_shot(
        self,
        shot_index: int,
        shot: Shot,
        *,
        last_frame: Path | None = None,
    ) -> None:
        """Record approved shot continuity anchor and color baseline for its scene."""
        if not shot.scene:
            return
        rec = self.records.get(shot.scene)
        if rec is None:
            rec = SceneStateRecord(scene_id=shot.scene)
            self.records[shot.scene] = rec
        rec.last_shot = shot_index
        if shot_index not in rec.approved_shots:
            rec.approved_shots.append(shot_index)
        else:
            # A newly approved take invalidates annotations of the previous take.
            rec.objects = [item for item in rec.objects if item.shot_index != shot_index]
        if shot.lighting:
            rec.last_lighting = shot.lighting
        if last_frame is not None:
            rec.last_frame = str(last_frame)
            measured = measure_frame_color(last_frame)
            if measured is not None:
                rec.color_profile = SceneColorProfile(
                    mean_luma=measured[0],
                    color_temp_rb=measured[1],
                    shot_index=shot_index,
                )

    def record_objects(
        self, scene_id: str, shot_index: int, observations: list[ObjectObservation]
    ) -> None:
        """Replace one approved shot's annotations as a unit, including on resume."""
        rec = self.records.get(scene_id)
        if rec is None or shot_index not in rec.approved_shots:
            raise ValueError("expected an approved shot in this scene")
        if any(item.shot_index != shot_index for item in observations):
            raise ValueError("observation belongs to a different shot")
        retained = [item for item in rec.objects if item.shot_index != shot_index]
        updated = SceneStateRecord.model_validate(
            {**rec.model_dump(exclude={"objects"}), "objects": retained + observations}
        )
        rec.objects = updated.objects

    @validate_call
    def object_anchor(
        self,
        scene_id: str,
        object_id: str,
        *,
        shot_index: Annotated[int, Field(strict=True, ge=1)],
        frame_index: Annotated[int, Field(strict=True, ge=0)],
        view: str,
        model_version: str,
    ) -> ObjectAnchor | None:
        rec = self.records.get(scene_id)
        if rec is None:
            return None
        return select_anchor(
            rec.objects, object_id, shot_index=shot_index, frame_index=frame_index,
            view=view, model_version=model_version,
        )

    def reference_for_scene(
        self,
        scene_id: str | None,
        *,
        allow_last_frame_fallback: bool = True,
        require_exists: bool = True,
    ) -> str | None:
        if not scene_id:
            return None
        rec = self.records.get(scene_id)
        if rec is None:
            return None
        candidates = [rec.set_reference]
        if allow_last_frame_fallback:
            candidates.append(rec.last_frame)
        for cand in candidates:
            if not cand:
                continue
            if not require_exists or Path(cand).is_file():
                return cand
        return None

    def previous_frame_for_scene(self, scene_id: str | None) -> Path | None:
        if not scene_id:
            return None
        rec = self.records.get(scene_id)
        if rec is None or not rec.last_frame:
            return None
        path = Path(rec.last_frame)
        return path if path.is_file() else None

    def to_dict(self) -> dict[str, Any]:
        return {sid: rec.model_dump(mode="json") for sid, rec in self.records.items()}

    @classmethod
    def from_dict(cls, payload: dict[str, Any]) -> SceneMemory:
        records = {
            sid: SceneStateRecord.model_validate(data)
            for sid, data in (payload or {}).items()
        }
        return cls(records)
