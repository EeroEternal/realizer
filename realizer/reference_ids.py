"""Reference-asset naming conventions for Realizer.

Namespaces are intentionally separate:

* ``character:<character_id>:<view_id>`` — generated/uploaded character view.
* ``scene:<scene_index>:<image_id>`` — generated/uploaded scene image.
* ``frame:<shot_id>:<label>`` — a persisted frame extracted from a shot video.
* ``shot:<shot_id>:first|last`` — a synthetic, non-persisted shot-frame reference
  resolved from the shot's keyframes or selected video attempt.

Only the last namespace is synthetic. Never classify an id as synthetic merely
because it starts with ``shot:``; a persisted extracted frame must use the
``frame:`` namespace.
"""

from __future__ import annotations

import re

CHARACTER_NAMESPACE = "character"
SCENE_NAMESPACE = "scene"
FRAME_NAMESPACE = "frame"
SHOT_NAMESPACE = "shot"

SHOT_FRAME_IDS = frozenset({"first", "last"})
_SHOT_REFERENCE_RE = re.compile(r"^shot:[^:]+:(first|last)$")


def character_reference_id(character_id: str, view_id: str) -> str:
    return f"{CHARACTER_NAMESPACE}:{character_id}:{view_id}"


def scene_reference_id(scene_index: int | str, image_id: str) -> str:
    return f"{SCENE_NAMESPACE}:{scene_index}:{image_id}"


def extracted_frame_reference_id(shot_id: str, label: str) -> str:
    label = re.sub(r"[^\w.-]+", "-", label.strip(), flags=re.UNICODE).strip("-")
    return f"{FRAME_NAMESPACE}:{shot_id}:{label or 'frame'}"


def shot_frame_reference_id(shot_id: str, frame: str) -> str:
    if frame not in SHOT_FRAME_IDS:
        raise ValueError(f"unknown synthetic shot frame: {frame!r}")
    return f"{SHOT_NAMESPACE}:{shot_id}:{frame}"


def is_synthetic_shot_reference(asset_id: str) -> bool:
    return bool(_SHOT_REFERENCE_RE.fullmatch(asset_id or ""))


def is_extracted_frame_reference(asset_id: str) -> bool:
    return (asset_id or "").startswith(f"{FRAME_NAMESPACE}:")


def reference_namespace(asset_id: str) -> str:
    return (asset_id or "").split(":", 1)[0]
