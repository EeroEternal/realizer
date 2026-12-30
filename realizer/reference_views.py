"""Actor reference view defaults, migration and video prompt manifests.

Each Studio character owns a small gallery of reference views. ``front`` is the
generation gate for character consistency; ``side``, ``back`` and ``closeup`` are
optional extra views. The gallery is persisted beside the legacy
``references.actors`` map, which stays readable for old projects but is no longer
the source of truth once ``actor_views`` has been written.
"""

from __future__ import annotations

from collections.abc import Iterable, Mapping, MutableMapping, Sequence
from typing import TYPE_CHECKING, Literal

from pydantic import BaseModel, model_validator

from .scene import PlanCharacter

if TYPE_CHECKING:
    from .projects import Project, ProjectShot

#: Default view ids mapped to their user-facing labels, in display order.
DEFAULT_REFERENCE_VIEWS: dict[str, str] = {
    "front": "正面全身",
    "side": "侧面全身",
    "back": "背面全身",
    "closeup": "面部特写",
}

#: vllm-omni accepts at most this many reference images for one H3 request.
MAX_REFERENCE_IMAGES = 12

_VIEW_ORDER = {
    view_id: index for index, view_id in enumerate(DEFAULT_REFERENCE_VIEWS)
}

_VIEW_DIRECTIONS: dict[str, str] = {
    "front": "正面全身，正对镜头自然站立，完整展示五官、发型、体型和服装",
    "side": "侧面全身，身体与镜头约成90度，完整展示侧脸、发型和服装轮廓",
    "back": "背面全身，背对镜头自然站立，完整展示后脑发型和服装背面",
    "closeup": "面部特写，肩部以上，清晰展示五官、表情、发型和妆造细节",
}


class ReferenceView(BaseModel):
    """One image slot in a character's reference gallery."""

    id: str
    label: str = ""
    prompt: str = ""
    image: str | None = None
    source: Literal["generated", "imported"] | None = None
    stale: bool = False
    generated_at: float | None = None
    error: str | None = None

    @model_validator(mode="after")
    def fill_label(self):
        if not self.label:
            self.label = DEFAULT_REFERENCE_VIEWS.get(self.id, self.id)
        return self


def _character_description(character: PlanCharacter) -> str:
    details = [
        f"{label}：{value.strip()}"
        for label, value in (
            ("性别", character.gender),
            ("年龄", character.age),
            ("外貌", character.appearance),
            ("服装", character.costume),
            ("备注", character.notes),
        )
        if value and value.strip()
    ]
    return "；".join(details) or "保持该角色在各视角中的外观、发型与服装一致"


def default_reference_prompt(character: PlanCharacter, view_id: str) -> str:
    """Return the deterministic default prompt for one character view."""
    label = DEFAULT_REFERENCE_VIEWS.get(view_id)
    if label is None:
        raise ValueError(f"unknown reference view: {view_id!r}")
    name = character.name or character.id
    return (
        f"角色参考图：{name}（{label}）。{_VIEW_DIRECTIONS[view_id]}。"
        f"角色设定：{_character_description(character)}。"
        "要求：单人、同一人物、同一套服装和发型，真实摄影质感，柔和均匀的棚拍布光，"
        "纯净浅灰色背景，无其他人物，无文字，无水印。"
    )


def _ordered_views(views: Sequence[ReferenceView]) -> list[ReferenceView]:
    return sorted(
        views,
        key=lambda view: _VIEW_ORDER.get(view.id, len(_VIEW_ORDER)),
    )


def _find_character(
    characters: Iterable[PlanCharacter], actor: str
) -> PlanCharacter | None:
    for character in characters:
        if character.id == actor or character.name == actor:
            return character
    return None


def _ensure_default_views(
    actor_views: MutableMapping[str, list[ReferenceView]],
    actor: str,
    character: PlanCharacter,
) -> list[ReferenceView]:
    views = actor_views.setdefault(actor, [])
    known = {view.id for view in views}
    for view_id, label in DEFAULT_REFERENCE_VIEWS.items():
        if view_id in known:
            continue
        views.append(
            ReferenceView(
                id=view_id,
                label=label,
                prompt=default_reference_prompt(character, view_id),
            )
        )
    views.sort(key=lambda view: _VIEW_ORDER.get(view.id, len(_VIEW_ORDER)))
    return views


def _merge_view(target: ReferenceView, extra: ReferenceView) -> None:
    """Fill missing fields on a canonical view from a display-name duplicate."""
    if not target.label and extra.label:
        target.label = extra.label
    if not target.prompt and extra.prompt:
        target.prompt = extra.prompt
    if target.image is None and extra.image is not None:
        target.image = extra.image
        if target.generated_at is None:
            target.generated_at = extra.generated_at
    if target.source is None and extra.source is not None:
        target.source = extra.source
    if target.generated_at is None and extra.generated_at is not None:
        target.generated_at = extra.generated_at
    if target.error is None and extra.error is not None:
        target.error = extra.error
    target.stale = target.stale or extra.stale


def _canonicalize_gallery(
    actor_views: MutableMapping[str, list[ReferenceView]],
    raw_key: str,
    canonical_key: str,
) -> None:
    """Move a gallery keyed by a display name to the resolved character id."""
    if raw_key == canonical_key:
        return
    raw_views = actor_views.pop(raw_key, None)
    if raw_views is None:
        return
    canonical_views = actor_views.get(canonical_key)
    if canonical_views is None:
        actor_views[canonical_key] = raw_views
        return
    canonical_by_id = {view.id: view for view in canonical_views}
    for view in raw_views:
        existing = canonical_by_id.get(view.id)
        if existing is None:
            canonical_views.append(view)
            canonical_by_id[view.id] = view
        else:
            _merge_view(existing, view)


def _bind_legacy_image(views: Sequence[ReferenceView], image: str) -> None:
    if not image:
        return
    front = next((view for view in views if view.id == "front"), None)
    if front is None or front.image is not None:
        return
    front.image = image
    front.source = "imported"
    front.stale = False
    front.generated_at = None
    front.error = None


def ensure_actor_views(
    project: Project, actor: str | PlanCharacter
) -> list[ReferenceView]:
    """Ensure ``actor`` has all default views and return its gallery.

    Existing views keep their prompt, image and provenance; only missing default
    views are appended. Galleries keyed by a display name are moved to the
    resolved ``character.id`` so a shot referencing the id finds them. The helper
    mutates ``project.references.actor_views`` because callers persist the
    project afterwards, and it is idempotent.
    """
    if isinstance(actor, PlanCharacter):
        key = actor.id
        character = actor
    else:
        key = str(actor).strip()
        if not key:
            raise ValueError("actor must not be empty")
        scene_plan = project.scene_plan
        character = (
            _find_character(scene_plan.characters, key)
            if scene_plan is not None
            else None
        ) or PlanCharacter(id=key)

    gallery_key = character.id
    if character.name and character.name != gallery_key:
        _canonicalize_gallery(
            project.references.actor_views, character.name, gallery_key
        )
    _canonicalize_gallery(project.references.actor_views, key, gallery_key)

    views = _ensure_default_views(
        project.references.actor_views, gallery_key, character
    )
    legacy_image = project.references.actors.get(key, "")
    if not legacy_image and gallery_key != key:
        legacy_image = project.references.actors.get(gallery_key, "")
    _bind_legacy_image(views, legacy_image)
    return views


def migrate_legacy_actor_views(
    actor_views: MutableMapping[str, list[ReferenceView]],
    actors: Mapping[str, str],
    characters: Iterable[PlanCharacter] = (),
) -> None:
    """Migrate legacy single actor images into ``front`` views.

    A legacy key is resolved to a scene-plan character by id or display name and
    the gallery is stored under ``character.id``; only unknown actors keep their
    raw key. A front image already present in ``actor_views`` always wins, so a
    legacy ``references.actors`` entry cannot roll back a newer gallery write.
    """
    character_list = list(characters)
    for actor, image in actors.items():
        key = str(actor).strip()
        if not key:
            continue
        resolved = _find_character(character_list, key)
        character = resolved or PlanCharacter(id=key)
        gallery_key = character.id
        _canonicalize_gallery(actor_views, key, gallery_key)
        views = _ensure_default_views(actor_views, gallery_key, character)
        _bind_legacy_image(views, image)


def ensure_project_reference_views(project: Project) -> None:
    """Create and canonicalize galleries after a project's scene plan changes.

    Pydantic's construction validator covers fresh loads, but service code can
    assign a completed ``scene_plan`` to an already validated project. Call this
    helper at those explicit update sites so every character has default views
    whose prompts use the real character description.
    """
    characters = (
        project.scene_plan.characters if project.scene_plan is not None else []
    )
    for character in characters:
        ensure_actor_views(project, character)
    migrate_legacy_actor_views(
        project.references.actor_views,
        project.references.actors,
        characters,
    )


def _available_views(views: Sequence[ReferenceView]) -> list[ReferenceView]:
    return [
        view
        for view in _ordered_views(views)
        if view.image and not view.stale
    ]


def reference_image_views(
    shot: ProjectShot, actor_views: Mapping[str, Sequence[ReferenceView]]
) -> list[tuple[str, ReferenceView]]:
    """Return the ``(actor, view)`` pairs that will be sent to H3, in order.

    Actors follow ``shot.characters`` order and each actor's views follow the
    default front/side/back/closeup order. Stale or imageless views are skipped
    because they are never sent to H3. This is the single ordering source for
    both the multipart reference list and :func:`reference_manifest`.
    """
    selected: list[tuple[str, ReferenceView]] = []
    seen: set[str] = set()
    for actor in shot.characters:
        if actor in seen:
            continue
        seen.add(actor)
        for view in _available_views(actor_views.get(actor, ())):
            selected.append((actor, view))
    return selected


def reference_manifest(
    shot: ProjectShot,
    actor_views: Mapping[str, Sequence[ReferenceView]],
    *,
    scene_labels: Sequence[str] = (),
) -> str:
    """Return the prompt suffix that maps image slots to their actors.

    More than :data:`MAX_REFERENCE_IMAGES` eligible views raises ``ValueError``
    instead of silently truncating.
    """
    selected = reference_image_views(shot, actor_views)
    total = len(selected) + len(scene_labels)
    if total > MAX_REFERENCE_IMAGES:
        raise ValueError(
            f"shot {shot.id} requires {total} reference images; "
            f"at most {MAX_REFERENCE_IMAGES} are allowed"
        )

    entries: list[str] = []
    cursor = 1
    index = 0
    while index < len(selected):
        actor = selected[index][0]
        end_index = index + 1
        while end_index < len(selected) and selected[end_index][0] == actor:
            end_index += 1
        count = end_index - index
        end = cursor + count - 1
        slots = str(cursor) if end == cursor else f"{cursor}-{end}"
        view_ids = ", ".join(view.id for _, view in selected[index:end_index])
        entries.append(f"{slots} = {actor} ({view_ids})")
        cursor = end + 1
        index = end_index

    for label in scene_labels:
        entries.append(f"{cursor} = {label}")
        cursor += 1

    if not entries:
        return ""
    return "Reference images: " + "; ".join(entries)
