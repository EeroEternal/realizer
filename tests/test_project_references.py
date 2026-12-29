"""Tests for actor reference views, defaults, migration and manifests."""

from __future__ import annotations

import asyncio
import base64
from io import BytesIO

import pytest
from fastapi.testclient import TestClient
from PIL import Image

from realizer.config import Settings
from realizer.project_service import ProjectService
from realizer.project_store import ProjectStore
from realizer.projects import (
    Project,
    ProjectAttempt,
    ProjectConflict,
    ProjectReferences,
    ProjectScene,
    ProjectScenePlan,
    ProjectShot,
    ProjectValidationError,
    ShotPromptPlan,
)
from realizer.reference_views import (
    DEFAULT_REFERENCE_VIEWS,
    ReferenceView,
    default_reference_prompt,
    ensure_actor_views,
    ensure_project_reference_views,
    reference_manifest,
)
from realizer.scene import PlanCharacter, PlanScene, PlanShot, ScriptPlan
from realizer.server import create_app


def _project_with_characters(*characters: PlanCharacter) -> Project:
    return Project(
        id="project-1",
        title="Reference project",
        script="A screenplay.",
        created_at=0.0,
        updated_at=0.0,
        scene_plan={
            "title": "Reference project",
            "logline": "",
            "characters": [character.model_dump() for character in characters],
            "scenes": [],
        },
    )


def _view(
    view_id: str,
    image: str | None = None,
    *,
    stale: bool = False,
) -> ReferenceView:
    return ReferenceView(
        id=view_id,
        label=DEFAULT_REFERENCE_VIEWS[view_id],
        image=image,
        source="generated" if image else None,
        stale=stale,
    )


def _shot(characters: list[str]) -> ProjectShot:
    return ProjectShot(
        id="shot_1",
        scene_index=0,
        beat="A character waits.",
        characters=characters,
        continuity="hard_cut",
    )


def _png_bytes(color: str = "red") -> bytes:
    buf = BytesIO()
    Image.new("RGB", (32, 32), color).save(buf, format="PNG")
    return buf.getvalue()


def _png_data_url(color: str = "red") -> str:
    return "data:image/png;base64," + base64.b64encode(
        _png_bytes(color)
    ).decode("ascii")


def _make_service(tmp_path) -> tuple[ProjectService, ProjectStore]:
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path / "data"))
    store = ProjectStore(settings, repo_root=tmp_path)
    service = ProjectService(settings, store=store, h3_factory=lambda: None)
    return service, store


class FakeSeedream:
    """Seedream stand-in that records prompts/images and can fail or block."""

    def __init__(
        self,
        *,
        fail_prompts: set[str] | None = None,
        release: asyncio.Event | None = None,
    ) -> None:
        self.calls: list[dict] = []
        self.fail_prompts = set(fail_prompts or ())
        self.started = asyncio.Event()
        self.release = release
        self.closed = False

    async def generate(
        self, prompt: str, *, images=None, size: str | None = None
    ) -> bytes:
        self.calls.append(
            {"prompt": prompt, "images": list(images or []), "size": size}
        )
        if self.release is not None:
            self.started.set()
            await self.release.wait()
        if prompt in self.fail_prompts:
            raise RuntimeError(f"seedream failed for {prompt}")
        return _png_bytes("green")

    async def aclose(self) -> None:
        self.closed = True


class _SceneDirector:
    def __init__(self, plan: ScriptPlan) -> None:
        self.plan = plan

    async def plan_scene(self, script, *, constraints=None):
        del script, constraints
        return self.plan


def _make_reference_service(
    tmp_path,
    seedream: FakeSeedream,
    *,
    director=None,
    settings: Settings | None = None,
) -> tuple[ProjectService, ProjectStore]:
    settings = settings or Settings(
        h3_provider="mock",
        data_dir=str(tmp_path / "data"),
        image_model="doubao-seedream-5-5-261028",
    )
    store = ProjectStore(settings, repo_root=tmp_path)
    service = ProjectService(
        settings,
        store=store,
        director=director,
        h3_factory=lambda: None,
        seedream_factory=lambda settings: seedream,
    )
    return service, store


def _reference_project(
    service: ProjectService, store: ProjectStore, character: PlanCharacter
) -> Project:
    project = store.create_project("Reference project", "A screenplay.")
    project.scene_plan = _scene_plan(character)
    ensure_project_reference_views(project)
    store.save(project)
    return service.get_project(project.id)


def _views_by_id(project: Project, actor: str = "wang") -> dict[str, ReferenceView]:
    return {view.id: view for view in project.references.actor_views[actor]}


def _set_prompts(project: Project, actor: str = "wang") -> None:
    prompts = {
        "front": "front prompt",
        "side": "side prompt",
        "back": "back prompt",
        "closeup": "closeup prompt",
    }
    for view in project.references.actor_views[actor]:
        view.prompt = prompts[view.id]


def _scene_plan(*characters: PlanCharacter) -> ProjectScenePlan:
    return ProjectScenePlan(
        title="Reference project",
        logline="",
        characters=list(characters),
        scenes=[ProjectScene(heading="ROOM - NIGHT")],
    )


def _prompt_plan(
    *,
    mode: str = "t2v",
    effective_continuity: str = "hard_cut",
    first_frame_source: str | None = None,
    first_frame_attempt: int | None = None,
) -> ShotPromptPlan:
    return ShotPromptPlan(
        prompt="A prompt",
        mode=mode,
        hard_cut=effective_continuity == "hard_cut",
        effective_continuity=effective_continuity,
        first_frame_source=first_frame_source,
        first_frame_attempt=first_frame_attempt,
    )


def _attempt(state_revision: int = 0, *, attempt: int = 1) -> ProjectAttempt:
    return ProjectAttempt(
        attempt=attempt,
        seed=123,
        clip=f"shots/shot_1/attempt-{attempt:02}.mp4",
        contact_sheet=f"shots/shot_1/attempt-{attempt:02}.jpg",
        state_revision=state_revision,
        technical={"passed": True},
        technical_pass=True,
        review={"accepted": True, "score": 90},
        accepted=True,
    )


def _find_view(project: Project, actor: str, view_id: str) -> ReferenceView:
    return next(
        view
        for view in project.references.actor_views[actor]
        if view.id == view_id
    )


def _accept(shot: ProjectShot, attempt_no: int = 1) -> None:
    shot.attempts = [_attempt(shot.state_revision, attempt=attempt_no)]
    shot.selected_attempt = attempt_no
    shot.selected_frame = f"shots/{shot.id}/attempt-{attempt_no:02}-last.jpg"
    shot.status = "accepted"
    shot.stale = False


def _accepted_explicit_first_frame_project(
    store: ProjectStore, image_path: str
) -> Project:
    project = Project(
        id="project-1",
        title="Reference project",
        script="A screenplay.",
        created_at=0.0,
        updated_at=0.0,
        scene_plan=_scene_plan(PlanCharacter(id="wang", name="Wang")),
        shots=[
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="Explicitly bound to Wang's front view.",
                characters=["wang"],
                reference_first_frame=image_path,
                plan=_prompt_plan(),
            ),
            ProjectShot(
                id="shot_2",
                scene_index=0,
                beat="Continues the explicitly bound shot.",
                characters=[],
                continuity="continue_previous",
                plan=_prompt_plan(
                    mode="i2v",
                    effective_continuity="continue_previous",
                    first_frame_source="shot_1",
                    first_frame_attempt=1,
                ),
            ),
        ],
    )
    for shot in project.shots:
        _accept(shot)
    front = _find_view(project, "wang", "front")
    front.image = image_path
    front.source = "generated"
    store.save(project)
    path = store.media_path(project.id, image_path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(_png_bytes("red"))
    return project


def _assert_explicit_first_frame_replacement_invalidated(
    project: Project, image_path: str
) -> None:
    bound, downstream = project.shots
    assert bound.reference_first_frame == image_path
    assert bound.state_revision == 1
    assert bound.selected_attempt is None
    assert bound.selected_frame is None
    assert bound.stale is True
    assert bound.plan_stale is False
    assert downstream.state_revision == 1
    assert downstream.selected_attempt is None
    assert downstream.selected_frame is None
    assert downstream.plan_stale is True
    assert downstream.stale is True
    assert downstream.status == "needs_plan"


def test_legacy_actor_reference_migrates_to_front_view():
    references = ProjectReferences(
        actors={"Wang": "references/actor-Wang.png"},
    )

    views = references.actor_views["Wang"]

    assert [view.id for view in views] == ["front", "side", "back", "closeup"]
    front = views[0]
    assert front.image == "references/actor-Wang.png"
    assert front.source == "imported"
    assert front.stale is False
    assert front.error is None
    assert front.generated_at is None
    assert all(view.image is None for view in views[1:])
    # The legacy field stays readable for old data and old clients.
    assert references.actors == {"Wang": "references/actor-Wang.png"}


def test_legacy_actor_migration_does_not_overwrite_current_front_view():
    references = ProjectReferences(
        actors={"Wang": "references/legacy.png"},
        actor_views={
            "Wang": [
                ReferenceView(
                    id="front",
                    label="正面全身",
                    image="references/current.png",
                    source="generated",
                    generated_at=123.0,
                )
            ]
        },
    )

    views = references.actor_views["Wang"]

    assert [view.id for view in views] == ["front", "side", "back", "closeup"]
    assert views[0].image == "references/current.png"
    assert views[0].source == "generated"
    assert views[0].generated_at == 123.0


def test_project_migration_creates_default_views_for_scene_plan_characters():
    project = _project_with_characters(
        PlanCharacter(id="wang_miao", name="Wang Miao", appearance="Thin, glasses"),
    )

    views = project.references.actor_views["wang_miao"]

    assert [view.id for view in views] == ["front", "side", "back", "closeup"]
    assert all(view.image is None for view in views)
    assert all(view.source is None for view in views)
    assert "Wang Miao" in views[0].prompt

    reloaded = Project.model_validate(project.model_dump(mode="json"))
    assert [
        view.id for view in reloaded.references.actor_views["wang_miao"]
    ] == ["front", "side", "back", "closeup"]


def test_project_migration_imports_legacy_actor_into_matching_character():
    project = _project_with_characters(
        PlanCharacter(id="wang_miao", name="Wang Miao"),
    )
    project.references.actors["wang_miao"] = "references/actor-wang-miao.png"

    reloaded = Project.model_validate(project.model_dump(mode="json"))

    views = reloaded.references.actor_views["wang_miao"]
    assert [view.id for view in views] == ["front", "side", "back", "closeup"]
    assert views[0].image == "references/actor-wang-miao.png"
    assert views[0].source == "imported"


def test_scene_plan_assignment_requires_explicit_reference_sync():
    project = Project(
        id="project-1",
        title="Reference project",
        script="A screenplay.",
        created_at=0.0,
        updated_at=0.0,
    )
    assert project.references.actor_views == {}

    project.scene_plan = ProjectScenePlan(
        characters=[
            PlanCharacter(
                id="wang_miao",
                name="Wang Miao",
                appearance="thin face, glasses",
            )
        ],
    )

    # Assignment is deliberately not a hidden migration hook.
    assert project.references.actor_views == {}

    ensure_project_reference_views(project)

    views = project.references.actor_views["wang_miao"]
    assert [view.id for view in views] == ["front", "side", "back", "closeup"]
    assert "Wang Miao" in views[0].prompt
    assert "thin face, glasses" in views[0].prompt


def test_project_store_load_populates_reference_views(tmp_path):
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path / "data"))
    store = ProjectStore(settings, repo_root=tmp_path)
    project = _project_with_characters(
        PlanCharacter(
            id="wang_miao",
            name="Wang Miao",
            appearance="thin face, glasses",
        )
    )
    project.references.actor_views.clear()
    store.save(project)

    loaded = store.load(project.id)

    views = loaded.references.actor_views["wang_miao"]
    assert [view.id for view in views] == ["front", "side", "back", "closeup"]
    assert "thin face, glasses" in views[0].prompt


def test_display_name_legacy_reference_resolves_to_character_id():
    project = _project_with_characters(
        PlanCharacter(id="wang_miao", name="Wang Miao"),
    )
    payload = project.model_dump(mode="json")
    payload["references"]["actors"] = {
        "Wang Miao": "references/actor-wang-miao.png",
    }
    payload["references"]["actor_views"] = {}

    reloaded = Project.model_validate(payload)

    assert "Wang Miao" not in reloaded.references.actor_views
    views = reloaded.references.actor_views["wang_miao"]
    assert [view.id for view in views] == ["front", "side", "back", "closeup"]
    assert views[0].image == "references/actor-wang-miao.png"
    assert views[0].source == "imported"
    assert reference_manifest(
        _shot(["wang_miao"]), reloaded.references.actor_views
    ) == "Reference images: 1 = wang_miao (front)"


def test_ensure_actor_views_canonicalizes_display_name_gallery():
    project = _project_with_characters(
        PlanCharacter(id="wang_miao", name="Wang Miao"),
    )
    project.references.actor_views["Wang Miao"] = [
        ReferenceView(
            id="front",
            image="references/actor-wang-miao.png",
            source="imported",
        )
    ]

    views = ensure_actor_views(project, "Wang Miao")

    assert "Wang Miao" not in project.references.actor_views
    assert views is project.references.actor_views["wang_miao"]
    assert [view.id for view in views] == ["front", "side", "back", "closeup"]
    assert views[0].image == "references/actor-wang-miao.png"
    assert views[0].source == "imported"


def test_default_views_and_prompt_are_stable():
    assert list(DEFAULT_REFERENCE_VIEWS) == ["front", "side", "back", "closeup"]
    assert DEFAULT_REFERENCE_VIEWS == {
        "front": "正面全身",
        "side": "侧面全身",
        "back": "背面全身",
        "closeup": "面部特写",
    }
    assert ReferenceView(id="side").label == "侧面全身"

    character = PlanCharacter(
        id="wang_miao",
        name="Wang Miao",
        gender="male",
        age="40s",
        appearance="thin face, glasses",
        costume="grey jacket",
    )
    prompts = {
        view_id: default_reference_prompt(character, view_id)
        for view_id in DEFAULT_REFERENCE_VIEWS
    }

    for view_id, prompt in prompts.items():
        assert "Wang Miao" in prompt
        assert DEFAULT_REFERENCE_VIEWS[view_id] in prompt
        assert prompt == default_reference_prompt(character, view_id)
    assert "thin face, glasses" in prompts["front"]
    assert "grey jacket" in prompts["front"]
    assert len(set(prompts.values())) == 4

    with pytest.raises(ValueError, match="unknown reference view"):
        default_reference_prompt(character, "profile")


def test_ensure_actor_views_is_idempotent_and_preserves_edits():
    project = _project_with_characters(PlanCharacter(id="wang_miao", name="Wang Miao"))

    views = ensure_actor_views(project, "wang_miao")
    assert [view.id for view in views] == ["front", "side", "back", "closeup"]

    views[0].prompt = "custom front prompt"
    views[0].image = "references/actor-wang-front.png"
    views[0].source = "imported"

    again = ensure_actor_views(project, project.scene_plan.characters[0])
    assert again is views
    assert len(again) == 4
    assert again[0].prompt == "custom front prompt"
    assert again[0].image == "references/actor-wang-front.png"

    unknown = ensure_actor_views(project, "stranger")
    assert [view.id for view in unknown] == ["front", "side", "back", "closeup"]
    assert "stranger" in unknown[0].prompt


def test_reference_manifest_orders_actors_and_views():
    actor_views = {
        "wang": [
            _view("closeup", "wang-closeup.png"),
            _view("front", "wang-front.png"),
            _view("back", "wang-back.png"),
            _view("side", "wang-side.png"),
        ],
        "li": [
            _view("side", "li-side.png"),
            _view("closeup", "li-closeup.png"),
            _view("front", "li-front.png"),
            _view("back", "li-back.png"),
        ],
        "unused": [_view(view_id, f"unused-{view_id}.png") for view_id in DEFAULT_REFERENCE_VIEWS],
    }

    manifest = reference_manifest(_shot(["wang", "li"]), actor_views)

    assert manifest == (
        "Reference images: 1-4 = wang (front, side, back, closeup); "
        "5-8 = li (front, side, back, closeup)"
    )
    assert "unused" not in manifest

    actor_views["wang"][3].stale = True
    actor_views["li"][2].image = None
    manifest = reference_manifest(_shot(["wang", "li"]), actor_views)

    assert "wang (front, back, closeup)" in manifest
    assert "li (side, back, closeup)" in manifest
    assert reference_manifest(_shot([]), actor_views) == ""


def test_reference_manifest_rejects_more_than_12_references():
    actor_views = {
        f"actor_{index}": [
            _view(view_id, f"actor-{index}-{view_id}.png")
            for view_id in DEFAULT_REFERENCE_VIEWS
        ]
        for index in range(4)
    }

    with pytest.raises(ValueError, match="12"):
        reference_manifest(_shot(list(actor_views)), actor_views)

    manifest = reference_manifest(_shot(list(actor_views)[:3]), actor_views)
    assert "9-12 = actor_2 (front, side, back, closeup)" in manifest


def test_front_import_updates_actor_views_and_reference_urls(tmp_path):
    settings = Settings(h3_provider="mock", data_dir=str(tmp_path / "data"))
    app = create_app(settings)
    with TestClient(app) as client:
        created = client.post(
            "/api/projects",
            json={"title": "Reference project", "script": "A screenplay."},
        )
        assert created.status_code == 200
        pid = created.json()["project"]["id"]

        service = app.state.project_service
        project = service.get_project(pid)
        project.scene_plan = _scene_plan(PlanCharacter(id="wang", name="Wang"))
        service.store.save(project)

        response = client.post(
            f"/api/projects/{pid}/references/actors/wang/views/front/import",
            json={"data_url": _png_data_url("green")},
        )

        assert response.status_code == 200
        payload = response.json()["project"]
        front = payload["references"]["actor_views"]["wang"][0]
        assert front["id"] == "front"
        assert front["image"] == "references/wang-front.png"
        assert front["source"] == "imported"
        assert front["stale"] is False
        assert front["error"] is None
        # The view route writes only actor_views; the legacy map stays untouched.
        assert payload["references"]["actors"] == {}
        expected_url = (
            f"/api/projects/{pid}/media/references/wang-front.png"
        )
        assert payload["references_urls"]["actors"]["wang"] == expected_url
        assert client.get(expected_url).status_code == 200


def test_legacy_actor_reference_upload_updates_front_view(tmp_path):
    service, store = _make_service(tmp_path)
    project = store.create_project("Reference project", "A screenplay.")
    project.scene_plan = _scene_plan(
        PlanCharacter(id="wang", name="Wang", appearance="tall, glasses")
    )
    store.save(project)

    updated = service.save_reference(
        project.id, kind="actor", target="wang", image_bytes=_png_bytes("blue")
    )

    assert updated.references.actors == {"wang": "references/wang-front.png"}
    front = _find_view(updated, "wang", "front")
    assert front.image == "references/wang-front.png"
    assert front.source == "imported"
    assert front.stale is False
    assert front.error is None
    assert "tall, glasses" in front.prompt
    assert [
        view.image for view in updated.references.actor_views["wang"][1:]
    ] == [None, None, None]
    assert service.store.media_path(
        project.id, "references/wang-front.png"
    ).is_file()

    deleted = service.delete_reference(project.id, kind="actor", target="wang")

    assert deleted.references.actors == {}
    front = _find_view(deleted, "wang", "front")
    assert front.image is None
    assert front.source is None
    assert front.stale is False
    assert [view.id for view in deleted.references.actor_views["wang"]] == [
        "front",
        "side",
        "back",
        "closeup",
    ]
    assert "tall, glasses" in front.prompt


def test_reference_prompt_update_is_preserved(tmp_path):
    service, store = _make_service(tmp_path)
    project = store.create_project("Reference project", "A screenplay.")
    project.scene_plan = _scene_plan(PlanCharacter(id="wang", name="Wang"))
    store.save(project)
    original = service.get_project(project.id)

    updated = service.update_reference_prompt(
        project.id, "wang", "front", "  custom front prompt  "
    )

    front = _find_view(updated, "wang", "front")
    assert front.prompt == "  custom front prompt  "
    assert front.image is None
    assert front.source is None
    assert front.stale is False
    assert updated.revision == original.revision + 1
    assert updated.updated_at >= original.updated_at

    reloaded = service.get_project(project.id)
    assert _find_view(reloaded, "wang", "front").prompt == "  custom front prompt  "
    ensure_project_reference_views(reloaded)
    assert _find_view(reloaded, "wang", "front").prompt == "  custom front prompt  "

    with pytest.raises(ProjectValidationError, match="unknown reference view"):
        service.update_reference_prompt(project.id, "wang", "profile", "nope")


def test_front_import_marks_dependent_views_stale(tmp_path):
    service, store = _make_service(tmp_path)
    project = _project_with_characters(PlanCharacter(id="wang", name="Wang"))
    project.references.actor_views["wang"] = [
        ReferenceView(
            id="front",
            prompt="old front prompt",
            image="references/old-front.png",
            source="generated",
            generated_at=10.0,
        ),
        ReferenceView(
            id="side",
            prompt="side prompt",
            image="references/wang-side.png",
            source="generated",
            generated_at=11.0,
        ),
        ReferenceView(
            id="back",
            prompt="imported back prompt",
            image="references/wang-back.png",
            source="imported",
        ),
        ReferenceView(
            id="closeup",
            prompt="closeup prompt",
            image="references/wang-closeup.png",
            source="generated",
            stale=True,
            generated_at=12.0,
        ),
    ]
    store.save(project)

    updated = service.import_reference_view(
        project.id, "wang", "front", _png_bytes("green")
    )

    views = {view.id: view for view in updated.references.actor_views["wang"]}
    assert views["front"].image == "references/wang-front.png"
    assert views["front"].source == "imported"
    assert views["front"].stale is False
    assert views["front"].generated_at is None
    assert views["front"].prompt == "old front prompt"
    assert views["side"].stale is True
    assert views["side"].prompt == "side prompt"
    assert views["side"].image == "references/wang-side.png"
    assert views["back"].stale is False
    assert views["back"].source == "imported"
    assert views["closeup"].stale is True
    assert views["closeup"].prompt == "closeup prompt"


def test_reference_change_invalidates_hard_cut_attempts_and_downstream(tmp_path):
    service, store = _make_service(tmp_path)
    project = Project(
        id="project-1",
        title="Reference project",
        script="A screenplay.",
        created_at=0.0,
        updated_at=0.0,
        scene_plan=_scene_plan(PlanCharacter(id="wang", name="Wang")),
        shots=[
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="Hard cut with a character.",
                characters=["wang"],
                plan=_prompt_plan(),
            ),
            ProjectShot(
                id="shot_2",
                scene_index=0,
                beat="Continues from shot_1.",
                characters=[],
                continuity="continue_previous",
                plan=_prompt_plan(
                    mode="i2v",
                    effective_continuity="continue_previous",
                    first_frame_source="shot_1",
                    first_frame_attempt=1,
                ),
            ),
            ProjectShot(
                id="shot_3",
                scene_index=0,
                beat="Hard cut without characters.",
                characters=[],
                plan=_prompt_plan(),
            ),
        ],
    )
    _accept(project.shots[0])
    _accept(project.shots[1])
    _accept(project.shots[2])
    store.save(project)

    updated = service.import_reference_view(
        project.id, "wang", "front", _png_bytes("green")
    )

    hard_cut = updated.shots[0]
    assert hard_cut.state_revision == 1
    assert hard_cut.selected_attempt is None
    assert hard_cut.selected_frame is None
    assert hard_cut.stale is True

    downstream = updated.shots[1]
    assert downstream.state_revision == 1
    assert downstream.selected_attempt is None
    assert downstream.selected_frame is None
    assert downstream.plan_stale is True
    assert downstream.stale is True
    assert downstream.status == "needs_plan"

    unrelated = updated.shots[2]
    assert unrelated.state_revision == 0
    assert unrelated.selected_attempt == 1
    assert unrelated.stale is False

    with pytest.raises(ProjectConflict, match="stale"):
        asyncio.run(service.accept(project.id, "shot_1", attempt=1))


def test_import_replacement_invalidates_explicit_first_frame_and_downstream(tmp_path):
    service, store = _make_service(tmp_path)
    image_path = "references/wang-front.png"
    project = _accepted_explicit_first_frame_project(store, image_path)

    updated = service.import_reference_view(
        project.id, "wang", "front", _png_bytes("green")
    )

    _assert_explicit_first_frame_replacement_invalidated(updated, image_path)
    assert store.media_path(project.id, image_path).read_bytes() == _png_bytes("green")


def test_seedream_replacement_invalidates_explicit_first_frame_and_downstream(
    tmp_path,
):
    async def scenario():
        seedream = FakeSeedream()
        service, store = _make_reference_service(tmp_path, seedream)
        image_path = "references/wang-front.png"
        project = _accepted_explicit_first_frame_project(store, image_path)

        service.start_generate_references(project.id, "wang", ["front"])
        finished = await service.wait_for_job(project.id, timeout=5)

        assert finished.status == "succeeded"
        updated = service.get_project(project.id)
        _assert_explicit_first_frame_replacement_invalidated(updated, image_path)
        assert _find_view(updated, "wang", "front").source == "generated"
        assert store.media_path(project.id, image_path).read_bytes() == _png_bytes(
            "green"
        )

    asyncio.run(scenario())


def test_legacy_upload_replacement_invalidates_explicit_first_frame_and_downstream(
    tmp_path,
):
    service, store = _make_service(tmp_path)
    image_path = "references/wang-front.png"
    project = _accepted_explicit_first_frame_project(store, image_path)
    project.references.actors["wang"] = image_path
    store.save(project)

    updated = service.save_reference(
        project.id, kind="actor", target="wang", image_bytes=_png_bytes("green")
    )

    _assert_explicit_first_frame_replacement_invalidated(updated, image_path)
    assert updated.references.actors == {"wang": image_path}
    assert _find_view(updated, "wang", "front").image == image_path
    assert store.media_path(project.id, image_path).read_bytes() == _png_bytes("green")


def test_reference_change_does_not_invalidate_continuous_shot(tmp_path):
    service, store = _make_service(tmp_path)
    project = Project(
        id="project-1",
        title="Reference project",
        script="A screenplay.",
        created_at=0.0,
        updated_at=0.0,
        scene_plan=_scene_plan(PlanCharacter(id="wang", name="Wang")),
        shots=[
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="Establishing hard cut without characters.",
                characters=[],
                plan=_prompt_plan(),
            ),
            ProjectShot(
                id="shot_2",
                scene_index=0,
                beat="Wang continues from shot_1.",
                characters=["wang"],
                continuity="continue_previous",
                plan=_prompt_plan(
                    mode="i2v",
                    effective_continuity="continue_previous",
                    first_frame_source="shot_1",
                    first_frame_attempt=1,
                ),
            ),
        ],
    )
    _accept(project.shots[0])
    _accept(project.shots[1])
    store.save(project)

    updated = service.import_reference_view(
        project.id, "wang", "front", _png_bytes("green")
    )

    continuous = updated.shots[1]
    assert continuous.state_revision == 0
    assert continuous.selected_attempt == 1
    assert continuous.selected_frame == "shots/shot_2/attempt-01-last.jpg"
    assert continuous.stale is False
    assert continuous.plan_stale is False
    assert continuous.status == "accepted"


def test_character_description_change_marks_generated_views_stale_but_keeps_imported(
    tmp_path,
):
    service, store = _make_service(tmp_path)
    character = PlanCharacter(
        id="wang", name="Wang", appearance="thin face, glasses"
    )
    project = _project_with_characters(character)
    front = _find_view(project, "wang", "front")
    front.prompt = "my custom front prompt"
    front.image = "references/generated-front.png"
    front.source = "generated"
    front.stale = False
    front.generated_at = 100.0
    side = _find_view(project, "wang", "side")
    side.image = "references/imported-side.png"
    side.source = "imported"
    side.stale = False
    back = _find_view(project, "wang", "back")
    back.image = "references/generated-back.png"
    back.source = "generated"
    back.stale = False
    closeup = _find_view(project, "wang", "closeup")
    closeup.image = "references/generated-closeup.png"
    closeup.source = "generated"
    closeup.stale = True
    store.save(project)

    updated = service.apply_changes(
        project.id,
        {
            "scene_plan": {
                "characters": [
                    PlanCharacter(
                        id="wang",
                        name="Wang",
                        appearance="thin face, glasses, scar",
                    ).model_dump()
                ]
            }
        },
        base_revision=project.revision,
    )

    views = {view.id: view for view in updated.references.actor_views["wang"]}
    assert views["front"].stale is True
    assert views["front"].source == "generated"
    assert views["front"].prompt == "my custom front prompt"
    assert views["back"].stale is True
    assert views["closeup"].stale is True
    assert views["side"].stale is False
    assert views["side"].source == "imported"
    assert views["side"].image == "references/imported-side.png"

    reloaded = service.get_project(project.id)
    assert _find_view(reloaded, "wang", "front").prompt == "my custom front prompt"
    assert _find_view(reloaded, "wang", "front").stale is True
    assert _find_view(reloaded, "wang", "side").stale is False


def test_import_reference_view_paths_are_unique_for_non_ascii_and_ambiguous_actors(
    tmp_path,
):
    service, store = _make_service(tmp_path)
    project = _project_with_characters(
        PlanCharacter(id="王邈", name="王邈"),
        PlanCharacter(id="李雷", name="李雷"),
        PlanCharacter(id="Li Na", name="Li Na"),
        PlanCharacter(id="Li_Na", name="Li_Na"),
    )
    store.save(project)
    colors = {
        "王邈": "red",
        "李雷": "green",
        "Li Na": "blue",
        "Li_Na": "yellow",
    }

    paths: dict[str, str] = {}
    for actor, color in colors.items():
        updated = service.import_reference_view(
            project.id, actor, "front", _png_bytes(color)
        )
        front = _find_view(updated, actor, "front")
        assert front.image is not None
        assert front.source == "imported"
        paths[actor] = front.image

    assert len(set(paths.values())) == len(paths)
    assert paths["王邈"].startswith("references/item-")
    assert paths["李雷"].startswith("references/item-")
    assert paths["Li Na"].startswith("references/Li_Na-")
    assert paths["Li Na"] != "references/Li_Na-front.png"
    for actor, rel in paths.items():
        media = store.media_path(project.id, rel)
        assert media.is_file()
        assert media.read_bytes() == _png_bytes(colors[actor])


def test_legacy_actor_reference_paths_are_unique_for_non_ascii_actors(tmp_path):
    service, store = _make_service(tmp_path)

    first = service.create_project("Reference project", "A screenplay.")
    service.save_reference(
        first.id, kind="actor", target="王邈", image_bytes=_png_bytes("red")
    )
    updated = service.save_reference(
        first.id, kind="actor", target="李雷", image_bytes=_png_bytes("green")
    )

    first_rel = updated.references.actors["王邈"]
    second_rel = updated.references.actors["李雷"]
    assert first_rel != second_rel
    assert first_rel.startswith("references/item-")
    assert second_rel.startswith("references/item-")
    assert store.media_path(first.id, first_rel).read_bytes() == _png_bytes("red")
    assert store.media_path(first.id, second_rel).read_bytes() == _png_bytes("green")


def test_legacy_actor_upload_does_not_overwrite_or_invalidate_another_actor(tmp_path):
    service, store = _make_service(tmp_path)
    project = Project(
        id="project-1",
        title="Reference project",
        script="A screenplay.",
        created_at=0.0,
        updated_at=0.0,
        scene_plan=_scene_plan(
            PlanCharacter(id="actor-wang", name="Actor Wang"),
            PlanCharacter(id="wang-front", name="Wang Front"),
        ),
        shots=[
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="Actor Wang waits.",
                characters=["actor-wang"],
                plan=_prompt_plan(),
            ),
            ProjectShot(
                id="shot_2",
                scene_index=0,
                beat="Wang Front waits.",
                characters=["wang-front"],
                plan=_prompt_plan(),
            ),
        ],
    )
    for shot in project.shots:
        _accept(shot)
    owned_path = "references/actor-wang-front.png"
    owned_front = _find_view(project, "actor-wang", "front")
    owned_front.image = owned_path
    owned_front.source = "imported"
    project.references.actors["actor-wang"] = owned_path
    store.save(project)
    owned_media = store.media_path(project.id, owned_path)
    owned_media.parent.mkdir(parents=True, exist_ok=True)
    owned_media.write_bytes(_png_bytes("red"))

    updated = service.save_reference(
        project.id,
        kind="actor",
        target="wang-front",
        image_bytes=_png_bytes("blue"),
    )

    new_front = _find_view(updated, "wang-front", "front")
    assert new_front.image == "references/wang-front-front.png"
    assert new_front.image != owned_path
    assert updated.references.actors["wang-front"] == new_front.image
    assert updated.references.actors["actor-wang"] == owned_path
    assert _find_view(updated, "actor-wang", "front").image == owned_path
    assert owned_media.read_bytes() == _png_bytes("red")
    assert store.media_path(project.id, new_front.image).read_bytes() == _png_bytes(
        "blue"
    )
    actor_wang_shot, wang_front_shot = updated.shots
    assert actor_wang_shot.state_revision == 0
    assert actor_wang_shot.selected_attempt == 1
    assert actor_wang_shot.stale is False
    assert wang_front_shot.state_revision == 1
    assert wang_front_shot.selected_attempt is None
    assert wang_front_shot.stale is True


def test_legacy_actor_delete_clears_bound_first_frame_and_invalidates(tmp_path):
    service, store = _make_service(tmp_path)
    project = Project(
        id="project-1",
        title="Reference project",
        script="A screenplay.",
        created_at=0.0,
        updated_at=0.0,
        scene_plan=_scene_plan(PlanCharacter(id="wang", name="Wang")),
        shots=[
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="Bound hard cut with Wang.",
                characters=["wang"],
                reference_first_frame="references/actor-wang.png",
                plan=_prompt_plan(),
            ),
            ProjectShot(
                id="shot_2",
                scene_index=0,
                beat="Bound hard cut without the actor listed.",
                characters=[],
                reference_first_frame="references/actor-wang.png",
                plan=_prompt_plan(),
            ),
        ],
    )
    _accept(project.shots[0])
    _accept(project.shots[1])
    project.references.actors["wang"] = "references/actor-wang.png"
    front = _find_view(project, "wang", "front")
    front.image = "references/actor-wang.png"
    front.source = "imported"
    store.save(project)

    updated = service.delete_reference(project.id, kind="actor", target="wang")

    for shot in updated.shots:
        assert shot.reference_first_frame is None
        assert shot.state_revision == 1
        assert shot.selected_attempt is None
        assert shot.selected_frame is None
        assert shot.stale is True
    assert updated.references.actors == {}
    front = _find_view(updated, "wang", "front")
    assert front.image is None
    assert front.source is None


def test_delete_reference_view_front_clears_bound_first_frame_and_invalidates(
    tmp_path,
):
    service, store = _make_service(tmp_path)
    project = Project(
        id="project-1",
        title="Reference project",
        script="A screenplay.",
        created_at=0.0,
        updated_at=0.0,
        scene_plan=_scene_plan(PlanCharacter(id="wang", name="Wang")),
        shots=[
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="Bound hard cut with Wang.",
                characters=["wang"],
                reference_first_frame="references/wang-front.png",
                plan=_prompt_plan(),
            )
        ],
    )
    _accept(project.shots[0])
    front = _find_view(project, "wang", "front")
    front.image = "references/wang-front.png"
    front.source = "imported"
    store.save(project)

    updated = service.delete_reference_view(project.id, "wang", "front")

    shot = updated.shots[0]
    assert shot.reference_first_frame is None
    assert shot.state_revision == 1
    assert shot.selected_attempt is None
    assert shot.selected_frame is None
    assert shot.stale is True
    front = _find_view(updated, "wang", "front")
    assert front.image is None
    assert front.source is None


def test_delete_non_front_reference_view_invalidates_shots_and_bound_frames(
    tmp_path,
):
    service, store = _make_service(tmp_path)
    project = Project(
        id="project-1",
        title="Reference project",
        script="A screenplay.",
        created_at=0.0,
        updated_at=0.0,
        scene_plan=_scene_plan(PlanCharacter(id="wang", name="Wang")),
        shots=[
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="Explicitly bound to the side view.",
                characters=[],
                reference_first_frame="references/wang-side.png",
                plan=_prompt_plan(),
            ),
            ProjectShot(
                id="shot_2",
                scene_index=0,
                beat="Hard cut using Wang references.",
                characters=["wang"],
                plan=_prompt_plan(),
            ),
        ],
    )
    _accept(project.shots[0])
    _accept(project.shots[1])
    side = _find_view(project, "wang", "side")
    side.image = "references/wang-side.png"
    side.source = "generated"
    store.save(project)

    updated = service.delete_reference_view(project.id, "wang", "side")

    bound, reference_user = updated.shots
    assert bound.reference_first_frame is None
    assert bound.state_revision == 1
    assert bound.selected_attempt is None
    assert bound.selected_frame is None
    assert bound.stale is True
    assert reference_user.state_revision == 1
    assert reference_user.selected_attempt is None
    assert reference_user.selected_frame is None
    assert reference_user.stale is True
    side = _find_view(updated, "wang", "side")
    assert side.image is None
    assert side.source is None
    assert _find_view(updated, "wang", "front").image is None


def test_generate_references_front_first_then_dependent_views(tmp_path):
    async def scenario():
        seedream = FakeSeedream()
        service, store = _make_reference_service(tmp_path, seedream)
        project = _reference_project(
            service, store, PlanCharacter(id="wang", name="Wang")
        )
        _set_prompts(project)
        store.save(project)

        job = service.start_generate_references(project.id)

        assert job.kind == "references"
        assert job.shot_id is None
        finished = await service.wait_for_job(project.id, timeout=5)
        assert finished.id == job.id
        assert finished.status == "succeeded"
        assert finished.error is None

        saved = service.get_project(project.id)
        views = _views_by_id(saved)
        assert [call["prompt"] for call in seedream.calls] == [
            views[view_id].prompt
            for view_id in ("front", "side", "back", "closeup")
        ]
        assert views["front"].image == "references/wang-front.png"
        for view in views.values():
            assert view.image is not None
            assert view.source == "generated"
            assert view.stale is False
            assert view.generated_at is not None
            assert view.error is None
            assert store.media_path(project.id, view.image).is_file()
        # A fresh generation job replaces the whole image-less gallery.
        assert [view.image for view in views.values()] == [
            f"references/wang-{view_id}.png"
            for view_id in ("front", "side", "back", "closeup")
        ]

    asyncio.run(scenario())


def test_generate_references_uses_front_as_image_input(tmp_path):
    async def scenario():
        seedream = FakeSeedream()
        service, store = _make_reference_service(tmp_path, seedream)
        project = _reference_project(
            service, store, PlanCharacter(id="wang", name="Wang")
        )

        service.start_generate_references(project.id)
        finished = await service.wait_for_job(project.id, timeout=5)
        assert finished.status == "succeeded"

        saved = service.get_project(project.id)
        front = _views_by_id(saved)["front"]
        front_path = store.media_path(project.id, front.image)
        assert front_path.is_file()

        assert seedream.calls[0]["images"] == []
        for call in seedream.calls[1:]:
            assert call["images"] == [front_path]
        assert seedream.closed is True

    asyncio.run(scenario())


def test_generate_references_preserves_edited_prompts(tmp_path):
    async def scenario():
        seedream = FakeSeedream()
        service, store = _make_reference_service(tmp_path, seedream)
        project = _reference_project(
            service, store, PlanCharacter(id="wang", name="Wang")
        )
        _set_prompts(project)
        views = _views_by_id(project)
        views["side"].image = "references/imported-side.png"
        views["side"].source = "imported"
        views["side"].generated_at = None
        imported = store.media_path(project.id, "references/imported-side.png")
        imported.parent.mkdir(parents=True, exist_ok=True)
        imported.write_bytes(_png_bytes("blue"))
        store.save(project)
        prompts = {view.id: view.prompt for view in views.values()}

        service.start_generate_references(project.id)
        finished = await service.wait_for_job(project.id, timeout=5)
        assert finished.status == "succeeded"

        saved = _views_by_id(service.get_project(project.id))
        assert {view.id: view.prompt for view in saved.values()} == prompts
        assert [call["prompt"] for call in seedream.calls] == [
            prompts["front"],
            prompts["back"],
            prompts["closeup"],
        ]
        assert saved["side"].image == "references/imported-side.png"
        assert saved["side"].source == "imported"
        assert saved["side"].stale is False

    asyncio.run(scenario())


def test_generate_references_survives_seedream_failure_per_view(tmp_path):
    async def scenario():
        seedream = FakeSeedream(fail_prompts={"side prompt"})
        service, store = _make_reference_service(tmp_path, seedream)
        project = _reference_project(
            service, store, PlanCharacter(id="wang", name="Wang")
        )
        _set_prompts(project)
        store.save(project)

        service.start_generate_references(project.id)
        finished = await service.wait_for_job(project.id, timeout=5)

        assert finished.status == "succeeded"
        assert finished.error is None
        saved = _views_by_id(service.get_project(project.id))
        assert saved["front"].image == "references/wang-front.png"
        assert saved["back"].image == "references/wang-back.png"
        assert saved["closeup"].image == "references/wang-closeup.png"
        assert saved["side"].image is None
        assert saved["side"].source is None
        assert saved["side"].error is not None
        assert "seedream failed for side prompt" in saved["side"].error
        assert [call["prompt"] for call in seedream.calls] == [
            "front prompt",
            "side prompt",
            "back prompt",
            "closeup prompt",
        ]
        # The failed side view did not stop the later dependents from using front.
        for call in seedream.calls[2:]:
            assert call["images"] == [
                store.media_path(project.id, saved["front"].image)
            ]

    asyncio.run(scenario())


def _auto_plan() -> ScriptPlan:
    return ScriptPlan(
        title="Auto references",
        logline="",
        characters=[PlanCharacter(id="wang", name="Wang", appearance="short hair")],
        scenes=[
            PlanScene(
                heading="ROOM - NIGHT",
                shots=[
                    PlanShot(
                        id="shot_1",
                        beat="Wang waits",
                        characters=["wang"],
                        duration=6,
                        continuity="hard_cut",
                    )
                ],
            )
        ],
    )


def test_plan_scene_auto_queues_reference_job(tmp_path):
    async def scenario():
        seedream = FakeSeedream()
        service, store = _make_reference_service(
            tmp_path, seedream, director=_SceneDirector(_auto_plan())
        )
        project = service.create_project("Auto references", "A screenplay.")

        first = service.start_plan_scene(project.id)
        assert first.kind == "plan_scene"
        planned = await service.wait_for_job(project.id, timeout=5)
        assert planned.status == "succeeded"

        # The auto-queued reference job may finish before the first
        # ``wait_for_job`` returns, so settle on the final terminal job.
        for _ in range(100):
            saved = service.get_project(project.id)
            if (
                saved.active_job is None
                and saved.last_job is not None
                and saved.last_job.kind == "references"
            ):
                break
            await asyncio.sleep(0.01)
        generated = saved.last_job
        assert generated is not None
        assert generated.kind == "references"
        assert generated.status == "succeeded"
        assert generated.id != first.id

        saved = service.get_project(project.id)
        assert saved.active_job is None
        assert saved.last_job is not None
        assert saved.last_job.kind == "references"
        views = _views_by_id(saved)
        assert {view.source for view in views.values()} == {"generated"}
        assert all(view.image is not None for view in views.values())
        assert all(view.stale is False for view in views.values())
        assert len(seedream.calls) == 4

        # Replanning does not overwrite the now-complete gallery: there is no
        # missing view, so no second automatic reference job is queued.
        service.start_plan_scene(project.id, replace=True)
        replanned = await service.wait_for_job(project.id, timeout=5)
        assert replanned.kind == "plan_scene"
        assert replanned.status == "succeeded"
        assert len(seedream.calls) == 4
        unchanged = _views_by_id(service.get_project(project.id))
        assert {view.id: view.image for view in unchanged.values()} == {
            view.id: view.image for view in views.values()
        }

    asyncio.run(scenario())


def test_reference_job_respects_one_active_job(tmp_path):
    async def scenario():
        release = asyncio.Event()
        seedream = FakeSeedream(release=release)
        service, store = _make_reference_service(tmp_path, seedream)
        project = _reference_project(
            service, store, PlanCharacter(id="wang", name="Wang")
        )

        job = service.start_generate_references(project.id)
        await asyncio.wait_for(seedream.started.wait(), timeout=5)
        running = service.get_project(project.id)
        assert running.active_job is not None
        assert running.active_job.id == job.id
        assert running.active_job.kind == "references"

        with pytest.raises(ProjectConflict, match="active job"):
            service.start_generate_references(project.id)
        with pytest.raises(ProjectConflict, match="active job"):
            service.start_plan_scene(project.id)
        assert service.get_project(project.id).active_job.id == job.id

        release.set()
        finished = await service.wait_for_job(project.id, timeout=5)
        assert finished.id == job.id
        assert finished.status == "succeeded"
        assert service.get_project(project.id).active_job is None

    asyncio.run(scenario())


def test_generate_front_marks_dependents_stale_and_keeps_old_images(tmp_path):
    async def scenario():
        seedream = FakeSeedream()
        service, store = _make_reference_service(tmp_path, seedream)
        project = _reference_project(
            service, store, PlanCharacter(id="wang", name="Wang")
        )
        views = _views_by_id(project)
        views["front"].image = "references/old-front.png"
        views["front"].source = "generated"
        views["side"].image = "references/old-side.png"
        views["side"].source = "generated"
        for relative in (
            "references/old-front.png",
            "references/old-side.png",
        ):
            path = store.media_path(project.id, relative)
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(_png_bytes("red"))
        project.references.actors["wang"] = "references/old-front.png"
        store.save(project)

        service.start_generate_references(project.id, "wang", ["front"])
        finished = await service.wait_for_job(project.id, timeout=5)
        assert finished.status == "succeeded"

        saved = service.get_project(project.id)
        saved_views = _views_by_id(saved)
        assert saved_views["front"].image == "references/wang-front.png"
        assert saved_views["front"].source == "generated"
        assert saved_views["front"].stale is False
        assert saved_views["side"].image == "references/old-side.png"
        assert saved_views["side"].stale is True
        # The legacy map cannot outlive a newly generated front.
        assert "wang" not in saved.references.actors
        # Old media is not deleted when a view is regenerated.
        assert store.media_path(project.id, "references/old-front.png").is_file()
        assert store.media_path(project.id, "references/old-side.png").is_file()
        assert len(seedream.calls) == 1

    asyncio.run(scenario())


def test_generate_references_invalidates_reference_user_shots(tmp_path):
    async def scenario():
        seedream = FakeSeedream()
        service, store = _make_reference_service(tmp_path, seedream)
        project = _project_with_characters(PlanCharacter(id="wang", name="Wang"))
        project.scene_plan = _scene_plan(PlanCharacter(id="wang", name="Wang"))
        project.shots = [
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="Wang waits.",
                characters=["wang"],
                plan=_prompt_plan(),
            )
        ]
        _accept(project.shots[0])
        ensure_project_reference_views(project)
        store.save(project)

        service.start_generate_references(project.id)
        finished = await service.wait_for_job(project.id, timeout=5)
        assert finished.status == "succeeded"

        shot = service.get_project(project.id).shots[0]
        assert shot.state_revision == 1
        assert shot.selected_attempt is None
        assert shot.selected_frame is None
        assert shot.stale is True

    asyncio.run(scenario())


def test_plan_scene_auto_generation_respects_settings(tmp_path):
    async def scenario():
        seedream = FakeSeedream()
        settings = Settings(
            h3_provider="mock",
            data_dir=str(tmp_path / "data"),
            image_model="doubao-seedream-5-5-261028",
            auto_generate_references=False,
        )
        service, _ = _make_reference_service(
            tmp_path,
            seedream,
            director=_SceneDirector(_auto_plan()),
            settings=settings,
        )
        project = service.create_project("Auto references", "A screenplay.")

        service.start_plan_scene(project.id)
        finished = await service.wait_for_job(project.id, timeout=5)

        assert finished.kind == "plan_scene"
        assert finished.status == "succeeded"
        saved = service.get_project(project.id)
        assert saved.active_job is None
        assert saved.last_job is not None
        assert saved.last_job.kind == "plan_scene"
        assert seedream.calls == []
        assert all(
            view.image is None
            for view in _views_by_id(saved).values()
        )

    asyncio.run(scenario())
