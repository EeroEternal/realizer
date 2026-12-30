from __future__ import annotations

import pytest
from pydantic import ValidationError

from realizer.workflow import KeyframeSet

from realizer.projects import (
    diff_changes,
    NewShot,
    Project,
    ProjectAttempt,
    ProjectChanges,
    ProjectJob,
    ProjectShot,
    ProjectValidationError,
    ShotChanges,
    ShotPromptPlan,
    apply_changes,
    diff_changes,
    redact_absolute_paths,
)


def _project_payload() -> dict:
    return {
        "id": "project-1",
        "title": "Test project",
        "script": "A two-shot screenplay.",
        "created_at": 0.0,
        "updated_at": 0.0,
        "scene_plan": {
            "title": "Test project",
            "logline": "A test logline.",
            "characters": [{"id": "wang_miao", "name": "Wang Miao"}],
            "scenes": [
                {
                    "heading": "Room - Night",
                    "location": "Room",
                    "time_of_day": "night",
                    "weather": "clear",
                    "style": "cinematic",
                    "objects": ["desk"],
                }
            ],
        },
        "shots": [
            {
                "id": "shot_1",
                "scene_index": 0,
                "beat": "Wang reads an email.",
                "characters": ["wang_miao"],
                "continuity": "hard_cut",
            },
            {
                "id": "shot_2",
                "scene_index": 0,
                "beat": "Wang answers the phone.",
                "characters": ["wang_miao"],
                "continuity": "from_shot",
                "from_shot": "shot_1",
            },
        ],
    }


def test_draft_project_allows_empty_scene_plan_and_shots():
    project = Project(
        id="draft-1",
        title="Draft",
        script="Screenplay",
        created_at=0.0,
        updated_at=0.0,
    )

    assert project.status == "draft"
    assert project.revision == 0
    assert project.scene_plan_stale is False
    assert project.scene_plan is None
    assert project.shots == []
    assert project.chat == []
    assert project.active_job is None
    assert project.last_job is None
    assert project.master is None


def test_project_accepts_valid_scene_character_and_earlier_shot_references():
    project = Project(**_project_payload())

    assert [shot.id for shot in project.shots] == ["shot_1", "shot_2"]
    assert project.shots[0].duration == 6
    assert project.shots[0].status == "needs_plan"
    assert project.shots[1].from_shot == "shot_1"


def test_project_rejects_shots_without_a_scene_plan():
    payload = _project_payload()
    payload["scene_plan"] = None

    with pytest.raises(ValidationError, match="scene_index"):
        Project(**payload)


def test_from_shot_continuity_requires_a_source():
    with pytest.raises(ValidationError, match="requires from_shot"):
        ProjectShot(
            id="shot_1",
            scene_index=0,
            beat="A shot without its continuity source",
            continuity="from_shot",
        )


def test_project_rejects_duplicate_shot_ids():
    payload = _project_payload()
    payload["shots"][1]["id"] = "shot_1"

    with pytest.raises(ValidationError, match="duplicate shot id"):
        Project(**payload)


@pytest.mark.parametrize(
    "shot_id",
    [
        "../../outside",
        "/tmp/studio-escape",
        r"..\..\outside",
        "shot/1",
        r"shot\1",
        ".",
        "..",
        ".hidden",
        "shot.1",
        "_shot",
        "-shot",
        "shot 1",
    ],
)
def test_project_models_reject_unsafe_shot_ids(shot_id):
    payload = _project_payload()
    payload["shots"][0]["id"] = shot_id
    payload["shots"][1]["from_shot"] = "shot_1"

    with pytest.raises(ValidationError, match="shot id|String should match"):
        Project(**payload)
    with pytest.raises(ValidationError, match="shot id|String should match"):
        NewShot(
            id=shot_id,
            scene_index=0,
            beat="New shot",
            duration=6,
            continuity="hard_cut",
        )
    with pytest.raises(ValidationError, match="shot id|String should match"):
        ProjectChanges(shots={shot_id: {"beat": "Changed"}})
    with pytest.raises(ValidationError, match="shot id|String should match"):
        ProjectChanges(remove_shots=[shot_id])
    with pytest.raises(ValidationError, match="shot id|String should match"):
        ProjectChanges(shot_order=[shot_id])


def test_project_rejects_case_folded_shot_aliases():
    payload = _project_payload()
    payload["shots"][0]["id"] = "Shot_1"
    payload["shots"][1]["id"] = "shot_1"
    payload["shots"][1]["continuity"] = "hard_cut"
    payload["shots"][1]["from_shot"] = None

    with pytest.raises(ValidationError, match="duplicate shot id"):
        Project(**payload)


@pytest.mark.parametrize("shot_id", ["../escape", r"bad\alias", "."])
def test_all_shot_reference_fields_use_the_safe_id_grammar(shot_id):
    with pytest.raises(ValidationError, match="shot id|String should match"):
        ProjectShot(
            id="shot_1",
            scene_index=0,
            beat="Dependent",
            continuity="from_shot",
            from_shot=shot_id,
        )
    with pytest.raises(ValidationError, match="shot id|String should match"):
        ShotPromptPlan(
            prompt="Continuity",
            effective_continuity="from_shot",
            first_frame_source=shot_id,
            first_frame_attempt=1,
        )
    with pytest.raises(ValidationError, match="shot id|String should match"):
        ProjectJob(id="job-1", kind="generate", shot_id=shot_id)


def test_project_rejects_unknown_character_references():
    payload = _project_payload()
    payload["shots"][0]["characters"] = ["unknown_character"]

    with pytest.raises(ValidationError, match="unknown characters"):
        Project(**payload)


@pytest.mark.parametrize("scene_index", [-1, 1])
def test_project_rejects_invalid_scene_indexes(scene_index: int):
    payload = _project_payload()
    payload["shots"][0]["scene_index"] = scene_index

    with pytest.raises(ValidationError, match="scene_index"):
        Project(**payload)


@pytest.mark.parametrize("from_shot", ["shot_2", "missing_shot"])
def test_project_rejects_from_shot_that_is_not_an_earlier_shot(from_shot: str):
    payload = _project_payload()
    payload["shots"][0]["continuity"] = "from_shot"
    payload["shots"][0]["from_shot"] = from_shot

    with pytest.raises(ValidationError, match="earlier shot"):
        Project(**payload)


def test_project_changes_rejects_extra_fields():
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProjectChanges(revision=4)


@pytest.mark.parametrize("collection", ["characters", "scenes"])
def test_nested_replacement_models_reject_unknown_fields(collection):
    value = (
        {"id": "wang", "name": "Wang", "unexpected": "state"}
        if collection == "characters"
        else {"heading": "Room", "unexpected": "state"}
    )

    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProjectChanges(scene_plan={collection: [value]})


def test_project_rejects_duplicate_and_case_folded_character_ids():
    payload = _project_payload()
    payload["scene_plan"]["characters"].append(
        {"id": "Wang_Miao", "name": "Duplicate Wang"}
    )

    with pytest.raises(ValidationError, match="character ids must be unique"):
        Project(**payload)


def test_project_changes_accepts_partial_shot_changes():
    changes = ProjectChanges(
        shots={
            "shot_1": {
                "beat": "A revised beat",
                "plan": {"prompt": "A revised video prompt"},
            }
        }
    )

    shot = changes.shots["shot_1"]
    assert isinstance(shot, ShotChanges)
    assert shot.beat == "A revised beat"
    assert shot.scene_index is None
    assert shot.plan is not None
    assert shot.plan.prompt == "A revised video prompt"
    assert shot.plan.mode is None


def test_change_models_reject_generated_state_fields():
    with pytest.raises(ValidationError):
        ProjectChanges(shots={"shot_1": {"attempts": []}})
    with pytest.raises(ValidationError):
        ProjectChanges(shots={"shot_1": {"status": "accepted"}})
    with pytest.raises(ValidationError):
        ProjectChanges(
            shots={"shot_1": {"plan": {"effective_continuity": "hard_cut"}}}
        )
    with pytest.raises(ValidationError, match="Extra inputs are not permitted"):
        ProjectChanges(
            add_shots=[
                {
                    "id": "shot_3",
                    "scene_index": 0,
                    "beat": "A new beat",
                    "duration": 6,
                    "continuity": "hard_cut",
                    "attempts": [],
                }
            ]
        )


def test_shot_prompt_plan_serializes_and_preserves_defaults():
    plan = ShotPromptPlan(prompt="Slow push in", effective_continuity="hard_cut")

    dumped = plan.model_dump(mode="json")
    assert dumped == {
        "prompt": "Slow push in",
        "mode": "t2v",
        "duration": 6,
        "ratio": "16:9",
        "resolution": "768P",
        "hard_cut": True,
        "rationale": "",
        "effective_continuity": "hard_cut",
        "first_frame_source": None,
        "first_frame_attempt": None,
    }
    assert ShotPromptPlan.model_validate(dumped) == plan


def test_project_attempt_serializes_and_preserves_defaults():
    attempt = ProjectAttempt(
        attempt=1,
        seed=1101,
        clip="shots/shot_1/attempt-01.mp4",
        contact_sheet="shots/shot_1/attempt-01.jpg",
        state_revision=0,
        created_at=0.0,
    )

    dumped = attempt.model_dump(mode="json")
    assert dumped["technical"] == {}
    assert dumped["technical_pass"] is False
    assert dumped["review"] == {}
    assert dumped["accepted"] is False
    assert dumped["error"] is None
    assert ProjectAttempt.model_validate(dumped) == attempt


def test_project_job_serializes_and_preserves_defaults():
    job = ProjectJob(id="job-1", kind="plan_scene", started_at=0.0)

    dumped = job.model_dump(mode="json")
    assert dumped == {
        "id": "job-1",
        "kind": "plan_scene",
        "shot_id": None,
        "status": "queued",
        "started_at": 0.0,
        "finished_at": None,
        "error": None,
    }
    assert ProjectJob.model_validate(dumped) == job


@pytest.mark.parametrize(
    "required_field", ["id", "scene_index", "beat", "duration", "continuity"]
)
def test_new_shot_requires_design_identity_fields(required_field: str):
    payload = {
        "id": "shot_3",
        "scene_index": 0,
        "beat": "A new beat",
        "duration": 8,
        "continuity": "hard_cut",
    }
    del payload[required_field]

    with pytest.raises(ValidationError) as exc_info:
        NewShot(**payload)

    assert required_field in {error["loc"][0] for error in exc_info.value.errors()}


@pytest.mark.parametrize(
    ("derived_field", "value"),
    [
        ("effective_continuity", "hard_cut"),
        ("first_frame_source", "shot_1"),
        ("first_frame_attempt", 1),
    ],
)
def test_added_shot_plan_rejects_derived_fields(derived_field: str, value: object):
    payload = {
        "add_shots": [
            {
                "id": "shot_3",
                "scene_index": 0,
                "beat": "A new beat",
                "duration": 8,
                "continuity": "hard_cut",
                "plan": {
                    "prompt": "Hold still",
                    "effective_continuity": "hard_cut",
                    derived_field: value,
                },
            }
        ]
    }

    with pytest.raises(ValidationError) as exc_info:
        ProjectChanges(**payload)

    assert ("add_shots", 0, "plan", derived_field) in {
        tuple(error["loc"]) for error in exc_info.value.errors()
    }


def test_new_shot_accepts_optional_design_plan_and_storyboard_fields():
    shot = NewShot(
        id="shot_3",
        scene_index=0,
        beat="A new beat",
        duration=8,
        continuity="hard_cut",
        characters=["wang_miao"],
        dialogue=["Hello"],
        screen_text=["Title"],
        shot_design="Close-up",
        prompt_brief="A quiet moment",
        allow_static=True,
        plan={"prompt": "Hold still"},
        storyboard_prompt="Storyboard drawing",
    )

    assert shot.dialogue == ["Hello"]
    assert shot.plan is not None
    assert shot.plan.duration is None
    assert shot.storyboard_prompt == "Storyboard drawing"


def _production_project() -> Project:
    project = Project(**_project_payload())
    for shot in project.shots:
        shot.plan = ShotPromptPlan(
            prompt=f"{shot.id} original prompt",
            effective_continuity=shot.continuity,
            first_frame_source=shot.from_shot,
            first_frame_attempt=1 if shot.from_shot is not None else None,
        )
        shot.attempts = [
            ProjectAttempt(
                attempt=1,
                seed=1101,
                clip=f"shots/{shot.id}/attempt-01.mp4",
                state_revision=shot.state_revision,
                technical_pass=True,
                accepted=True,
                created_at=0.0,
            )
        ]
        shot.selected_attempt = 1
        shot.status = "accepted"
    return project


def _three_shot_project() -> Project:
    payload = _project_payload()
    payload["shots"].append(
        {
            "id": "shot_3",
            "scene_index": 0,
            "beat": "Wang considers his answer.",
            "characters": ["wang_miao"],
            "continuity": "continue_previous",
        }
    )
    return Project(**payload)


@pytest.mark.parametrize(
    ("field", "value"),
    [("title", "Retitled project"), ("script", "A rewritten screenplay.")],
)
def test_apply_title_or_script_edit_marks_existing_scene_plan_stale(
    field: str, value: str
):
    project = _production_project()

    result = apply_changes(project, ProjectChanges(**{field: value}))

    assert getattr(result, field) == value
    assert result.scene_plan_stale is True
    assert [shot.state_revision for shot in result.shots] == [0, 0]
    assert project.scene_plan_stale is False


def test_apply_prompt_only_edit_invalidates_attempt_without_requiring_replan():
    project = _production_project()
    original_attempts = project.shots[0].attempts

    result = apply_changes(
        project,
        ProjectChanges(shots={"shot_1": {"plan": {"prompt": "A revised prompt"}}}),
    )

    edited = result.shots[0]
    assert edited.plan is not None
    assert edited.plan.prompt == "A revised prompt"
    assert edited.state_revision == 1
    assert edited.stale is True
    assert edited.selected_attempt is None
    assert edited.plan_stale is False
    assert edited.attempts == original_attempts
    assert edited.attempts[0].state_revision == 0
    assert result.shots[1] == project.shots[1]
    assert result.revision == project.revision + 1

    assert project.shots[0].selected_attempt == 1
    assert project.shots[0].state_revision == 0
    assert project.shots[0].plan is not None
    assert project.shots[0].plan.prompt == "shot_1 original prompt"
    assert project.revision == 0


def test_apply_storyboard_edit_is_prompt_only_invalidation():
    project = _production_project()

    result = apply_changes(
        project,
        ProjectChanges(
            shots={"shot_1": {"storyboard_prompt": "A revised storyboard"}}
        ),
    )

    assert result.shots[0].storyboard_prompt == "A revised storyboard"
    assert result.shots[0].state_revision == 1
    assert result.shots[0].stale is True
    assert result.shots[0].plan_stale is False


def test_apply_shot_design_edit_invalidates_shot_but_not_plan_stale():
    project = _production_project()

    result = apply_changes(
        project,
        ProjectChanges(shots={"shot_1": {"shot_design": "An overhead close-up"}}),
    )

    assert result.shots[0].shot_design == "An overhead close-up"
    assert result.shots[0].state_revision == 1
    assert result.shots[0].selected_attempt is None
    assert result.shots[0].stale is True
    assert result.shots[0].plan_stale is False
    assert result.shots[0].attempts == project.shots[0].attempts
    assert result.shots[1] == project.shots[1]


def test_apply_continuity_edit_can_clear_source_without_rewriting_recorded_plan():
    project = _production_project()
    original_plan = project.shots[1].plan

    result = apply_changes(
        project,
        ProjectChanges(
            shots={"shot_2": {"continuity": "hard_cut", "from_shot": None}}
        ),
    )

    edited = result.shots[1]
    assert edited.continuity == "hard_cut"
    assert edited.from_shot is None
    assert edited.state_revision == 1
    assert edited.stale is True
    assert edited.plan_stale is False
    assert edited.plan == original_plan
    assert edited.plan is not None
    assert edited.plan.effective_continuity == "from_shot"
    assert edited.plan.first_frame_source == "shot_1"


def test_apply_character_edit_invalidates_only_referencing_shots():
    project = _production_project()
    project.shots[1].characters = []

    result = apply_changes(
        project,
        ProjectChanges(
            scene_plan={
                "characters": [{"id": "wang_miao", "name": "Older Wang Miao"}]
            }
        ),
    )

    assert result.scene_plan is not None
    assert result.scene_plan.characters[0].name == "Older Wang Miao"
    assert result.shots[0].state_revision == 1
    assert result.shots[0].stale is True
    assert result.shots[0].plan_stale is False
    assert result.shots[1] == project.shots[1]


def test_apply_scene_metadata_edit_invalidates_only_shots_in_that_scene():
    payload = _project_payload()
    payload["scene_plan"]["scenes"].append(
        {
            "heading": "Street - Dawn",
            "location": "Street",
            "time_of_day": "dawn",
        }
    )
    payload["shots"][1]["scene_index"] = 1
    project = Project(**payload)
    scenes = project.scene_plan.model_dump()["scenes"]
    scenes[0]["location"] = "Courtyard"

    result = apply_changes(project, ProjectChanges(scene_plan={"scenes": scenes}))

    assert result.scene_plan is not None
    assert result.scene_plan.scenes[0].location == "Courtyard"
    assert result.scene_plan.scenes[1].location == "Street"
    assert result.shots[0].state_revision == 1
    assert result.shots[0].stale is True
    assert result.shots[0].plan_stale is False
    assert result.shots[1] == project.shots[1]


def test_apply_reorder_invalidates_only_changed_frame_dependencies():
    project = _three_shot_project()

    result = apply_changes(
        project, ProjectChanges(shot_order=["shot_1", "shot_3", "shot_2"])
    )

    assert [shot.id for shot in result.shots] == ["shot_1", "shot_3", "shot_2"]
    shots = {shot.id: shot for shot in result.shots}
    assert shots["shot_3"].state_revision == 1
    assert shots["shot_3"].stale is True
    assert shots["shot_3"].plan_stale is False
    assert shots["shot_2"].state_revision == 0
    assert shots["shot_2"].stale is False
    assert shots["shot_2"].plan_stale is False
    assert shots["shot_1"].state_revision == 0


def test_apply_remove_invalidates_shot_whose_predecessor_changed():
    project = _three_shot_project()

    result = apply_changes(project, ProjectChanges(remove_shots=["shot_2"]))

    assert [shot.id for shot in result.shots] == ["shot_1", "shot_3"]
    assert result.shots[0].state_revision == 0
    assert result.shots[1].state_revision == 1
    assert result.shots[1].stale is True
    assert result.shots[1].plan_stale is False


def test_apply_rejects_removing_a_referenced_shot_without_mutating_input():
    project = _production_project()
    before = project.model_dump()

    with pytest.raises(ProjectValidationError, match="removed shot"):
        apply_changes(project, ProjectChanges(remove_shots=["shot_1"]))

    assert project.model_dump() == before


@pytest.mark.parametrize(
    "shot_order",
    [
        ["shot_1"],
        ["shot_1", "shot_1"],
        ["shot_1", "missing_shot"],
        ["shot_1", "shot_2", "shot_3"],
    ],
)
def test_apply_shot_order_requires_every_current_id_exactly_once(shot_order: list[str]):
    project = _production_project()
    before = project.model_dump()

    with pytest.raises(ProjectValidationError, match="shot_order"):
        apply_changes(project, ProjectChanges(shot_order=shot_order))

    assert project.model_dump() == before


def test_apply_add_shot_appends_and_materializes_safe_persisted_plan():
    project = _production_project()

    result = apply_changes(
        project,
        ProjectChanges(
            add_shots=[
                {
                    "id": "shot_3",
                    "scene_index": 0,
                    "beat": "A new beat",
                    "characters": ["wang_miao"],
                    "duration": 8,
                    "continuity": "hard_cut",
                    "plan": {"prompt": "Hold still", "duration": 8},
                }
            ]
        ),
    )

    assert [shot.id for shot in result.shots] == ["shot_1", "shot_2", "shot_3"]
    added = result.shots[2]
    assert isinstance(added.plan, ShotPromptPlan)
    assert added.plan.prompt == "Hold still"
    assert added.plan.duration == 8
    assert added.plan.effective_continuity == "hard_cut"
    assert added.plan.first_frame_source is None
    assert added.plan.first_frame_attempt is None
    assert added.state_revision == 0
    assert added.plan_stale is False
    assert added.stale is False
    assert [shot.id for shot in project.shots] == ["shot_1", "shot_2"]


def test_apply_added_continue_previous_plan_uses_safe_hard_cut_fallback():
    project = Project(**_project_payload())

    result = apply_changes(
        project,
        ProjectChanges(
            add_shots=[
                {
                    "id": "shot_3",
                    "scene_index": 0,
                    "beat": "Continue the action",
                    "duration": 6,
                    "continuity": "continue_previous",
                    "plan": {"prompt": "Continue the camera move"},
                }
            ]
        ),
    )

    plan = result.shots[-1].plan
    assert isinstance(plan, ShotPromptPlan)
    assert plan.effective_continuity == "hard_cut"
    assert plan.first_frame_source is None
    assert plan.first_frame_attempt is None


def test_apply_added_from_shot_plan_preserves_source_but_not_client_attempt():
    project = _production_project()

    result = apply_changes(
        project,
        ProjectChanges(
            add_shots=[
                {
                    "id": "shot_3",
                    "scene_index": 0,
                    "beat": "Reuse the first frame",
                    "duration": 6,
                    "continuity": "from_shot",
                    "from_shot": "shot_1",
                    "plan": {"prompt": "Start from the source frame"},
                }
            ]
        ),
    )

    plan = result.shots[-1].plan
    assert isinstance(plan, ShotPromptPlan)
    assert plan.effective_continuity == "from_shot"
    assert plan.first_frame_source == "shot_1"
    assert plan.first_frame_attempt is None


@pytest.mark.parametrize(
    ("new_shot", "message"),
    [
        (
            {
                "id": "shot_1",
                "scene_index": 0,
                "beat": "Duplicate id",
                "duration": 6,
                "continuity": "hard_cut",
            },
            "duplicate shot id",
        ),
        (
            {
                "id": "shot_3",
                "scene_index": 1,
                "beat": "Invalid scene",
                "duration": 6,
                "continuity": "hard_cut",
            },
            "scene_index",
        ),
        (
            {
                "id": "shot_3",
                "scene_index": 0,
                "beat": "Invalid continuity",
                "duration": 6,
                "continuity": "from_shot",
                "from_shot": "shot_3",
            },
            "earlier shot",
        ),
    ],
)
def test_apply_add_shot_validates_id_scene_index_and_continuity(
    new_shot: dict, message: str
):
    project = _production_project()
    before = project.model_dump()

    with pytest.raises(ProjectValidationError, match=message):
        apply_changes(project, ProjectChanges(add_shots=[new_shot]))

    assert project.model_dump() == before


def test_apply_add_shots_rejects_duplicate_new_ids():
    project = Project(**_project_payload())
    new_shot = {
        "id": "shot_3",
        "scene_index": 0,
        "beat": "A new beat",
        "duration": 6,
        "continuity": "hard_cut",
    }
    before = project.model_dump()

    with pytest.raises(ProjectValidationError, match="duplicate shot id"):
        apply_changes(project, ProjectChanges(add_shots=[new_shot, new_shot]))

    assert project.model_dump() == before


def test_apply_invalid_shot_change_leaves_input_project_unchanged():
    project = _production_project()
    before = project.model_dump()

    with pytest.raises(ProjectValidationError, match="unknown shot"):
        apply_changes(
            project, ProjectChanges(shots={"missing_shot": {"beat": "Invalid"}})
        )

    assert project.model_dump() == before


def test_apply_completed_project_edit_leaves_complete_status():
    project = _production_project()
    project.status = "complete"

    result = apply_changes(project, ProjectChanges(title="A new edit"))

    assert result.status == "scene_ready"
    assert project.status == "complete"


def test_apply_noop_changes_return_deep_copy_without_revision_or_invalidation():
    project = _production_project()

    changes = ProjectChanges(
        title=project.title,
        shots={"shot_1": {"plan": {"prompt": "shot_1 original prompt"}}},
        shot_order=["shot_1", "shot_2"],
    )
    result = apply_changes(project, changes)

    assert result is not project
    assert result.shots[0] is not project.shots[0]
    assert result.model_dump() == project.model_dump()
    assert diff_changes(project, changes) == []


def test_diff_changes_returns_only_editable_path_before_after_entries():
    project = _production_project()

    diff = diff_changes(
        project,
        ProjectChanges(
            title="Preview title",
            shots={"shot_1": {"plan": {"prompt": "Preview prompt"}}},
        ),
    )

    assert diff == [
        {"path": "title", "before": "Test project", "after": "Preview title"},
        {
            "path": "shots.shot_1.plan.prompt",
            "before": "shot_1 original prompt",
            "after": "Preview prompt",
        },
    ]
    assert all(set(entry) == {"path", "before", "after"} for entry in diff)
    assert project.title == "Test project"
    assert project.shots[0].plan is not None
    assert project.shots[0].plan.prompt == "shot_1 original prompt"


def test_redact_absolute_paths_removes_unix_windows_quoted_and_file_paths():
    message = (
        "ffprobe '/usr/local/bin/ffprobe' failed for '/var/tmp/my clip.mp4'; "
        "also C:\\Users\\me\\clip.mp4 and file:///tmp/secret.mp4"
    )

    redacted = redact_absolute_paths(message)

    for path in (
        "/usr/local/bin/ffprobe",
        "/var/tmp/my clip.mp4",
        "C:\\Users\\me\\clip.mp4",
        "/tmp/secret.mp4",
    ):
        assert path not in redacted
    assert "<path>" in redacted


def test_redact_absolute_paths_leaves_urls_and_relative_fragments():
    message = "see https://example.com/api/v1, 1/2, 2026/12/19, and/or"

    assert redact_absolute_paths(message) == message


def test_redact_absolute_paths_removes_unc_and_unquoted_whitespace_paths():
    unc = r"\\server\media\secret clip.mp4"
    windows = r"C:\Users\me\my clip.mp4"
    unix = "/var/tmp/unquoted secret.jpg"
    message = f"failed on {unc}; then {windows}; then {unix}; retry later"

    redacted = redact_absolute_paths(message)

    for path in (unc, windows, unix):
        assert path not in redacted
    assert "secret clip.mp4" not in redacted
    assert "my clip.mp4" not in redacted
    assert "unquoted secret.jpg" not in redacted
    assert "retry later" in redacted
    assert redacted.count("<path>") == 3


def test_apply_keyframe_prompt_edit_preserves_keyframe_media():
    project = Project.model_validate(_project_payload())
    project.shots[0].workflow_status = "needs_keyframes"
    project.shots[0].keyframes = KeyframeSet(
        mode="first_last",
        first_frame="shots/shot_1/first.png",
        last_frame="shots/shot_1/last.png",
        first_source="generated",
        last_source="generated",
        first_prompt="Old first prompt",
        last_prompt="Old last prompt",
    )

    result = apply_changes(
        project,
        ProjectChanges(
            shots={
                "shot_1": {
                    "keyframes": {"first_prompt": "New first prompt"}
                }
            }
        ),
    )

    assert result.shots[0].keyframes is not None
    assert result.shots[0].keyframes.first_prompt == "New first prompt"
    assert result.shots[0].keyframes.last_prompt == "Old last prompt"
    assert result.shots[0].keyframes.first_frame == "shots/shot_1/first.png"
    assert result.shots[0].keyframes.last_frame == "shots/shot_1/last.png"
    assert diff_changes(
        project,
        ProjectChanges(
            shots={
                "shot_1": {
                    "keyframes": {"first_prompt": "New first prompt"}
                }
            }
        ),
    ) == [
        {
            "path": "shots.shot_1.keyframes.first_prompt",
            "before": "Old first prompt",
            "after": "New first prompt",
        }
    ]


def test_apply_keyframe_prompt_edit_rejects_missing_or_reused_keyframes():
    project = Project.model_validate(_project_payload())
    with pytest.raises(ProjectValidationError, match="no keyframes"):
        apply_changes(
            project,
            ProjectChanges(
                shots={"shot_1": {"keyframes": {"first_prompt": "New"}}}
            ),
        )

    project.shots[0].keyframes = KeyframeSet(
        mode="first_only",
        first_frame="previous.png",
        last_frame=None,
        first_source="previous",
        last_source="none",
        first_prompt=None,
        last_prompt=None,
    )
    with pytest.raises(ProjectValidationError, match="reused"):
        apply_changes(
            project,
            ProjectChanges(
                shots={"shot_1": {"keyframes": {"first_prompt": "New"}}}
            ),
        )
    with pytest.raises(ProjectValidationError, match="no last keyframe"):
        apply_changes(
            project,
            ProjectChanges(
                shots={"shot_1": {"keyframes": {"last_prompt": "New"}}}
            ),
        )


def test_apply_keyframe_prompt_edit_ignores_null_unchanged_fields():
    project = Project.model_validate(_project_payload())
    project.shots[0].keyframes = KeyframeSet(
        mode="first_last",
        first_frame="shots/shot_1/first.png",
        last_frame="shots/shot_1/last.png",
        first_source="generated",
        last_source="generated",
        first_prompt="Old first prompt",
        last_prompt="Old last prompt",
    )

    result = apply_changes(
        project,
        ProjectChanges(
            shots={
                "shot_1": {
                    "keyframes": {
                        "first_prompt": "New first prompt",
                        "last_prompt": None,
                    }
                }
            }
        ),
    )

    assert result.shots[0].keyframes.first_prompt == "New first prompt"
    assert result.shots[0].keyframes.last_prompt == "Old last prompt"


def test_apply_keyframe_prompt_edit_ignores_blank_unchanged_fields():
    project = Project.model_validate(_project_payload())
    project.shots[0].keyframes = KeyframeSet(
        mode="first_only",
        first_frame="shots/shot_1/first.png",
        last_frame=None,
        first_source="generated",
        last_source="none",
        first_prompt="Old first prompt",
        last_prompt=None,
    )

    result = apply_changes(
        project,
        ProjectChanges(
            shots={
                "shot_1": {
                    "keyframes": {
                        "first_prompt": "New first prompt",
                        "last_prompt": "",
                    }
                }
            }
        ),
    )

    assert result.shots[0].keyframes.first_prompt == "New first prompt"
    assert result.shots[0].keyframes.last_prompt is None


def test_apply_keyframe_reference_edit_accepts_scene_shot_reference():
    project = Project.model_validate(_project_payload())
    project.shots[1].scene_reference_shots = ["shot_1"]
    project.shots[1].keyframes = KeyframeSet(
        mode="first_only",
        first_frame="shots/shot_2/first.png",
        last_frame=None,
        first_source="generated",
        last_source="none",
        first_prompt="First prompt",
        last_prompt=None,
        reference_image_ids=["scene:0:wide"],
    )

    result = apply_changes(
        project,
        ProjectChanges(
            shots={
                "shot_2": {
                    "keyframes": {
                        "reference_image_ids": ["shot:shot_1:first"]
                    }
                }
            }
        ),
    )

    assert result.shots[1].keyframes.reference_image_ids == ["shot:shot_1:first"]


def test_apply_keyframe_reference_edit_rejects_unknown_ids():
    project = Project.model_validate(_project_payload())
    project.shots[0].keyframes = KeyframeSet(
        mode="first_only",
        first_frame="shots/shot_1/first.png",
        last_frame=None,
        first_source="generated",
        last_source="none",
        first_prompt="First prompt",
        last_prompt=None,
        reference_image_ids=[],
    )
    with pytest.raises(ProjectValidationError, match="unknown"):
        apply_changes(
            project,
            ProjectChanges(
                shots={
                    "shot_1": {
                        "keyframes": {
                            "reference_image_ids": ["shot:missing:first"]
                        }
                    }
                }
            ),
        )


def test_apply_keyframe_reference_edit_accepts_an_earlier_shot_last_frame():
    project = Project.model_validate(_project_payload())
    project.shots[1].keyframes = KeyframeSet(
        mode="first_only",
        first_frame="shots/shot_2/first.png",
        last_frame=None,
        first_source="generated",
        last_source="none",
        first_prompt="First prompt",
        last_prompt=None,
        reference_image_ids=[],
    )

    result = apply_changes(
        project,
        ProjectChanges(
            shots={
                "shot_2": {
                    "keyframes": {"reference_image_ids": ["shot:shot_1:last"]}
                }
            }
        ),
    )
    assert result.shots[1].keyframes.reference_image_ids == ["shot:shot_1:last"]


def test_scene_reference_change_preserves_explicit_keyframe_reference_edit():
    project = Project.model_validate(_project_payload())
    project.shots[1].keyframes = KeyframeSet(
        mode="first_only",
        first_frame="shots/shot_2/first.png",
        last_frame=None,
        first_source="generated",
        last_source="none",
        first_prompt="First prompt",
        last_prompt=None,
        reference_image_ids=["scene:0:wide"],
    )

    result = apply_changes(
        project,
        ProjectChanges(
            shots={
                "shot_2": {
                    "scene_reference_shots": ["shot_1"],
                    "keyframes": {
                        "reference_image_ids": ["shot:shot_1:last"]
                    },
                }
            }
        ),
    )

    assert result.shots[1].keyframes is not None
    assert result.shots[1].keyframes.reference_image_ids == ["shot:shot_1:last"]
    assert result.shots[1].scene_reference_shots == ["shot_1"]


def test_explicit_keyframe_edit_survives_design_and_scene_reference_changes():
    project = Project.model_validate(_project_payload())
    project.shots[1].keyframes = KeyframeSet(
        mode="first_only",
        first_frame="shots/shot_2/first.png",
        last_frame=None,
        first_source="generated",
        last_source="none",
        first_prompt="Old prompt",
        last_prompt=None,
        reference_image_ids=["scene:0:wide"],
    )

    result = apply_changes(
        project,
        ProjectChanges(
            shots={
                "shot_2": {
                    "shot_design": "New design",
                    "prompt_brief": "New brief",
                    "scene_reference_shots": ["shot_1"],
                    "keyframes": {
                        "first_prompt": "New prompt",
                        "reference_image_ids": ["shot:shot_1:last"],
                    },
                }
            }
        ),
    )

    assert result.shots[1].keyframes is not None
    assert result.shots[1].keyframes.first_prompt == "New prompt"
    assert result.shots[1].keyframes.reference_image_ids == ["shot:shot_1:last"]


def test_apply_keyframe_mode_edit_switches_to_first_only():
    project = _production_project()
    project.shots[0].keyframes = KeyframeSet(
        mode="first_last",
        first_frame="shots/shot_1/first.png",
        last_frame="shots/shot_1/last.png",
        first_source="generated",
        last_source="generated",
        first_prompt="First prompt",
        last_prompt="Last prompt",
        reference_image_ids=["scene:0:wide"],
    )

    result = apply_changes(
        project,
        ProjectChanges(shots={"shot_1": {"keyframes": {"mode": "first_only"}}}),
    )

    assert result.shots[0].keyframes is not None
    assert result.shots[0].keyframes.mode == "first_only"
    assert result.shots[0].keyframes.first_prompt == "First prompt"
    assert result.shots[0].workflow_status in {"keyframes_reviewed", "prompt_ready"}


def test_diff_includes_keyframe_mode_change():
    project = _production_project()
    project.shots[0].keyframes = KeyframeSet(
        mode="first_last",
        first_frame="shots/shot_1/first.png",
        last_frame="shots/shot_1/last.png",
        first_source="generated",
        last_source="generated",
        first_prompt="First prompt",
        last_prompt="Last prompt",
    )

    diff = diff_changes(
        project,
        ProjectChanges(shots={"shot_1": {"keyframes": {"mode": "first_only"}}}),
    )
    assert any(
        entry["path"] == "shots.shot_1.keyframes.mode"
        and entry["before"] == "first_last"
        and entry["after"] == "first_only"
        for entry in diff
    )
