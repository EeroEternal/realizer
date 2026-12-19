from __future__ import annotations

import pytest
from pydantic import ValidationError

from realizer.projects import (
    NewShot,
    Project,
    ProjectAttempt,
    ProjectChanges,
    ProjectJob,
    ProjectShot,
    ShotChanges,
    ShotPromptPlan,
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
