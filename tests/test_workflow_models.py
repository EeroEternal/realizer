"""Neutral workflow models, ports and policy-gate tests.

These tests pin the contract later engine/adapters tasks consume: a neutral
``WorkflowState`` that serializes to JSON and accepts the existing
reference/keyframe model dumps, and pure policies that decide the Studio user
gates versus the automation auto-advance.
"""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import get_args

import pytest
from pydantic import ValidationError

from realizer.film_references import (
    CharacterReferencePlan,
    ImageReview,
    KeyframeAsset,
    ReferenceAsset,
    ReferenceImageSpec,
    ReferencePlan,
)
from realizer.scene import PlanScene, PlanShot, ScriptPlan
from realizer.world import ShotPlan
from realizer.workflow import (
    AutoPolicy,
    GeneratedVideo,
    InspectionResult,
    KeyframeMode,
    KeyframeSet,
    ShotPlanResult,
    ShotState,
    StudioPolicy,
    VideoAttempt,
    WorkflowGate,
    WorkflowPause,
    WorkflowResult,
    WorkflowState,
)
from realizer.workflow import ports


def accepted_review(score: float = 88) -> ImageReview:
    return ImageReview(accepted=True, score=score)


def reference_asset(image_id: str, *, kind: str = "character", owner: str = "a") -> ReferenceAsset:
    return ReferenceAsset(
        id=image_id,
        kind=kind,
        owner=owner,
        prompt=f"prompt for {image_id}",
        references=[],
        path=f"/tmp/{image_id.replace(':', '-')}.png",
        review=accepted_review(),
        attempts=[{"attempt": 1, "review": accepted_review().model_dump(mode="json")}],
    )


def keyframe_asset(shot_id: str = "shot_1") -> KeyframeAsset:
    """An existing automation keyframe dump (the legacy shape to accept)."""
    return KeyframeAsset(
        first_frame=f"/tmp/{shot_id}-first.png",
        last_frame=f"/tmp/{shot_id}-last.png",
        first_source="generated",
        last_source="generated",
        first_prompt="first frame prompt",
        last_prompt="last frame prompt",
        reference_image_ids=["character:a:front"],
        attempts=[{"attempt": 1, "frame": "first"}],
    )


def script_plan() -> ScriptPlan:
    return ScriptPlan(
        title="Demo",
        scenes=[
            PlanScene(
                heading="INT. ROOM - NIGHT",
                shots=[
                    PlanShot(id="shot_1", beat="Open on the room", continuity="hard_cut"),
                ],
            )
        ],
    )


def reference_plan() -> ReferencePlan:
    return ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="a",
                views=[ReferenceImageSpec(id="front", prompt="front view")],
            )
        ]
    )


def workflow_state() -> WorkflowState:
    return WorkflowState(
        project_id="demo",
        title="Demo",
        shots=[ShotState(id="shot_1", scene_index=0)],
    )


# --------------------------------------------------------------------- state


def test_workflow_state_defaults_to_running_without_gate():
    state = WorkflowState(project_id="demo")

    assert state.status == "running"
    assert state.gate is None
    assert state.revision == 0
    assert state.title == "Untitled"
    assert state.scene_plan is None
    assert state.reference_plan is None
    assert state.references == []
    assert state.shots == []


def test_shot_state_allows_legacy_shots_without_keyframes():
    shot = ShotState(id="shot_1", scene_index=0, continuity="hard_cut")

    assert shot.keyframes is None
    assert shot.plan is None
    assert shot.attempts == []
    assert shot.selected_attempt is None
    assert shot.status == "needs_keyframes"
    assert shot.storyboard_prompt is None


def test_shot_state_accepts_a_plan_shot_dump():
    plan_shot = PlanShot(
        id="shot_2",
        beat="She opens the letter",
        characters=["a"],
        duration=8,
        dialogue=["hello"],
        screen_text=["LETTER"],
        shot_design="close on hands",
        prompt_brief="hands opening an envelope",
        continuity="from_shot",
        from_shot="shot_1",
        allow_static=False,
    )

    shot = ShotState(scene_index=0, **plan_shot.model_dump())

    assert shot.id == "shot_2"
    assert shot.characters == ["a"]
    assert shot.duration == 8
    assert shot.continuity == "from_shot"
    assert shot.from_shot == "shot_1"
    assert shot.shot_design == "close on hands"
    assert shot.keyframes is None


def test_shot_state_requires_from_shot_for_from_shot_continuity():
    with pytest.raises(ValidationError):
        ShotState(id="shot_2", scene_index=0, continuity="from_shot")


def test_keyframe_mode_accepts_only_first_last_and_first_only():
    assert set(get_args(KeyframeMode)) == {"first_last", "first_only"}
    assert KeyframeSet(mode="first_last").mode == "first_last"
    assert KeyframeSet(mode="first_only").mode == "first_only"

    for invalid in ("both", "last_only", "first_only ", "FIRST_LAST", ""):
        with pytest.raises(ValidationError):
            KeyframeSet(mode=invalid)


def test_keyframe_set_defaults_to_first_last():
    keyframes = KeyframeSet()

    assert keyframes.mode == "first_last"
    assert keyframes.first_frame is None
    assert keyframes.last_frame is None
    assert keyframes.first_source == "generated"
    assert keyframes.last_source == "generated"
    assert keyframes.reference_image_ids == []
    assert keyframes.first_review is None
    assert keyframes.last_review is None


def test_keyframe_set_accepts_an_existing_keyframe_asset_dump():
    dump = keyframe_asset().model_dump(mode="json")

    keyframes = KeyframeSet.model_validate(dump)

    assert keyframes.mode == "first_last"
    assert keyframes.first_frame == "/tmp/shot_1-first.png"
    assert keyframes.last_frame == "/tmp/shot_1-last.png"
    assert keyframes.first_source == "generated"
    assert keyframes.reference_image_ids == ["character:a:front"]
    assert keyframes.attempts == [{"attempt": 1, "frame": "first"}]


def test_workflow_gate_rejects_unknown_stage_and_action():
    with pytest.raises(ValidationError):
        WorkflowGate(stage="unknown_stage")
    with pytest.raises(ValidationError):
        WorkflowGate(stage="references_reviewed", actions=["explode"])


def test_status_literals_reject_unknown_values():
    with pytest.raises(ValidationError):
        WorkflowState(project_id="demo", status="queued")
    with pytest.raises(ValidationError):
        ShotState(id="shot_1", scene_index=0, status="planned")


# ------------------------------------------------------------ serialization


def test_workflow_state_round_trips_through_json_with_existing_model_dumps():
    plan = script_plan()
    references = reference_plan()
    reference = reference_asset("character:a:front")
    scene_reference = reference_asset("scene:0:wide", kind="scene", owner="0")
    state = WorkflowState(
        project_id="demo",
        title="Demo",
        scene_plan=plan.model_dump(mode="json"),
        reference_plan=references.model_dump(mode="json"),
        references=[
            reference.model_dump(mode="json"),
            scene_reference.model_dump(mode="json"),
        ],
        shots=[
            ShotState(
                id="shot_1",
                scene_index=0,
                characters=["a"],
                keyframes=keyframe_asset().model_dump(mode="json"),
                plan=ShotPlan(prompt="she opens the letter", mode="i2v").model_dump(
                    mode="json"
                ),
                status="prompt_ready",
            )
        ],
        revision=3,
    )

    payload = json.loads(state.model_dump_json())

    assert payload["status"] == "running"
    assert payload["gate"] is None
    assert payload["revision"] == 3
    assert payload["scene_plan"]["title"] == "Demo"
    assert payload["reference_plan"]["characters"][0]["character_id"] == "a"
    assert payload["references"][0]["review"]["accepted"] is True
    assert payload["shots"][0]["keyframes"]["first_source"] == "generated"

    restored = WorkflowState.model_validate(payload)

    assert restored == state
    assert isinstance(restored.scene_plan, ScriptPlan)
    assert isinstance(restored.reference_plan, ReferencePlan)
    assert isinstance(restored.references[0], ReferenceAsset)
    assert isinstance(restored.shots[0].keyframes, KeyframeSet)
    assert isinstance(restored.shots[0].plan, ShotPlan)
    assert WorkflowState.model_validate_json(state.model_dump_json()) == state


def test_workflow_state_accepts_existing_reference_and_keyframe_instances():
    reference = reference_asset("character:a:front")
    keyframes = keyframe_asset()
    state = WorkflowState(
        project_id="demo",
        references=[reference],
        shots=[ShotState(id="shot_1", scene_index=0, keyframes=keyframes)],
    )

    assert state.references == [reference]
    assert isinstance(state.shots[0].keyframes, KeyframeSet)
    assert state.shots[0].keyframes.first_frame == keyframes.first_frame
    assert state.shots[0].keyframes.attempts == keyframes.attempts


def test_workflow_state_gate_accepts_a_gate_dump():
    gate = WorkflowGate(
        stage="references_reviewed",
        reason="review",
        actions=["continue"],
    )

    state = WorkflowState(project_id="demo", gate=gate.model_dump())

    assert isinstance(state.gate, WorkflowGate)
    assert state.gate.stage == "references_reviewed"


# ----------------------------------------------------------- extra=forbid


def test_neutral_models_forbid_unknown_fields():
    state = workflow_state()
    invalid_payloads = [
        (WorkflowState, {"project_id": "demo", "unknown": 1}),
        (ShotState, {"id": "shot_1", "scene_index": 0, "unknown": 1}),
        (KeyframeSet, {"unknown": 1}),
        (WorkflowGate, {"stage": "references_reviewed", "unknown": 1}),
        (WorkflowPause, {"stage": "reference", "unknown": 1}),
        (WorkflowResult, {"state": state, "unknown": 1}),
        (InspectionResult, {"technical": {}, "unknown": 1}),
        (ShotPlanResult, {"plan": ShotPlan(prompt="p").model_dump(), "unknown": 1}),
        (VideoAttempt, {"attempt": 1, "unknown": 1}),
        (GeneratedVideo, {"clip": "/tmp/clip.mp4", "unknown": 1}),
    ]
    for model, payload in invalid_payloads:
        with pytest.raises(ValidationError):
            model.model_validate(payload)


# --------------------------------------------------------------- results


def test_workflow_result_defaults_to_no_gate_and_no_pause():
    result = WorkflowResult(state=workflow_state())

    assert result.gate is None
    assert result.pause is None


def test_workflow_result_carries_gate_and_pause():
    state = workflow_state()
    gate = WorkflowGate(stage="keyframes_reviewed", shot_id="shot_1", reason="review")
    pause = WorkflowPause(
        stage="last_frame",
        shot_id="shot_1",
        owner="shot_1",
        attempts=3,
        attempt_history=[{"attempt": 1}],
        review=ImageReview(accepted=False, issues=["bad framing"]),
        error="not accepted after 3 attempts",
    )

    result = WorkflowResult(state=state, gate=gate, pause=pause)

    assert result.gate.stage == "keyframes_reviewed"
    assert result.pause is not None
    assert result.pause.review is not None
    assert result.pause.review.issues == ["bad framing"]
    assert json.loads(result.model_dump_json())["pause"]["attempts"] == 3


def test_workflow_pause_accepts_the_automation_pause_shape():
    pause = WorkflowPause.model_validate(
        {
            "stage": "reference",
            "shot_id": None,
            "image_id": "character:a:front",
            "owner": "character:a:front",
            "attempts": 3,
            "attempt_history": [{"attempt": 1}],
            "review": accepted_review().model_dump(mode="json"),
            "error": "review rejected",
        }
    )

    assert pause.image_id == "character:a:front"
    assert pause.owner == "character:a:front"
    assert pause.attempts == 3
    assert pause.review is not None and pause.review.accepted is True


# ---------------------------------------------------------------- policies


def test_studio_policy_gates_after_references():
    gate = StudioPolicy().after_references(workflow_state())

    assert gate is not None
    assert gate.stage == "references_reviewed"
    assert gate.shot_id is None
    assert gate.reason
    assert "retry" in gate.actions
    assert "edit" in gate.actions
    assert "continue" in gate.actions
    assert gate.pause is False


def test_auto_policy_has_no_gate_after_references():
    assert AutoPolicy().after_references(workflow_state()) is None


def test_studio_policy_gates_after_keyframes_with_shot_id():
    gate = StudioPolicy().after_keyframes(workflow_state(), "shot_1")

    assert gate is not None
    assert gate.stage == "keyframes_reviewed"
    assert gate.shot_id == "shot_1"
    assert "retry" in gate.actions
    assert "continue" in gate.actions
    assert gate.pause is False


def test_auto_policy_has_no_gate_after_keyframes():
    assert AutoPolicy().after_keyframes(workflow_state(), "shot_1") is None


def test_studio_policy_returns_an_acceptance_gate_after_video():
    gate = StudioPolicy().after_video(workflow_state(), "shot_1")

    assert gate is not None
    assert gate.stage == "video_acceptance"
    assert gate.shot_id == "shot_1"
    assert "accept" in gate.actions
    assert "retry" in gate.actions
    assert gate.pause is False


def test_auto_policy_has_no_gate_after_video():
    assert AutoPolicy().after_video(workflow_state(), "shot_1") is None


def test_studio_policy_never_auto_accepts_video():
    assert StudioPolicy().auto_accept_video is False
    assert StudioPolicy.auto_accept_video is False


def test_auto_policy_auto_accepts_video():
    assert AutoPolicy().auto_accept_video is True
    assert AutoPolicy.auto_accept_video is True


def test_studio_policy_turns_a_reference_failure_into_a_paused_retry_gate():
    pause = WorkflowPause(
        stage="reference",
        image_id="character:a:front",
        owner="character:a:front",
        attempts=3,
        attempt_history=[{"attempt": 1}, {"attempt": 2}, {"attempt": 3}],
        review=ImageReview(accepted=False, issues=["bad hands"]),
        error="reference image was not accepted after 3 attempts",
    )

    gate = StudioPolicy().image_failure(workflow_state(), pause)

    assert gate is not None
    assert gate.stage == "references_reviewed"
    assert gate.shot_id is None
    assert gate.pause is True
    assert "retry" in gate.actions
    assert "edit" in gate.actions
    assert gate.reason == pause.error


def test_studio_policy_turns_a_keyframe_failure_into_a_shot_gate():
    pause = WorkflowPause(
        stage="last_frame",
        shot_id="shot_1",
        owner="shot_1",
        attempts=3,
        review=ImageReview(accepted=False, issues=["framing is wrong"]),
        error="keyframe was not accepted after 3 attempts",
    )

    gate = StudioPolicy().image_failure(workflow_state(), pause)

    assert gate is not None
    assert gate.stage == "keyframes_reviewed"
    assert gate.shot_id == "shot_1"
    assert gate.pause is True
    assert "retry" in gate.actions


def test_auto_policy_does_not_gate_an_image_failure():
    pause = WorkflowPause(stage="reference", image_id="character:a:front", attempts=3)

    assert AutoPolicy().image_failure(workflow_state(), pause) is None


def test_policies_are_pure_and_do_not_touch_the_filesystem(monkeypatch):
    """Policies decide gates from in-memory state only (no I/O side effects)."""

    def forbidden_io(*args, **kwargs):
        raise AssertionError("policies must not perform I/O")

    monkeypatch.setattr("builtins.open", forbidden_io)
    state = workflow_state()
    pause = WorkflowPause(stage="reference", image_id="missing.png", attempts=3)

    assert StudioPolicy().after_references(state) is not None
    assert StudioPolicy().after_keyframes(state, "shot_1") is not None
    assert StudioPolicy().after_video(state, "shot_1") is not None
    assert StudioPolicy().image_failure(state, pause) is not None
    assert AutoPolicy().after_references(state) is None
    assert AutoPolicy().after_keyframes(state, "shot_1") is None
    assert AutoPolicy().after_video(state, "shot_1") is None
    assert AutoPolicy().image_failure(state, pause) is None


# ------------------------------------------------------------------- ports


def test_ports_are_protocols_with_the_expected_methods():
    expected = {
        ports.ScenePlanner: "plan_scene",
        ports.ReferencePlanner: "plan_references",
        ports.ImageGenerator: "generate",
        ports.ImageReviewer: "review_image",
        ports.KeyframePlanner: "plan_keyframes",
        ports.ShotPlanner: "plan_shot",
        ports.VideoGenerator: "generate_video",
        ports.VideoReviewer: "review_video",
        ports.TechnicalInspector: "inspect",
        ports.Mixer: "mix",
    }
    for protocol, method in expected.items():
        assert getattr(protocol, "_is_protocol", False) is True
        assert getattr(protocol, method).__name__ == method

    assert getattr(ports.WorkflowStore, "_is_protocol", False) is True
    assert hasattr(ports.WorkflowStore, "save")
    assert hasattr(ports.WorkflowStore, "load")


# --------------------------------------------------------------- packaging


def test_pyproject_ships_every_realizer_package():
    """A non-editable wheel must include the new workflow subpackage."""
    root = Path(__file__).resolve().parents[1]
    pyproject = (root / "pyproject.toml").read_text(encoding="utf-8")
    section = re.search(
        r"(?ms)^\[tool\.setuptools\]$(.*?)(?=^\[|\Z)", pyproject
    )
    assert section is not None, "pyproject.toml has no [tool.setuptools] section"
    packages = re.search(r"(?ms)^packages\s*=\s*\[(.*?)\]", section.group(1))
    assert packages is not None, (
        "pyproject.toml must list packages explicitly so realizer.workflow "
        "ships in a non-editable wheel"
    )
    configured = set(re.findall(r'"([^"]+)"', packages.group(1)))
    on_disk = {
        ".".join(init.parent.relative_to(root).parts)
        for init in (root / "realizer").rglob("__init__.py")
        if "__pycache__" not in init.parts
    }

    assert "realizer.workflow" in on_disk
    assert on_disk <= configured, (
        "pyproject.toml packages "
        f"{sorted(configured)} miss {sorted(on_disk - configured)}"
    )
