"""Reference-stage orchestration tests for the shared workflow engine.

The ports are faked at the external planning/generation/review/persistence
boundaries.  The real image-attempt helper still writes and reviews real image
files, so these tests exercise feedback, retry, validation and pause behavior
rather than a mock of that helper.
"""

from __future__ import annotations

import asyncio
import copy
import io
from pathlib import Path
from types import SimpleNamespace
from typing import Any

import pytest
from PIL import Image

from realizer.film_references import (
    CharacterReferencePlan,
    ImageReview,
    ImageStageError,
    KeyframePlan,
    ReferenceAsset,
    ReferenceImageSpec,
    ReferencePlan,
    SceneReferencePlan,
)
from realizer.scene import PlanCharacter, PlanScene, PlanShot, ScriptPlan, ShotReview
from realizer.workflow import (
    AutoPolicy,
    GeneratedVideo,
    InspectionResult,
    KeyframeSet,
    ShotPlanResult,
    ShotState,
    StudioPolicy,
    VideoAttempt,
    WorkflowState,
)
from realizer.world import ShotPlan
from realizer.workflow.adapters import RunStoreAdapter
from realizer.workflow.engine import WorkflowEngine


def _image_bytes() -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (12, 8), color="navy").save(output, format="PNG")
    return output.getvalue()


PNG_BYTES = _image_bytes()


def _script_plan() -> ScriptPlan:
    return ScriptPlan(
        title="Reference demo",
        characters=[PlanCharacter(id="lin", appearance="red coat")],
        scenes=[
            PlanScene(
                heading="INT. ROOM - NIGHT",
                shots=[
                    PlanShot(
                        id="shot_1",
                        beat="Lin enters",
                        characters=["lin"],
                        continuity="hard_cut",
                    )
                ],
            )
        ],
    )


def _reference_plan(*, second_view: bool = False) -> ReferencePlan:
    views = [ReferenceImageSpec(id="front", prompt="hero portrait")]
    if second_view:
        views.append(ReferenceImageSpec(id="side", prompt="hero side portrait"))
    return ReferencePlan(
        characters=[CharacterReferencePlan(character_id="lin", views=views)]
    )


def _accepted(score: float = 90) -> ImageReview:
    return ImageReview(accepted=True, score=score)


def _rejected(score: float, feedback: str) -> ImageReview:
    return ImageReview(accepted=False, score=score, feedback=feedback)


class FakeScenePlanner:
    def __init__(self, plan: ScriptPlan) -> None:
        self.plan = plan
        self.calls: list[dict[str, Any]] = []

    async def plan_scene(
        self, script: str, *, constraints: dict[str, Any] | None = None
    ) -> ScriptPlan:
        self.calls.append({"script": script, "constraints": constraints})
        return self.plan


class FakeReferencePlanner:
    def __init__(self, plan: ReferencePlan) -> None:
        self.plan = plan
        self.calls: list[ScriptPlan] = []

    async def plan_references(self, plan: ScriptPlan) -> ReferencePlan:
        self.calls.append(plan)
        return self.plan


class FakeImageGenerator:
    def __init__(self, *responses: bytes | Exception) -> None:
        self.responses = list(responses) or [PNG_BYTES]
        self.calls: list[dict[str, Any]] = []

    async def generate(self, prompt: str, **kwargs: Any) -> bytes:
        self.calls.append({"prompt": prompt, **kwargs})
        response = self.responses[
            min(len(self.calls) - 1, len(self.responses) - 1)
        ]
        if isinstance(response, Exception):
            raise response
        return response


class FakeImageReviewer:
    def __init__(self, *responses: Any) -> None:
        self.responses = list(responses) or [_accepted()]
        self.calls: list[dict[str, Any]] = []

    async def review_image(self, **kwargs: Any) -> Any:
        self.calls.append(kwargs)
        response = self.responses[
            min(len(self.calls) - 1, len(self.responses) - 1)
        ]
        if isinstance(response, Exception):
            raise response
        return response


class FakeKeyframePlanner:
    def __init__(self, reference_ids: list[str] | None = None) -> None:
        self.calls: list[dict[str, Any]] = []
        self.reference_ids = list(reference_ids or [])

    async def plan_keyframes(self, **kwargs: Any) -> KeyframePlan:
        self.calls.append(kwargs)
        return KeyframePlan(
            first_frame_prompt=(
                "first frame prompt"
                if kwargs["first_frame_source"] == "generated"
                else None
            ),
            last_frame_prompt="last frame prompt",
            reference_image_ids=list(self.reference_ids),
        )


class FakeShotPlanner:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def plan_shot(self, **kwargs: Any) -> ShotPlanResult:
        self.calls.append(kwargs)
        shot = kwargs["shot"]
        return ShotPlanResult(
            plan=ShotPlan(
                prompt=f"video prompt {len(self.calls)}",
                duration=shot.duration,
            ),
            storyboard_prompt=f"storyboard {len(self.calls)}",
        )


class FakeVideoGenerator:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def generate_video(self, **kwargs: Any) -> GeneratedVideo:
        self.calls.append(copy.deepcopy(kwargs))
        clip_path = Path(kwargs["clip_path"])
        clip_path.parent.mkdir(parents=True, exist_ok=True)
        clip_path.write_bytes(f"clip {len(self.calls)}".encode())
        return GeneratedVideo(clip=str(clip_path), task=f"task-{len(self.calls)}")


class FakeVideoReviewer:
    def __init__(self, *responses: ShotReview) -> None:
        self.responses = list(responses) or [ShotReview(accepted=True, score=95)]
        self.calls: list[dict[str, Any]] = []

    async def review_video(self, **kwargs: Any) -> ShotReview:
        self.calls.append(kwargs)
        return self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]


class FakeInspector:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def inspect(self, **kwargs: Any) -> InspectionResult:
        self.calls.append(kwargs)
        clip = Path(kwargs["clip"])
        return InspectionResult(
            contact_sheet=str(clip.with_suffix(".jpg")),
            technical={"passed": True},
            technical_pass=True,
        )


class FakeMixer:
    def __init__(self) -> None:
        self.calls: list[dict[str, Any]] = []

    async def mix(self, **kwargs: Any) -> dict[str, Any]:
        self.calls.append(kwargs)
        Path(kwargs["out_path"]).write_bytes(b"master")
        return {"shots": len(kwargs["state"].shots)}


class FakeStore:
    def __init__(self) -> None:
        self.states: list[WorkflowState] = []

    def save(self, state: WorkflowState) -> None:
        self.states.append(copy.deepcopy(state))


class ReloadingStore:
    """Persist through the real adapter and reload every saved checkpoint."""

    def __init__(self, out: Path) -> None:
        self.adapter = RunStoreAdapter(out)
        self.loaded: list[WorkflowState] = []

    def save(self, state: WorkflowState) -> None:
        self.adapter.save(state)
        self.loaded.append(self.adapter.load(state.project_id))


def _ports(
    tmp_path: Path,
    *,
    scene_plan: ScriptPlan | None = None,
    reference_plan: ReferencePlan | None = None,
    generator: FakeImageGenerator | None = None,
    reviewer: FakeImageReviewer | None = None,
) -> SimpleNamespace:
    return SimpleNamespace(
        scene_planner=FakeScenePlanner(scene_plan or _script_plan()),
        reference_planner=FakeReferencePlanner(reference_plan or _reference_plan()),
        image_generator=generator or FakeImageGenerator(),
        image_reviewer=reviewer or FakeImageReviewer(),
        keyframe_planner=FakeKeyframePlanner(),
        shot_planner=FakeShotPlanner(),
        video_generator=FakeVideoGenerator(),
        video_reviewer=FakeVideoReviewer(),
        technical_inspector=FakeInspector(),
        mixer=FakeMixer(),
        store=FakeStore(),
        out_dir=tmp_path,
        threshold=80.0,
        keyframe_size="1024x1024",
        base_seed=1101,
        max_retries=2,
    )


def _state(scene_plan: ScriptPlan | None = None) -> WorkflowState:
    return WorkflowState(project_id="demo", scene_plan=scene_plan or _script_plan())


def _asset(image_id: str, prompt: str) -> ReferenceAsset:
    return ReferenceAsset(
        id=image_id,
        kind="character",
        owner="lin",
        prompt=prompt,
        references=[],
        path=f"/tmp/{image_id.replace(':', '-')}.png",
        review=_accepted(),
        attempts=[{"attempt": 1, "prompt": prompt, "error": None}],
    )


def test_plan_scene_stores_plan_and_forwards_constraints(tmp_path: Path):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = WorkflowState(project_id="demo")
    constraints = {"max_shots": 2, "style": "noir"}

    result = asyncio.run(engine.plan_scene(state, "A screenplay", constraints))

    assert result.state.scene_plan == ports.scene_planner.plan
    assert result.state.title == "Reference demo"
    assert result.state.status == "running"
    assert result.gate is None
    assert result.pause is None
    assert ports.scene_planner.calls == [
        {"script": "A screenplay", "constraints": constraints}
    ]
    assert ports.reference_planner.calls == []
    assert ports.store.states[-1].scene_plan == ports.scene_planner.plan


def test_auto_policy_prepares_references_in_order_without_a_user_gate(tmp_path: Path):
    plan = ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="lin",
                views=[ReferenceImageSpec(id="front", prompt="hero portrait")],
            )
        ],
        scenes=[
            SceneReferencePlan(
                scene_index=0,
                images=[ReferenceImageSpec(id="wide", prompt="room wide")],
            )
        ],
    )
    ports = _ports(tmp_path, reference_plan=plan)
    engine = WorkflowEngine(ports, AutoPolicy())
    planned = asyncio.run(
        engine.plan_scene(WorkflowState(project_id="demo"), "A screenplay")
    )

    result = asyncio.run(engine.prepare_references(planned.state))

    assert ports.reference_planner.calls == [_script_plan()]
    assert result.state.reference_plan == plan
    assert [asset.id for asset in result.state.references] == [
        "character:lin:front",
        "scene:0:wide",
    ]
    assert [call["kind"] for call in ports.image_reviewer.calls] == [
        "character",
        "scene",
    ]
    assert all(Path(asset.path).is_file() for asset in result.state.references)
    assert result.state.status == "running"
    assert result.state.gate is None
    assert result.gate is None
    assert result.pause is None


def test_studio_reference_success_returns_gate_without_planning_shots(tmp_path: Path):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    state = _state()

    result = asyncio.run(engine.prepare_references(state))

    assert result.state.status == "awaiting_user"
    assert result.gate is not None
    assert result.gate.stage == "references_reviewed"
    assert result.gate.actions == ["retry", "edit", "continue"]
    assert result.gate.pause is False
    assert result.state.gate == result.gate
    assert result.pause is None
    assert result.state.shots == []


def test_three_rejections_pause_with_feedback_and_structured_history(tmp_path: Path):
    generator = FakeImageGenerator()
    reviewer = FakeImageReviewer(
        _rejected(40, "fix the coat"),
        _rejected(50, "fix the face"),
        _rejected(60, "fix the light"),
    )
    ports = _ports(tmp_path, generator=generator, reviewer=reviewer)
    engine = WorkflowEngine(ports, StudioPolicy())

    result = asyncio.run(engine.prepare_references(_state()))

    assert result.state.status == "paused"
    assert result.state.references == []
    assert result.pause is not None
    assert result.pause.stage == "reference"
    assert result.pause.image_id == "character:lin:front"
    assert result.pause.owner == "character:lin:front"
    assert result.pause.attempts == 3
    assert len(result.pause.attempt_history) == 3
    assert result.pause.review is not None
    assert result.pause.review.feedback == "fix the light"
    assert "fix the light" in (result.pause.error or "")
    assert result.gate is not None
    assert result.gate.stage == "references_reviewed"
    assert result.gate.actions == ["retry", "edit"]
    assert result.gate.pause is True
    assert result.state.gate == result.gate

    prompts = [call["prompt"] for call in generator.calls]
    assert prompts == ["hero portrait", "hero portrait", "hero portrait"]
    assert [call["attempt"] for call in reviewer.calls] == [1, 2, 3]
    # Plan save + one save after each attempt + final paused-state save.
    assert len(ports.store.states) == 5
    assert ports.store.states[-1].status == "paused"


def test_every_failed_attempt_is_saved_and_reloadable_with_its_content(
    tmp_path: Path,
):
    reviewer = FakeImageReviewer(
        _rejected(40, "fix the coat"),
        _rejected(50, "fix the face"),
        _rejected(60, "fix the light"),
    )
    ports = _ports(tmp_path, reviewer=reviewer)
    store = ReloadingStore(tmp_path / "persistent-run")
    ports.store = store
    engine = WorkflowEngine(ports, StudioPolicy())

    result = asyncio.run(engine.prepare_references(_state()))

    # Index zero is the reference-plan save; later entries are attempt saves.
    first = store.loaded[1].pause
    assert first is not None
    assert first.owner == "character:lin:front"
    assert first.attempts == 1
    assert len(first.attempt_history) == 1
    assert first.attempt_history[0]["attempt"] == 1
    assert first.attempt_history[0]["prompt"] == "hero portrait"
    assert first.attempt_history[0]["review"]["feedback"] == "fix the coat"

    second = store.loaded[2].pause
    assert second is not None
    assert second.attempts == 2
    assert len(second.attempt_history) == 2
    assert second.attempt_history[1]["prompt"] == "hero portrait"
    assert second.attempt_history[1]["review"]["feedback"] == "fix the face"

    reloaded_pause = store.loaded[-1].pause
    assert result.pause is not None
    assert reloaded_pause == result.pause
    assert result.state.pause == result.pause
    assert store.loaded[-1].status == "paused"
    assert len(reloaded_pause.attempt_history) == 3


def test_generation_review_and_parse_errors_each_consume_an_attempt(tmp_path: Path):
    generator = FakeImageGenerator(
        RuntimeError("generation down"), PNG_BYTES, PNG_BYTES, PNG_BYTES
    )
    reviewer = FakeImageReviewer(
        RuntimeError("review down"),
        {"accepted": "not-a-boolean"},
        _accepted(),
    )
    ports = _ports(tmp_path, generator=generator, reviewer=reviewer)
    engine = WorkflowEngine(ports, AutoPolicy())

    result = asyncio.run(engine.prepare_references(_state()))

    assert result.state.status == "paused"
    assert result.pause is not None
    assert result.pause.attempts == 3
    assert len(result.pause.attempt_history) == 3
    assert "generation down" in result.pause.attempt_history[0]["error"]
    assert "review down" in result.pause.attempt_history[1]["error"]
    assert "review failed:" in result.pause.attempt_history[2]["error"]
    assert len(generator.calls) == 3
    assert len(reviewer.calls) == 2


def test_accepted_assets_survive_a_later_reference_failure(tmp_path: Path):
    plan = ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="lin",
                views=[
                    ReferenceImageSpec(id="front", prompt="hero portrait"),
                    ReferenceImageSpec(
                        id="side",
                        prompt="hero side portrait",
                        reference_ids=["character:lin:front"],
                    ),
                ],
            )
        ]
    )
    reviewer = FakeImageReviewer(
        _accepted(),
        _rejected(40, "wrong profile"),
        _rejected(50, "still wrong"),
        _rejected(60, "bad anatomy"),
    )
    ports = _ports(tmp_path, reference_plan=plan, reviewer=reviewer)
    engine = WorkflowEngine(ports, AutoPolicy())

    result = asyncio.run(engine.prepare_references(_state()))

    assert [asset.id for asset in result.state.references] == [
        "character:lin:front"
    ]
    front = result.state.references[0]
    assert front.review.accepted is True
    assert len(front.attempts) == 1
    assert Path(front.path).is_file()
    assert result.pause is not None
    assert result.pause.owner == "character:lin:side"
    assert len(result.pause.attempt_history) == 3
    side_generation = ports.image_generator.calls[1]
    assert side_generation["images"] == [Path(front.path)]


def test_retry_targets_one_asset_and_preserves_other_accepted_assets(tmp_path: Path):
    plan = _reference_plan(second_view=True)
    front = _asset("character:lin:front", "original front prompt")
    side = _asset("character:lin:side", "edited side prompt")
    original_front = front.model_dump(mode="json")
    state = _state()
    state.reference_plan = plan
    state.references = [front, side]
    state.status = "awaiting_user"
    ports = _ports(tmp_path, reference_plan=plan)
    engine = WorkflowEngine(ports, StudioPolicy())

    result = asyncio.run(engine.retry_reference(state, "character:lin:side"))

    assert len(ports.image_generator.calls) == 1
    assert ports.image_generator.calls[0]["prompt"] == "edited side prompt"
    assert ports.reference_planner.calls == []
    assert [asset.id for asset in result.state.references] == [
        "character:lin:front",
        "character:lin:side",
    ]
    assert result.state.references[0].model_dump(mode="json") == original_front
    assert result.state.references[1].review.accepted is True
    assert len(result.state.references[1].attempts) == 1
    assert result.state.references[1].attempts[0]["attempt"] == 1
    assert result.state.status == "awaiting_user"
    assert result.gate is not None
    assert result.gate.stage == "references_reviewed"
    assert result.pause is None


def test_retry_exhaustion_preserves_accepted_target_and_unrelated_assets(
    tmp_path: Path,
):
    plan = _reference_plan(second_view=True)
    front = _asset("character:lin:front", "original front prompt")
    side = _asset("character:lin:side", "accepted side prompt")
    original_assets = [front.model_dump(mode="json"), side.model_dump(mode="json")]
    state = _state()
    state.reference_plan = plan
    state.references = [front, side]
    state.status = "awaiting_user"
    reviewer = FakeImageReviewer(
        _rejected(40, "new side one"),
        _rejected(50, "new side two"),
        _rejected(60, "new side three"),
    )
    ports = _ports(tmp_path, reference_plan=plan, reviewer=reviewer)
    engine = WorkflowEngine(ports, StudioPolicy())

    result = asyncio.run(engine.retry_reference(state, "character:lin:side"))

    assert result.state.status == "paused"
    assert [
        asset.model_dump(mode="json") for asset in result.state.references
    ] == original_assets
    assert result.pause is not None
    assert result.pause.owner == "character:lin:side"
    assert result.pause.attempts == 3
    assert [record["attempt"] for record in result.pause.attempt_history] == [1, 2, 3]
    assert [
        record["review"]["feedback"] for record in result.pause.attempt_history
    ] == ["new side one", "new side two", "new side three"]
    assert result.state.pause == result.pause


def test_user_retry_after_pause_starts_a_fresh_three_attempt_cycle(tmp_path: Path):
    reviewer = FakeImageReviewer(
        _rejected(10, "first cycle one"),
        _rejected(20, "first cycle two"),
        _rejected(30, "first cycle three"),
        _rejected(40, "second cycle one"),
        _rejected(50, "second cycle two"),
        _accepted(85),
    )
    ports = _ports(tmp_path, reviewer=reviewer)
    engine = WorkflowEngine(ports, StudioPolicy())
    paused = asyncio.run(engine.prepare_references(_state()))
    assert paused.pause is not None

    result = asyncio.run(
        engine.retry_reference(paused.state, "character:lin:front")
    )

    assert result.pause is None
    assert result.state.status == "awaiting_user"
    assert result.gate is not None
    assert result.gate.stage == "references_reviewed"
    assert result.gate.pause is False
    assert len(result.state.references) == 1
    asset = result.state.references[0]
    assert [record["attempt"] for record in asset.attempts] == [1, 2, 3]
    assert len(asset.attempts) == 3
    assert [call["attempt"] for call in reviewer.calls] == [1, 2, 3, 1, 2, 3]
    second_cycle_prompts = [
        call["prompt"] for call in ports.image_generator.calls[3:]
    ]
    assert second_cycle_prompts == ["hero portrait"] * 3


def test_retry_unknown_reference_id_fails_before_image_generation(tmp_path: Path):
    state = _state()
    state.reference_plan = _reference_plan()
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())

    with pytest.raises(ImageStageError, match="unknown reference id"):
        asyncio.run(engine.retry_reference(state, "character:lin:missing"))

    assert ports.image_generator.calls == []
    assert ports.image_reviewer.calls == []


@pytest.mark.parametrize(
    ("plan", "message"),
    [
        (
            ReferencePlan(
                characters=[
                    CharacterReferencePlan(
                        character_id="lin",
                        views=[
                            ReferenceImageSpec(id="front", prompt="one"),
                            ReferenceImageSpec(id="front", prompt="two"),
                        ],
                    )
                ]
            ),
            "duplicate reference id",
        ),
        (
            ReferencePlan(
                characters=[
                    CharacterReferencePlan(
                        character_id="lin",
                        views=[
                            ReferenceImageSpec(
                                id="front",
                                prompt="one",
                                reference_ids=["character:lin:missing"],
                            )
                        ],
                    )
                ]
            ),
            "unknown reference id",
        ),
    ],
)
def test_invalid_reference_ids_fail_before_image_generation(
    tmp_path: Path, plan: ReferencePlan, message: str
):
    ports = _ports(tmp_path, reference_plan=plan)
    engine = WorkflowEngine(ports, AutoPolicy())

    with pytest.raises(ImageStageError, match=message):
        asyncio.run(engine.prepare_references(_state()))

    assert ports.image_generator.calls == []
    assert ports.image_reviewer.calls == []


# ------------------------------------------------------------- keyframe stages


def _stage_state(*shots: ShotState) -> WorkflowState:
    state = _state()
    state.shots = list(shots)
    return state


def _write_frame(path: Path) -> str:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(PNG_BYTES)
    return str(path)


def _existing_keyframes(
    tmp_path: Path,
    shot_id: str,
    *,
    mode: str = "first_last",
    with_last: bool = True,
) -> KeyframeSet:
    folder = tmp_path / "fixtures" / shot_id
    first = _write_frame(folder / "first.png")
    last = _write_frame(folder / "last.png") if with_last else None
    return KeyframeSet(
        mode=mode,
        first_frame=first,
        last_frame=last,
        first_source="generated",
        last_source="generated" if last else "none",
        first_prompt="original first prompt",
        last_prompt="original last prompt" if with_last else None,
        first_review=_accepted(),
        last_review=_accepted() if last else None,
    )


def _accepted_attempt(
    attempt: int = 1,
    *,
    clip: str = "/tmp/accepted.mp4",
    last_frame: str | None = None,
) -> VideoAttempt:
    return VideoAttempt(
        attempt=attempt,
        clip=clip,
        plan=ShotPlan(prompt="accepted prompt", mode="i2v"),
        technical={"last_frame": last_frame} if last_frame else {"passed": True},
        technical_pass=True,
        review=ShotReview(accepted=True, score=95),
        accepted=True,
    )


def test_hard_cut_first_last_generates_and_reviews_both_frames(tmp_path: Path):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _stage_state(ShotState(id="shot_1", scene_index=0))

    result = asyncio.run(engine.generate_keyframes(state, "shot_1", "first_last"))

    keyframes = result.state.shots[0].keyframes
    assert keyframes is not None
    assert keyframes.mode == "first_last"
    assert keyframes.first_source == "generated"
    assert keyframes.last_source == "generated"
    assert Path(keyframes.first_frame or "").is_file()
    assert Path(keyframes.last_frame or "").is_file()
    assert keyframes.first_review == _accepted()
    assert keyframes.last_review == _accepted()
    prompts = [call["prompt"] for call in ports.image_generator.calls]
    assert "first frame prompt" in prompts[0]
    assert "last frame prompt" in prompts[1]
    assert [call["kind"] for call in ports.image_reviewer.calls] == [
        "first_frame",
        "last_frame",
    ]
    assert ports.image_generator.calls[1]["images"] == [Path(keyframes.first_frame)]
    assert result.state.shots[0].status == "needs_prompt"
    assert result.gate is None
    assert ports.video_generator.calls == []


def test_hard_cut_first_only_generates_first_and_stops_at_studio_gate(tmp_path: Path):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    state = _stage_state(ShotState(id="shot_1", scene_index=0))

    result = asyncio.run(engine.generate_keyframes(state, "shot_1", "first_only"))

    keyframes = result.state.shots[0].keyframes
    assert keyframes is not None
    assert keyframes.mode == "first_only"
    assert Path(keyframes.first_frame or "").is_file()
    assert keyframes.last_frame is None
    assert keyframes.last_source == "none"
    assert keyframes.last_prompt is None
    assert keyframes.last_review is None
    assert len(ports.image_generator.calls) == 1
    assert len(ports.image_reviewer.calls) == 1
    assert result.state.status == "awaiting_user"
    assert result.state.shots[0].status == "keyframes_reviewed"
    assert result.gate is not None
    assert result.gate.stage == "keyframes_reviewed"
    assert result.gate.shot_id == "shot_1"
    assert ports.shot_planner.calls == []
    assert ports.video_generator.calls == []


def test_keyframes_require_a_scene_plan_before_agent_planning(tmp_path: Path):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    state = WorkflowState(
        project_id="demo", shots=[ShotState(id="shot_1", scene_index=0)]
    )

    with pytest.raises(ImageStageError, match="scene plan is required"):
        asyncio.run(engine.generate_keyframes(state, "shot_1", "first_last"))

    assert ports.keyframe_planner.calls == []
    assert ports.image_generator.calls == []


def test_automation_rejects_studio_only_first_only_mode(tmp_path: Path):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _stage_state(ShotState(id="shot_1", scene_index=0))

    with pytest.raises(ImageStageError, match="first_only is Studio-only"):
        asyncio.run(engine.generate_keyframes(state, "shot_1", "first_only"))

    assert ports.keyframe_planner.calls == []
    assert ports.image_generator.calls == []


@pytest.mark.parametrize(
    ("continuity", "from_shot", "expected_source"),
    [
        ("continue_previous", None, "previous"),
        ("from_shot", "shot_1", "from_shot"),
    ],
)
def test_continuous_first_last_reuses_predecessor_generated_last(
    tmp_path: Path,
    continuity: str,
    from_shot: str | None,
    expected_source: str,
):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())
    predecessor = ShotState(id="shot_1", scene_index=0)
    predecessor.keyframes = _existing_keyframes(tmp_path, "shot_1")
    current = ShotState(
        id="shot_2",
        scene_index=0,
        continuity=continuity,
        from_shot=from_shot,
    )
    state = _stage_state(predecessor, current)

    result = asyncio.run(engine.generate_keyframes(state, "shot_2", "first_last"))

    predecessor_last = predecessor.keyframes.last_frame
    keyframes = result.state.shots[1].keyframes
    assert keyframes is not None
    assert keyframes.first_frame == predecessor_last
    assert keyframes.first_source == expected_source
    assert keyframes.last_frame != predecessor_last
    assert Path(keyframes.last_frame or "").is_file()
    prompts = [call["prompt"] for call in ports.image_generator.calls]
    assert "last frame prompt" in prompts[0]
    assert "参考图信息" not in prompts[0]
    assert ports.keyframe_planner.calls[0]["first_frame_source"] == expected_source
    assert ports.video_generator.calls == []


def test_continuous_first_only_prefers_predecessor_generated_last(tmp_path: Path):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    predecessor = ShotState(id="shot_1", scene_index=0)
    predecessor.keyframes = _existing_keyframes(tmp_path, "shot_1")
    current = ShotState(
        id="shot_2", scene_index=0, continuity="continue_previous"
    )
    state = _stage_state(predecessor, current)

    result = asyncio.run(engine.generate_keyframes(state, "shot_2", "first_only"))

    keyframes = result.state.shots[1].keyframes
    assert keyframes is not None
    assert keyframes.first_frame == predecessor.keyframes.last_frame
    assert keyframes.first_source == "previous"
    assert keyframes.last_frame is None
    assert keyframes.last_source == "none"
    assert ports.image_generator.calls == []
    assert ports.image_reviewer.calls == []


def test_from_shot_first_only_falls_back_to_accepted_video_last(tmp_path: Path):
    video_last = _write_frame(tmp_path / "fixtures" / "accepted-last.png")
    predecessor = ShotState(
        id="shot_1",
        scene_index=0,
        status="accepted",
        selected_attempt=1,
        attempts=[_accepted_attempt(last_frame=video_last)],
    )
    current = ShotState(
        id="shot_2", scene_index=0, continuity="from_shot", from_shot="shot_1"
    )
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    state = _stage_state(predecessor, current)

    result = asyncio.run(engine.generate_keyframes(state, "shot_2", "first_only"))

    keyframes = result.state.shots[1].keyframes
    assert keyframes is not None
    assert keyframes.first_frame == video_last
    assert keyframes.first_source == "previous_video"
    assert keyframes.last_frame is None
    assert ports.keyframe_planner.calls[0]["first_frame_source"] == "previous_video"
    assert ports.image_generator.calls == []


def test_clip_only_accepted_video_fallback_extracts_last_frame(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    clip = tmp_path / "fixtures" / "accepted-clip.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"fake clip")
    predecessor = ShotState(
        id="shot_1",
        scene_index=0,
        status="accepted",
        selected_attempt=1,
        attempts=[_accepted_attempt(clip=str(clip))],
    )
    current = ShotState(
        id="shot_2", scene_index=0, continuity="continue_previous"
    )
    state = _stage_state(predecessor, current)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    calls: list[tuple[Path, Path]] = []

    def extract(video: Path, destination: Path) -> Path:
        calls.append((video, destination))
        destination.write_bytes(PNG_BYTES)
        return destination

    monkeypatch.setattr("realizer.workflow.engine.extract_last_frame", extract)

    result = asyncio.run(engine.generate_keyframes(state, "shot_2", "first_only"))

    assert len(calls) == 1
    video, expected = calls[0]
    assert video == clip
    assert expected.parent.parent == tmp_path / "shots"
    assert expected.name == "attempt-01-last.jpg"
    assert expected.read_bytes() == PNG_BYTES
    assert result.state.shots[0].attempts[0].technical["last_frame"] == str(expected)
    assert result.state.shots[1].keyframes is not None
    assert result.state.shots[1].keyframes.first_frame == str(expected)
    assert result.state.shots[1].keyframes.first_source == "previous_video"
    assert result.pause is None


def test_clip_only_accepted_video_extraction_failure_blocks_cleanly(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    clip = tmp_path / "fixtures" / "broken-clip.mp4"
    clip.parent.mkdir(parents=True, exist_ok=True)
    clip.write_bytes(b"broken clip")
    predecessor = ShotState(
        id="shot_1",
        scene_index=0,
        status="accepted",
        selected_attempt=1,
        attempts=[_accepted_attempt(clip=str(clip))],
    )
    current = ShotState(
        id="shot_2", scene_index=0, continuity="continue_previous"
    )
    state = _stage_state(predecessor, current)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())

    def fail_extraction(_video: Path, _destination: Path) -> Path:
        raise RuntimeError("clip decode failed")

    monkeypatch.setattr(
        "realizer.workflow.engine.extract_last_frame", fail_extraction
    )

    result = asyncio.run(engine.generate_keyframes(state, "shot_2", "first_only"))

    assert result.state.status == "paused"
    assert result.pause is not None
    assert "accepted video last frame extraction failed" in result.pause.error
    assert "clip decode failed" in result.pause.error
    assert result.state.shots[1].keyframes is None
    assert ports.keyframe_planner.calls == []
    assert ports.image_generator.calls == []


def test_continuous_first_only_without_either_source_blocks_cleanly(tmp_path: Path):
    predecessor = ShotState(id="shot_1", scene_index=0)
    current = ShotState(
        id="shot_2", scene_index=0, continuity="continue_previous"
    )
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    state = _stage_state(predecessor, current)

    result = asyncio.run(engine.generate_keyframes(state, "shot_2", "first_only"))

    assert result.state.status == "paused"
    assert result.pause is not None
    assert result.pause.stage == "first_frame"
    assert result.pause.shot_id == "shot_2"
    assert "shot_1" in (result.pause.error or "")
    assert "no generated last keyframe or accepted video last frame" in (
        result.pause.error or ""
    )
    assert result.gate is not None
    assert result.gate.stage == "keyframes_reviewed"
    assert result.gate.pause is True
    assert result.state.shots[1].keyframes is None
    assert ports.keyframe_planner.calls == []
    assert ports.image_generator.calls == []
    assert ports.video_generator.calls == []


def test_continuous_first_last_uses_accepted_video_last_fallback(tmp_path: Path):
    video_last = _write_frame(tmp_path / "fixtures" / "accepted-last.png")
    predecessor = ShotState(
        id="shot_1",
        scene_index=0,
        status="accepted",
        selected_attempt=1,
        attempts=[_accepted_attempt(last_frame=video_last)],
    )
    current = ShotState(
        id="shot_2", scene_index=0, continuity="continue_previous"
    )
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _stage_state(predecessor, current)

    result = asyncio.run(engine.generate_keyframes(state, "shot_2", "first_last"))

    keyframes = result.state.shots[1].keyframes
    assert keyframes is not None
    assert keyframes.first_frame == video_last
    assert keyframes.first_source == "previous_video"
    assert keyframes.last_frame != video_last
    assert ports.keyframe_planner.calls[0]["first_frame_source"] == "previous_video"
    assert len(ports.image_generator.calls) == 1


# ---------------------------------------------------------- prompt and video


@pytest.mark.parametrize("with_last", [True, False])
def test_plan_shot_receives_the_fixed_first_and_optional_last_frame(
    tmp_path: Path, with_last: bool
):
    shot = ShotState(id="shot_1", scene_index=0)
    shot.keyframes = _existing_keyframes(
        tmp_path,
        "shot_1",
        mode="first_last" if with_last else "first_only",
        with_last=with_last,
    )
    state = _stage_state(shot)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())

    result = asyncio.run(engine.plan_shot(state, "shot_1"))

    call = ports.shot_planner.calls[0]
    assert call["first_frame"] == Path(shot.keyframes.first_frame)
    assert call["last_frame"] == (
        Path(shot.keyframes.last_frame) if with_last else None
    )
    assert result.state.shots[0].plan is not None
    assert result.state.shots[0].plan.first_frame == shot.keyframes.first_frame
    assert result.state.shots[0].plan.last_frame == (
        shot.keyframes.last_frame if with_last else None
    )
    assert result.state.shots[0].status == "prompt_ready"
    assert result.gate is None
    assert ports.video_generator.calls == []


def test_plan_shot_receives_previous_shot_prompt_context(tmp_path: Path):
    first = ShotState(id="shot_1", scene_index=0)
    first.keyframes = _existing_keyframes(tmp_path, "shot_1")
    first.plan = ShotPlan(prompt="previous video prompt", mode="i2v")
    first.storyboard_prompt = "previous storyboard prompt"
    second = ShotState(id="shot_2", scene_index=0)
    second.keyframes = _existing_keyframes(tmp_path, "shot_2")
    state = _stage_state(first, second)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())

    asyncio.run(engine.plan_shot(state, "shot_2"))

    previous = ports.shot_planner.calls[0]["previous"]
    assert previous["id"] == "shot_1"
    assert previous["plan_prompt"] == "previous video prompt"
    assert previous["storyboard_prompt"] == "previous storyboard prompt"
    assert previous["keyframe_prompts"]["first"] == "original first prompt"


def test_generate_video_uses_first_only_request_without_reviewing_or_accepting(
    tmp_path: Path,
):
    shot = ShotState(id="shot_1", scene_index=0)
    shot.keyframes = _existing_keyframes(
        tmp_path, "shot_1", mode="first_only", with_last=False
    )
    state = _stage_state(shot)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    planned = asyncio.run(engine.plan_shot(state, "shot_1"))

    result = asyncio.run(engine.generate_video(planned.state, "shot_1"))

    call = ports.video_generator.calls[0]
    request = call["plan"]
    assert request.mode == "i2v"
    assert request.first_frame == shot.keyframes.first_frame
    assert request.last_frame is None
    assert request.reference_images == []
    assert request.reference_videos == []
    assert request.reference_audios == []
    assert call["seed"] == 1102
    assert len(result.state.shots[0].attempts) == 1
    attempt = result.state.shots[0].attempts[0]
    assert attempt.clip == call["clip_path"].as_posix()
    assert attempt.technical_pass is True
    assert attempt.review is None
    assert attempt.accepted is False
    assert result.state.shots[0].selected_attempt is None
    assert result.gate is None
    assert ports.video_reviewer.calls == []


def _planned_video_state(
    tmp_path: Path, ports: SimpleNamespace, engine: WorkflowEngine
) -> WorkflowState:
    shot = ShotState(id="shot_1", scene_index=0)
    shot.keyframes = _existing_keyframes(tmp_path, "shot_1")
    state = _stage_state(shot)
    planned = asyncio.run(engine.plan_shot(state, "shot_1"))
    return asyncio.run(engine.generate_video(planned.state, "shot_1")).state


def test_studio_video_review_returns_acceptance_gate_without_accepting(tmp_path: Path):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    state = _planned_video_state(tmp_path, ports, engine)

    result = asyncio.run(engine.review_video(state, "shot_1"))

    attempt = result.state.shots[0].attempts[-1]
    assert attempt.review == ShotReview(accepted=True, score=95)
    assert attempt.accepted is False
    assert result.state.shots[0].selected_attempt is None
    assert result.state.shots[0].status == "video_reviewed"
    assert result.state.status == "awaiting_user"
    assert result.gate is not None
    assert result.gate.stage == "video_acceptance"
    assert result.gate.shot_id == "shot_1"


def test_studio_accept_video_is_an_explicit_separate_command(tmp_path: Path):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    state = _planned_video_state(tmp_path, ports, engine)
    reviewed = asyncio.run(engine.review_video(state, "shot_1"))

    result = asyncio.run(engine.accept_video(reviewed.state, "shot_1"))

    assert result.state.shots[0].status == "accepted"
    assert result.state.shots[0].selected_attempt == 1
    assert result.state.shots[0].attempts[0].accepted is True
    assert result.state.status == "running"
    assert result.gate is None


def test_auto_review_accepts_only_a_passing_technical_and_agent_review(tmp_path: Path):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _planned_video_state(tmp_path, ports, engine)

    result = asyncio.run(engine.review_video(state, "shot_1"))

    assert result.state.shots[0].status == "accepted"
    assert result.state.shots[0].selected_attempt == 1
    assert result.state.shots[0].attempts[0].accepted is True
    assert result.gate is None


def test_auto_review_does_not_accept_below_the_existing_score_threshold(
    tmp_path: Path,
):
    ports = _ports(tmp_path)
    ports.video_reviewer = FakeVideoReviewer(ShotReview(accepted=True, score=79))
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _planned_video_state(tmp_path, ports, engine)

    result = asyncio.run(engine.review_video(state, "shot_1"))

    assert result.state.shots[0].attempts[0].accepted is False
    assert result.state.shots[0].selected_attempt is None
    assert result.state.shots[0].status == "video_reviewed"


def test_video_prompt_retry_reuses_identical_keyframes_and_keeps_history(
    tmp_path: Path,
):
    ports = _ports(tmp_path)
    ports.video_reviewer = FakeVideoReviewer(
        ShotReview(
            accepted=False,
            score=40,
            needs_prompt_revision=True,
            prompt_feedback="revise the motion",
        ),
        ShotReview(accepted=True, score=95),
    )
    engine = WorkflowEngine(ports, AutoPolicy())
    shot = ShotState(id="shot_1", scene_index=0)
    shot.keyframes = _existing_keyframes(tmp_path, "shot_1")
    fixed_first = shot.keyframes.first_frame
    fixed_last = shot.keyframes.last_frame
    state = _stage_state(shot)
    planned = asyncio.run(engine.plan_shot(state, "shot_1"))
    generated = asyncio.run(engine.generate_video(planned.state, "shot_1"))
    rejected = asyncio.run(engine.review_video(generated.state, "shot_1"))

    replanned = asyncio.run(engine.plan_shot(rejected.state, "shot_1"))
    retried = asyncio.run(engine.generate_video(replanned.state, "shot_1"))
    accepted = asyncio.run(engine.review_video(retried.state, "shot_1"))

    assert ports.shot_planner.calls[1]["feedback"] == "revise the motion"
    requests = [call["plan"] for call in ports.video_generator.calls]
    assert len(requests) == 2
    assert [request.first_frame for request in requests] == [fixed_first, fixed_first]
    assert [request.last_frame for request in requests] == [fixed_last, fixed_last]
    assert requests[0].prompt != requests[1].prompt
    assert len(accepted.state.shots[0].attempts) == 2
    assert accepted.state.shots[0].attempts[0].accepted is False
    assert accepted.state.shots[0].attempts[1].accepted is True
    assert accepted.state.shots[0].selected_attempt == 2


@pytest.mark.parametrize("command", ["plan_shot", "generate_video"])
def test_first_last_requires_its_last_frame_before_prompt_or_video(
    tmp_path: Path, command: str
):
    shot = ShotState(id="shot_1", scene_index=0)
    shot.keyframes = _existing_keyframes(tmp_path, "shot_1", with_last=False)
    shot.keyframes.mode = "first_last"
    shot.keyframes.last_source = "generated"
    shot.plan = ShotPlan(prompt="incomplete plan", mode="i2v")
    state = _stage_state(shot)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())

    with pytest.raises(ImageStageError, match="requires both first and last"):
        asyncio.run(getattr(engine, command)(state, "shot_1"))

    assert ports.shot_planner.calls == []
    assert ports.video_generator.calls == []
    assert state.shots[0].attempts == []


# ------------------------------------------------------ retry and invalidation


def test_retry_keyframe_targets_one_frame_and_invalidates_video_selection(
    tmp_path: Path,
):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _planned_video_state(tmp_path, ports, engine)
    accepted = asyncio.run(engine.review_video(state, "shot_1"))
    original_first = accepted.state.shots[0].keyframes.first_frame
    original_attempts = copy.deepcopy(accepted.state.shots[0].attempts)

    result = asyncio.run(engine.retry_keyframe(accepted.state, "shot_1", "last"))

    keyframes = result.state.shots[0].keyframes
    assert keyframes.first_frame == original_first
    assert [call["kind"] for call in ports.image_reviewer.calls] == ["last_frame"]
    assert "original last prompt" in ports.image_generator.calls[-1]["prompt"]
    assert result.state.shots[0].plan is None
    assert result.state.shots[0].storyboard_prompt is None
    assert result.state.shots[0].selected_attempt is None
    assert result.state.shots[0].attempts == original_attempts
    assert result.state.shots[0].status == "needs_prompt"


def test_reviewing_retained_history_after_keyframe_change_cannot_auto_accept(
    tmp_path: Path,
):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _planned_video_state(tmp_path, ports, engine)
    accepted = asyncio.run(engine.review_video(state, "shot_1"))
    review_calls = len(ports.video_reviewer.calls)
    invalidated = asyncio.run(engine.retry_keyframe(accepted.state, "shot_1", "last"))
    assert invalidated.state.shots[0].plan is None

    with pytest.raises(ImageStageError, match="attempt is stale"):
        asyncio.run(engine.review_video(invalidated.state, "shot_1"))

    assert len(ports.video_reviewer.calls) == review_calls
    assert invalidated.state.shots[0].selected_attempt is None
    assert invalidated.state.shots[0].status == "needs_prompt"


def test_reference_invalidation_blocks_review_of_retained_attempt_history(
    tmp_path: Path,
):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _planned_video_state(tmp_path, ports, engine)
    asset = _asset("character:lin:front", "original front prompt")
    state.shots[0].keyframes.reference_image_ids = [asset.id]
    state.reference_plan = _reference_plan()
    state.references = [asset]
    accepted = asyncio.run(engine.review_video(state, "shot_1"))
    review_calls = len(ports.video_reviewer.calls)
    invalidated = asyncio.run(engine.retry_reference(accepted.state, asset.id))
    assert invalidated.state.shots[0].keyframes is None
    assert invalidated.state.shots[0].plan is None

    with pytest.raises(ImageStageError, match="attempt is stale"):
        asyncio.run(engine.review_video(invalidated.state, "shot_1"))

    assert len(ports.video_reviewer.calls) == review_calls
    assert invalidated.state.shots[0].selected_attempt is None
    assert invalidated.state.shots[0].status == "needs_keyframes"


def test_legacy_attempt_without_attempt_plan_remains_reviewable(tmp_path: Path):
    legacy_plan = ShotPlan(prompt="legacy prompt", mode="t2v")
    legacy = ShotState(
        id="shot_1",
        scene_index=0,
        plan=legacy_plan,
        attempts=[
            VideoAttempt(
                attempt=1,
                clip="/tmp/legacy.mp4",
                technical_pass=True,
            )
        ],
        status="needs_video",
    )
    state = _stage_state(legacy)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())

    result = asyncio.run(engine.review_video(state, "shot_1"))

    assert result.state.shots[0].status == "accepted"
    assert result.state.shots[0].selected_attempt == 1
    assert result.state.shots[0].plan == legacy_plan
    assert result.state.shots[0].attempts[0].accepted is True


def test_starting_keyframes_preserves_legacy_attempt_history_but_deselects_it(
    tmp_path: Path,
):
    legacy = ShotState(
        id="shot_1",
        scene_index=0,
        plan=ShotPlan(prompt="legacy t2v", mode="t2v"),
        attempts=[_accepted_attempt()],
        selected_attempt=1,
        status="accepted",
    )
    state = _stage_state(legacy)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    original_attempts = copy.deepcopy(legacy.attempts)

    result = asyncio.run(engine.generate_keyframes(state, "shot_1", "first_only"))

    assert result.state.shots[0].attempts == original_attempts
    assert result.state.shots[0].attempts[0].accepted is True
    assert result.state.shots[0].selected_attempt is None
    assert result.state.shots[0].plan is None
    assert result.state.shots[0].status == "keyframes_reviewed"


def test_keyframe_review_exhaustion_checkpoints_every_attempt(tmp_path: Path):
    reviewer = FakeImageReviewer(
        _rejected(10, "bad first one"),
        _rejected(20, "bad first two"),
        _rejected(30, "bad first three"),
    )
    ports = _ports(tmp_path, reviewer=reviewer)
    store = ReloadingStore(tmp_path / "persistent-run")
    ports.store = store
    engine = WorkflowEngine(ports, StudioPolicy())
    state = _stage_state(ShotState(id="shot_1", scene_index=0))

    result = asyncio.run(engine.generate_keyframes(state, "shot_1", "first_only"))

    assert result.state.status == "paused"
    assert result.pause is not None
    assert result.pause.shot_id == "shot_1"
    assert result.pause.attempts == 3
    assert len(result.pause.attempt_history) == 3
    # Slot zero is the stage-start save; attempt checkpoints follow it.
    assert store.loaded[1].pause is not None
    assert store.loaded[1].pause.attempt_history[0]["attempt"] == 1
    assert store.loaded[2].pause is not None
    assert store.loaded[2].pause.attempt_history[1]["review"]["feedback"] == (
        "bad first two"
    )
    assert store.loaded[-1].pause == result.pause
    assert result.gate is not None
    assert result.gate.stage == "keyframes_reviewed"
    assert result.gate.pause is True


def test_failed_keyframe_retry_preserves_accepted_frames_and_video_selection(
    tmp_path: Path,
):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _planned_video_state(tmp_path, ports, engine)
    accepted = asyncio.run(engine.review_video(state, "shot_1"))
    original_keyframes = copy.deepcopy(accepted.state.shots[0].keyframes)
    original_plan = copy.deepcopy(accepted.state.shots[0].plan)
    original_attempts = copy.deepcopy(accepted.state.shots[0].attempts)
    ports.image_reviewer = FakeImageReviewer(
        _rejected(10, "new last one"),
        _rejected(20, "new last two"),
        _rejected(30, "new last three"),
    )

    result = asyncio.run(engine.retry_keyframe(accepted.state, "shot_1", "last"))

    assert result.state.status == "paused"
    assert result.state.shots[0].keyframes == original_keyframes
    assert result.state.shots[0].plan == original_plan
    assert result.state.shots[0].selected_attempt == 1
    assert result.state.shots[0].status == "accepted"
    assert result.state.shots[0].attempts == original_attempts
    assert result.pause is not None
    assert len(result.pause.attempt_history) == 3


def test_failed_full_regeneration_restores_frames_and_accepted_video(
    tmp_path: Path,
):
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _planned_video_state(tmp_path, ports, engine)
    accepted = asyncio.run(engine.review_video(state, "shot_1"))
    original_keyframes = copy.deepcopy(accepted.state.shots[0].keyframes)
    original_plan = copy.deepcopy(accepted.state.shots[0].plan)
    original_attempts = copy.deepcopy(accepted.state.shots[0].attempts)
    ports.image_reviewer = FakeImageReviewer(
        _accepted(),
        _rejected(10, "replacement last one"),
        _rejected(20, "replacement last two"),
        _rejected(30, "replacement last three"),
    )

    result = asyncio.run(
        engine.generate_keyframes(accepted.state, "shot_1", "first_last")
    )

    assert result.state.status == "paused"
    assert result.state.shots[0].keyframes == original_keyframes
    assert result.state.shots[0].plan == original_plan
    assert result.state.shots[0].selected_attempt == 1
    assert result.state.shots[0].status == "accepted"
    assert result.state.shots[0].attempts == original_attempts
    assert result.pause is not None
    assert result.pause.attempts == 3


def test_plan_after_keyframe_retry_ignores_stale_video_feedback(tmp_path: Path):
    ports = _ports(tmp_path)
    ports.video_reviewer = FakeVideoReviewer(
        ShotReview(
            accepted=False,
            score=30,
            needs_prompt_revision=True,
            prompt_feedback="obsolete video feedback",
        )
    )
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _planned_video_state(tmp_path, ports, engine)
    rejected = asyncio.run(engine.review_video(state, "shot_1"))
    retried = asyncio.run(engine.retry_keyframe(rejected.state, "shot_1", "last"))

    replanned = asyncio.run(engine.plan_shot(retried.state, "shot_1"))

    assert replanned.state.shots[0].plan is not None
    assert ports.shot_planner.calls[-1]["feedback"] is None


def test_retry_reference_invalidates_dependent_keyframes_and_video(tmp_path: Path):
    asset = _asset("character:lin:front", "original front prompt")
    shot = ShotState(id="shot_1", scene_index=0)
    shot.keyframes = _existing_keyframes(tmp_path, "shot_1")
    shot.keyframes.reference_image_ids = [asset.id]
    shot.plan = ShotPlan(prompt="stale video prompt", mode="i2v")
    shot.attempts = [_accepted_attempt()]
    shot.selected_attempt = 1
    shot.status = "accepted"
    state = _stage_state(shot)
    state.reference_plan = _reference_plan()
    state.references = [asset]
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    original_attempts = copy.deepcopy(shot.attempts)

    result = asyncio.run(engine.retry_reference(state, asset.id))

    invalidated = result.state.shots[0]
    assert invalidated.keyframes is None
    assert invalidated.plan is None
    assert invalidated.selected_attempt is None
    assert invalidated.status == "needs_keyframes"
    assert invalidated.attempts == original_attempts


def test_retrying_last_keyframe_invalidates_continuous_dependents(tmp_path: Path):
    predecessor = ShotState(id="shot_1", scene_index=0)
    predecessor.keyframes = _existing_keyframes(tmp_path, "shot_1")
    dependent = ShotState(
        id="shot_2", scene_index=0, continuity="continue_previous"
    )
    dependent.keyframes = KeyframeSet(
        mode="first_only",
        first_frame=predecessor.keyframes.last_frame,
        last_frame=None,
        first_source="previous",
        last_source="none",
    )
    dependent.plan = ShotPlan(prompt="stale continuous prompt", mode="i2v")
    dependent.attempts = [_accepted_attempt()]
    dependent.selected_attempt = 1
    dependent.status = "accepted"
    state = _stage_state(predecessor, dependent)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, AutoPolicy())

    result = asyncio.run(engine.retry_keyframe(state, "shot_1", "last"))

    assert result.state.shots[0].keyframes is not None
    invalidated = result.state.shots[1]
    assert invalidated.keyframes is None
    assert invalidated.plan is None
    assert invalidated.selected_attempt is None
    assert invalidated.status == "needs_keyframes"
    assert len(invalidated.attempts) == 1


def _previous_video_dependent(shot_id: str, first_frame: str) -> ShotState:
    dependent = ShotState(
        id=shot_id, scene_index=0, continuity="continue_previous"
    )
    dependent.keyframes = KeyframeSet(
        mode="first_only",
        first_frame=first_frame,
        last_frame=None,
        first_source="previous_video",
        last_source="none",
    )
    dependent.plan = ShotPlan(prompt=f"stale prompt {shot_id}", mode="i2v")
    dependent.attempts = [_accepted_attempt()]
    dependent.selected_attempt = 1
    dependent.status = "accepted"
    return dependent


def test_accepting_new_predecessor_attempt_invalidates_only_video_frame_users(
    tmp_path: Path,
):
    old_last = _write_frame(tmp_path / "fixtures" / "old-video-last.png")
    new_last = _write_frame(tmp_path / "fixtures" / "new-video-last.png")
    first = _accepted_attempt(attempt=1, clip="/tmp/first.mp4", last_frame=old_last)
    second = _accepted_attempt(attempt=2, clip="/tmp/second.mp4", last_frame=new_last)
    second.accepted = False
    predecessor = ShotState(
        id="shot_1",
        scene_index=0,
        keyframes=_existing_keyframes(tmp_path, "shot_1"),
        plan=copy.deepcopy(second.plan),
        attempts=[first, second],
        selected_attempt=1,
        status="accepted",
    )
    dependent = _previous_video_dependent("shot_2", old_last)
    recursive = _previous_video_dependent("shot_3", old_last)
    generated = ShotState(
        id="shot_4", scene_index=0, continuity="from_shot", from_shot="shot_1"
    )
    generated.keyframes = KeyframeSet(
        mode="first_last",
        first_frame=predecessor.keyframes.last_frame,
        last_frame=_write_frame(tmp_path / "fixtures" / "generated-dependent-last.png"),
        first_source="from_shot",
        last_source="generated",
    )
    generated.plan = ShotPlan(prompt="fixed generated plan", mode="i2v")
    generated.attempts = [_accepted_attempt()]
    generated.selected_attempt = 1
    generated.status = "accepted"
    original_generated = copy.deepcopy(generated)
    state = _stage_state(predecessor, dependent, recursive, generated)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())

    result = asyncio.run(engine.accept_video(state, "shot_1"))

    assert result.state.shots[0].selected_attempt == 2
    for invalidated in result.state.shots[1:3]:
        assert invalidated.keyframes is None
        assert invalidated.plan is None
        assert invalidated.selected_attempt is None
        assert invalidated.status == "needs_keyframes"
        assert len(invalidated.attempts) == 1
    assert result.state.shots[3] == original_generated


def test_replanning_predecessor_deselection_invalidates_video_frame_users(
    tmp_path: Path,
):
    old_last = _write_frame(tmp_path / "fixtures" / "old-video-last.png")
    predecessor = ShotState(id="shot_1", scene_index=0)
    predecessor.keyframes = _existing_keyframes(tmp_path, "shot_1")
    predecessor.plan = ShotPlan(prompt="old selected prompt", mode="i2v")
    predecessor.attempts = [_accepted_attempt(last_frame=old_last)]
    predecessor.selected_attempt = 1
    predecessor.status = "accepted"
    dependent = _previous_video_dependent("shot_2", old_last)
    state = _stage_state(predecessor, dependent)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())

    result = asyncio.run(engine.plan_shot(state, "shot_1"))

    assert result.state.shots[0].selected_attempt is None
    assert result.state.shots[1].keyframes is None
    assert result.state.shots[1].plan is None
    assert result.state.shots[1].selected_attempt is None
    assert result.state.shots[1].status == "needs_keyframes"


@pytest.mark.parametrize("command", ["generate_keyframes", "retry_keyframe"])
def test_first_only_predecessor_keyframe_change_invalidates_video_frame_users(
    tmp_path: Path, command: str
):
    old_last = _write_frame(tmp_path / "fixtures" / "old-video-last.png")
    predecessor = ShotState(id="shot_1", scene_index=0)
    predecessor.keyframes = _existing_keyframes(
        tmp_path, "shot_1", mode="first_only", with_last=False
    )
    predecessor.plan = ShotPlan(prompt="old selected prompt", mode="i2v")
    predecessor.attempts = [_accepted_attempt(last_frame=old_last)]
    predecessor.selected_attempt = 1
    predecessor.status = "accepted"
    dependent = _previous_video_dependent("shot_2", old_last)
    state = _stage_state(predecessor, dependent)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())

    if command == "generate_keyframes":
        result = asyncio.run(
            engine.generate_keyframes(state, "shot_1", "first_only")
        )
    else:
        result = asyncio.run(engine.retry_keyframe(state, "shot_1", "first"))

    assert result.state.shots[0].selected_attempt is None
    assert result.state.shots[1].keyframes is None
    assert result.state.shots[1].plan is None
    assert result.state.shots[1].selected_attempt is None
    assert result.state.shots[1].status == "needs_keyframes"


@pytest.mark.parametrize(
    ("max_retries", "expected_status"), [(2, "video_reviewed"), (0, "failed")]
)
def test_rejecting_rereview_deselection_invalidates_previous_video_dependents(
    tmp_path: Path, max_retries: int, expected_status: str
):
    old_last = _write_frame(tmp_path / "fixtures" / "old-video-last.png")
    attempt = _accepted_attempt(last_frame=old_last)
    predecessor = ShotState(
        id="shot_1",
        scene_index=0,
        keyframes=_existing_keyframes(
            tmp_path, "shot_1", mode="first_only", with_last=False
        ),
        plan=copy.deepcopy(attempt.plan),
        attempts=[attempt],
        selected_attempt=1,
        status="accepted",
    )
    dependent = _previous_video_dependent("shot_2", old_last)
    state = _stage_state(predecessor, dependent)
    ports = _ports(tmp_path)
    ports.max_retries = max_retries
    ports.video_reviewer = FakeVideoReviewer(ShotReview(accepted=False, score=20))
    engine = WorkflowEngine(ports, AutoPolicy())

    result = asyncio.run(engine.review_video(state, "shot_1"))

    assert result.state.shots[0].selected_attempt is None
    assert result.state.shots[0].status == expected_status
    assert result.state.shots[1].keyframes is None
    assert result.state.shots[1].plan is None
    assert result.state.shots[1].selected_attempt is None
    assert result.state.shots[1].status == "needs_keyframes"
    assert len(result.state.shots[1].attempts) == 1


def test_mix_accepts_a_legacy_selected_attempt_without_keyframes(tmp_path: Path):
    legacy = ShotState(
        id="shot_1",
        scene_index=0,
        plan=ShotPlan(prompt="legacy t2v", mode="t2v"),
        attempts=[_accepted_attempt()],
        selected_attempt=1,
        status="accepted",
    )
    state = _stage_state(legacy)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())

    result = asyncio.run(engine.mix(state))

    assert result.state.status == "complete"
    assert result.gate is None
    assert len(ports.mixer.calls) == 1
    assert ports.mixer.calls[0]["state"] is state
    assert ports.mixer.calls[0]["out_path"] == tmp_path / "master.mp4"
    assert (tmp_path / "master.mp4").read_bytes() == b"master"


def test_auto_policy_two_shot_fake_port_flow_reuses_frames_and_completes(
    tmp_path: Path,
):
    """A host-driven AutoPolicy run covers every stage with real engine code."""
    plan = _script_plan()
    plan.scenes[0].shots.append(
        PlanShot(
            id="shot_2",
            beat="Lin leaves",
            characters=["lin"],
            continuity="continue_previous",
        )
    )
    ports = _ports(tmp_path, scene_plan=plan)
    engine = WorkflowEngine(ports, AutoPolicy())

    async def run() -> WorkflowState:
        planned = await engine.plan_scene(
            WorkflowState(project_id="demo"), "A two-shot screenplay"
        )
        referenced = await engine.prepare_references(planned.state)
        assert referenced.gate is None
        state = referenced.state
        planned_shots = [
            (scene_index, shot)
            for scene_index, scene in enumerate(state.scene_plan.scenes)
            for shot in scene.shots
        ]
        for scene_index, planned_shot in planned_shots:
            current_shot = ShotState(
                **planned_shot.model_dump(), scene_index=scene_index
            )
            state.shots.append(current_shot)
            shot_id = current_shot.id
            keyframed = await engine.generate_keyframes(state, shot_id, "first_last")
            assert keyframed.gate is None
            prompted = await engine.plan_shot(keyframed.state, shot_id)
            generated = await engine.generate_video(prompted.state, shot_id)
            reviewed = await engine.review_video(generated.state, shot_id)
            assert reviewed.gate is None
            state = reviewed.state
        return (await engine.mix(state)).state

    state = asyncio.run(run())

    assert state.status == "complete"
    assert [shot.status for shot in state.shots] == ["accepted", "accepted"]
    assert [shot.selected_attempt for shot in state.shots] == [1, 1]
    assert len(ports.video_generator.calls) == 2
    assert len(ports.video_reviewer.calls) == 2
    first_request = ports.video_generator.calls[0]["plan"]
    second_request = ports.video_generator.calls[1]["plan"]
    assert first_request.first_frame == state.shots[0].keyframes.first_frame
    assert first_request.last_frame == state.shots[0].keyframes.last_frame
    assert second_request.first_frame == state.shots[0].keyframes.last_frame
    assert second_request.last_frame == state.shots[1].keyframes.last_frame
    assert state.shots[1].keyframes.first_source == "previous"
    assert len(ports.mixer.calls) == 1
    assert (tmp_path / "master.mp4").read_bytes() == b"master"


def test_prepare_references_skips_accepted_existing_assets(tmp_path: Path):
    plan = _reference_plan(second_view=True)
    ports = _ports(tmp_path, reference_plan=plan)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _state()
    state.reference_plan = plan
    state.references = [_asset("character:lin:front", "existing front")]

    result = asyncio.run(engine.prepare_references(state))

    assert [call["prompt"] for call in ports.image_generator.calls] == [
        "hero side portrait"
    ]
    assert [asset.id for asset in result.state.references] == [
        "character:lin:front",
        "character:lin:side",
    ]
    assert result.state.references[0].prompt == "existing front"


def test_reference_retry_uses_a_new_accepted_path_when_bytes_change(tmp_path: Path):
    other = io.BytesIO()
    Image.new("RGB", (12, 8), color="red").save(other, format="PNG")
    plan = ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="lin",
                views=[ReferenceImageSpec(id="front", prompt="hero portrait")],
            )
        ]
    )
    generator = FakeImageGenerator(PNG_BYTES, other.getvalue())
    ports = _ports(tmp_path, reference_plan=plan, generator=generator)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _state()
    state.reference_plan = plan

    first = asyncio.run(engine.prepare_references(state))
    first_path = first.state.references[0].path
    second = asyncio.run(engine.retry_reference(first.state, "character:lin:front"))
    second_path = second.state.references[0].path

    assert first_path != second_path
    assert Path(first_path).is_file()
    assert Path(second_path).is_file()
    assert Path(first_path).read_bytes() == PNG_BYTES
    assert Path(second_path).read_bytes() == other.getvalue()


def test_accepted_reference_prompt_excludes_review_feedback_but_keeps_attempt_history(
    tmp_path: Path,
):
    plan = _reference_plan()
    generator = FakeImageGenerator(PNG_BYTES, PNG_BYTES)
    reviewer = FakeImageReviewer(
        _rejected(40, "fix the coat"),
        _accepted(90),
    )
    ports = _ports(tmp_path, reference_plan=plan, generator=generator, reviewer=reviewer)
    engine = WorkflowEngine(ports, AutoPolicy())
    state = _state()
    state.reference_plan = plan

    result = asyncio.run(engine.prepare_references(state))
    asset = result.state.references[0]

    assert asset.prompt == "hero portrait"
    assert "Review feedback" not in asset.prompt
    assert all(
        "Review feedback" not in str(record.get("prompt", ""))
        for record in asset.attempts
    )


class RewritingImageReviewer(FakeImageReviewer):
    def __init__(self, *responses: Any) -> None:
        super().__init__(*responses)
        self.revisions: list[dict[str, Any]] = []

    async def revise_image_prompt(self, **kwargs: Any) -> str:
        self.revisions.append(kwargs)
        return f"revised: {kwargs['prompt']} [{kwargs['feedback']}]"


def test_rejected_reference_retry_uses_a_clean_rewritten_prompt(tmp_path: Path):
    reviewer = RewritingImageReviewer(
        _rejected(40, "fix the coat"),
        _accepted(90),
    )
    generator = FakeImageGenerator(PNG_BYTES, PNG_BYTES)
    ports = _ports(tmp_path, generator=generator, reviewer=reviewer)
    engine = WorkflowEngine(ports, AutoPolicy())

    result = asyncio.run(engine.prepare_references(_state()))

    assert [call["prompt"] for call in generator.calls] == [
        "hero portrait",
        "revised: hero portrait [fix the coat]",
    ]
    assert all("Review feedback" not in call["prompt"] for call in generator.calls)
    assert reviewer.revisions[0]["prompt"] == "hero portrait"
    assert reviewer.revisions[0]["feedback"] == "fix the coat"
    asset = result.state.references[0]
    assert asset.prompt == "revised: hero portrait [fix the coat]"
    assert asset.attempts[0]["prompt"] == "hero portrait"
    assert asset.attempts[1]["prompt"] == "revised: hero portrait [fix the coat]"


def test_keyframes_include_explicit_earlier_shot_position_reference(tmp_path: Path):
    frame = Path(_write_frame(tmp_path / "references" / "shot_1-first.png"))
    ports = _ports(tmp_path)
    ports.keyframe_planner = FakeKeyframePlanner(["shot:shot_1:first"])
    engine = WorkflowEngine(ports, StudioPolicy())
    state = _stage_state(
        ShotState(
            id="shot_2",
            scene_index=0,
            scene_reference_shots=["shot_1"],
        )
    )
    state.references = [
        ReferenceAsset(
            id="shot:shot_1:first",
            kind="scene",
            owner="shot_1",
            prompt="Position reference",
            path=str(frame),
            review=_accepted(),
            attempts=[],
        )
    ]

    result = asyncio.run(engine.generate_keyframes(state, "shot_2", "first_last"))

    keyframes = result.state.shots[0].keyframes
    assert keyframes is not None
    assert keyframes.reference_image_ids == ["shot:shot_1:first"]
    assert ports.image_generator.calls[0]["images"] == [frame]
    assert ports.image_generator.calls[1]["images"][0] == frame


def test_from_shot_first_last_accepts_accepted_video_last_frame(tmp_path: Path):
    video_last = _write_frame(tmp_path / "fixtures" / "accepted-last.png")
    predecessor = ShotState(
        id="shot_1",
        scene_index=0,
        status="accepted",
        selected_attempt=1,
        attempts=[_accepted_attempt(last_frame=video_last)],
    )
    current = ShotState(
        id="shot_2", scene_index=0, continuity="from_shot", from_shot="shot_1"
    )
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())
    state = _stage_state(predecessor, current)

    result = asyncio.run(engine.generate_keyframes(state, "shot_2", "first_last"))

    keyframes = result.state.shots[1].keyframes
    assert keyframes is not None
    assert keyframes.first_frame == video_last
    assert keyframes.first_source == "previous_video"
    assert keyframes.last_frame != video_last
    assert ports.keyframe_planner.calls[0]["first_frame_source"] == "previous_video"


def test_plan_shot_receives_all_previous_shots_not_only_nearest(tmp_path: Path):
    first = ShotState(id="shot_1", scene_index=0)
    first.keyframes = _existing_keyframes(tmp_path, "shot_1")
    first.plan = ShotPlan(prompt="first video prompt", mode="i2v")
    first.storyboard_prompt = "first storyboard prompt"
    second = ShotState(id="shot_2", scene_index=0)
    second.keyframes = _existing_keyframes(tmp_path, "shot_2")
    second.plan = ShotPlan(prompt="second video prompt", mode="i2v")
    second.storyboard_prompt = "second storyboard prompt"
    third = ShotState(id="shot_3", scene_index=0)
    third.keyframes = _existing_keyframes(tmp_path, "shot_3")
    state = _stage_state(first, second, third)
    ports = _ports(tmp_path)
    engine = WorkflowEngine(ports, StudioPolicy())

    asyncio.run(engine.plan_shot(state, "shot_3"))

    call = ports.shot_planner.calls[0]
    previous_shots = call["previous_shots"]
    assert [item["id"] for item in previous_shots] == ["shot_1", "shot_2"]
    assert [item["plan_prompt"] for item in previous_shots] == [
        "first video prompt",
        "second video prompt",
    ]
    assert call["previous"]["id"] == "shot_2"
