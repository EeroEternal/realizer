from __future__ import annotations

import asyncio
import importlib
import io
import json
from pathlib import Path

import pytest
from PIL import Image

import realizer.agent_film as agent_film_module
from realizer.agent_film import AgentFilmError, AgentFilmRunner
from realizer.config import Settings
from realizer.film_project import Shot as FilmShot
from realizer.film_references import (
    CharacterReferencePlan,
    ImageReview,
    KeyframePlan,
    ReferenceImageSpec,
    ReferencePlan,
    SceneReferencePlan,
)
from realizer.h3 import MockH3
from realizer.scene import PlanCharacter, PlanScene, PlanShot, ScriptPlan, ShotReview
from realizer.studio import ShotQualityReport
from realizer.workflow import AutoPolicy
from realizer.workflow.engine import WorkflowEngine
from realizer.world import (
    DirectorDecision,
    ShotPlan,
    StatePatch,
    WorldState,
)


def image_bytes(image_format: str = "PNG") -> bytes:
    output = io.BytesIO()
    Image.new("RGB", (12, 8), color="navy").save(output, format=image_format)
    return output.getvalue()


PNG_BYTES = image_bytes("PNG")
JPEG_BYTES = image_bytes("JPEG")


class FakeSeedream:
    def __init__(
        self,
        *responses: bytes | Exception,
        order: list[str] | None = None,
    ) -> None:
        self.calls: list[dict] = []
        self.responses = list(responses)
        self.order = order if order is not None else []

    async def generate(self, prompt, *, images=None, size=None):
        self.calls.append(
            {"prompt": prompt, "images": list(images or []), "size": size}
        )
        self.order.append("generate")
        if not self.responses:
            return PNG_BYTES
        response = self.responses[min(len(self.calls) - 1, len(self.responses) - 1)]
        if isinstance(response, Exception):
            raise response
        return response


class FakeDirector:
    name = "fake"

    def __init__(
        self,
        plan: ScriptPlan,
        reviews: list[ShotReview],
        *,
        reference_plan: ReferencePlan | None = None,
        image_reviews: list[ImageReview | Exception] | None = None,
        keyframe_reference_ids: list[str] | None = None,
        order: list[str] | None = None,
    ):
        self.plan = plan
        self.reviews = list(reviews)
        self.reference_plan = reference_plan
        self.image_reviews = list(image_reviews or [])
        self.keyframe_reference_ids = keyframe_reference_ids
        self.order = order if order is not None else []
        self.scene_calls = []
        self.reference_calls = []
        self.keyframe_calls = []
        self.plan_calls = []
        self.review_calls = []
        self.image_review_calls = []
        self.image_prompt_revisions = []

    async def plan_scene(self, script, *, constraints=None):
        self.order.append("plan_scene")
        self.scene_calls.append((script, constraints))
        return self.plan

    async def plan_references(self, plan):
        self.order.append("plan_references")
        self.reference_calls.append(plan)
        return self.reference_plan or _reference_plan(plan)

    async def plan_keyframes(
        self, *, shot, shot_context, references, first_frame_source
    ):
        self.order.append("plan_keyframes")
        self.keyframe_calls.append(
            {
                "shot": shot,
                "shot_context": shot_context,
                "references": references,
                "first_frame_source": first_frame_source,
            }
        )
        return KeyframePlan(
            first_frame_prompt=(
                f"first frame for {shot.id}"
                if first_frame_source == "generated"
                else None
            ),
            last_frame_prompt=f"last frame for {shot.id}",
            # Deliberately omit required anchors unless a test makes a selection.
            reference_image_ids=list(self.keyframe_reference_ids or []),
        )

    async def review_image(self, **kwargs):
        self.order.append("review_image")
        self.image_review_calls.append(kwargs)
        if self.image_reviews:
            review = self.image_reviews.pop(0)
            if isinstance(review, Exception):
                raise review
            return review
        return ImageReview(accepted=True, score=90)

    async def revise_image_prompt(self, *, prompt, feedback, kind, context=None):
        self.image_prompt_revisions.append(
            {
                "prompt": prompt,
                "feedback": feedback,
                "kind": kind,
                "context": context,
            }
        )
        return f"{prompt} [rewritten: {feedback}]"

    async def plan_shot(self, state, intent, *, context=None):
        self.order.append("plan_shot")
        self.plan_calls.append((state.model_copy(deep=True), intent, context))
        feedback = None
        if context:
            feedback = (context.get("shot_context") or {}).get("prompt_feedback")
        last = state.continuity.last_frame
        prompt = f"prompt for {intent}"
        if feedback:
            prompt += f" [{feedback}]"
        plan = ShotPlan(
            prompt=prompt,
            mode="i2v" if last else "t2v",
            hard_cut=False if last else True,
            duration=5,
            rationale="fake plan",
            first_frame=last,
        )
        return DirectorDecision(
            patch=StatePatch(narrative=f"after {intent}"),
            plan=plan,
            source="agent:fake",
            storyboard_prompt=f"storyboard: {intent}",
        )

    async def review_shot(self, **kwargs):
        self.review_calls.append(kwargs)
        if not self.reviews:
            raise AssertionError("no scripted review")
        return self.reviews.pop(0)


def _plan() -> ScriptPlan:
    return ScriptPlan(
        title="Test",
        characters=[
            PlanCharacter(
                id="wang_miao",
                name="王邈",
                gender="female",
                appearance="三十岁女性",
            )
        ],
        scenes=[
            PlanScene(
                heading="出租屋·夜",
                location="出租屋",
                time_of_day="夜",
                shots=[
                    PlanShot(
                        id="shot_1",
                        beat="看邮件",
                        characters=["wang_miao"],
                        duration=5,
                        continuity="hard_cut",
                        prompt_brief="王邈看裁员邮件",
                    ),
                    PlanShot(
                        id="shot_2",
                        beat="打电话",
                        characters=["wang_miao"],
                        duration=5,
                        continuity="continue_previous",
                        prompt_brief="王邈拨通电话",
                    ),
                    PlanShot(
                        id="shot_3",
                        beat="看招聘信息",
                        characters=["wang_miao"],
                        duration=5,
                        continuity="from_shot",
                        from_shot="shot_1",
                        prompt_brief="王邈回到电脑前看招聘信息",
                    ),
                ],
            )
        ],
    )


def _reference_plan(plan: ScriptPlan) -> ReferencePlan:
    return ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id=item.id,
                views=[
                    ReferenceImageSpec(
                        id="front",
                        prompt=f"{item.name or item.id} reference portrait",
                    )
                ],
            )
            for item in plan.characters
        ],
        scenes=[
            SceneReferencePlan(
                scene_index=index,
                images=[
                    ReferenceImageSpec(
                        id="wide",
                        prompt=f"{scene.heading or scene.location} reference",
                    )
                ],
            )
            for index, scene in enumerate(plan.scenes)
        ],
    )


def _single_shot_plan() -> ScriptPlan:
    plan = _plan()
    return ScriptPlan(
        title=plan.title,
        characters=plan.characters,
        scenes=[
            PlanScene(
                heading=plan.scenes[0].heading,
                location=plan.scenes[0].location,
                time_of_day=plan.scenes[0].time_of_day,
                shots=[plan.scenes[0].shots[0]],
            )
        ],
    )


def _settings(tmp_path: Path) -> Settings:
    return Settings(h3_provider="mock", data_dir=str(tmp_path / "cache"))


@pytest.fixture
def headless_media(monkeypatch: pytest.MonkeyPatch):
    """Make the ffmpeg-backed stages runnable without ffmpeg installed."""

    def fake_inspect(clip, *, name, contact_sheet_out=None, **kwargs):
        return ShotQualityReport(
            name=name,
            clip_path=str(clip),
            contact_sheet_path=(
                str(contact_sheet_out) if contact_sheet_out else None
            ),
            width=1280,
            height=720,
            video_duration_s=5.0,
            audio_duration_s=0.0,
            av_sync_drift_s=0.0,
            mean_luma=0.5,
            motion_score=0.25,
            seam_psnr_db=None,
            passed=True,
        )

    def fake_extract(clip, out):
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(JPEG_BYTES)
        return out

    def fake_mix(project, picks, out):
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mp4")
        return {"frames": 5 * 24}

    def fake_render(out, **kwargs):
        out = Path(out)
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_bytes(b"mp4")
        return out

    monkeypatch.setattr(agent_film_module, "inspect_clip", fake_inspect)
    monkeypatch.setattr(agent_film_module, "extract_last_frame", fake_extract)
    monkeypatch.setattr(agent_film_module, "mix", fake_mix)
    monkeypatch.setattr("realizer.h3.render_placeholder", fake_render)


def test_agent_film_runs_plan_generate_review_and_mix(
    tmp_path: Path, headless_media
):
    order: list[str] = []
    settings = _settings(tmp_path)
    director = FakeDirector(
        _plan(),
        [ShotReview(accepted=True, score=80) for _ in range(3)],
        order=order,
    )
    seedream = FakeSeedream(order=order)
    h3 = MockH3(settings, delay=0)
    out = tmp_path / "run"
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        seedream=seedream,
        max_retries=2,
        score_threshold=60,
        base_seed=7,
    )
    report = asyncio.run(runner.run("第一场：出租屋·夜。她看着邮件。"))
    assert report["status"] == "complete"
    assert (out / "master.mp4").is_file()
    assert (out / "scene_plan.json").is_file()
    assert len(report["shots"]) == 3
    assert all(shot["status"] == "accepted" for shot in report["shots"])
    assert report["shots"][0]["storyboard_prompt"] == "storyboard: 王邈看裁员邮件"
    assert report["shots"][0]["selected_attempt"] == 1
    assert len(director.plan_calls) == 3
    assert len(director.review_calls) == 3

    # Both keyframes are fixed before the first video prompt is planned.
    first_keyframe_plan = order.index("plan_keyframes")
    first_video_plan = order.index("plan_shot")
    assert order[first_keyframe_plan:first_video_plan].count("generate") == 2
    assert [call["first_frame_source"] for call in director.keyframe_calls] == [
        "generated",
        "previous",
        "from_shot",
    ]
    shot_records = report["shots"]
    keyframes = [shot["keyframes"] for shot in shot_records]
    assert keyframes[0]["first_source"] == "generated"
    assert keyframes[1]["first_source"] == "previous"
    assert keyframes[2]["first_source"] == "from_shot"
    assert keyframes[1]["first_frame"] == keyframes[0]["last_frame"]
    assert keyframes[2]["first_frame"] == keyframes[0]["last_frame"]
    assert all(item["last_source"] == "generated" for item in keyframes)

    # Every generated frame keeps its attempt history and accepted review.
    assert [attempt["frame"] for attempt in keyframes[0]["attempts"]] == [
        "first",
        "last",
    ]
    assert [attempt["frame"] for attempt in keyframes[1]["attempts"]] == ["last"]
    assert [attempt["frame"] for attempt in keyframes[2]["attempts"]] == ["last"]
    for item in keyframes:
        assert item["attempts"]
        assert all(attempt["review"]["accepted"] is True for attempt in item["attempts"])
        assert all(Path(attempt["image_path"]).is_file() for attempt in item["attempts"])

    references = report["references"]
    assert references["plan"]["characters"][0]["character_id"] == "wang_miao"
    assert [image["id"] for image in references["images"]] == [
        "character:wang_miao:front",
        "scene:0:wide",
    ]
    assert all(image["review"]["accepted"] is True for image in references["images"])
    assert all(image["attempts"] for image in references["images"])

    # Hard cuts generate first+last; continuous shots generate only last.
    assert len([call for call in seedream.calls if "shot_1" in call["prompt"]]) == 2
    shot_2_prompts = [
        call["prompt"] for call in seedream.calls if "shot_2" in call["prompt"]
    ]
    shot_3_prompts = [
        call["prompt"] for call in seedream.calls if "shot_3" in call["prompt"]
    ]
    assert len(shot_2_prompts) == 1
    assert "last frame for shot_2" in shot_2_prompts[0]
    assert "参考图信息" not in shot_2_prompts[0]
    assert len(shot_3_prompts) == 1
    assert "last frame for shot_3" in shot_3_prompts[0]
    assert "参考图信息" not in shot_3_prompts[0]

    for shot, (_state, _intent, context) in zip(
        shot_records, director.plan_calls, strict=True
    ):
        plan = shot["plan"]
        assert plan["mode"] == "i2v"
        assert plan["first_frame"] == shot["keyframes"]["first_frame"]
        assert plan["last_frame"] == shot["keyframes"]["last_frame"]
        assert shot["effective_video_mode"] == "fl2va"
        assert context["keyframe_paths"] == [
            plan["first_frame"],
            plan["last_frame"],
        ]
        assert all(Path(path).is_file() for path in context["keyframe_paths"])
        assert context["shot_context"]["effective_video_mode"] == "fl2va"

    # The video backend receives the same fixed first and last keyframes.
    video_plans = [task["plan"] for task in h3._tasks.values()]
    assert len(video_plans) == 3
    for video_plan, shot in zip(video_plans, shot_records, strict=True):
        assert video_plan.mode == "i2v"
        assert video_plan.first_frame == shot["keyframes"]["first_frame"]
        assert video_plan.last_frame == shot["keyframes"]["last_frame"]

    first_frame = keyframes[0]["last_frame"]
    # continue_previous and from_shot both resolve to shot 1's generated last.
    assert director.plan_calls[1][0].continuity.last_frame == first_frame
    assert director.plan_calls[2][0].continuity.last_frame == first_frame
    assert Path(first_frame).is_file()
    assert (out / "shot-001" / "attempt-01.mp4").is_file()
    assert (out / "shot-001" / "selected-last.jpg").is_file()

    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "complete"
    assert saved["shots"][2]["selected"]["plan"]["prompt"].startswith(
        "prompt for 王邈回到电脑前"
    )
    asyncio.run(h3.aclose())


def test_agent_film_preserves_world_lifecycle_across_shots(
    tmp_path: Path, headless_media
):
    out = tmp_path / "run"
    settings = _settings(tmp_path)
    plan = _plan()
    plan.scenes[0].style = "scene-style"
    director = FakeDirector(
        plan, [ShotReview(accepted=True, score=80) for _ in range(3)]
    )
    h3 = MockH3(settings, delay=0)
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        seedream=FakeSeedream(),
        style="cli-override",
    )

    report = asyncio.run(runner.run("她看着邮件。"))

    assert report["status"] == "complete"
    worlds = [call[0] for call in director.plan_calls]
    assert [world.narrative for world in worlds] == [
        "",
        "after 王邈看裁员邮件",
        "after 王邈拨通电话",
    ]
    assert [world.continuity.style for world in worlds] == [
        "cli-override",
        "cli-override",
        "cli-override",
    ]
    first_generated_last = report["shots"][0]["keyframes"]["last_frame"]
    assert [world.continuity.last_frame for world in worlds] == [
        None,
        first_generated_last,
        first_generated_last,
    ]
    first_clip = str(out / "shot-001" / "attempt-01.mp4")
    assert [world.continuity.last_clip for world in worlds] == [
        None,
        first_clip,
        first_clip,
    ]
    asyncio.run(h3.aclose())


def test_agent_film_does_not_publish_complete_before_master_validation(
    tmp_path: Path, headless_media, monkeypatch: pytest.MonkeyPatch
):
    out = tmp_path / "run"
    settings = _settings(tmp_path)
    director = FakeDirector(
        _single_shot_plan(), [ShotReview(accepted=True, score=80)]
    )
    h3 = MockH3(settings, delay=0)
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        seedream=FakeSeedream(),
    )
    inspect = agent_film_module.inspect_clip
    statuses_during_inspection: list[str] = []

    def observing_inspect(clip, *, name, **kwargs):
        if name == "master":
            saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
            statuses_during_inspection.append(saved["status"])
        return inspect(clip, name=name, **kwargs)

    monkeypatch.setattr(agent_film_module, "inspect_clip", observing_inspect)
    report = asyncio.run(runner.run("她看着邮件。"))

    assert statuses_during_inspection == ["running"]
    assert report["status"] == "complete"
    asyncio.run(h3.aclose())


def test_agent_film_preserves_project_service_compatibility_imports():
    # ProjectService's legacy generation/review path imports these helpers
    # directly even though automation now uses the shared engine adapters.
    project_service = importlib.import_module("realizer.project_service")

    assert project_service.AgentFilmRunner is AgentFilmRunner
    assert project_service._create_task is agent_film_module._create_task
    assert project_service._review_policy is agent_film_module._review_policy
    assert project_service._technical_pass is agent_film_module._technical_pass
    assert project_service._technical_payload is agent_film_module._technical_payload


def test_agent_film_uses_shared_engine_for_every_stage(
    tmp_path: Path, headless_media, monkeypatch: pytest.MonkeyPatch
):
    calls: list[str] = []
    policies: list[object] = []
    original_init = WorkflowEngine.__init__

    def recording_init(self, ports, policy):
        policies.append(policy)
        original_init(self, ports, policy)

    monkeypatch.setattr(WorkflowEngine, "__init__", recording_init)
    stage_names = [
        "plan_scene",
        "prepare_references",
        "generate_keyframes",
        "plan_shot",
        "generate_video",
        "review_video",
        "mix",
    ]
    for name in stage_names:
        original = getattr(WorkflowEngine, name)

        async def recording_stage(
            self, *args, _name=name, _original=original, **kwargs
        ):
            calls.append(_name)
            return await _original(self, *args, **kwargs)

        monkeypatch.setattr(WorkflowEngine, name, recording_stage)

    settings = _settings(tmp_path)
    director = FakeDirector(
        _single_shot_plan(), [ShotReview(accepted=True, score=80)]
    )
    h3 = MockH3(settings, delay=0)
    runner = AgentFilmRunner(
        settings,
        tmp_path / "run",
        director=director,
        h3=h3,
        seedream=FakeSeedream(),
    )

    report = asyncio.run(runner.run("她看着邮件。"))

    assert report["status"] == "complete"
    assert calls == stage_names
    assert len(policies) == 1
    assert isinstance(policies[0], AutoPolicy)
    asyncio.run(h3.aclose())


def test_agent_film_retries_with_prompt_feedback(
    tmp_path: Path, headless_media
):
    settings = _settings(tmp_path)
    director = FakeDirector(
        _plan(),
        [
            ShotReview(
                accepted=False,
                score=40,
                issues=["camera is wrong"],
                needs_prompt_revision=True,
                prompt_feedback="push the camera in more slowly",
            ),
            ShotReview(accepted=True, score=85),
        ],
    )
    # Only one shot is needed for this retry test.
    director.plan = ScriptPlan(
        title="Test",
        characters=director.plan.characters,
        scenes=[
            PlanScene(
                heading="出租屋·夜",
                location="出租屋",
                shots=[director.plan.scenes[0].shots[0]],
            )
        ],
    )
    h3 = MockH3(settings, delay=0)
    seedream = FakeSeedream()
    out = tmp_path / "run"
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        seedream=seedream,
        max_retries=2,
        score_threshold=60,
        base_seed=7,
    )
    report = asyncio.run(runner.run("她看着邮件。"))
    assert report["status"] == "complete"
    attempts = report["shots"][0]["attempts"]
    assert len(attempts) == 2
    assert attempts[0]["accepted"] is False
    assert attempts[1]["accepted"] is True
    assert len(director.plan_calls) == 2
    assert "push the camera in more slowly" in director.plan_calls[1][2]["shot_context"][
        "prompt_feedback"
    ]
    assert "push the camera in more slowly" in attempts[1]["prompt_feedback"]
    assert report["shots"][0]["selected_attempt"] == 2

    expected_call_keys = {
        "video_path",
        "shot_context",
        "plan_prompt",
        "storyboard_prompt",
        "technical",
        "contact_sheet",
        "first_frame",
        "policy",
        "attempt",
    }
    for index, (call, attempt) in enumerate(
        zip(director.review_calls, attempts, strict=True)
    ):
        expected_feedback = (
            None if index == 0 else "push the camera in more slowly"
        )
        assert set(call) == expected_call_keys
        assert call["video_path"] == Path(attempt["clip"])
        assert call["shot_context"] == director.plan_calls[index][2]["shot_context"]
        assert call["shot_context"]["first_frame"] == attempt["plan"]["first_frame"]
        assert call["shot_context"]["last_frame"] == attempt["plan"]["last_frame"]
        assert call["shot_context"]["prompt_feedback"] == expected_feedback
        assert call["plan_prompt"] == attempt["plan"]["prompt"]
        assert call["storyboard_prompt"] == attempt["storyboard_prompt"]
        assert call["technical"] == attempt["technical"]
        assert call["contact_sheet"] == Path(attempt["contact_sheet"])
        assert call["first_frame"] == Path(attempt["plan"]["first_frame"])
        assert call["attempt"] == attempt["attempt"]

    # Prompt revision re-plans video only; it never regenerates either keyframe.
    assert len(director.keyframe_calls) == 1
    assert len(seedream.calls) == 4  # two references + first/last keyframes
    first_frame = attempts[0]["plan"]["first_frame"]
    last_frame = attempts[0]["plan"]["last_frame"]
    assert attempts[1]["plan"]["first_frame"] == first_frame
    assert attempts[1]["plan"]["last_frame"] == last_frame
    assert director.plan_calls[0][2]["keyframe_paths"] == [first_frame, last_frame]
    assert director.plan_calls[1][2]["keyframe_paths"] == [first_frame, last_frame]
    assert Path(first_frame).read_bytes() == PNG_BYTES
    assert Path(last_frame).read_bytes() == PNG_BYTES
    asyncio.run(h3.aclose())


def test_agent_film_intermediate_shot_reports_keep_legacy_shape(
    tmp_path: Path, headless_media
):
    out = tmp_path / "run"
    snapshots: list[dict] = []

    def observe():
        saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
        snapshots.append(saved["shots"][0])

    class ObservingDirector(FakeDirector):
        async def plan_keyframes(self, **kwargs):
            observe()
            return await super().plan_keyframes(**kwargs)

        async def plan_shot(self, state, intent, *, context=None):
            observe()
            return await super().plan_shot(state, intent, context=context)

        async def review_shot(self, **kwargs):
            observe()
            return await super().review_shot(**kwargs)

    settings = _settings(tmp_path)
    director = ObservingDirector(
        _single_shot_plan(),
        [
            ShotReview(
                accepted=False,
                score=40,
                issues=["camera"],
                needs_prompt_revision=True,
                prompt_feedback="slower",
            ),
            ShotReview(accepted=True, score=85),
        ],
    )
    h3 = MockH3(settings, delay=0)
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        seedream=FakeSeedream(),
    )

    report = asyncio.run(runner.run("她看着邮件。"))

    assert len(snapshots) == 5
    assert all(shot["status"] == "planning" for shot in snapshots)
    assert all(shot["effective_video_mode"] == "fl2va" for shot in snapshots)
    assert all("selected_attempt" not in shot for shot in snapshots)
    assert all("selected" not in shot for shot in snapshots)
    assert report["shots"][0]["status"] == "accepted"
    assert report["shots"][0]["selected_attempt"] == 2
    assert report["shots"][0]["selected"]["attempt"] == 2
    asyncio.run(h3.aclose())


def test_agent_film_stops_after_max_retries(
    tmp_path: Path, headless_media
):
    settings = _settings(tmp_path)
    director = FakeDirector(
        _plan(),
        [
            ShotReview(accepted=False, score=40, issues=["still wrong"]),
            ShotReview(accepted=False, score=40, issues=["still wrong"]),
        ],
    )
    director.plan = ScriptPlan(
        title="Test",
        characters=director.plan.characters,
        scenes=[
            PlanScene(
                heading="出租屋·夜",
                location="出租屋",
                shots=[director.plan.scenes[0].shots[0]],
            )
        ],
    )
    h3 = MockH3(settings, delay=0)
    out = tmp_path / "run"
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        seedream=FakeSeedream(),
        max_retries=1,
        score_threshold=60,
        base_seed=7,
    )
    with pytest.raises(AgentFilmError, match="no accepted take"):
        asyncio.run(runner.run("她看着邮件。"))
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["shots"][0]["status"] == "failed"
    assert report["shots"][0]["effective_video_mode"] == "fl2va"
    assert "selected_attempt" not in report["shots"][0]
    assert "selected" not in report["shots"][0]
    assert len(report["shots"][0]["attempts"]) == 2
    assert not (out / "master.mp4").exists()
    asyncio.run(h3.aclose())


def test_agent_film_builds_sound_project_with_dialogue_and_voices(tmp_path: Path):
    settings = _settings(tmp_path)
    plan = _plan()
    plan.scenes[0].shots[0].dialogue = ["王邈：你好。"]
    runner = AgentFilmRunner(
        settings,
        tmp_path / "run",
        sound=True,
        music="warm",
    )
    film = runner._build_film(
        plan,
        [FilmShot(prompt="prompt", duration=5, original_db=0) for _ in plan.scenes[0].shots],
        with_sound=True,
    )
    assert "wang_miao" in film.actors
    assert film.sound.music == "warm"
    assert film.sound.voices["wang_miao"] == 0
    assert len(film.shots[0].dialogue) == 1
    line = film.shots[0].dialogue[0]
    assert line.actor == "wang_miao"
    assert line.text == "你好。"
    assert line.start == 0.3
    assert film.export_dialogue is True
    assert film.duck_music is True


def test_agent_film_performance_is_passed_to_review(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, headless_media
):
    settings = _settings(tmp_path)
    director = FakeDirector(
        _plan(),
        [ShotReview(accepted=True, score=80) for _ in range(3)],
    )
    h3 = MockH3(settings, delay=0)
    model = tmp_path / "face.task"
    model.write_text("model", encoding="utf-8")
    seen: list[tuple[Path, Path]] = []

    def fake_analyze(video: Path, face_model: Path):
        seen.append((Path(video), Path(face_model)))
        return {"status": "ok", "samples": [], "motion": {}, "lip_timing": {"status": "no_dialogue"}}

    monkeypatch.setattr(agent_film_module, "analyze_performance", fake_analyze)
    runner = AgentFilmRunner(
        settings,
        tmp_path / "run",
        director=director,
        h3=h3,
        seedream=FakeSeedream(),
        max_retries=2,
        score_threshold=60,
        base_seed=7,
        performance=True,
        performance_model=model,
    )
    report = asyncio.run(runner.run("第一场：出租屋·夜。她看着邮件。"))
    assert report["status"] == "complete"
    assert len(seen) == 3
    assert report["shots"][0]["attempts"][0]["performance"]["status"] == "ok"
    assert director.review_calls[0]["shot_context"]["performance"]["status"] == "ok"
    asyncio.run(h3.aclose())


def test_agent_film_prepares_references_before_shot_planning(
    tmp_path: Path, headless_media
):
    order: list[str] = []
    settings = _settings(tmp_path)
    director = FakeDirector(
        _single_shot_plan(),
        [ShotReview(accepted=True, score=80)],
        image_reviews=[
            ImageReview(accepted=False, score=40, feedback="face shape differs"),
            ImageReview(accepted=True, score=88),
            ImageReview(accepted=True, score=88),
        ],
        order=order,
    )
    seedream = FakeSeedream(order=order)
    h3 = MockH3(settings, delay=0)
    out = tmp_path / "run"
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        seedream=seedream,
        max_retries=2,
        score_threshold=60,
        base_seed=7,
    )
    report = asyncio.run(runner.run("第一场：出租屋·夜。她看着邮件。"))

    assert report["status"] == "complete"
    # The visual anchors exist before any shot prompt is planned.
    assert order.index("plan_scene") < order.index("plan_references")
    assert order.index("plan_references") < order.index("generate")
    assert order.index("generate") < order.index("plan_keyframes")
    assert order.index("plan_keyframes") < order.index("plan_shot")
    assert len(seedream.calls) == 5  # three reference attempts + two keyframes
    assert all(call["size"] is None for call in seedream.calls[:3])
    assert all(call["size"] == "1344x768" for call in seedream.calls[3:])
    assert len(director.plan_calls) == 1

    references = report["references"]
    assert references["plan"]["characters"][0]["character_id"] == "wang_miao"
    assert references["plan"]["scenes"][0]["scene_index"] == 0
    assert [image["id"] for image in references["images"]] == [
        "character:wang_miao:front",
        "scene:0:wide",
    ]
    first = references["images"][0]
    assert first["review"]["accepted"] is True
    assert len(first["attempts"]) == 2
    assert first["attempts"][0]["review"]["accepted"] is False
    assert "face shape differs" in first["attempts"][1]["prompt"]
    assert all(Path(image["path"]).is_file() for image in references["images"])
    assert (out / "master.mp4").is_file()
    asyncio.run(h3.aclose())


def test_agent_film_pauses_after_three_rejected_references(tmp_path: Path):
    settings = _settings(tmp_path)
    director = FakeDirector(
        _single_shot_plan(),
        [ShotReview(accepted=True, score=80)],
        image_reviews=[
            ImageReview(
                accepted=False,
                score=30,
                issues=["wrong face"],
                feedback="fix the face",
            )
            for _ in range(3)
        ],
    )
    seedream = FakeSeedream()
    h3 = MockH3(settings, delay=0)
    out = tmp_path / "run"
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        seedream=seedream,
        max_retries=2,
        score_threshold=60,
        base_seed=7,
    )
    report = asyncio.run(runner.run("第一场：出租屋·夜。她看着邮件。"))

    assert report["status"] == "paused"
    pause = report["pause"]
    assert pause["stage"] == "reference"
    assert pause["owner"] == "character:wang_miao:front"
    assert pause["image_id"] == "character:wang_miao:front"
    assert pause["attempts"] == 3
    assert pause["review"]["accepted"] is False
    assert pause["error"]
    assert not (out / "master.mp4").exists()
    assert len(seedream.calls) == 3
    assert len(director.image_review_calls) == 3
    assert director.plan_calls == []

    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "paused"
    assert saved["pause"]["owner"] == "character:wang_miao:front"
    assert saved["references"]["plan"]["characters"][0]["character_id"] == "wang_miao"
    assert saved["references"]["images"] == []
    asyncio.run(h3.aclose())


def test_agent_film_pauses_at_last_keyframe_without_master_or_mix(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    settings = _settings(tmp_path)
    director = FakeDirector(
        _single_shot_plan(),
        [ShotReview(accepted=True, score=80)],
        image_reviews=[
            ImageReview(accepted=True, score=90),  # character reference
            ImageReview(accepted=True, score=90),  # scene reference
            ImageReview(accepted=True, score=90),  # first keyframe
            *[
                ImageReview(
                    accepted=False,
                    score=30,
                    issues=["framing is wrong"],
                    feedback="keep the framing of the first frame",
                )
                for _ in range(3)
            ],
        ],
    )
    seedream = FakeSeedream()
    h3 = MockH3(settings, delay=0)
    mix_calls: list[Path] = []

    def fake_mix(project, picks, out):
        mix_calls.append(Path(out))
        return {"frames": 5 * 24}

    monkeypatch.setattr(agent_film_module, "mix", fake_mix)
    out = tmp_path / "run"
    runner = AgentFilmRunner(
        settings,
        out,
        director=director,
        h3=h3,
        seedream=seedream,
        max_retries=2,
        score_threshold=60,
        base_seed=7,
    )
    report = asyncio.run(runner.run("第一场：出租屋·夜。她看着邮件。"))

    assert report["status"] == "paused"
    pause = report["pause"]
    assert pause["stage"] == "last_frame"
    assert pause["shot_id"] == "shot_1"
    assert pause["owner"] == "shot_1"
    assert pause["attempts"] == 3
    assert pause["review"]["accepted"] is False
    assert pause["review"]["issues"] == ["framing is wrong"]
    assert pause["error"]
    assert mix_calls == []
    assert not (out / "master.mp4").exists()
    # The paused keyframe stage stops before any video prompt or generation.
    assert director.plan_calls == []
    assert len([call for call in seedream.calls if "shot_1" in call["prompt"]]) == 4

    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved["status"] == "paused"
    assert saved["pause"] == pause
    assert saved["references"]["images"]
    assert saved["shots"][0]["status"] == "failed"
    assert saved["shots"][0]["effective_video_mode"] == "fl2va"
    assert "selected_attempt" not in saved["shots"][0]
    assert "selected" not in saved["shots"][0]
    partial = saved["shots"][0]["keyframes"]
    assert partial["first_frame"] is not None
    assert partial["last_frame"] is None
    assert [record["frame"] for record in partial["attempts"]] == [
        "first",
        "last",
        "last",
        "last",
    ]
    assert len(pause["attempt_history"]) == 4
    assert pause["error"]
    asyncio.run(h3.aclose())


def test_agent_film_cli_exit_code_tracks_report_status(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str]
):
    script = tmp_path / "script.txt"
    script.write_text("第一场：出租屋·夜。她看着邮件。", encoding="utf-8")

    class FakeSettings:
        @staticmethod
        def from_env():
            return _settings(tmp_path)

    class FakeRunner:
        report: dict

        def __init__(self, *args, **kwargs):
            pass

        async def run(self, script, *, title=None):
            return dict(FakeRunner.report)

    monkeypatch.setattr(agent_film_module, "Settings", FakeSettings)
    monkeypatch.setattr(agent_film_module, "AgentFilmRunner", FakeRunner)

    FakeRunner.report = {
        "status": "paused",
        "shots": [],
        "pause": {
            "stage": "reference",
            "owner": "character:wang_miao:front",
            "attempts": 3,
            "review": {"accepted": False},
        },
    }
    assert (
        agent_film_module.main(
            [str(script), "--out", str(tmp_path / "paused-run")]
        )
        == 1
    )
    paused_output = capsys.readouterr().out
    assert "status: paused" in paused_output
    assert (
        "pause: stage=reference owner=character:wang_miao:front attempts=3"
        in paused_output
    )
    assert "master:" not in paused_output

    FakeRunner.report = {"status": "failed", "shots": [], "error": "boom"}
    assert (
        agent_film_module.main(
            [str(script), "--out", str(tmp_path / "failed-run")]
        )
        == 1
    )
    failed_output = capsys.readouterr().out
    assert "status: failed" in failed_output
    assert "master:" not in failed_output

    FakeRunner.report = {"status": "complete", "shots": []}
    assert (
        agent_film_module.main(
            [str(script), "--out", str(tmp_path / "complete-run")]
        )
        == 0
    )
    complete_output = capsys.readouterr().out
    assert "status: complete" in complete_output
    assert f"master: {tmp_path / 'complete-run' / 'master.mp4'}" in complete_output


def test_agent_film_cli_forwards_existing_runner_flags(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch
):
    script = tmp_path / "script.txt"
    script.write_text("她看着邮件。", encoding="utf-8")
    captured = {}

    class FakeSettings:
        @staticmethod
        def from_env():
            return _settings(tmp_path)

    class FakeRunner:
        def __init__(self, settings, out, **kwargs):
            captured["settings"] = settings
            captured["out"] = out
            captured["kwargs"] = kwargs

        async def run(self, script, *, title=None):
            captured["script"] = script
            captured["title"] = title
            return {"status": "complete", "shots": []}

    monkeypatch.setattr(agent_film_module, "Settings", FakeSettings)
    monkeypatch.setattr(agent_film_module, "AgentFilmRunner", FakeRunner)
    model = tmp_path / "face.task"
    out = tmp_path / "run"

    assert agent_film_module.main(
        [
            str(script),
            "--out",
            str(out),
            "--provider",
            "sand",
            "--retries",
            "4",
            "--score",
            "72.5",
            "--seed",
            "19",
            "--max-shots",
            "3",
            "--style",
            "noir",
            "--title",
            "Feature",
            "--sound",
            "--music",
            "warm",
            "--performance",
            "--performance-model",
            str(model),
        ]
    ) == 0

    assert captured["settings"].h3_provider == "sand"
    assert captured["out"] == out
    assert captured["script"] == "她看着邮件。"
    assert captured["title"] == "Feature"
    assert captured["kwargs"] == {
        "max_retries": 4,
        "score_threshold": 72.5,
        "base_seed": 19,
        "max_shots": 3,
        "style": "noir",
        "sound": True,
        "music": "warm",
        "performance": True,
        "performance_model": model,
    }


def test_agent_film_curates_per_shot_catalog_and_excludes_irrelevant_assets(
    tmp_path: Path, headless_media
):
    settings = _settings(tmp_path)
    plan = _single_shot_plan()
    plan.characters.append(
        PlanCharacter(id="lin", name="林", appearance="off-screen character")
    )
    plan.scenes.append(
        PlanScene(
            heading="办公室·日",
            location="办公室",
            shots=[
                PlanShot(
                    id="shot_2",
                    beat="王邈走进办公室",
                    characters=["wang_miao"],
                    continuity="hard_cut",
                )
            ],
        )
    )
    director = FakeDirector(
        plan, [ShotReview(accepted=True, score=80) for _ in range(2)]
    )
    seedream = FakeSeedream()
    h3 = MockH3(settings, delay=0)
    runner = AgentFilmRunner(
        settings,
        tmp_path / "run",
        director=director,
        h3=h3,
        seedream=seedream,
    )
    report = asyncio.run(runner.run("她看着邮件，然后走进办公室。"))

    assert report["status"] == "complete"
    # Planning still receives the global catalog; generation receives only the
    # deduplicated per-shot relevant subset.
    assert [item["id"] for item in director.keyframe_calls[0]["references"]] == [
        "character:wang_miao:front",
        "character:lin:front",
        "scene:0:wide",
        "scene:1:wide",
    ]
    image_by_id = {
        item["id"]: item["path"] for item in report["references"]["images"]
    }
    for index, selected_ids in enumerate(
        [
            ["character:wang_miao:front", "scene:0:wide"],
            ["character:wang_miao:front", "scene:1:wide"],
        ]
    ):
        shot_id = f"shot_{index + 1}"
        keyframes = report["shots"][index]["keyframes"]
        assert keyframes["reference_image_ids"] == selected_ids
        selected_paths = [image_by_id[image_id] for image_id in selected_ids]
        generations = [call for call in seedream.calls if shot_id in call["prompt"]]
        assert len(generations) == 2
        assert [str(path) for path in generations[0]["images"]] == selected_paths
        assert [str(path) for path in generations[1]["images"]] == [
            *selected_paths,
            keyframes["first_frame"],
        ]
        reviews = [
            call
            for call in director.image_review_calls
            if call["context"].get("shot_id") == shot_id
        ]
        assert [str(path) for path in reviews[0]["references"]] == selected_paths
        assert [str(path) for path in reviews[1]["references"]] == [
            *selected_paths,
            keyframes["first_frame"],
        ]
    asyncio.run(h3.aclose())


def test_agent_film_keeps_agent_selected_offscreen_reference(
    tmp_path: Path, headless_media
):
    plan = _single_shot_plan()
    plan.characters.append(
        PlanCharacter(id="lin", name="林", appearance="continuity photograph")
    )
    director = FakeDirector(
        plan,
        [ShotReview(accepted=True, score=80)],
        keyframe_reference_ids=["character:lin:front"],
    )
    seedream = FakeSeedream()
    h3 = MockH3(_settings(tmp_path), delay=0)
    runner = AgentFilmRunner(
        _settings(tmp_path),
        tmp_path / "run",
        director=director,
        h3=h3,
        seedream=seedream,
    )

    report = asyncio.run(runner.run("她看着邮件中的照片。"))

    selected = report["shots"][0]["keyframes"]["reference_image_ids"]
    assert set(selected) == {
        "character:lin:front",
        "character:wang_miao:front",
        "scene:0:wide",
    }
    assert len(selected) == 3
    generations = [call for call in seedream.calls if "shot_1" in call["prompt"]]
    assert len(generations[0]["images"]) == 3
    assert len(generations[1]["images"]) == 4  # three selected refs + first frame
    asyncio.run(h3.aclose())


def test_agent_film_pauses_when_continuous_first_frame_is_missing(
    tmp_path: Path, headless_media
):
    plan = _single_shot_plan()
    plan.scenes[0].shots[0].continuity = "continue_previous"
    director = FakeDirector(plan, [ShotReview(accepted=True, score=80)])
    seedream = FakeSeedream()
    h3 = MockH3(_settings(tmp_path), delay=0)
    runner = AgentFilmRunner(
        _settings(tmp_path),
        tmp_path / "run",
        director=director,
        h3=h3,
        seedream=seedream,
    )
    report = asyncio.run(runner.run("她看着邮件。"))

    assert report["status"] == "paused"
    assert report["pause"]["stage"] == "first_frame"
    assert report["pause"]["shot_id"] == "shot_1"
    assert director.keyframe_calls == []
    assert director.plan_calls == []
    # Only the character/scene references were generated; no replacement first.
    assert len(seedream.calls) == 2
    assert all("shot_1" not in call["prompt"] for call in seedream.calls)
    assert not (tmp_path / "run" / "master.mp4").exists()
    asyncio.run(h3.aclose())


def test_agent_film_image_context_contains_full_relevant_character_and_scene_data(
    tmp_path: Path, headless_media
):
    plan = _single_shot_plan()
    plan.characters[0].costume = "深蓝色旧大衣"
    plan.scenes[0].weather = "雷雨"
    plan.scenes[0].objects = ["旧电脑", "台灯"]
    director = FakeDirector(plan, [ShotReview(accepted=True, score=80)])
    h3 = MockH3(_settings(tmp_path), delay=0)
    runner = AgentFilmRunner(
        _settings(tmp_path),
        tmp_path / "run",
        director=director,
        h3=h3,
        seedream=FakeSeedream(),
    )

    report = asyncio.run(runner.run("她看着邮件。"))

    assert report["status"] == "complete"
    expected_character = plan.characters[0].model_dump(mode="json")
    expected_scene = plan.scenes[0].model_dump(mode="json")
    keyframe_context = director.keyframe_calls[0]["shot_context"]
    assert keyframe_context["character_details"] == [expected_character]
    assert keyframe_context["scene"] == expected_scene
    reference_reviews = director.image_review_calls[:2]
    assert reference_reviews[0]["context"]["character"] == expected_character
    assert reference_reviews[1]["context"]["scene"] == expected_scene
    keyframe_reviews = director.image_review_calls[2:]
    assert len(keyframe_reviews) == 2
    for call in keyframe_reviews:
        assert call["context"]["character_details"] == [expected_character]
        assert call["context"]["scene"] == expected_scene
    asyncio.run(h3.aclose())


@pytest.mark.parametrize("failure_kind", ["generation", "review"])
def test_agent_film_pause_preserves_reference_errors_and_accepted_assets(
    tmp_path: Path, failure_kind: str
):
    if failure_kind == "generation":
        seedream = FakeSeedream(
            PNG_BYTES,
            RuntimeError("scene boom one"),
            RuntimeError("scene boom two"),
            RuntimeError("scene boom three"),
        )
        image_reviews: list[ImageReview | Exception] = [
            ImageReview(accepted=True, score=90)
        ]
        terminal = "scene boom three"
    else:
        seedream = FakeSeedream()
        image_reviews = [
            ImageReview(accepted=True, score=90),
            RuntimeError("scene review one"),
            RuntimeError("scene review two"),
            RuntimeError("scene review three"),
        ]
        terminal = "scene review three"
    director = FakeDirector(
        _single_shot_plan(),
        [ShotReview(accepted=True, score=80)],
        image_reviews=image_reviews,
    )
    h3 = MockH3(_settings(tmp_path), delay=0)
    out = tmp_path / "run"
    runner = AgentFilmRunner(
        _settings(tmp_path),
        out,
        director=director,
        h3=h3,
        seedream=seedream,
    )

    report = asyncio.run(runner.run("她看着邮件。"))

    assert report["status"] == "paused"
    assert [image["id"] for image in report["references"]["images"]] == [
        "character:wang_miao:front"
    ]
    assert report["pause"]["attempts"] == 3
    assert len(report["pause"]["attempt_history"]) == 3
    assert terminal in report["pause"]["attempt_history"][-1]["error"]
    assert terminal in report["pause"]["error"]
    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert saved["references"]["images"] == report["references"]["images"]
    assert saved["pause"] == report["pause"]
    asyncio.run(h3.aclose())


def test_agent_film_pause_preserves_keyframe_review_errors_and_partial_frames(
    tmp_path: Path,
):
    director = FakeDirector(
        _single_shot_plan(),
        [ShotReview(accepted=True, score=80)],
        image_reviews=[
            ImageReview(accepted=True, score=90),
            ImageReview(accepted=True, score=90),
            ImageReview(accepted=True, score=90),
            RuntimeError("last review one"),
            RuntimeError("last review two"),
            RuntimeError("last review three"),
        ],
    )
    h3 = MockH3(_settings(tmp_path), delay=0)
    out = tmp_path / "run"
    runner = AgentFilmRunner(
        _settings(tmp_path),
        out,
        director=director,
        h3=h3,
        seedream=FakeSeedream(),
    )

    report = asyncio.run(runner.run("她看着邮件。"))

    assert report["status"] == "paused"
    assert "last review three" in report["pause"]["error"]
    assert len(report["pause"]["attempt_history"]) == 4
    partial = report["shots"][0]["keyframes"]
    assert partial["first_frame"] is not None
    assert partial["last_frame"] is None
    assert [record["frame"] for record in partial["attempts"]] == [
        "first",
        "last",
        "last",
        "last",
    ]
    assert "last review three" in partial["attempts"][-1]["error"]
    assert Path(partial["first_frame"]).is_file()
    assert not (out / "shot-001" / "last.png").exists()
    assert (out / "shot-001" / "last-attempt-01.png").is_file()
    assert (out / "shot-001" / "last-attempt-03.png").is_file()
    saved = json.loads((out / "report.json").read_text(encoding="utf-8"))
    shot_saved = json.loads((out / "shot-001" / "shot.json").read_text(encoding="utf-8"))
    assert saved["shots"][0]["keyframes"] == partial
    assert shot_saved["keyframes"] == partial
    asyncio.run(h3.aclose())


def test_agent_film_rejects_invented_reference_owners_before_generation(
    tmp_path: Path, headless_media
):
    plan = _single_shot_plan()
    reference_plan = _reference_plan(plan)
    reference_plan.characters.append(
        CharacterReferencePlan(
            character_id="ghost",
            views=[ReferenceImageSpec(id="front", prompt="invented person")],
        )
    )
    reference_plan.scenes.append(
        SceneReferencePlan(
            scene_index=1,
            images=[ReferenceImageSpec(id="wide", prompt="invented scene")],
        )
    )
    director = FakeDirector(
        plan,
        [ShotReview(accepted=True, score=80)],
        reference_plan=reference_plan,
    )
    seedream = FakeSeedream()
    h3 = MockH3(_settings(tmp_path), delay=0)
    runner = AgentFilmRunner(
        _settings(tmp_path),
        tmp_path / "run",
        director=director,
        h3=h3,
        seedream=seedream,
    )

    with pytest.raises(AgentFilmError, match="invented|unexpected"):
        asyncio.run(runner.run("她看着邮件。"))

    assert seedream.calls == []
    asyncio.run(h3.aclose())


class _IncompatibleDecisionDirector:
    def __init__(self, *, ratio: str = "16:9") -> None:
        self.ratio = ratio

    async def plan_shot(self, state, intent, *, context=None):
        return DirectorDecision(
            patch=StatePatch(),
            plan=ShotPlan(
                prompt="motion",
                mode="r2v",
                ratio=self.ratio,
                reference_images=["old-image"],
                reference_videos=["old-video"],
                reference_audios=["old-audio"],
            ),
        )


async def _plan_with_incompatible_decision(tmp_path: Path, settings: Settings):
    first = tmp_path / "first.png"
    last = tmp_path / "last.png"
    first.write_bytes(PNG_BYTES)
    last.write_bytes(PNG_BYTES)
    shot = _single_shot_plan().scenes[0].shots[0]
    runner = AgentFilmRunner(
        settings,
        tmp_path / "run",
        director=_IncompatibleDecisionDirector(ratio="9:16"),
    )
    _decision, plan = await runner._plan_for_shot(
        WorldState(location="room"),
        shot,
        "motion",
        {"shot_id": shot.id},
        first,
        last,
        [first, last],
    )
    return plan


def test_agent_film_keyframe_planning_clears_incompatible_reference_roles(
    tmp_path: Path,
):
    plan = asyncio.run(_plan_with_incompatible_decision(tmp_path, _settings(tmp_path)))

    assert plan.mode == "i2v"
    assert plan.reference_images == []
    assert plan.reference_videos == []
    assert plan.reference_audios == []


def test_agent_film_sand_plan_keeps_the_pre_generated_keyframe_ratio(
    tmp_path: Path,
):
    settings = Settings(h3_provider="sand", h3_ratio="16:9")

    plan = asyncio.run(_plan_with_incompatible_decision(tmp_path, settings))

    assert plan.ratio == "16:9"
    assert plan.resolution == "1080p"


def test_agent_film_rejects_omni_before_planning_or_image_spend(tmp_path: Path):
    settings = Settings(h3_provider="omni", data_dir=str(tmp_path / "cache"))
    director = FakeDirector(_plan(), [ShotReview(accepted=True, score=80)])
    seedream = FakeSeedream()
    runner = AgentFilmRunner(
        settings,
        tmp_path / "run",
        director=director,
        seedream=seedream,
    )
    with pytest.raises(AgentFilmError, match="omni"):
        asyncio.run(runner.run("她看着邮件。"))

    assert director.scene_calls == []
    assert director.reference_calls == []
    assert seedream.calls == []


def test_agent_film_fails_before_image_spend_when_reference_plan_omits_character(
    tmp_path: Path,
):
    plan = _single_shot_plan()
    incomplete = ReferencePlan(
        characters=[],
        scenes=[
            SceneReferencePlan(
                scene_index=0,
                images=[ReferenceImageSpec(id="wide", prompt="night room")],
            )
        ],
    )
    director = FakeDirector(
        plan,
        [ShotReview(accepted=True, score=80)],
        reference_plan=incomplete,
    )
    seedream = FakeSeedream()
    runner = AgentFilmRunner(
        _settings(tmp_path),
        tmp_path / "run",
        director=director,
        seedream=seedream,
    )
    with pytest.raises(AgentFilmError, match="wang_miao"):
        asyncio.run(runner.run("她看着邮件。"))
    assert seedream.calls == []


@pytest.mark.parametrize("provider", ["mock", "seedance", "sand", "minimax"])
def test_agent_film_accepts_fl2va_capable_providers(provider: str):
    settings = Settings(h3_provider=provider)
    assert agent_film_module._provider_supports_fl2va(settings) is True


def test_agent_film_rejects_omni_provider_capability():
    settings = Settings(h3_provider="omni")
    assert agent_film_module._provider_supports_fl2va(settings) is False
