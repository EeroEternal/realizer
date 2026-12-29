"""Adapter contracts between neutral workflow ports and existing services."""

from __future__ import annotations

import asyncio
import copy
import json
from dataclasses import asdict
from pathlib import Path

from realizer.config import Settings
from realizer.film_references import (
    CharacterReferencePlan,
    ImageReview,
    KeyframePlan,
    ReferenceAsset,
    ReferenceImageSpec,
    ReferencePlan,
)
from realizer.h3 import TaskInfo
from realizer.projects import (
    Project,
    ProjectAttempt,
    ProjectReferences,
    ProjectScene,
    ProjectScenePlan,
    ProjectShot,
    ShotPromptPlan,
)
from realizer.project_store import ProjectStore
from realizer.reference_views import ReferenceView
from realizer.scene import (
    PlanCharacter,
    PlanScene,
    PlanShot,
    ScriptPlan,
    ShotReview,
)
from realizer.studio import ShotQualityReport
from realizer.workflow.adapters import (
    AgentImageReviewer,
    AgentKeyframePlanner,
    AgentReferencePlanner,
    AgentScenePlanner,
    AgentShotPlanner,
    AgentVideoReviewer,
    InspectionAdapter,
    MixAdapter,
    ProjectStoreAdapter,
    RunStoreAdapter,
    SeedreamImageGenerator,
    VideoAdapter,
)
from realizer.workflow.models import (
    GeneratedVideo,
    KeyframeSet,
    ShotPlanResult,
    ShotState,
    VideoAttempt,
    WorkflowGate,
    WorkflowPause,
    WorkflowState,
)
from realizer.world import DirectorDecision, ShotPlan


def make_script_plan() -> ScriptPlan:
    return ScriptPlan(
        title="Demo",
        characters=[
            PlanCharacter(
                id="wang",
                name="Wang",
                gender="female",
                age="30",
                appearance="short hair",
                costume="blue coat",
            )
        ],
        scenes=[
            PlanScene(
                heading="INT. ROOM - NIGHT",
                location="Room",
                time_of_day="night",
                weather="rain",
                style="naturalistic",
                objects=["desk"],
                shots=[
                    PlanShot(
                        id="shot_1",
                        beat="Wang reads a letter",
                        characters=["wang"],
                        duration=6,
                        dialogue=["Wang: 你好"],
                        screen_text=["LETTER"],
                        shot_design="close-up",
                        prompt_brief="slow push in",
                        continuity="hard_cut",
                        allow_static=True,
                    )
                ],
            )
        ],
    )


def make_reference_plan() -> ReferencePlan:
    return ReferencePlan(
        characters=[
            CharacterReferencePlan(
                character_id="wang",
                views=[ReferenceImageSpec(id="front", prompt="front view")],
            )
        ]
    )


def make_reference_asset(path: str = "/tmp/wang-front.png") -> ReferenceAsset:
    return ReferenceAsset(
        id="character:wang:front",
        kind="character",
        owner="wang",
        prompt="front view",
        path=path,
        review=ImageReview(accepted=True, score=91),
        attempts=[{"attempt": 1}],
    )


def make_shot() -> ShotState:
    planned = make_script_plan().scenes[0].shots[0]
    return ShotState(
        **planned.model_dump(),
        scene_index=0,
        keyframes=KeyframeSet(
            first_frame="/tmp/first.png",
            last_frame="/tmp/last.png",
            first_prompt="first",
            last_prompt="last",
            reference_image_ids=["character:wang:front"],
        ),
        plan=ShotPlan(
            prompt="video prompt",
            duration=6,
            first_frame="/tmp/first.png",
            last_frame="/tmp/last.png",
        ),
        storyboard_prompt="storyboard",
    )


def make_quality_report(clip: Path) -> ShotQualityReport:
    return ShotQualityReport(
        name="attempt-01",
        clip_path=str(clip),
        contact_sheet_path=str(clip.with_suffix(".jpg")),
        width=1280,
        height=720,
        video_duration_s=6.0,
        audio_duration_s=6.0,
        av_sync_drift_s=0.0,
        mean_luma=100.0,
        motion_score=2.5,
        seam_psnr_db=32.0,
        passed=True,
        notes=[],
        lighting={"mean_luma": [100.0]},
    )


class FakeDirector:
    def __init__(self) -> None:
        self.scene_calls = []
        self.reference_calls = []
        self.keyframe_calls = []
        self.image_review_calls = []
        self.shot_plan_calls = []
        self.video_review_calls = []
        self.decision_plan = ShotPlan(prompt="agent video prompt", duration=6)

    async def plan_scene(self, script, *, constraints=None):
        self.scene_calls.append((script, constraints))
        return make_script_plan()

    async def plan_references(self, plan):
        self.reference_calls.append(plan)
        return make_reference_plan()

    async def plan_keyframes(
        self, *, shot, shot_context, references, first_frame_source
    ):
        self.keyframe_calls.append(
            {
                "shot": shot,
                "shot_context": shot_context,
                "references": references,
                "first_frame_source": first_frame_source,
            }
        )
        return KeyframePlan(
            first_frame_prompt="first",
            last_frame_prompt="last",
            reference_image_ids=["character:wang:front"],
        )

    async def review_image(self, **kwargs):
        self.image_review_calls.append(kwargs)
        return ImageReview(accepted=True, score=93)

    async def plan_shot(self, state, intent, *, context=None):
        self.shot_plan_calls.append((state, intent, context))
        return DirectorDecision(
            plan=self.decision_plan,
            storyboard_prompt="agent storyboard",
        )

    async def review_shot(self, **kwargs):
        self.video_review_calls.append(kwargs)
        return ShotReview(accepted=True, score=89)


def test_agent_scene_planner_delegates_script_and_constraints():
    director = FakeDirector()

    result = asyncio.run(
        AgentScenePlanner(director).plan_scene(
            "A screenplay", constraints={"max_shots": 3}
        )
    )

    assert result == make_script_plan()
    assert director.scene_calls == [("A screenplay", {"max_shots": 3})]


def test_agent_reference_planner_passes_the_script_plan():
    director = FakeDirector()
    plan = make_script_plan()

    result = asyncio.run(AgentReferencePlanner(director).plan_references(plan))

    assert result == make_reference_plan()
    assert director.reference_calls == [plan]


def test_agent_keyframe_planner_translates_state_and_reference_assets():
    director = FakeDirector()
    shot = make_shot()
    asset = make_reference_asset()

    result = asyncio.run(
        AgentKeyframePlanner(director).plan_keyframes(
            shot=shot,
            scene_plan=make_script_plan(),
            references=[asset],
            first_frame_source="generated",
        )
    )

    assert isinstance(result, KeyframePlan)
    call = director.keyframe_calls[0]
    assert call["shot"] == make_script_plan().scenes[0].shots[0]
    assert call["shot_context"]["scene_heading"] == "INT. ROOM - NIGHT"
    assert call["shot_context"]["character_details"][0]["id"] == "wang"
    assert call["shot_context"]["effective_video_mode"] == "fl2va"
    assert call["references"] == [
        {
            "id": "character:wang:front",
            "kind": "character",
            "owner": "wang",
            "prompt": "front view",
            "references": [],
            "path": "/tmp/wang-front.png",
        }
    ]
    assert call["first_frame_source"] == "generated"


def test_agent_image_reviewer_passes_candidate_and_every_reference_path():
    director = FakeDirector()
    candidate = Path("candidate.png")
    references = [Path("front.png"), Path("side.png")]

    result = asyncio.run(
        AgentImageReviewer(director).review_image(
            image_path=candidate,
            prompt="portrait",
            references=references,
            context={"character_id": "wang"},
            kind="character",
            attempt=2,
            policy={"accept_score_min": 80},
        )
    )

    assert result == ImageReview(accepted=True, score=93)
    assert director.image_review_calls == [
        {
            "image_path": candidate,
            "prompt": "portrait",
            "references": references,
            "context": {"character_id": "wang"},
            "kind": "character",
            "attempt": 2,
            "policy": {"accept_score_min": 80},
        }
    ]


def test_agent_shot_planner_passes_frames_and_binds_them_to_result():
    director = FakeDirector()
    settings = Settings(h3_provider="mock", h3_duration=6)

    result = asyncio.run(
        AgentShotPlanner(director, settings=settings).plan_shot(
            shot=make_shot(),
            scene_plan=make_script_plan(),
            first_frame=Path("/tmp/first.png"),
            last_frame=Path("/tmp/last.png"),
            feedback="slower camera",
        )
    )

    assert isinstance(result, ShotPlanResult)
    assert result.plan.first_frame == "/tmp/first.png"
    assert result.plan.last_frame == "/tmp/last.png"
    assert result.plan.mode == "i2v"
    assert result.plan.reference_images == []
    assert result.storyboard_prompt == "agent storyboard"
    state, intent, context = director.shot_plan_calls[0]
    assert state.location == "Room"
    assert state.characters[0].id == "wang"
    assert intent == "slow push in"
    assert context["keyframe_paths"] == ["/tmp/first.png", "/tmp/last.png"]
    assert context["shot_context"]["prompt_feedback"] == "slower camera"
    assert context["shot_context"]["first_frame"] == "/tmp/first.png"
    assert context["shot_context"]["last_frame"] == "/tmp/last.png"


def test_agent_shot_planner_forces_sand_ratio_to_generated_keyframes():
    director = FakeDirector()
    director.decision_plan = ShotPlan(
        prompt="agent video prompt", duration=6, ratio="16:9"
    )
    settings = Settings(h3_provider="sand", h3_ratio="9:16")

    result = asyncio.run(
        AgentShotPlanner(director, settings=settings).plan_shot(
            shot=make_shot(),
            scene_plan=make_script_plan(),
            first_frame=Path("/tmp/first.png"),
            last_frame=Path("/tmp/last.png"),
        )
    )

    assert result.plan.ratio == "9:16"


def test_agent_shot_planner_does_not_drop_references_for_text_only_plans():
    director = FakeDirector()
    director.decision_plan = ShotPlan(
        prompt="agent video prompt",
        duration=6,
        reference_images=["/tmp/reference.png"],
    )

    result = asyncio.run(
        AgentShotPlanner(director).plan_shot(
            shot=make_shot(),
            scene_plan=make_script_plan(),
            first_frame=None,
            last_frame=None,
        )
    )

    assert result.plan.mode == "t2v"
    assert result.plan.reference_images == ["/tmp/reference.png"]


def test_agent_video_reviewer_uses_attempt_data_and_selected_references():
    director = FakeDirector()
    shot = make_shot()
    plan = shot.plan.model_copy(
        update={"first_frame": "/tmp/first.png", "last_frame": "/tmp/last.png"}
    )
    attempt = VideoAttempt(
        attempt=2,
        clip="/tmp/attempt-02.mp4",
        contact_sheet="/tmp/attempt-02.jpg",
        plan=plan,
        storyboard_prompt="attempt storyboard",
        technical={"passed": True, "has_audio": True},
    )
    state = WorkflowState(
        project_id="demo",
        scene_plan=make_script_plan(),
        references=[make_reference_asset()],
        shots=[shot],
    )

    result = asyncio.run(
        AgentVideoReviewer(director, policy={"accept_score_min": 75}).review_video(
            state=state, shot=shot, attempt=attempt
        )
    )

    assert result == ShotReview(accepted=True, score=89)
    call = director.video_review_calls[0]
    assert call["video_path"] == Path("/tmp/attempt-02.mp4")
    assert call["plan_prompt"] == "video prompt"
    assert call["storyboard_prompt"] == "attempt storyboard"
    assert call["technical"] == {"passed": True, "has_audio": True}
    assert call["contact_sheet"] == Path("/tmp/attempt-02.jpg")
    assert call["first_frame"] == Path("/tmp/first.png")
    assert call["reference_images"] == [Path("/tmp/wang-front.png")]
    assert call["policy"] == {"accept_score_min": 75}
    assert call["attempt"] == 2


class FakeSeedream:
    def __init__(self) -> None:
        self.calls = []

    async def generate(self, prompt, *, images=None, size=None):
        self.calls.append((prompt, images, size))
        return b"image bytes"


def test_seedream_image_generator_passes_prompt_references_and_size():
    client = FakeSeedream()
    images = (Path("front.png"),)

    result = asyncio.run(
        SeedreamImageGenerator(client).generate(
            "portrait", images=images, size="1280x720"
        )
    )

    assert result == b"image bytes"
    assert client.calls == [("portrait", [Path("front.png")], "1280x720")]


class FakeH3:
    def __init__(self) -> None:
        self.create_calls = []
        self.wait_calls = []
        self.download_calls = []

    async def create(self, plan, *, seed=None):
        self.create_calls.append((plan, seed))
        return "task-123"

    async def wait(self, task):
        self.wait_calls.append(task)
        return TaskInfo(id=task, status="succeeded", url="file:///clip.mp4")

    async def download(self, url, destination):
        self.download_calls.append((url, destination))
        return Path(destination)


def test_video_adapter_returns_downloaded_clip_and_provider_task():
    client = FakeH3()
    settings = Settings(h3_provider="mock")
    plan = ShotPlan(prompt="video", first_frame="/tmp/first.png")
    clip = Path("/tmp/attempt-01.mp4")

    result = asyncio.run(
        VideoAdapter(settings, client=client).generate_video(
            plan=plan, clip_path=clip, seed=1202
        )
    )

    assert result == GeneratedVideo(clip=str(clip), task="task-123")
    assert client.create_calls == [(plan, 1202)]
    assert client.wait_calls == ["task-123"]
    assert client.download_calls == [("file:///clip.mp4", clip)]


def test_video_adapter_does_not_send_seed_to_legacy_h3_create(tmp_path):
    class SeedanceH3(FakeH3):
        async def create(self, plan):
            self.create_calls.append((plan, None))
            return "task-seedance"

    client = SeedanceH3()
    clip = tmp_path / "clip.mp4"

    result = asyncio.run(
        VideoAdapter(Settings(h3_provider="seedance"), client=client).generate_video(
            plan=ShotPlan(prompt="video"), clip_path=clip, seed=99
        )
    )

    assert result.clip == str(clip)
    assert len(client.create_calls) == 1


def test_inspection_adapter_returns_technical_and_performance_data(tmp_path):
    clip = tmp_path / "attempt-01.mp4"
    clip.write_bytes(b"video")
    report = make_quality_report(clip)
    calls = []

    def inspector(path, **kwargs):
        calls.append((path, kwargs))
        return report

    def performance(video, model):
        assert video == clip
        assert model == tmp_path / "face.task"
        return {"status": "ok", "blink": {"max": 0.4}}

    settings = Settings(h3_provider="mock", seam_psnr_warn=20.0)
    adapter = InspectionAdapter(
        settings,
        performance=True,
        performance_model=tmp_path / "face.task",
        inspector=inspector,
        performance_analyzer=performance,
    )
    # The real runner skips analysis when the model is missing; create it here.
    (tmp_path / "face.task").write_bytes(b"model")

    result = asyncio.run(
        adapter.inspect(state=WorkflowState(), shot=make_shot(), clip=clip, attempt=1)
    )

    assert result.contact_sheet == str(clip.with_suffix(".jpg"))
    assert result.technical_pass is True
    assert result.technical["width"] == 1280
    assert result.technical["height"] == 720
    assert result.technical["has_audio"] is True
    assert result.technical["performance"]["status"] == "ok"
    assert calls == [
        (
            clip,
            {
                "name": "attempt-01",
                "contact_sheet_out": clip.with_suffix(".jpg"),
                "anchor_first_frame": "/tmp/first.png",
                "min_seam_psnr": 20.0,
                "allow_silent": True,
                "allow_static": True,
            },
        )
    ]


def inspect_with_seam(tmp_path, seam_psnr_db):
    clip = tmp_path / "attempt-01.mp4"
    clip.write_bytes(b"video")
    report = make_quality_report(clip)
    report.seam_psnr_db = seam_psnr_db
    adapter = InspectionAdapter(
        Settings(h3_provider="minimax", seam_psnr_warn=25.0),
        inspector=lambda *args, **kwargs: report,
    )

    return asyncio.run(
        adapter.inspect(state=WorkflowState(), shot=make_shot(), clip=clip, attempt=1)
    )


def test_inspection_adapter_rejects_missing_seam_for_non_mock_first_frame(tmp_path):
    result = inspect_with_seam(tmp_path, None)

    assert result.technical["passed"] is True
    assert result.technical_pass is False


def test_inspection_adapter_rejects_below_threshold_seam_for_non_mock_first_frame(
    tmp_path,
):
    result = inspect_with_seam(tmp_path, 24.9)

    assert result.technical["passed"] is True
    assert result.technical_pass is False


def test_inspection_adapter_accepts_threshold_seam_for_non_mock_first_frame(tmp_path):
    result = inspect_with_seam(tmp_path, 25.0)

    assert result.technical["passed"] is True
    assert result.technical_pass is True


def test_mix_adapter_maps_selected_attempts_to_existing_film_mix():
    clip = Path("/tmp/attempt-01.mp4")
    report = make_quality_report(clip)
    shot = make_shot()
    shot.plan = shot.plan.model_copy(update={"duration": 6})
    shot.status = "accepted"
    shot.selected_attempt = 1
    shot.attempts = [
        VideoAttempt(
            attempt=1,
            clip=str(clip),
            contact_sheet=report.contact_sheet_path,
            plan=shot.plan,
            technical={**asdict(report), "has_audio": True},
            technical_pass=True,
            accepted=True,
        )
    ]
    state = WorkflowState(
        project_id="demo",
        title="Demo",
        scene_plan=make_script_plan(),
        shots=[shot],
        status="complete",
    )
    calls = []

    def mixer(project, picks, out):
        calls.append((project, picks, out))
        return {"frames": 144}

    result = asyncio.run(
        MixAdapter(base_seed=7, mixer=mixer).mix(
            state=state, out_path=Path("/tmp/master.mp4")
        )
    )

    assert result == {"frames": 144}
    project, picks, out = calls[0]
    assert project.title == "Demo"
    assert project.seed == 7
    assert project.shots[0].prompt == "video prompt"
    assert project.shots[0].duration == 6
    assert picks == [report]
    assert out == Path("/tmp/master.mp4")


def test_mix_adapter_sound_schedules_dialogue_with_selected_plan_duration():
    state = make_complete_state()
    shot = state.shots[0]
    shot.duration = 4
    shot.plan = shot.plan.model_copy(update={"duration": 12})
    shot.attempts[0].plan = shot.plan
    shot.dialogue = [f"Wang: {'一' * 20}", "Wang: 二二"]
    calls = []

    def mixer(project, picks, out):
        calls.append((project, picks, out))
        return {"frames": 288}

    result = asyncio.run(
        MixAdapter(sound=True, mixer=mixer).mix(
            state=state, out_path=Path("/tmp/master.mp4")
        )
    )

    assert result == {"frames": 288}
    film_shot = calls[0][0].shots[0]
    assert film_shot.duration == 12
    assert len(film_shot.dialogue) == 2
    assert film_shot.dialogue[1].text == "二二"


def make_legacy_project(store: ProjectStore) -> Project:
    directory = store.project_dir("legacy")
    image = directory / "references" / "wang-front.png"
    image.parent.mkdir(parents=True)
    image.write_bytes(b"image")
    return Project(
        id="legacy",
        title="Legacy",
        script="A screenplay",
        scene_plan=ProjectScenePlan(
            title="Legacy",
            characters=[PlanCharacter(id="wang", name="Wang")],
            scenes=[ProjectScene(heading="INT. ROOM - NIGHT", location="Room")],
        ),
        shots=[
            ProjectShot(
                id="shot_1",
                scene_index=0,
                beat="Wang reads a letter",
                characters=["wang"],
                continuity="hard_cut",
                reference_first_frame="references/wang-front.png",
                continuity_warning="keep this warning",
                selected_frame="references/wang-front.png",
                plan_stale=True,
                stale=True,
                plan=ShotPromptPlan(
                    prompt="legacy prompt",
                    effective_continuity="hard_cut",
                ),
                attempts=[
                    ProjectAttempt(
                        attempt=1,
                        seed=5,
                        clip="shots/shot_1/attempt-01.mp4",
                        generation_mode="ref2va",
                        reference_images=["references/wang-front.png"],
                        created_at=42.0,
                    )
                ],
            )
        ],
        references=ProjectReferences(
            actor_views={
                "wang": [
                    ReferenceView(
                        id="front",
                        prompt="imported front",
                        image="references/wang-front.png",
                        source="imported",
                        stale=True,
                        error="preserve the legacy diagnostic",
                    )
                ]
            }
        ),
    )


def test_project_store_adapter_maps_legacy_views_without_deleting_them(tmp_path):
    project_store = ProjectStore(Settings(data_dir=str(tmp_path)))
    project = make_legacy_project(project_store)
    before = copy.deepcopy(project.references.actor_views)
    project_store.save(project)
    adapter = ProjectStoreAdapter(project_store)

    state = adapter.load("legacy")
    state.title = "Legacy revised"
    state.status = "awaiting_user"
    state.gate = WorkflowGate(stage="references_reviewed", actions=["continue"])
    adapter.save(state)

    assert [asset.id for asset in state.references] == ["character:wang:front"]
    asset = state.references[0]
    assert asset.kind == "character"
    assert asset.owner == "wang"
    assert asset.prompt == "imported front"
    assert asset.path == str(
        (project_store.project_dir("legacy") / "references/wang-front.png").resolve()
    )
    assert asset.review.accepted is True
    assert asset.review.score == 100
    saved = project_store.load("legacy")
    assert saved.references.actor_views == before
    saved_shot = saved.shots[0]
    assert saved_shot.reference_first_frame == "references/wang-front.png"
    assert saved_shot.continuity_warning == "keep this warning"
    assert saved_shot.selected_frame == "references/wang-front.png"
    assert saved_shot.plan_stale is True
    assert saved_shot.stale is True
    assert saved_shot.attempts[0].generation_mode == "ref2va"
    assert saved_shot.attempts[0].reference_images == ["references/wang-front.png"]
    assert saved_shot.attempts[0].created_at == 42.0
    reloaded = adapter.load("legacy")
    assert reloaded.title == "Legacy revised"
    assert reloaded.status == "awaiting_user"
    assert reloaded.gate == state.gate
    assert [asset.id for asset in reloaded.references] == ["character:wang:front"]


def test_project_store_adapter_preserves_reference_order_with_legacy_assets(tmp_path):
    project_store = ProjectStore(Settings(data_dir=str(tmp_path)))
    project_store.save(make_legacy_project(project_store))
    adapter = ProjectStoreAdapter(project_store)
    state = adapter.load("legacy")
    state.references.append(
        ReferenceAsset(
            id="scene:0:wide",
            kind="scene",
            owner="0",
            prompt="wide view",
            path="/tmp/scene-wide.png",
            review=ImageReview(accepted=True, score=90),
        )
    )

    adapter.save(state)
    reloaded = adapter.load("legacy")

    assert [asset.id for asset in state.references] == [
        "character:wang:front",
        "scene:0:wide",
    ]
    assert [asset.id for asset in reloaded.references] == [
        "character:wang:front",
        "scene:0:wide",
    ]


def test_project_store_adapter_preserves_canonical_review_and_attempts(tmp_path):
    project_store = ProjectStore(Settings(data_dir=str(tmp_path)))
    project_store.save(make_legacy_project(project_store))
    adapter = ProjectStoreAdapter(project_store)
    state = adapter.load("legacy")
    canonical_path = str(
        project_store.project_dir("legacy") / "references" / "canonical.png"
    )
    attempts = [
        {
            "attempt": 1,
            "image_path": canonical_path,
            "review": {"accepted": False, "score": 17, "issues": ["bad hands"]},
            "error": "review rejected",
        }
    ]
    state.references = [
        ReferenceAsset(
            id="character:wang:front",
            kind="character",
            owner="wang",
            prompt="canonical prompt",
            path=canonical_path,
            review=ImageReview(
                accepted=False, score=17, issues=["bad hands"], feedback="redo"
            ),
            attempts=attempts,
        )
    ]

    adapter.save(state)
    loaded = adapter.load("legacy")

    asset = loaded.references[0]
    assert asset.review == ImageReview(
        accepted=False, score=17, issues=["bad hands"], feedback="redo"
    )
    assert asset.review.score == 17
    assert asset.path == canonical_path
    assert asset.attempts == attempts


def make_complete_state() -> WorkflowState:
    clip = Path("/tmp/attempt-01.mp4")
    report = make_quality_report(clip)
    shot = make_shot()
    shot.status = "accepted"
    shot.selected_attempt = 1
    shot.attempts = [
        VideoAttempt(
            attempt=1,
            seed=1202,
            task="task-123",
            clip=str(clip),
            contact_sheet=report.contact_sheet_path,
            plan=shot.plan,
            storyboard_prompt="storyboard",
            technical={
                **asdict(report),
                "has_audio": True,
                "performance": {"status": "ok"},
            },
            technical_pass=True,
            review=ShotReview(accepted=True, score=89),
            accepted=True,
        )
    ]
    return WorkflowState(
        project_id="run-1",
        title="Demo",
        scene_plan=make_script_plan(),
        reference_plan=make_reference_plan(),
        references=[make_reference_asset()],
        shots=[shot],
        status="complete",
        revision=4,
    )


def test_run_store_adapter_writes_existing_cli_report_fields(tmp_path):
    out = tmp_path / "run"
    state = make_complete_state()
    store = RunStoreAdapter(
        out, provider="mock", script="A screenplay", created_at=123.0
    )

    store.save(
        state,
        timeline={"frames": 144},
        master={"clip_path": str(out / "master.mp4"), "passed": True},
        selected_last_frames={"shot_1": str(out / "shot-001/selected-last.jpg")},
    )

    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["title"] == "Demo"
    assert report["provider"] == "mock"
    assert report["script"] == "A screenplay"
    assert report["status"] == "complete"
    assert report["created_at"] == 123.0
    assert report["scene_plan"]["title"] == "Demo"
    assert report["scenes"] == [
        {
            "heading": "INT. ROOM - NIGHT",
            "location": "Room",
            "shots": ["shot_1"],
        }
    ]
    assert report["references"]["plan"] == make_reference_plan().model_dump(
        mode="json"
    )
    assert report["references"]["images"] == [
        make_reference_asset().model_dump(mode="json")
    ]
    shot = report["shots"][0]
    assert shot["shot_id"] == "shot_1"
    assert shot["scene_heading"] == "INT. ROOM - NIGHT"
    assert shot["planned_continuity"] == "hard_cut"
    assert shot["continuity"] == "hard_cut"
    assert shot["first_frame"] == "/tmp/first.png"
    assert shot["last_frame"] == str(out / "shot-001/selected-last.jpg")
    assert shot["effective_video_mode"] == "fl2va"
    assert shot["keyframes"]["last_frame"] == "/tmp/last.png"
    assert shot["selected_attempt"] == 1
    assert shot["selected"]["last_frame"] == str(
        out / "shot-001/selected-last.jpg"
    )
    attempt = shot["attempts"][0]
    assert attempt["task"] == "task-123"
    assert attempt["technical"]["passed"] is True
    assert "width" not in attempt["technical"]
    assert "performance" not in attempt["technical"]
    assert attempt["performance"] == {"status": "ok"}
    assert attempt["review"]["score"] == 89
    assert report["timeline"] == {"frames": 144}
    assert report["master"]["passed"] is True


def test_run_store_adapter_preserves_failed_and_uncertain_attempt_fields(tmp_path):
    out = tmp_path / "failed-run"
    state = make_complete_state()
    state.status = "failed"
    shot = state.shots[0]
    shot.status = "failed"
    shot.selected_attempt = None
    shot.attempts = [
        VideoAttempt(
            attempt=1,
            seed=1202,
            plan=shot.plan,
            storyboard_prompt="storyboard",
            error="connection failed",
        ),
        VideoAttempt(
            attempt=2,
            seed=1203,
            task="task-unknown",
            plan=shot.plan,
            storyboard_prompt="storyboard",
            error="request outcome unknown",
        ),
    ]

    RunStoreAdapter(out).save(
        state,
        error="AgentFilmError: generation failed",
        shot_errors={"shot_1": "AgentFilmError: generation failed"},
        uncertain_attempts={"shot_1": {1: False, 2: True}},
    )

    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "failed"
    assert report["error"] == "AgentFilmError: generation failed"
    saved_shot = report["shots"][0]
    assert saved_shot["status"] == "failed"
    assert saved_shot["error"] == "AgentFilmError: generation failed"
    assert "last_frame" not in saved_shot
    assert saved_shot["attempts"][0]["error"] == "connection failed"
    assert saved_shot["attempts"][0]["uncertain"] is False
    assert saved_shot["attempts"][1]["error"] == "request outcome unknown"
    assert saved_shot["attempts"][1]["uncertain"] is True


def test_run_store_adapter_preserves_sound_fallback_warning(tmp_path):
    out = tmp_path / "sound-fallback"

    RunStoreAdapter(out).save(
        make_complete_state(),
        sound_warning=(
            "local sound post-production failed; used original audio: RuntimeError: mix"
        ),
    )

    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "complete"
    assert report["sound_warning"] == (
        "local sound post-production failed; used original audio: RuntimeError: mix"
    )


def test_run_store_adapter_round_trips_state_and_writes_pause(tmp_path):
    out = tmp_path / "run"
    state = make_complete_state()
    RunStoreAdapter(out).save(state)

    loaded = RunStoreAdapter(out).load("run-1")

    assert loaded == state

    paused = WorkflowState(project_id="run-1", status="paused")
    pause = WorkflowPause(
        stage="reference",
        owner="character:wang:front",
        attempts=3,
        error="not accepted",
    )
    RunStoreAdapter(out).save(paused, pause=pause)
    report = json.loads((out / "report.json").read_text(encoding="utf-8"))
    assert report["status"] == "paused"
    assert report["pause"] == pause.model_dump(mode="json")
