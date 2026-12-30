from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest
from PIL import Image

import realizer.agent as agent_module
from realizer.agent import (
    AgentDirector,
    AgentError,
    CommandRuntime,
    DEFAULT_SKILLS,
    build_agent_markdown,
    _opencode_args,
    install_skills,
    parse_opencode_output,
    parse_skill_names,
    effective_skill_names,
    write_agent_definition,
)
from realizer.config import Settings
from realizer.director import parse_decision
from realizer.film_references import ImageReview, ImageStageError, ImageStagePaused
from realizer.projects import ProjectChanges
from realizer.scene import PlanCharacter, PlanScene, PlanShot, ScriptPlan
from realizer.session import Store
from realizer.workflow.models import ShotState
from realizer.world import Shot, ShotPlan, WorldState


class FakeRuntime:
    name = "fake"

    def __init__(self, response: str | None = None, error: BaseException | None = None):
        self.response = response
        self.error = error
        self.installed: list[str] | None = None
        self.calls: list[tuple[str, list[Path], float]] = []

    def install(self, skill_names):
        self.installed = list(skill_names)

    async def run(self, prompt, *, files=(), timeout=300.0):
        self.calls.append((prompt, list(files), timeout))
        if self.error:
            raise self.error
        return self.response or ""


def test_agent_director_installs_both_skills_and_parses_storyboard_prompt():
    settings = Settings(
        agent_profile="director",
        agent_model="tokenhub/deepseek-v4-1-flash-261214",
        h3_provider="minimax",
        h3_model="MiniMax-H3",
        image_model="vision-model-x",
    )
    content = json.dumps(
        {
            "patch": {"narrative": " walked forward", "camera_movement": "walk forward"},
            "plan": {
                "prompt": "integrated_multimodal_description: [Shot 1] ...",
                "mode": "i2v",
                "duration": 6,
                "rationale": "continue forward",
            },
            "storyboard_prompt": "Universal storyboard: the camera walks forward.",
        }
    )
    runtime = FakeRuntime(response=content)
    director = AgentDirector(settings, runtime=runtime)
    assert runtime.installed == [
        *DEFAULT_SKILLS,
        "cinematic-image-prompt",
    ]
    assert "h3-prompt-writing" in director.system_prompt
    assert "universal-cinematic-video-prompting" in director.system_prompt
    assert "MiniMax-H3" in director.system_prompt
    assert "vision-model-x" in director.system_prompt

    state = WorldState(location="Tokyo night street")
    decision = asyncio.run(director.decide(state, "往前走"))
    assert decision.plan.prompt.startswith("integrated_multimodal_description")
    assert decision.storyboard_prompt == "Universal storyboard: the camera walks forward."
    assert decision.source == "agent:fake"
    prompt, files, _ = runtime.calls[0]
    assert "@h3-prompt-writing" in prompt
    assert "@universal-cinematic-video-prompting" in prompt
    assert '"task": "plan_shot"' in prompt
    assert files == []


def test_agent_director_falls_back_when_runtime_fails():
    runtime = FakeRuntime(error=AgentError("boom"))
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=runtime,
    )
    state = WorldState(location="Tokyo")
    decision = asyncio.run(director.decide(state, "往前走"))
    assert decision.source == "rule"
    assert decision.warning is not None
    assert "agent director failed" in decision.warning
    assert "used rule director" in decision.warning


def test_install_skills_and_agent_definition(tmp_path: Path):
    workdir = tmp_path / "project"
    settings = Settings(
        agent_profile="cinematic",
        agent_model="tokenhub/deepseek-v4-1-flash-261214",
        h3_provider="minimax",
        h3_model="MiniMax-H3",
        image_model="vision-model-x",
    )
    installed = install_skills(workdir, DEFAULT_SKILLS)
    assert {path.name for path in installed} == set(DEFAULT_SKILLS)
    for name in DEFAULT_SKILLS:
        assert (workdir / ".opencode/skills" / name / "SKILL.md").is_file()
    agent_path = write_agent_definition(workdir, settings, DEFAULT_SKILLS)
    assert agent_path == workdir / ".opencode/agents/cinematic.md"
    text = agent_path.read_text(encoding="utf-8")
    assert "mode: primary" in text
    assert "steps: 64" in text
    assert "action: shell" in text
    assert "h3-prompt-writing" in text
    assert "universal-cinematic-video-prompting" in text
    assert "MiniMax-H3" in text
    assert "vision-model-x" in text
    assert (workdir / ".opencode/realizer/cinematic.system.txt").is_file()


def test_parse_opencode_output_uses_final_message_text():
    events = [
        {"type": "step_start"},
        {"type": "tool_use", "part": {"type": "tool", "tool": "skill"}},
        {"type": "text", "part": {"messageID": "m1", "text": "first message"}},
        {"type": "text", "part": {"messageID": "m2", "text": "final "}},
        {"type": "text", "part": {"messageID": "m2", "text": "answer"}},
        {"type": "step_finish"},
    ]
    stdout = "\n".join(json.dumps(event) for event in events)
    assert parse_opencode_output(stdout) == "final answer"


def test_opencode_args_include_profile_model_and_attachment(tmp_path: Path):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"x")
    args = _opencode_args(
        "/bin/opencode",
        "director",
        "tokenhub/deepseek-v4-1-flash-261214",
        "hello",
        [frame],
        standalone=True,
    )
    assert args[:2] == ["/bin/opencode", "run"]
    assert "--standalone" in args
    assert args[args.index("--agent") + 1] == "director"
    assert args[args.index("--model") + 1] == "tokenhub/deepseek-v4-1-flash-261214"
    assert args[args.index("--file") + 1] == str(frame)
    assert args[2] == "hello"


def test_storyboard_prompt_is_persisted(tmp_path: Path):
    store = Store(tmp_path / "realizer.db")
    try:
        shot = Shot(
            session_id="session-1",
            index=0,
            intent="walk",
            plan=ShotPlan(prompt="video prompt"),
            storyboard_prompt="storyboard prompt",
        )
        store.add_shot(shot)
        loaded = store.get_shot(shot.id)
        assert loaded is not None
        assert loaded.storyboard_prompt == "storyboard prompt"
    finally:
        store.close()


def test_store_migrates_old_shots_table(tmp_path: Path):
    db = tmp_path / "old.db"
    conn = sqlite3.connect(db)
    conn.execute(
        "CREATE TABLE shots (id TEXT PRIMARY KEY, session_id TEXT NOT NULL, idx INTEGER NOT NULL,"
        " intent TEXT NOT NULL, plan TEXT NOT NULL, status TEXT NOT NULL, task_id TEXT,"
        " clip_path TEXT, last_frame_path TEXT, first_frame_path TEXT, seam_psnr REAL,"
        " continuity_warning TEXT, drift_note TEXT, speculative INTEGER NOT NULL DEFAULT 0,"
        " patch TEXT, usage TEXT, cost_usd REAL, error TEXT, created_at REAL NOT NULL,"
        " finished_at REAL)"
    )
    conn.execute(
        "CREATE TABLE sessions (id TEXT PRIMARY KEY, created_at REAL NOT NULL,"
        " auto_advance INTEGER NOT NULL DEFAULT 0, prefetch INTEGER NOT NULL DEFAULT 0,"
        " max_speculative INTEGER NOT NULL DEFAULT 1, max_shots INTEGER NOT NULL DEFAULT 12,"
        " state TEXT NOT NULL)"
    )
    conn.commit()
    conn.close()
    store = Store(db)
    try:
        columns = {row["name"] for row in store._conn.execute("PRAGMA table_info(shots)")}
        assert "storyboard_prompt" in columns
    finally:
        store.close()


def test_agent_predict_and_check_drift(tmp_path: Path):
    frame = tmp_path / "frame.jpg"
    frame.write_bytes(b"x")
    runtime = FakeRuntime(
        response='{"contradiction": true, "note": "画面是白天，状态写的是夜晚"}'
    )
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=runtime,
    )
    state = WorldState(location="Tokyo")
    assert asyncio.run(director.check_drift(state, str(frame))) == "画面是白天，状态写的是夜晚"
    assert runtime.calls[-1][1] == [frame]

    runtime.response = "继续前进"
    assert asyncio.run(director.predict(state)) == "继续前进"


def test_command_runtime_runs_template(tmp_path: Path):
    workdir = tmp_path / "project"
    settings = Settings(
        agent_type="command",
        agent_profile="director",
        agent_command="cat {prompt_file}",
        agent_model="x",
    )
    runtime = CommandRuntime(settings, workdir)
    runtime.install(DEFAULT_SKILLS)
    assert asyncio.run(runtime.run("hello agent", timeout=30)) == "hello agent"
    assert (workdir / ".opencode/agents/director.md").is_file()
    assert (workdir / ".opencode/realizer/director.system.txt").is_file()


def test_parse_skill_names_defaults_to_both():
    assert parse_skill_names("") == list(DEFAULT_SKILLS)
    assert parse_skill_names("a, b") == ["a", "b"]


def test_parse_decision_repairs_raw_newlines_inside_strings():
    content = (
        '{"patch": {}, "plan": {"prompt": "line1\nline2", '
        '"mode": "t2v", "duration": 5, "rationale": "x"}, '
        '"storyboard_prompt": "story\nboard"}'
    )
    # The Python literal above contains real newlines where the model would
    # sometimes emit them inside a JSON string.
    decision = parse_decision(content, WorldState(location="x"), source="test")
    assert decision.plan.prompt == "line1\nline2"
    assert decision.storyboard_prompt == "story\nboard"


def test_parse_decision_accepts_string_false_for_hard_cut():
    state = WorldState(location="x", continuity={"last_frame": "/tmp/frame.jpg"})
    content = json.dumps(
        {
            "patch": {},
            "plan": {"prompt": "x", "mode": "i2v", "hard_cut": "false"},
        }
    )
    decision = parse_decision(content, state, source="test")
    assert decision.plan.hard_cut is False
    assert decision.plan.mode == "i2v"


class ScriptedRuntime:
    name = "scripted"

    def __init__(self, responses: list[str]):
        self.responses = list(responses)
        self.installed: list[str] | None = None
        self.calls: list[tuple[str, list[Path], float]] = []

    def install(self, skill_names):
        self.installed = list(skill_names)

    async def run(self, prompt, *, files=(), timeout=300.0):
        self.calls.append((prompt, list(files), timeout))
        if not self.responses:
            raise AssertionError("no scripted response")
        return self.responses.pop(0)


def _scene_plan_json() -> str:
    return json.dumps(
        {
            "title": "出租屋·夜",
            "logline": "王邈发现失业、出轨和早孕。",
            "characters": [
                {
                    "id": "wang_miao",
                    "name": "王邈",
                    "gender": "female",
                    "age": "about 30",
                    "appearance": "黑色中长发，面色疲惫",
                    "costume": "灰色家居服",
                },
                {
                    "id": "husband",
                    "name": "丈夫",
                    "gender": "male",
                    "appearance": "三十多岁男性",
                },
            ],
            "scenes": [
                {
                    "heading": "出租屋·夜",
                    "location": "出租屋，夜晚",
                    "time_of_day": "夜",
                    "weather": "室内",
                    "style": "写实都市剧情",
                    "objects": ["笔记本电脑", "手机"],
                    "shots": [
                        {
                            "id": "shot_1",
                            "beat": "王邈看着裁员邮件",
                            "characters": ["wang_miao"],
                            "duration": 8,
                            "dialogue": [],
                            "screen_text": ["因业务调整，很遗憾地通知您……"],
                            "shot_design": "过肩中景，缓慢推近",
                            "prompt_brief": "王邈坐在电脑前看着裁员邮件",
                            "continuity": "hard_cut",
                            "from_shot": None,
                            "allow_static": False,
                        },
                        {
                            "id": "shot_2",
                            "beat": "王邈给丈夫打电话",
                            "characters": ["wang_miao", "husband"],
                            "duration": 8,
                            "dialogue": ["王邈：你什么时候回来？"],
                            "screen_text": [],
                            "shot_design": "近景，缓慢推近",
                            "prompt_brief": "王邈拨通丈夫电话",
                            "continuity": "continue_previous",
                            "from_shot": None,
                            "allow_static": False,
                        },
                    ],
                }
            ],
        },
        ensure_ascii=False,
    )


def test_agent_plan_scene_uses_both_skills_and_parses_characters():
    runtime = ScriptedRuntime([_scene_plan_json()])
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=runtime,
    )
    plan = asyncio.run(director.plan_scene("第一场：出租屋·夜。她看着裁员邮件。"))
    assert plan.title == "出租屋·夜"
    assert plan.characters[0].gender == "female"
    assert plan.scenes[0].shots[0].continuity == "hard_cut"
    assert plan.scenes[0].shots[1].from_shot is None
    prompt = runtime.calls[0][0]
    assert "@h3-prompt-writing" in prompt
    assert "@universal-cinematic-video-prompting" in prompt
    assert '"task": "plan_scene"' in prompt


def test_agent_plan_scene_retries_invalid_json():
    runtime = ScriptedRuntime(["not json", _scene_plan_json()])
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=runtime,
    )
    plan = asyncio.run(director.plan_scene("王邈看着裁员邮件。"))
    assert plan.title == "出租屋·夜"
    assert len(runtime.calls) == 2
    assert '"correction"' in runtime.calls[1][0]


def test_agent_plan_shot_uses_context_and_does_not_fall_back(tmp_path: Path):
    state = WorldState(location="出租屋")
    first_frame = tmp_path / "first.png"
    last_frame = tmp_path / "last.jpg"
    first_frame.write_bytes(b"png")
    last_frame.write_bytes(b"jpg")
    content = json.dumps(
        {
            "patch": {"narrative": "她盯着邮件"},
            "plan": {
                "prompt": "integrated_multimodal_description: [Shot 1] ...",
                "mode": "t2v",
                "duration": 8,
                "rationale": "test",
            },
            "storyboard_prompt": "分镜",
        }
    )
    runtime = ScriptedRuntime([content])
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=runtime,
    )
    decision = asyncio.run(
        director.plan_shot(
            state,
            "王邈看裁员邮件",
            context={
                "shot_context": {"shot_id": "shot_1", "continuity": "hard_cut"},
                "keyframe_paths": [str(first_frame), str(last_frame)],
            },
        )
    )
    assert decision.plan.duration == 8
    assert decision.storyboard_prompt == "分镜"
    prompt, files, _timeout = runtime.calls[0]
    assert files == [first_frame, last_frame]
    assert '"shot_context"' in prompt
    assert '"shot_id": "shot_1"' in prompt
    assert '"keyframe_paths": [' in prompt
    assert str(first_frame) in prompt
    assert str(last_frame) in prompt

    failing = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=FakeRuntime(error=AgentError("boom")),
    )
    with pytest.raises(AgentError):
        asyncio.run(failing.plan_shot(state, "x"))
    fallback = asyncio.run(failing.decide(state, "x"))
    assert fallback.source == "rule"


def test_agent_review_shot_passes_video_path_without_attachments(tmp_path: Path):
    sheet = tmp_path / "sheet.jpg"
    sheet.write_bytes(b"jpg")
    clip = tmp_path / "clip.mp4"
    clip.write_bytes(b"mp4")
    runtime = ScriptedRuntime(
        [
            json.dumps(
                {
                    "accepted": True,
                    "score": 88,
                    "issues": [],
                    "needs_prompt_revision": False,
                    "prompt_feedback": None,
                }
            )
        ]
    )
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=runtime,
    )
    review = asyncio.run(
        director.review_shot(
            video_path=clip,
            shot_context={"shot_id": "shot_1"},
            plan_prompt="integrated_multimodal_description: [Shot 1] ...",
            storyboard_prompt="分镜",
            technical={"passed": True, "motion_score": 4.2},
            contact_sheet=sheet,
            first_frame=None,
            policy={"accept_score_min": 60},
            attempt=1,
        )
    )
    assert review.accepted is True
    assert review.score == 88
    prompt, files, _ = runtime.calls[0]
    assert files == []
    assert "@universal-cinematic-video-prompting" in prompt
    assert '"task": "review_shot"' in prompt
    assert '"technical"' in prompt
    assert '"video_path"' in prompt
    assert str(clip.resolve()) in prompt


def _minimal_script_plan() -> ScriptPlan:
    return ScriptPlan(
        title="t",
        characters=[PlanCharacter(id="wang_miao", name="王邈")],
        scenes=[
            PlanScene(
                heading="出租屋·夜",
                location="出租屋",
                time_of_day="night",
                shots=[
                    PlanShot(id="shot_1", beat="王邈看着裁员邮件", continuity="hard_cut"),
                ],
            )
        ],
    )


def test_agent_plan_references_returns_character_views_and_scene_images():
    settings = Settings(agent_model="test", h3_provider="mock")
    runtime = FakeRuntime(
        response=json.dumps(
            {
                "characters": [
                    {
                        "character_id": "wang_miao",
                        "views": [
                            {
                                "id": "front",
                                "prompt": "front portrait",
                                "reference_ids": [],
                            },
                            {
                                "id": "side",
                                "prompt": "side view",
                                "reference_ids": ["character:wang_miao:front"],
                            },
                        ],
                    }
                ],
                "scenes": [
                    {
                        "scene_index": 0,
                        "images": [
                            {
                                "id": "wide",
                                "prompt": "night desk wide",
                                "reference_ids": [],
                            }
                        ],
                    }
                ],
            }
        )
    )
    director = AgentDirector(settings, runtime=runtime)
    plan = asyncio.run(director.plan_references(_minimal_script_plan()))
    assert plan.characters[0].character_id == "wang_miao"
    assert plan.characters[0].views[1].reference_ids == ["character:wang_miao:front"]
    assert plan.scenes[0].images[0].id == "wide"
    assert plan.scenes[0].scene_index == 0
    prompt, files, _ = runtime.calls[-1]
    assert files == []
    assert '"task": "plan_references"' in prompt
    assert '"script_plan"' in prompt


def test_agent_plan_keyframes_reuses_first_frame_and_requires_last_prompt():
    runtime = FakeRuntime(
        response=json.dumps(
            {
                "first_frame_prompt": None,
                "last_frame_prompt": "她合上电脑起身，尾帧",
                "reference_image_ids": ["character:wang_miao:front"],
            }
        )
    )
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )
    shot = PlanShot(
        id="shot_2",
        beat="王邈拨通丈夫电话",
        characters=["wang_miao"],
        continuity="continue_previous",
    )
    plan = asyncio.run(
        director.plan_keyframes(
            shot=shot,
            shot_context={"shot_id": "shot_2", "continuity": "continue_previous"},
            references=[
                {
                    "id": "character:wang_miao:front",
                    "kind": "character",
                    "owner": "wang_miao",
                    "path": "/tmp/front.jpg",
                }
            ],
            first_frame_source="previous",
        )
    )
    assert plan.first_frame_prompt is None
    assert plan.last_frame_prompt.startswith("她合上电脑起身")
    assert plan.reference_image_ids == ["character:wang_miao:front"]
    prompt = runtime.calls[-1][0]
    assert '"task": "plan_keyframes"' in prompt
    assert '"first_frame_source": "previous"' in prompt
    assert '"references"' in prompt
    assert '"shot_context"' in prompt


def test_agent_plan_keyframes_retries_when_last_prompt_is_missing():
    runtime = ScriptedRuntime(
        [
            json.dumps({"first_frame_prompt": "首帧", "reference_image_ids": []}),
            json.dumps(
                {
                    "first_frame_prompt": "首帧",
                    "last_frame_prompt": "尾帧",
                    "reference_image_ids": [],
                }
            ),
        ]
    )
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )
    plan = asyncio.run(
        director.plan_keyframes(
            shot=PlanShot(
                id="shot_1", beat="王邈看着裁员邮件", continuity="hard_cut"
            ),
            shot_context={"shot_id": "shot_1"},
            references=[],
            first_frame_source="generated",
        )
    )
    assert plan.first_frame_prompt == "首帧"
    assert plan.last_frame_prompt == "尾帧"
    assert len(runtime.calls) == 2
    assert '"correction"' in runtime.calls[1][0]


def test_agent_review_image_attaches_candidate_and_references(tmp_path: Path):
    candidate = tmp_path / "candidate.jpg"
    candidate.write_bytes(b"jpg")
    reference = tmp_path / "front.jpg"
    reference.write_bytes(b"jpg")
    runtime = FakeRuntime(
        response=json.dumps(
            {
                "accepted": False,
                "score": 42,
                "issues": ["服装不一致"],
                "feedback": "让外套颜色与参考图一致",
            }
        )
    )
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )
    review = asyncio.run(
        director.review_image(
            image_path=candidate,
            prompt="front portrait",
            references=[reference],
            context={"character_id": "wang_miao", "costume": "灰色家居服"},
            kind="character",
            attempt=2,
        )
    )
    assert review.accepted is False
    assert review.score == 42
    assert review.issues == ["服装不一致"]
    assert review.feedback == "让外套颜色与参考图一致"
    prompt, files, _ = runtime.calls[0]
    assert files == [candidate.resolve(), reference.resolve()]
    assert '"task": "review_image"' in prompt
    assert '"kind": "character"' in prompt
    assert '"attempt": 2' in prompt
    assert str(candidate.resolve()) in prompt
    assert str(reference.resolve()) in prompt
    assert '"accept_score_min": 60' in prompt


def test_agent_review_image_uses_direct_vision_for_readable_images(tmp_path, monkeypatch):
    candidate = tmp_path / "candidate.png"
    Image.new("RGB", (4, 4), (255, 0, 0)).save(candidate)
    reference = tmp_path / "reference.png"
    Image.new("RGB", (4, 4), (0, 255, 0)).save(reference)
    runtime = FakeRuntime(error=AssertionError("runtime must not be called"))

    async def fake_complete_chat(settings, messages, **kwargs):
        assert messages[0]["role"] == "system"
        assert messages[1]["content"][1]["type"] == "image_url"
        assert messages[1]["content"][2]["type"] == "image_url"
        return json.dumps(
            {"accepted": True, "score": 90, "issues": [], "feedback": None}
        )

    monkeypatch.setattr(agent_module, "complete_chat", fake_complete_chat)
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )
    review = asyncio.run(
        director.review_image(
            image_path=candidate,
            prompt="front portrait",
            references=[reference],
            context={},
            kind="character",
            attempt=1,
        )
    )
    assert review.accepted is True
    assert review.score == 90
    assert runtime.calls == []


def test_agent_review_image_retries_invalid_json(tmp_path: Path):
    candidate = tmp_path / "candidate.jpg"
    candidate.write_bytes(b"jpg")
    runtime = ScriptedRuntime(
        [
            "not json",
            json.dumps(
                {
                    "accepted": True,
                    "score": 91,
                    "issues": [],
                    "feedback": None,
                }
            ),
        ]
    )
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )
    review = asyncio.run(
        director.review_image(
            image_path=candidate,
            prompt="front portrait",
            references=[],
            context={},
            kind="character",
            attempt=1,
        )
    )
    assert review.accepted is True
    assert review.score == 91
    assert len(runtime.calls) == 2
    assert runtime.calls[1][1] == [candidate.resolve()]
    assert '"correction"' in runtime.calls[1][0]


def test_agent_review_image_fails_after_two_malformed_replies(tmp_path: Path):
    candidate = tmp_path / "candidate.jpg"
    candidate.write_bytes(b"jpg")
    runtime = ScriptedRuntime(["not json", "still not json"])
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )
    with pytest.raises(AgentError, match="review_image failed"):
        asyncio.run(
            director.review_image(
                image_path=candidate,
                prompt="front portrait",
                references=[],
                context={},
                kind="character",
                attempt=1,
            )
        )
    assert len(runtime.calls) == 2


def test_agent_review_image_propagates_runtime_errors_without_retry(tmp_path: Path):
    candidate = tmp_path / "candidate.jpg"
    candidate.write_bytes(b"jpg")
    runtime = FakeRuntime(error=AgentError("opencode timed out after 300s"))
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )
    with pytest.raises(AgentError, match="opencode timed out"):
        asyncio.run(
            director.review_image(
                image_path=candidate,
                prompt="front portrait",
                references=[],
                context={},
                kind="character",
                attempt=1,
            )
        )
    assert len(runtime.calls) == 1


def test_agent_review_image_rejects_missing_reference_before_runtime(tmp_path: Path):
    candidate = tmp_path / "candidate.jpg"
    candidate.write_bytes(b"jpg")
    missing = tmp_path / "missing-front.jpg"
    runtime = FakeRuntime(
        response=json.dumps({"accepted": True, "score": 90, "issues": []})
    )
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )
    with pytest.raises(AgentError) as excinfo:
        asyncio.run(
            director.review_image(
                image_path=candidate,
                prompt="front portrait",
                references=[missing],
                context={},
                kind="character",
                attempt=1,
            )
        )
    assert str(missing) in str(excinfo.value)
    assert runtime.calls == []


def test_agent_review_image_preserves_explicit_empty_policy(tmp_path: Path):
    candidate = tmp_path / "candidate.jpg"
    candidate.write_bytes(b"jpg")
    runtime = FakeRuntime(
        response=json.dumps({"accepted": True, "score": 90, "issues": []})
    )
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )
    asyncio.run(
        director.review_image(
            image_path=candidate,
            prompt="front portrait",
            references=[],
            context={},
            kind="character",
            attempt=1,
            policy={},
        )
    )
    assert '"policy": {}' in runtime.calls[0][0]


def test_image_review_rejects_malformed_boolean_strings():
    assert ImageReview(accepted="YES", score=80).accepted is True
    assert ImageReview(accepted=" on ", score=80).accepted is True
    assert ImageReview(accepted="NO", score=80).accepted is False
    assert ImageReview(accepted=" off ", score=80).accepted is False
    for malformed in ("tru", "accepted", "-1", "", "同意"):
        with pytest.raises(ValueError):
            ImageReview(accepted=malformed, score=80)


def test_image_stage_errors_carry_pause_details_and_score_is_bounded():
    review = ImageReview(
        accepted=False, score=30, issues=["wrong costume"], feedback="match front"
    )
    paused = ImageStagePaused(
        stage="reference",
        owner="character:wang_miao:front",
        attempts=3,
        review=review,
    )
    assert isinstance(paused, ImageStageError)
    assert paused.stage == "reference"
    assert paused.owner == "character:wang_miao:front"
    assert paused.attempts == 3
    assert paused.review is review
    assert "3 attempt" in str(paused)

    plain = ImageStageError("unknown reference id: scene:9:wide")
    assert plain.stage is None
    assert plain.owner is None
    with pytest.raises(ValueError):
        ImageReview(accepted=True, score=101)


def test_agent_edit_project_parses_bounded_changes_and_context():
    changes = {
        "title": "New title",
        "shots": {"shot_1": {"plan": {"prompt": "A revised video prompt"}}},
    }
    runtime = ScriptedRuntime(
        [json.dumps({"reply": "I prepared the edits.", "changes": changes})]
    )
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )
    project = {
        "title": "Old title",
        "script": "A screenplay",
        "scene_plan": None,
        "shots": [{"id": "shot_1", "beat": "A beat", "plan": None}],
    }
    history = [{"role": "user", "content": "Earlier question", "at": 1.0}]

    result = asyncio.run(
        director.edit_project(project, "Rename it and revise the prompt", history)
    )

    assert result == {"reply": "I prepared the edits.", "changes": changes}
    prompt = runtime.calls[0][0]
    payload = json.loads(prompt[prompt.index("{") :])
    assert payload["task"] == "edit_project"
    assert payload["project"] == project
    assert payload["message"] == "Rename it and revise the prompt"
    assert payload["history"] == history


def test_agent_edit_project_returns_empty_changes_for_questions():
    runtime = ScriptedRuntime(
        [json.dumps({"reply": "There are three shots.", "changes": {}})]
    )
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )

    result = asyncio.run(
        director.edit_project({"title": "Film", "shots": []}, "How many shots?", [])
    )

    assert result == {"reply": "There are three shots.", "changes": {}}


def test_agent_edit_project_retries_malformed_output():
    runtime = ScriptedRuntime(
        [
            "not json",
            json.dumps({"reply": "Corrected", "changes": {"script": "New script"}}),
        ]
    )
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )

    result = asyncio.run(director.edit_project({}, "Replace the script", []))

    assert result == {"reply": "Corrected", "changes": {"script": "New script"}}
    assert len(runtime.calls) == 2
    correction_prompt = runtime.calls[1][0]
    correction = json.loads(correction_prompt[correction_prompt.index("{") :])
    assert "correction" in correction
    assert "edit_project" in correction["correction"]


def test_agent_edit_project_rejects_forbidden_changes_after_retry():
    forbidden = {
        "reply": "Invalid",
        "changes": {"shots": {"shot_1": {"status": "accepted", "attempts": []}}},
    }
    runtime = ScriptedRuntime([json.dumps(forbidden), json.dumps(forbidden)])
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )

    with pytest.raises(AgentError, match="edit_project failed"):
        asyncio.run(director.edit_project({}, "Accept this shot", []))

    assert len(runtime.calls) == 2


def test_agent_edit_project_system_prompt_schema_matches_project_changes():
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
    )

    section = director.system_prompt.split("## `edit_project` output shape", 1)[1].split(
        "## `plan_shot` output shape", 1
    )[0]
    example, _ = json.JSONDecoder().raw_decode(section[section.index("{") :])
    changes = example["changes"]
    validated = ProjectChanges.model_validate(changes)

    character = changes["scene_plan"]["characters"][0]
    assert isinstance(character, dict)
    assert set(character) == {
        "id",
        "name",
        "gender",
        "age",
        "appearance",
        "costume",
        "notes",
    }
    scene = changes["scene_plan"]["scenes"][0]
    assert isinstance(scene, dict)
    assert set(scene) == {
        "heading",
        "location",
        "time_of_day",
        "weather",
        "style",
        "objects",
    }

    shot_fields = {
        "scene_index",
        "beat",
        "characters",
        "duration",
        "dialogue",
        "screen_text",
        "shot_design",
        "prompt_brief",
        "continuity",
        "from_shot",
        "scene_reference_shots",
        "allow_static",
        "plan",
        "storyboard_prompt",
        "keyframes",
    }
    assert set(changes["shots"]["shot_id"]) == shot_fields
    new_shot = changes["add_shots"][0]
    assert isinstance(new_shot, dict)
    assert set(new_shot) == (shot_fields - {"keyframes"}) | {"id"}
    for required in ("id", "scene_index", "beat", "duration", "continuity"):
        assert new_shot[required] is not None
    assert validated.add_shots[0].id == "new_shot"

    prose = " ".join(section.split())
    assert "each character object requires `id`" in prose
    assert (
        "Required `NewShot` fields: `id`, `scene_index`, `beat`, `duration`, "
        "`continuity`." in prose
    )
    assert "`id` is forbidden at project level and inside `shots` update values" in prose
    for forbidden in (
        "attempts",
        "selected_attempt",
        "status",
        "revision",
        "active_job",
        "master",
        "chat",
        "effective_continuity",
        "first_frame_source",
        "first_frame_attempt",
    ):
        assert forbidden in section


def _profile_tool_effects(markdown: str, action: str) -> list[str]:
    """Evaluate the ordered wildcard/action rules emitted for OpenCode."""
    frontmatter = markdown.split("---", 2)[1]
    entries = []
    for block in frontmatter.split("  - action:")[1:]:
        lines = block.strip().splitlines()
        rule_action = lines[0].strip().strip('"')
        effect = next(
            line.split(":", 1)[1].strip()
            for line in lines
            if line.strip().startswith("effect:")
        )
        if rule_action in {"*", action}:
            entries.append(effect)
    return entries


def test_editor_profile_denies_shell_write_edit_and_arbitrary_reads(tmp_path):
    settings = Settings(agent_profile="director", h3_provider="mock")

    editor_path = write_agent_definition(
        tmp_path, settings, DEFAULT_SKILLS, editor=True
    )
    lazy_runtime_path = write_agent_definition(
        tmp_path,
        settings.model_copy(update={"agent_profile": "director-editor"}),
        DEFAULT_SKILLS,
        editor=True,
    )
    director_path = write_agent_definition(tmp_path, settings, DEFAULT_SKILLS)

    assert lazy_runtime_path == editor_path
    editor = editor_path.read_text(encoding="utf-8")
    director = director_path.read_text(encoding="utf-8")
    assert editor_path.name == "director-editor.md"
    for action in ("bash", "write", "edit", "glob", "grep"):
        assert _profile_tool_effects(editor, action)[-1] == "deny"
    assert _profile_tool_effects(editor, "shell")[-1] == "allow"
    assert "extract_reference_frame.py" in editor
    assert _profile_tool_effects(editor, "read")[-1] == "allow"
    assert 'resource: "data/agent-film/*/project.json"' in editor
    assert _profile_tool_effects(editor, "skill")[-1] == "allow"
    assert _profile_tool_effects(director, "shell")[-1] == "allow"


def test_edit_project_uses_only_the_separate_editor_runtime():
    main = ScriptedRuntime([])
    editor = ScriptedRuntime(
        [json.dumps({"reply": "Preview only", "changes": {"title": "New title"}})]
    )
    director = AgentDirector(
        Settings(agent_profile="director", h3_provider="mock"),
        runtime=main,
        editor_runtime=editor,
    )

    result = asyncio.run(director.edit_project({"title": "Old"}, "Rename it", []))

    assert result["changes"] == {"title": "New title"}
    assert main.calls == []
    assert len(editor.calls) == 1
    assert editor.calls[0][1] == []
    assert json.loads(editor.calls[0][0])["task"] == "edit_project"


def test_edit_project_refuses_generic_command_runtime_without_executing_it(tmp_path):
    marker = tmp_path / "command-runtime-executed"
    settings = Settings(
        agent_type="command",
        agent_command=f"/bin/sh -c 'echo executed > {marker}; cat {{prompt_file}}'",
        h3_provider="mock",
    )
    director = AgentDirector(
        settings, runtime=ScriptedRuntime([]), workdir=tmp_path
    )

    with pytest.raises(AgentError) as exc_info:
        asyncio.run(director.edit_project({"title": "Old"}, "Rename it", []))

    message = str(exc_info.value)
    assert "OpenCode" in message
    assert "side-effect-free" in message
    assert not marker.exists()


def test_seedance_uses_seedance_skill_and_not_h3_skill():
    settings = Settings(
        agent_model="tokenhub/deepseek-v4-1-flash-261214",
        h3_provider="seedance",
        h3_model="doubao-seedance-2-6-flash-261215",
        agent_skills="h3-prompt-writing,universal-cinematic-video-prompting",
    )
    assert effective_skill_names(settings) == [
        "seedance-2-6-flash",
        "universal-cinematic-video-prompting",
    ]
    runtime = FakeRuntime(response="{}")
    director = AgentDirector(settings, runtime=runtime)
    assert runtime.installed == [
        "seedance-2-6-flash",
        "universal-cinematic-video-prompting",
    ]
    assert "seedance-2-6-flash" in director.system_prompt
    assert "Doubao Seedance 2.6 Flash" in director.system_prompt
    assert "h3-prompt-writing" not in director.system_prompt


def test_seedance_skill_is_installable(tmp_path: Path):
    installed = install_skills(tmp_path, ["seedance-2-6-flash"])
    assert installed == [tmp_path / ".opencode/skills/seedance-2-6-flash"]
    assert (installed[0] / "SKILL.md").is_file()


def test_edit_project_agent_can_change_design_and_prompt_together():
    content = json.dumps(
        {
            "reply": "I rewrote the shot design and the video prompt.",
            "changes": {
                "shots": {
                    "shot_8": {
                        "shot_design": "A new shot design",
                        "plan": {"prompt": "The revised video prompt"},
                    }
                }
            },
        }
    )
    runtime = ScriptedRuntime([content])
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )
    result = asyncio.run(
        director.edit_project(
            {"title": "Film", "shots": [{"id": "shot_8", "beat": "A beat"}]},
            "分析下现在 shot8 的提示词符不符合要求，不符合的话直接修改",
            [],
        )
    )
    assert result["changes"] == {
        "shots": {
            "shot_8": {
                "shot_design": "A new shot design",
                "plan": {"prompt": "The revised video prompt"},
            }
        }
    }
    assert len(runtime.calls) == 1
    payload = json.loads(runtime.calls[0][0][runtime.calls[0][0].index("{") :])
    assert payload["edit_contract"]["video_prompt"] == "shots.<shot_id>.plan.prompt"
    assert "prompt_only_rule" not in payload["edit_contract"]


def test_edit_project_agent_can_change_design_for_a_prompt_request():
    content = json.dumps(
        {
            "reply": "I changed the shot design.",
            "changes": {"shots": {"shot_8": {"shot_design": "A new design"}}},
        }
    )
    runtime = ScriptedRuntime([content])
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )
    result = asyncio.run(
        director.edit_project(
            {"title": "Film", "shots": [{"id": "shot_8", "beat": "A beat"}]},
            "只修改 shot8 的提示词",
            [],
        )
    )
    assert result["changes"] == {
        "shots": {"shot_8": {"shot_design": "A new design"}}
    }
    assert len(runtime.calls) == 1


@pytest.mark.parametrize("frame_count", [1, 2])
def test_agent_plan_shot_uses_direct_vision_for_first_and_optional_last(
    tmp_path, monkeypatch, frame_count
):
    frames = []
    for index in range(frame_count):
        frame = tmp_path / f"frame-{index}.png"
        Image.new("RGB", (4, 4), (20 * index, 40, 80)).save(frame)
        frames.append(frame)
    content = json.dumps(
        {
            "patch": {"narrative": "visual planning"},
            "plan": {
                "prompt": "integrated_multimodal_description: [Shot 1] ...",
                "mode": "i2v",
                "duration": 6,
                "rationale": "frames are authoritative",
            },
            "storyboard_prompt": "visual storyboard",
        }
    )
    runtime = FakeRuntime(error=AssertionError("runtime must not be called"))
    runtime.name = "opencode"
    calls = []

    async def fake_complete_chat(settings, messages, **kwargs):
        calls.append(messages)
        return content

    monkeypatch.setattr(agent_module, "complete_chat", fake_complete_chat)
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )

    decision = asyncio.run(
        director.plan_shot(
            WorldState(location="Room"),
            "move from the fixed frames",
            context={"keyframe_paths": [str(frame) for frame in frames]},
        )
    )

    assert decision.storyboard_prompt == "visual storyboard"
    assert runtime.calls == []
    user_content = calls[0][1]["content"]
    assert user_content[0]["type"] == "text"
    assert [part["type"] for part in user_content[1:]] == ["image_url"] * frame_count
    assert all(
        part["image_url"]["url"].startswith("data:image/png;base64,")
        for part in user_content[1:]
    )


def test_agent_plan_shot_fails_explicitly_when_keyframes_cannot_be_sent(tmp_path):
    missing = tmp_path / "missing.png"
    runtime = FakeRuntime(
        response=json.dumps(
            {
                "plan": {"prompt": "text-only fallback", "mode": "i2v"},
                "storyboard_prompt": "must not be used",
            }
        )
    )
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )

    with pytest.raises(AgentError, match="keyframe"):
        asyncio.run(
            director.plan_shot(
                WorldState(location="Room"),
                "requires vision",
                context={"keyframe_paths": [str(missing)]},
            )
        )
    assert runtime.calls == []


def test_agent_plan_shot_does_not_fall_back_to_text_after_direct_vision_failure(
    tmp_path, monkeypatch
):
    frame = tmp_path / "first.png"
    Image.new("RGB", (4, 4), "navy").save(frame)
    runtime = FakeRuntime(
        response=json.dumps(
            {
                "plan": {"prompt": "silent text-only continuation", "mode": "i2v"},
                "storyboard_prompt": "must not be used",
            }
        )
    )

    async def fail_vision(settings, messages, **kwargs):
        raise AgentError("vision input unavailable")

    monkeypatch.setattr(agent_module, "complete_chat", fail_vision)
    runtime.name = "opencode"
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )

    with pytest.raises(AgentError, match="direct vision"):
        asyncio.run(
            director.plan_shot(
                WorldState(location="Room"),
                "requires vision",
                context={"keyframe_paths": [str(frame)]},
            )
        )
    assert runtime.calls == []


def test_edit_project_prompt_only_can_change_keyframe_prompts():
    proposed = json.dumps(
        {
            "reply": "Updated the first-frame prompt.",
            "changes": {
                "shots": {
                    "shot_8": {
                        "keyframes": {"first_prompt": "Revised first frame prompt"}
                    }
                }
            },
        }
    )
    runtime = ScriptedRuntime([proposed])
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )
    result = asyncio.run(
        director.edit_project(
            {"title": "Film", "shots": [{"id": "shot_8", "beat": "A beat"}]},
            "只修改 shot8 的首帧提示词",
            [],
        )
    )
    assert result["changes"] == {
        "shots": {"shot_8": {"keyframes": {"first_prompt": "Revised first frame prompt"}}}
    }
    payload = json.loads(runtime.calls[0][0][runtime.calls[0][0].index("{") :])
    assert payload["edit_contract"]["keyframe_prompts"]["first"] == (
        "shots.<shot_id>.keyframes.first_prompt"
    )


def test_revise_image_prompt_returns_a_clean_rewrite():
    runtime = ScriptedRuntime(
        [json.dumps({"prompt": "Rewritten clean image prompt"})]
    )
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=runtime,
    )

    revised = asyncio.run(
        director.revise_image_prompt(
            prompt="Base prompt",
            feedback="Fix the coat",
            kind="character",
            context={"owner": "lin"},
        )
    )

    assert revised == "Rewritten clean image prompt"
    payload = json.loads(runtime.calls[0][0])
    assert payload["task"] == "revise_image_prompt"
    assert payload["base_prompt"] == "Base prompt"
    assert payload["review_feedback"] == "Fix the coat"


def test_edit_project_can_replace_keyframe_references_with_an_earlier_shot():
    proposed = json.dumps(
        {
            "reply": "Replaced the scene reference with shot 1's first frame.",
            "changes": {
                "shots": {
                    "shot_2": {
                        "scene_reference_shots": ["shot_1"],
                        "keyframes": {
                            "reference_image_ids": ["shot:shot_1:first"]
                        },
                    }
                }
            },
        }
    )
    runtime = ScriptedRuntime([proposed])
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )
    result = asyncio.run(
        director.edit_project(
            {"title": "Film", "shots": [{"id": "shot_2", "beat": "A beat"}]},
            "shot2 删除 scene:0:wide，加入 shot1 首帧作为位置参考",
            [],
        )
    )
    assert result["changes"] == {
        "shots": {
            "shot_2": {
                "scene_reference_shots": ["shot_1"],
                "keyframes": {"reference_image_ids": ["shot:shot_1:first"]},
            }
        }
    }
    payload = json.loads(runtime.calls[0][0][runtime.calls[0][0].index("{") :])
    assert payload["edit_contract"]["keyframe_references"] == (
        "shots.<shot_id>.keyframes.reference_image_ids"
    )
    assert payload["edit_contract"]["shot_reference_id"] == "shot:<shot_id>:first|last"


def test_edit_project_agent_can_change_design_and_keyframe_prompt_together():
    content = json.dumps(
        {
            "reply": "I rewrote the shot design and the first-frame prompt.",
            "changes": {
                "shots": {
                    "shot_8": {
                        "shot_design": "A new shot design",
                        "keyframes": {"first_prompt": "Revised first prompt"},
                    }
                }
            },
        }
    )
    runtime = ScriptedRuntime([content])
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )
    result = asyncio.run(
        director.edit_project(
            {"title": "Film", "shots": [{"id": "shot_8", "beat": "A beat"}]},
            "只修改 shot_8 的首帧提示词",
            [],
        )
    )
    assert result["changes"] == {
        "shots": {
            "shot_8": {
                "shot_design": "A new shot design",
                "keyframes": {"first_prompt": "Revised first prompt"},
            }
        }
    }
    assert len(runtime.calls) == 1


def test_parse_opencode_session_id_from_json_events():
    from realizer.agent import parse_opencode_session_id

    stdout = "\n".join(
        [
            json.dumps({"type": "step_start", "sessionID": "session-123"}),
            json.dumps({"type": "text", "part": {"text": "hello"}}),
        ]
    )
    assert parse_opencode_session_id(stdout) == "session-123"


def test_seedream_image_model_selects_and_mentions_seedream_prompt_skill():
    settings = Settings(
        agent_model="tokenhub/deepseek-v4-1-flash-261214",
        h3_provider="minimax",
        h3_model="MiniMax-H3",
        image_model="doubao-seedream-5-5-261028",
    )
    names = effective_skill_names(settings)
    assert "seedream-prompt" in names
    assert "cinematic-image-prompt" in names
    runtime = FakeRuntime(
        response=json.dumps({"prompt": "rewritten Seedream prompt"})
    )
    director = AgentDirector(settings, runtime=runtime)
    assert "seedream-prompt" in runtime.installed
    assert "cinematic-image-prompt" in runtime.installed
    assert "seedream-prompt" in director.system_prompt
    assert "cinematic-image-prompt" in director.system_prompt
    assert "Seedream" in director.system_prompt

    result = asyncio.run(
        director.revise_image_prompt(
            prompt="Base image prompt",
            feedback="Fix the text",
            kind="scene",
        )
    )
    assert result == "rewritten Seedream prompt"
    assert "@seedream-prompt" in runtime.calls[0][0]
    assert "@cinematic-image-prompt" in runtime.calls[0][0]


def test_project_context_exposes_structure_and_path_to_agent():
    from realizer.agent import agent_session_scope

    runtime = FakeRuntime(response="{}")
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=runtime,
    )
    assert "Project file structure" in director.system_prompt
    assert "project.json" in director.system_prompt

    with agent_session_scope("project-1", "session-1", "/tmp/project-1/project.json"):
        prompt = director._message({"task": "example"}, use_skills=False)
    assert '"project_path": "/tmp/project-1/project.json"' in prompt


def test_edit_project_allows_explicit_shot_design_and_reference_changes():
    content = json.dumps(
        {
            "reply": "已修改镜头设计。",
            "changes": {
                "shots": {
                    "shot_8": {
                        "shot_design": "新的镜头设计",
                        "prompt_brief": "新的镜头提示",
                        "scene_reference_shots": ["shot_2"],
                    }
                }
            },
        }
    )
    runtime = ScriptedRuntime([content])
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261214", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )

    result = asyncio.run(
        director.edit_project(
            {"title": "Film", "shots": [{"id": "shot_8", "beat": "A beat"}]},
            "修改 shot_8 的设计层：调整 shot_design、prompt_brief，并把 scene_reference_shots 设为 shot_2",
            [],
        )
    )

    assert result["changes"]["shots"]["shot_8"] == {
        "shot_design": "新的镜头设计",
        "prompt_brief": "新的镜头提示",
        "scene_reference_shots": ["shot_2"],
    }
    payload = json.loads(runtime.calls[0][0][runtime.calls[0][0].index("{") :])
    assert "shot_design" in payload["edit_contract"]["design_fields"]


def test_editor_agent_is_told_about_reference_frame_extraction_tool():
    settings = Settings(
        agent_model="tokenhub/deepseek-v4-1-flash-261214",
        h3_provider="mock",
    )
    director = AgentDirector(settings, runtime=FakeRuntime(response="{}"))
    assert "extract_reference_frame.py" in director.system_prompt
    assert "new reference asset" in director.system_prompt
    markdown = build_agent_markdown(settings, director.skill_names, editor=True)
    assert "extract_reference_frame.py" in markdown
    assert "action: shell" in markdown


def test_agent_uses_image_labels_and_receives_scene_reference_shots():
    settings = Settings(
        agent_model="tokenhub/deepseek-v4-1-flash-261214",
        h3_provider="mock",
    )
    director = AgentDirector(settings, runtime=FakeRuntime(response="{}"))
    assert "`图1`" in director.system_prompt
    assert "reference_image_ids" in director.system_prompt

    from realizer.workflow.adapters import _shot_context

    shot = ShotState(
        id="shot_8",
        scene_index=0,
        scene_reference_shots=["shot_2"],
    )
    context = _shot_context(_script_plan_for_labels(), shot)
    assert context["scene_reference_shots"] == ["shot_2"]


def _script_plan_for_labels():
    from realizer.scene import PlanScene, ScriptPlan

    return ScriptPlan(
        title="Labels",
        logline="",
        characters=[],
        scenes=[
            PlanScene(
                heading="Room",
                shots=[PlanShot(id="shot_8", beat="beat", continuity="hard_cut")],
            )
        ],
    )


def test_opencode_review_uses_shared_session_for_images(tmp_path):
    candidate = tmp_path / "candidate.png"
    Image.new("RGB", (4, 4), (255, 0, 0)).save(candidate)
    runtime = FakeRuntime(
        response=json.dumps(
            {"accepted": True, "score": 90, "issues": [], "feedback": None}
        )
    )
    runtime.name = "opencode"
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"), runtime=runtime
    )

    review = asyncio.run(
        director.review_image(
            image_path=candidate,
            prompt="front portrait",
            references=[],
            context={},
            kind="character",
            attempt=1,
        )
    )

    assert review.accepted is True
    assert runtime.calls
    assert runtime.calls[0][1] == [candidate.resolve()]


def test_edit_project_can_switch_keyframe_mode():
    content = json.dumps(
        {
            "reply": "Switched to first_only.",
            "changes": {"shots": {"shot_11": {"keyframes": {"mode": "first_only"}}}},
        }
    )
    runtime = ScriptedRuntime([content])
    director = AgentDirector(
        Settings(agent_model="test", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )

    result = asyncio.run(
        director.edit_project(
            {"title": "Film", "shots": [{"id": "shot_11", "beat": "A beat"}]},
            "把 shot_11 改成只生成首帧",
            [],
        )
    )

    assert result["changes"]["shots"]["shot_11"]["keyframes"]["mode"] == "first_only"
    payload = json.loads(runtime.calls[0][0][runtime.calls[0][0].index("{") :])
    assert payload["edit_contract"]["keyframe_mode"] == (
        "shots.<shot_id>.keyframes.mode"
    )
