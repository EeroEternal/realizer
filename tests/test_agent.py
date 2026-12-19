from __future__ import annotations

import asyncio
import json
import sqlite3
from pathlib import Path

import pytest

from realizer.agent import (
    AgentDirector,
    AgentError,
    CommandRuntime,
    DEFAULT_SKILLS,
    _opencode_args,
    install_skills,
    parse_opencode_output,
    parse_skill_names,
    write_agent_definition,
)
from realizer.config import Settings
from realizer.director import parse_decision
from realizer.projects import ProjectChanges
from realizer.session import Store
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
        agent_model="tokenhub/deepseek-v4-1-flash-261017",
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
    assert runtime.installed == list(DEFAULT_SKILLS)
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
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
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
        agent_model="tokenhub/deepseek-v4-1-flash-261017",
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
    assert "steps: 24" in text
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
        "tokenhub/deepseek-v4-1-flash-261017",
        "hello",
        [frame],
        standalone=True,
    )
    assert args[:2] == ["/bin/opencode", "run"]
    assert "--standalone" in args
    assert args[args.index("--agent") + 1] == "director"
    assert args[args.index("--model") + 1] == "tokenhub/deepseek-v4-1-flash-261017"
    assert args[args.index("--file") + 1] == str(frame)
    assert args[-1] == "hello"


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
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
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
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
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
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
        runtime=runtime,
    )
    plan = asyncio.run(director.plan_scene("王邈看着裁员邮件。"))
    assert plan.title == "出租屋·夜"
    assert len(runtime.calls) == 2
    assert '"correction"' in runtime.calls[1][0]


def test_agent_plan_shot_uses_context_and_does_not_fall_back(tmp_path: Path):
    state = WorldState(location="出租屋")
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
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
        runtime=runtime,
    )
    decision = asyncio.run(
        director.plan_shot(
            state,
            "王邈看裁员邮件",
            context={"shot_context": {"shot_id": "shot_1", "continuity": "hard_cut"}},
        )
    )
    assert decision.plan.duration == 8
    assert decision.storyboard_prompt == "分镜"
    prompt = runtime.calls[0][0]
    assert '"shot_context"' in prompt
    assert '"shot_id": "shot_1"' in prompt

    failing = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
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
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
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


def test_agent_edit_project_parses_bounded_changes_and_context():
    changes = {
        "title": "New title",
        "shots": {"shot_1": {"plan": {"prompt": "A revised video prompt"}}},
    }
    runtime = ScriptedRuntime(
        [json.dumps({"reply": "I prepared the edits.", "changes": changes})]
    )
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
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
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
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
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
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
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
        runtime=ScriptedRuntime([]),
        editor_runtime=runtime,
    )

    with pytest.raises(AgentError, match="edit_project failed"):
        asyncio.run(director.edit_project({}, "Accept this shot", []))

    assert len(runtime.calls) == 2


def test_agent_edit_project_system_prompt_schema_matches_project_changes():
    director = AgentDirector(
        Settings(agent_model="tokenhub/deepseek-v4-1-flash-261017", h3_provider="mock"),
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
        "allow_static",
        "plan",
        "storyboard_prompt",
    }
    assert set(changes["shots"]["shot_id"]) == shot_fields
    new_shot = changes["add_shots"][0]
    assert isinstance(new_shot, dict)
    assert set(new_shot) == shot_fields | {"id"}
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
    for action in ("shell", "bash", "write", "edit", "read", "glob", "grep"):
        assert _profile_tool_effects(editor, action)[-1] == "deny"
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
