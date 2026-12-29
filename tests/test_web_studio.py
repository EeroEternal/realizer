"""Static and route checks for the self-contained Studio frontend."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest
from fastapi.testclient import TestClient

from realizer.config import Settings
from realizer.server import create_app

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def read_web(name: str) -> str:
    return (WEB / name).read_text(encoding="utf-8")


@pytest.fixture
def client(tmp_path: Path):
    settings = Settings(
        director="rule",
        h3_provider="mock",
        data_dir=str(tmp_path / "data"),
    )
    with TestClient(create_app(settings)) as test_client:
        yield test_client


def test_studio_page_and_fixed_asset_routes(client: TestClient):
    studio = read_web("studio.html")

    for path in ("/studio", "/studio/project-1"):
        response = client.get(path)
        assert response.status_code == 200
        assert response.headers["content-type"].startswith("text/html")
        assert response.text == studio

    css = client.get("/studio.css")
    assert css.status_code == 200
    assert css.headers["content-type"].startswith("text/css")
    assert css.text == read_web("studio.css")

    js = client.get("/studio.js")
    assert js.status_code == 200
    assert js.headers["content-type"].startswith("text/javascript")
    assert js.text == read_web("studio.js")


def test_studio_html_has_an_accessible_shell_and_no_javascript_state():
    html = read_web("studio.html")

    assert 'id="app"' in html
    assert 'href="/studio.css' in html
    assert 'src="/studio.js' in html
    assert 'href="/studio"' in html
    assert 'href="/tasks"' in html
    assert "Realizer" in html
    assert "Studio" in html
    assert 'aria-live="polite"' in html
    assert re.search(r'<div id="studio-state"[^>]*\bhidden\b', html)
    assert "<noscript>" in html
    assert "请启用 JavaScript" in html


def test_existing_index_and_task_center_pages_are_unchanged(client: TestClient):
    index = client.get("/")
    tasks = client.get("/tasks")

    assert index.status_code == 200
    assert index.text == read_web("index.html")
    assert tasks.status_code == 200
    assert tasks.text == read_web("tasks.html")


def test_project_list_and_create_use_the_project_api():
    js = read_web("studio.js")

    assert 'fetch("/api/projects"' in js
    assert 'method: "POST"' in js
    assert "JSON.stringify({ title, script })" in js
    assert "renderProjectList" in js
    assert "createProject" in js
    assert "project-list" in js
    assert "new-project" in js
    assert "/studio/" in js
    assert "encodeURIComponent" in js
    assert "cover_url" in js


def test_script_editor_loads_detail_and_saves_explicit_revisioned_changes():
    js = read_web("studio.js")

    assert "/api/projects/${encodeURIComponent(" in js
    assert 'method: "PATCH"' in js
    assert "base_revision" in js
    assert "changes" in js
    assert "project-title" in js
    assert "project-script" in js
    assert "保存剧本" in js
    assert "loadProject" in js
    assert "saveScript" in js
    assert "revision" in js


def test_scene_planning_has_replace_confirmation_job_status_and_polling():
    js = read_web("studio.js")

    assert "生成分镜" in js
    assert "/plan-scene" in js
    assert "startPlanScene" in js
    assert "JSON.stringify({ replace })" in js
    assert "window.confirm" in js
    assert "归档" in js
    assert "active_job" in js
    assert "last_job" in js
    assert "pollProjectJob" in js
    assert "setTimeout" in js
    assert "2000" in js
    for status in ("queued", "running", "succeeded", "failed"):
        assert status in js


def test_script_stage_warns_about_stale_plans_and_summarizes_scenes_and_characters():
    js = read_web("studio.js")

    assert "scene_plan_stale" in js
    assert "scene_plan" in js
    assert "characters" in js
    assert "scenes" in js
    assert "renderSceneSummary" in js
    assert "renderCharacterSummary" in js
    assert "剧本已修改" in js
    assert "替换现有分镜" in js


def test_workspace_tabs_use_url_query_state_and_accessible_tab_semantics():
    js = read_web("studio.js")

    for tab in ("script", "shots", "master"):
        assert f'id: "{tab}"' in js
    for label in ("剧本", "镜头制作", "成片"):
        assert label in js
    assert 'params.get("tab")' in js
    assert 'params.set("tab"' in js
    assert "history.pushState" in js
    assert "history.replaceState" in js
    assert '"popstate"' in js
    assert '"tablist"' in js
    assert '"tabpanel"' in js
    assert "aria-selected" in js
    assert "ArrowRight" in js
    assert "ArrowLeft" in js
    assert "renderPlaceholder" in js


def test_dynamic_content_uses_safe_dom_and_same_origin_media():
    js = read_web("studio.js")

    assert "document.createElement" in js
    assert "textContent" in js
    assert "replaceChildren" in js
    assert "sameOriginMediaUrl" in js
    for unsafe in ("innerHTML", "outerHTML", "insertAdjacentHTML", "document.write", "eval("):
        assert unsafe not in js


def test_studio_css_is_dark_responsive_and_has_focus_and_state_styles():
    css = read_web("studio.css")

    assert "color-scheme: dark" in css
    assert "@media (max-width:" in css
    assert ":focus-visible" in css
    assert "prefers-reduced-motion" in css
    for selector in (
        ".project-card",
        ".status-badge",
        ".studio-tabs",
        ".script-editor",
        ".job-status",
        ".scene-card",
        ".character-card",
    ):
        assert selector in css


def test_shots_tab_has_editable_cards_url_pagination_stale_badges_and_plan_jobs():
    js = read_web("studio.js")

    for symbol in (
        "renderShotsTab",
        "saveShot",
        "startPlanShot",
        "shot-card",
        "shot-switcher-select",
        "navigateShot",
    ):
        assert symbol in js
    assert 'params.get("shot")' in js
    assert 'params.set("shot"' in js
    for label in (
        "节拍",
        "角色",
        "时长",
        "对白",
        "屏幕文字",
        "镜头设计",
        "提示词简述",
        "连续性",
        "生成提示词",
        "保存镜头",
    ):
        assert label in js
    for field in (
        "beat",
        "characters",
        "duration",
        "dialogue",
        "screen_text",
        "shot_design",
        "prompt_brief",
        "continuity",
        "from_shot",
    ):
        assert field in js
    assert "/shots/${encodeURIComponent(shotId)}/plan" in js
    assert "plan_stale" in js
    assert "提示词已过期" in js
    assert "结果已过期" in js


def test_agent_chat_previews_and_applies_changes_without_auto_apply():
    js = read_web("studio.js")

    for symbol in (
        "renderAgentPanel",
        "sendChatMessage",
        "renderChatProposal",
        "applyChatChanges",
        "cancelChatChanges",
        "pendingChat",
        "chat-message",
        "chat-diff",
        "chat-status",
    ):
        assert symbol in js
    assert '/chat' in js
    assert "应用修改" in js
    assert "取消" in js
    assert "base_revision: currentProject.revision" in js
    assert "diff" in js
    assert "changes" in js


def test_shot_and_chat_styles_include_responsive_cards_and_previews():
    css = read_web("studio.css")

    for selector in (
        ".shot-card",
        ".shot-grid",
        ".shots-pagination",
        ".shot-meta",
        ".chat-messages",
        ".chat-message",
        ".chat-diff",
        ".chat-preview",
    ):
        assert selector in css


def test_production_tab_edits_prompts_and_starts_explicit_generation_jobs():
    js = read_web("studio.js")

    for symbol in (
        "renderProductionTab",
        "saveProduction",
        "startGenerate",
        "acceptAttempt",
        "productionDrafts",
    ):
        assert symbol in js
    for label in ("生成提示词", "生成视频", "保存制作提示词", "接受", "重拍"):
        assert label in js
    assert "storyboard_prompt" in js
    assert "plan.prompt" in js
    assert "/shots/${encodeURIComponent(shotId)}/generate" in js
    assert "/shots/${encodeURIComponent(shotId)}/accept" in js
    assert "base_revision: currentProject.revision" in js
    assert "override_review" in js
    assert "technical_pass" in js
    assert "state_revision" in js
    assert "window.confirm" in js


def test_production_tab_renders_attempt_media_reviews_and_frame_dependencies():
    js = read_web("studio.js")

    for field in (
        "clip_url",
        "contact_sheet_url",
        "technical_pass",
        "review",
        "issues",
        "prompt_feedback",
        "first_frame_source",
        "first_frame_attempt",
        "effective_continuity",
        "continuity_warning",
    ):
        assert field in js
    for element in ("attempt-card", "attempt-video", "attempt-contact-sheet", "review-issues"):
        assert element in js
    assert "不会自动接受或重拍" in js
    assert "首帧" in js


def test_production_styles_cover_media_attempts_and_responsive_actions():
    css = read_web("studio.css")

    for selector in (
        ".production-card",
        ".production-grid",
        ".attempt-card",
        ".attempt-grid",
        ".attempt-video",
        ".attempt-contact-sheet",
        ".review-issues",
        ".production-actions",
    ):
        assert selector in css


def test_master_tab_summarizes_acceptance_and_starts_an_explicit_mix_job():
    js = read_web("studio.js")

    for symbol in (
        "renderMasterTab",
        "updateMasterControls",
        "startMix",
        "master-shot-summary",
        "master-player",
        "master-report-link",
        "mix-project",
    ):
        assert symbol in js
    assert "合成成片" in js
    assert "/mix" in js
    assert "poster_url" in js
    assert "selected_attempt" in js
    assert "state_revision" in js
    assert "/tasks/${encodeURIComponent(" in js


def test_master_styles_cover_summary_player_and_report():
    css = read_web("studio.css")

    for selector in (
        ".master-summary",
        ".master-shot-summary",
        ".master-player",
        ".master-actions",
        ".master-report",
    ):
        assert selector in css


def test_existing_index_links_to_studio(client: TestClient):
    response = client.get("/")

    assert response.status_code == 200
    assert 'href="/studio"' in response.text
    assert "Studio" in response.text


def test_studio_task_import_ui_is_wired():
    script = (WEB / "studio.js").read_text(encoding="utf-8")
    assert "/api/projects/import" in script
    assert "/api/film-tasks" in script
    assert "import-task-select" in script
    assert "import-task-submit" in script
    assert "导入已有 Task" in script
    assert "workspace-delete" in script
    assert "job-cancel" in script
    assert "/cancel" in script


def test_studio_javascript_has_valid_syntax():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")

    result = subprocess.run(
        [node, "--check", str(WEB / "studio.js")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_studio_javascript_behavioral_regressions():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")

    result = subprocess.run(
        [node, "--test", str(ROOT / "tests" / "web_studio_behavior.test.js")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr


def test_all_frontend_pages_load_shared_image_lightbox(client: TestClient):
    for path in ("/studio", "/tasks", "/"):
        page = client.get(path)
        assert page.status_code == 200, path
        assert "/image-lightbox.js" in page.text, path
        assert "/image-lightbox.css" in page.text, path

    script = client.get("/image-lightbox.js")
    assert script.status_code == 200
    assert "addEventListener(\"click\"" in script.text
    assert "closest(\"img\")" in script.text
    assert "Escape" in script.text
    assert 'aria-modal' in script.text

    css = client.get("/image-lightbox.css")
    assert css.status_code == 200
    assert "image-lightbox" in css.text
    assert "max-width: calc(100vw - 56px)" in css.text
