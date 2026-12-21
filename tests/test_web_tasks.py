"""Static checks for the self-contained task-center frontend."""

from __future__ import annotations

import re
import shutil
import subprocess
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
WEB = ROOT / "web"


def read_web(name: str) -> str:
    return (WEB / name).read_text(encoding="utf-8")


def test_tasks_html_loads_the_task_center_assets_and_app_root():
    html = read_web("tasks.html")

    assert 'id="app"' in html
    assert 'href="/tasks.css"' in html
    assert 'src="/tasks.js"' in html
    assert "Realizer" in html
    assert "任务中心" in html
    assert 'href="/"' in html


def test_task_list_uses_the_film_task_api_and_links_to_task_details():
    js = read_web("tasks.js")

    assert "/api/film-tasks" in js
    assert "任务中心" in js
    assert "/tasks/" in js
    assert "textContent" in js
    assert "innerHTML" not in js


def test_task_center_css_has_card_status_and_tab_styles():
    css = read_web("tasks.css")

    assert ".task-card" in css
    assert ".status-badge" in css
    assert ".tab" in css


def test_task_detail_has_all_five_tabs():
    js = read_web("tasks.js")

    for label in ("总览", "镜头设计", "视频提示词", "生成结果", "Agent 调用"):
        assert label in js


def test_shot_pagination_has_controls_and_url_query_state():
    js = read_web("tasks.js")

    for text in ("首页", "上一页", "下一页", "末页", "第 ", " / ", " 页", "每页"):
        assert text in js
    assert 'params.get("tab")' in js
    assert 'params.get("page")' in js
    assert 'params.set("tab"' in js
    assert 'params.set("page"' in js
    assert 'params.delete("page")' in js
    assert "history.pushState" in js
    assert '"popstate"' in js


def test_prompt_tab_shows_final_prompt_translation_and_copy_controls():
    js = read_web("tasks.js")

    assert "renderPrompts" in js
    assert "shot.plan.prompt" in js
    assert "prompt_zh" in js
    assert "参考译文（未发送）" in js
    assert "storyboard_prompt" in js
    assert "rationale" in js
    assert "navigator.clipboard.writeText(shot.plan.prompt)" in js
    assert "复制英文提示词" in js


def test_results_tab_has_selected_assets_reviews_and_video_source_fallback():
    js = read_web("tasks.js")

    assert "renderResults" in js
    assert "shot.selected" in js
    assert "shot.attempts" in js
    assert "shot.review" in js
    assert "shot.review_6frame" in js
    assert "master.sources" in js
    assert "contact_sheet_url" in js
    assert "last_frame_url" in js
    assert "sources" in js
    assert 'video.addEventListener("error"' in js


def test_calls_tab_fetches_summaries_and_renders_full_call_details():
    js = read_web("tasks.js")

    assert "/calls" in js
    assert "user_text" in js
    assert "final_text" in js
    assert "tool_calls" in js


def test_existing_index_links_to_the_task_center():
    html = read_web("index.html")

    assert 'href="/tasks"' in html
    assert "任务中心" in html


def test_no_javascript_shows_the_error_without_a_permanent_loading_state():
    html = read_web("tasks.html")

    assert re.search(r'<div id="task-state"[^>]*\bhidden\b', html)
    assert "<noscript>" in html
    assert "请启用 JavaScript" in html


def _relative_luminance(hex_color: str) -> float:
    channels = [int(hex_color[index:index + 2], 16) / 255 for index in (1, 3, 5)]
    linear = [
        channel / 12.92 if channel <= 0.04045 else ((channel + 0.055) / 1.055) ** 2.4
        for channel in channels
    ]
    return sum(channel * weight for channel, weight in zip(linear, (0.2126, 0.7152, 0.0722)))


def _contrast_ratio(first: str, second: str) -> float:
    light, dark = sorted((_relative_luminance(first), _relative_luminance(second)), reverse=True)
    return (light + 0.05) / (dark + 0.05)


def test_cover_placeholder_text_has_aa_contrast_across_its_gradient():
    css = read_web("tasks.css")
    placeholder = css.split(".cover-placeholder {", 1)[1].split("}", 1)[0]
    strong = css.split(".cover-placeholder strong {", 1)[1].split("}", 1)[0]
    background = placeholder.split("background:", 1)[1].split(";", 1)[0]
    backgrounds = re.findall(r"#[0-9a-fA-F]{6}", background)
    text = re.search(r"color:\s*(#[0-9a-fA-F]{6})", placeholder).group(1)
    strong_text = re.search(r"color:\s*(#[0-9a-fA-F]{6})", strong).group(1)

    assert len(backgrounds) == 2
    for background in backgrounds:
        assert _contrast_ratio(text, background) >= 4.5
        assert _contrast_ratio(strong_text, background) >= 4.5


def test_tasks_javascript_has_valid_syntax():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")

    result = subprocess.run(
        [node, "--check", str(WEB / "tasks.js")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stderr


def test_tasks_javascript_behavioral_regressions():
    node = shutil.which("node")
    if node is None:
        pytest.skip("node is not available")

    result = subprocess.run(
        [node, "--test", str(ROOT / "tests" / "web_tasks_behavior.test.js")],
        capture_output=True,
        text=True,
        check=False,
    )

    assert result.returncode == 0, result.stdout + result.stderr
