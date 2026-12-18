"""Static checks for the self-contained task-center frontend."""

from __future__ import annotations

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
