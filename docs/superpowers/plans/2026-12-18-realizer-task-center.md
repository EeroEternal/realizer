# Realizer Task Center Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a read-only Realizer task center at `/tasks` that lists every Agent Film run and shows its screenplay, paginated shot designs, final video prompts, current and historical reviews, accepted clips, and agent calls.

**Architecture:** A new `realizer/taskboard.py` read model scans `data/agent-film/*/report.json` and serializes summaries/details with safe media URLs. `realizer/server.py` exposes JSON/media routes and serves a static `web/tasks.html` + vanilla JS/CSS task-center SPA; the existing `/` studio and session APIs stay intact.

**Tech Stack:** Python 3.10+, FastAPI, Pydantic v2, pytest, vanilla JavaScript/CSS, existing `FileResponse`.

**Spec:** `docs/superpowers/specs/2026-12-18-realizer-task-center-design.md`

## Global Constraints

- One task = one complete Agent Film run; no create/start/retry/edit actions from the task center.
- Keep `/` and all existing `/api/sessions`/`/api/shots` behavior unchanged.
- Do not add Python packages or a Node/build step.
- Reviews come only from `report.json`; never merge `video_path_reviews.json` or `report_6frame.json`. A report review is current even if `review_method` is absent, but must be labeled legacy/unmarked.
- Data root is `REALIZER_DATA_DIR` if absolute, otherwise resolved against the repository root (`web/..`), never process CWD.
- Media is read-only and restricted to files under the run directory with suffixes `.mp4`, `.webm`, `.jpg`, `.jpeg`, `.png`, `.webp`, `.gif`.
- Asset paths may be relative or stale absolute paths from a copied run; resolve without trusting paths outside the run.
- Compat encodes are optional additional playback sources; the original stays first.
- Shot pagination defaults to 3 per page, with a 3/6 selector; page and tab are in URL query parameters.
- Tests must run without H3/network; existing 117 tests must keep passing.
- Do not print or embed API keys or base64 attachments.

**Baseline:** The worktree already contains approved Agent Film/review changes and the design doc. Before Task 1, if `git status --short` is dirty, commit that existing work as a baseline (`chore: baseline agent film review updates`) so task commits do not mix unrelated changes. Do not rewrite history.

## Review Focus

These are behaviors the spec implies but the task-center happy path may not exercise; each has a test in the owning task.

1. A run copied to another path, or a report with stale build-host paths, must still resolve media when the relative layout is preserved. (Task 2)
2. A report with no `review_method`, or with a newer sidecar review file, must show the report review as current with a legacy/unmarked label and must not merge sidecar data. (Task 2)
3. A malformed `report.json` or missing optional file must not crash the task list or turn task detail into a 500; list returns errors and detail returns a clean 404/empty state. (Tasks 1, 2, 4)
4. Path traversal, symlink escape, and disallowed media suffixes must never serve files outside the run or non-media files. (Tasks 2, 4)
5. A missing/malformed `agent_transcript.json` must show an “unavailable” calls state, not fail the run detail; video playback must fall back to a compat source if the browser fires an error. (Tasks 3, 4, 7)

---

### Task 0: Baseline (if needed)

- [ ] **Step 1: Inspect the worktree**

Run: `git status --short`

If it is clean, skip this task. If dirty, commit the already-approved work before touching task-center files:

```bash
git add -A
git commit -m "chore: baseline agent film review updates"
```

- [ ] **Step 2: Confirm clean baseline**

Run: `git status --short`  
Expected: no output.

---

### Task 1: Task discovery and list summaries

**Files:**
- Create: `realizer/taskboard.py`
- Create: `tests/test_taskboard.py`

**Interfaces:**
- `data_root(data_dir: str | Path, repo_root: Path) -> Path`
- `task_root(data_dir: str | Path, repo_root: Path) -> Path`
- `validate_task_id(task_id: str) -> str`
- `media_url(task_id: str, relative: str) -> str`
- `resolve_asset(run_dir: Path, recorded: str | Path | None, repo_root: Path | None = None) -> Path | None`
- `list_tasks(data_dir: str | Path, repo_root: Path) -> dict[str, Any]`
- Exceptions: `TaskNotFound`, `TaskError`

- [ ] **Step 1: Write failing tests for discovery and summary**

Create `tests/test_taskboard.py`. Use a fixture helper that writes a minimal run directory:

```python
def write_run(root: Path, run_id: str, *, title="Run", status="complete",
              created=1.0, shots=None, master=True):
    run = root / "data" / "agent-film" / run_id
    run.mkdir(parents=True)
    report = {
        "title": title,
        "status": status,
        "created_at": created,
        "script": "第一场 夜。",
        "provider": "omni",
        "review_method": "video_path",
        "shots": shots or [],
        "master": {},
    }
    if master:
        (run / "master.mp4").write_bytes(b"mp4")
        (run / "master.jpg").write_bytes(b"jpg")
        report["master"] = {"clip_path": "master.mp4", "contact_sheet_path": "master.jpg"}
    (run / "report.json").write_text(json.dumps(report, ensure_ascii=False), encoding="utf-8")
    return run
```

Tests must assert:
- `list_tasks(tmp_path / "data", tmp_path)` finds two runs sorted by `created_at` descending, with `title`, `status`, `script_excerpt`, `shot_count`, `accepted_count`, `rejected_count`, `average_score`, `cover_url`, and `task id`.
- A run with an accepted shot and a rejected shot has counts 1/1 and `average_score` is the mean of their `review.score` values.
- `master_url` and `cover_url` use `/api/film-tasks/<id>/media/...` and a missing master/clip yields `null`.
- A directory without `report.json` and a report with invalid JSON are skipped; `errors` is non-empty and the valid task still appears.
- `data_root` uses `repo_root` for relative data dirs: with `monkeypatch.chdir(other_dir)`, `list_tasks("data", tmp_path)` still finds the run under `tmp_path/data/agent-film`.
- `resolve_asset` finds `data/agent-film/<old-run>/shot-001/attempt-01.mp4` when the actual run is copied to another directory, and refuses `../` paths.
- `validate_task_id("..")` / `validate_task_id("../x")` / `validate_task_id(".hidden/../x")` raise `TaskError`.

- [ ] **Step 2: Run tests and see them fail**

Run: `pytest tests/test_taskboard.py -v`  
Expected: import/name failures because `realizer.taskboard` does not exist.

- [ ] **Step 3: Implement the read-model helpers and `list_tasks`**

In `realizer/taskboard.py` implement:
- `data_root`: absolute `data_dir` as-is; relative `repo_root / data_dir`.
- `task_root`: `data_root / "agent-film"`.
- `validate_task_id`: regex `^[A-Za-z0-9._-]+$`, reject `.`/`..`.
- `media_url`: URL-quote task id and relative path with `urllib.parse.quote(..., safe="/")`.
- `resolve_asset`: normalize; prefer the run-directory-name suffix, then the `agent-film` segment's following run segment, then `run_dir / recorded`, `data_root / recorded`, `repo_root / recorded`; return only an existing file whose resolved path is inside `run_dir`.
- `list_tasks`: iterate direct children of `task_root`; require `report.json`; skip malformed with an `errors` entry; build summaries; sort `created_at` descending then id descending. Use `report.get("review_method") or "legacy"`.

Do not add compat sources yet; that is Task 2.

- [ ] **Step 4: Run tests and the existing suite**

Run: `pytest tests/test_taskboard.py -v`  
Expected: pass.

Run: `pytest -q`  
Expected: all existing tests plus the new ones pass.

- [ ] **Step 5: Commit**

```bash
git add realizer/taskboard.py tests/test_taskboard.py
git commit -m "feat: discover agent film tasks and list summaries"
```

---

### Task 2: Task detail, asset resolution, compat sources

**Files:**
- Modify: `realizer/taskboard.py`
- Modify: `tests/test_taskboard.py`

**Interfaces:**
- `load_task(data_dir: str | Path, repo_root: Path, task_id: str) -> dict[str, Any]`
- `resolve_media(data_dir: str | Path, repo_root: Path, task_id: str, relative: str) -> Path`
- Exception: `MediaError`
- Internal helpers: `_asset_url`, `_sources`, `compat_paths`, `_script`, `_scene_plan`

- [ ] **Step 1: Write failing detail tests**

Add tests asserting:
- `load_task` returns `id`, `title`, `status`, `created_at`, `script`, `script_source`, `scene_plan`, `master`, `shots`, and `review_method`.
- A shot maps `plan.prompt`, `storyboard_prompt`, `review`, `review_6frame` (when present), `selected`, `attempts`, review `issues`/`score`, and selected clip/contact-sheet URLs.
- `load_task` with a report lacking `review_method` returns current review data and `review_method == "legacy"`; a `video_path_reviews.json` with a different review is ignored.
- A missing `script.txt` falls back to `report["script"]`; missing `scene_plan.json` uses `report["scene_plan"]`; missing both give empty defaults; missing master gives `master is None`.
- A copied run with stale `data/agent-film/<old>/...` and absolute host paths resolves existing assets, while a path pointing outside remains `null`.
- `compat_paths`/`sources` add `attempt-01-compat.mp4` and `attempt-01.webm` (and `master-compat.mp4`) after the original; original is `sources[0]`.
- `master.sources`, `selected.sources`, and `attempts[].sources` are present; list summaries gain `master_sources`.
- `video_model_prompts.json` provides `prompt_zh` and the label says reference-only; missing file leaves it `None`.
- `load_task` on an invalid/missing id raises `TaskNotFound`; malformed report raises `TaskError`.
- `resolve_media` serves allowed files and raises `MediaError`/`TaskNotFound` for traversal, disallowed suffix (`report.json`), missing file, and symlink outside the run.

- [ ] **Step 2: Run new tests and see them fail**

Run: `pytest tests/test_taskboard.py -k "load_task or media or source or compat" -v`  
Expected: failure until implementation.

- [ ] **Step 3: Implement detail and media read model**

- Implement `load_task` using `report.json` only for reviews.
- Resolve report asset paths relative to the run dir with the same rules; absolute/relative stale paths must not read outside.
- Build `master`, `shots`, `selected`, `attempts`; map current `review` and optional `review_6frame`.
- Add `compat_paths(primary)` and `_sources`; update `list_tasks` to add `master_sources`.
- Implement `resolve_media`: reject absolute paths/`..`; only the six allowed suffixes; resolve and ensure inside `run_dir`; return the file or raise `MediaError`.
- Keep path URLs through `media_url`; never return a filesystem path.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_taskboard.py -v`  
Expected: pass.

Run: `pytest -q`  
Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add realizer/taskboard.py tests/test_taskboard.py
git commit -m "feat: serialize task detail with safe asset and compat resolution"
```

---

### Task 3: Agent call list and detail

**Files:**
- Modify: `realizer/taskboard.py`
- Modify: `tests/test_taskboard.py`

**Interfaces:**
- `list_calls(data_dir: str | Path, repo_root: Path, task_id: str) -> dict[str, Any]`
- `get_call(data_dir: str | Path, repo_root: Path, task_id: str, index: int) -> dict[str, Any] | None`

- [ ] **Step 1: Write failing call tests**

- `list_calls` with a fixture transcript returns `available: true`, `count`, `source`, and summaries with `index`, `kind`, `shot_id`, `tool_names`, `user_chars`, `final_chars`, `time_created`.
- `get_call` returns the exact full call including `user_text`, `assistant_texts`, `tool_calls`, `final_text`; missing index returns `None`.
- Missing transcript returns `available: false`, `count: 0`, and no exception.
- Malformed transcript returns `available: false` with a note and no exception.
- `load_task` includes the same calls block (`available`, `count`, `source`, `note`) without embedding all call bodies.
- A report with `review_method == "video_path"` and an older transcript includes a note that the transcript may predate the current review pass.

- [ ] **Step 2: Run new tests and see them fail**

Run: `pytest tests/test_taskboard.py -k "call" -v`  
Expected: failure.

- [ ] **Step 3: Implement call reading**

Read `<run>/agent_transcript.json` when present. Do not read base64 or attachments; the transcript already omits them. Summaries only in list/detail; full bodies only in `get_call`. Catch `json.JSONDecodeError` and return unavailable. Index is the transcript `call["index"]` (1-based). Update `load_task`’s calls block.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_taskboard.py -v`  
Expected: pass.

Run: `pytest -q`  
Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add realizer/taskboard.py tests/test_taskboard.py
git commit -m "feat: expose agent call list and detail from task transcripts"
```

---

### Task 4: FastAPI pages and JSON/media routes

**Files:**
- Modify: `realizer/server.py`
- Create: `tests/test_task_api.py`

**Interfaces:**
- Add routes:
  - `GET /tasks` -> `web/tasks.html`
  - `GET /tasks/{task_id}` -> `web/tasks.html`
  - `GET /api/film-tasks`
  - `GET /api/film-tasks/{task_id}`
  - `GET /api/film-tasks/{task_id}/calls`
  - `GET /api/film-tasks/{task_id}/calls/{index}`
  - `GET /api/film-tasks/{task_id}/media/{path:path}`
- Use `taskboard` functions with `(settings.data_dir, WEB_DIR.parent)`.
- Map `TaskNotFound`/`TaskError` to clean 404s; `MediaError` to 400/404.

- [ ] **Step 1: Write failing route tests**

Use `fastapi.testclient.TestClient` with `Settings(director="rule", h3_provider="mock", data_dir=str(tmp_path/"data"))`. Write a minimal run fixture, then assert:
- `/tasks` returns 200 HTML containing the task-center shell; `/tasks/<run>` also returns 200 HTML.
- `GET /api/film-tasks` returns the run summary; unknown task detail/calls/media return 404.
- `GET /api/film-tasks/<run>` returns shots and master; media URL returns bytes with a video MIME type for a clip.
- `GET .../media/report.json` is rejected; `../` traversal and a symlink outside the run are rejected.
- `GET .../calls` and `/calls/1` work for a transcript fixture; missing transcript is 200 with `available: false`; missing call index is 404.
- Existing `/api/health` still works.

- [ ] **Step 2: Run route tests and see them fail**

Run: `pytest tests/test_task_api.py -v`  
Expected: 404 for `/tasks` and `/api/film-tasks` before implementation.

- [ ] **Step 3: Implement routes**

Import `taskboard` and `FileResponse` as needed. Serve `WEB_DIR / "tasks.html"` for both task pages. Use a small MIME map for media suffixes; no directory listing. Keep route definitions before `return app`. Do not alter existing routes.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_task_api.py -v`  
Expected: pass.

Run: `pytest -q`  
Expected: pass.

- [ ] **Step 5: Commit**

```bash
git add realizer/server.py tests/test_task_api.py
git commit -m "feat: add task center pages and film task APIs"
```

---

### Task 5: Task-center shell and task list UI

**Files:**
- Create: `web/tasks.html`
- Create: `web/tasks.css`
- Create: `web/tasks.js` (list rendering first)
- Create: `tests/test_web_tasks.py`

**Interfaces:**
- `GET /api/film-tasks` is the only list data source.
- DOM root `#app`; header with “Realizer / 任务中心” and a link to `/`.
- List cards link to `/tasks/<id>`.

- [ ] **Step 1: Write a shell test**

Create `tests/test_web_tasks.py` that reads the three files and asserts:
- `tasks.html` loads `tasks.css` and `tasks.js` and has `#app`;
- `tasks.js` contains `/api/film-tasks`, `任务中心`, and renders a link to `/tasks/`;
- `tasks.css` contains a card/status/tab selector; syntax check with `node --check web/tasks.js` when `node` is available (skip otherwise).

- [ ] **Step 2: Run test and see it fail**

Run: `pytest tests/test_web_tasks.py -v`  
Expected: missing files failure.

- [ ] **Step 3: Implement the shell and list**

Build the dark UI consistent with `web/index.html`:
- Fetch `/api/film-tasks`; show loading, error (including `errors`), and empty state.
- Cards show cover, title, status badge, created date, shot counts, average score, provider/review method, script excerpt; whole card is a link to `/tasks/<id>`.
- Add a refresh button; escape all data with `textContent`/DOM nodes.

- [ ] **Step 4: Run test and manual endpoint check**

Run: `pytest tests/test_web_tasks.py -v`  
Expected: pass.

Run: `pytest -q`  
Expected: pass.

Manual on 216: start `uvicorn realizer.server:app --port 8010` (H3 off), `curl -s http://127.0.0.1:8010/tasks` contains the shell; open `/tasks` in a browser if available and confirm `rental-night-run` appears with `needs_retake`.

- [ ] **Step 5: Commit**

```bash
git add web/tasks.html web/tasks.css web/tasks.js tests/test_web_tasks.py
git commit -m "feat: add task center shell and task list"
```

---

### Task 6: Task detail header, overview, and paginated shots

**Files:**
- Modify: `web/tasks.js`
- Modify: `web/tasks.css`

**Interfaces:**
- Detail route reads `location.pathname` `/tasks/<id>`.
- Tabs: `overview`, `shots`, `prompts`, `results`, `calls`; tab/page in query.
- `shots` page size default 3; selector 3/6; URL `?tab=shots&page=N`.

- [ ] **Step 1: Add manual/static checks**

Extend `tests/test_web_tasks.py` to assert the JS has tab labels `总览/镜头设计/视频提示词/生成结果/Agent 调用`, pagination text, and the `page`/`tab` query handling.

- [ ] **Step 2: Implement detail and pagination**

- Fetch `/api/film-tasks/<id>`; render loading/error/404 with a back link.
- Header: title, status, id, created, provider, review method; back to `/tasks`.
- Overview: full script in a `<pre>`; characters and scenes; master video/poster; warning when `status != "complete"`.
- Shots: render page slice (`slice((page-1)*pageSize, ...)`), cards with shot id/status/scene/beat/duration/continuity/shot design/prompt brief/dialogue/screen text/storyboard `<details>`; first/prev/next/last + page label; clamp invalid page; update query with `history.pushState`; `popstate` re-renders.
- Tab switch clears `page` for non-shot tabs; deep links work.

- [ ] **Step 3: Run static tests**

Run: `pytest tests/test_web_tasks.py -v`  
Expected: pass.

- [ ] **Step 4: Manual browser check**

On 216 with the server running, open `/tasks/rental-night-run`; verify 9 shots paginate 3/3/3, page changes in URL, storyboard expands, overview script shows.

- [ ] **Step 5: Commit**

```bash
git add web/tasks.js web/tasks.css tests/test_web_tasks.py
git commit -m "feat: add task detail overview and paginated shot designs"
```

---

### Task 7: Prompt tab and results tab

**Files:**
- Modify: `web/tasks.js`
- Modify: `web/tasks.css`

**Interfaces:**
- Prompt tab uses `shot.plan.prompt`; copy button; optional `shot.prompt_zh` labeled reference-only.
- Results use `shot.selected`, `shot.attempts`, `shot.review`, `shot.review_6frame`, `master.sources`.

- [ ] **Step 1: Extend static checks**

Assert JS references `plan.prompt`, `prompt_zh`, `review_6frame`, `sources`, `contact_sheet_url`, the copy button, and an `addEventListener("error"` fallback handler for video sources.

- [ ] **Step 2: Implement prompts**

Per-shot accordion; monospace English prompt; copy uses `navigator.clipboard.writeText(shot.plan.prompt)` with visible feedback; mode/duration/seed; Chinese block labeled “参考译文（未发送）”; storyboard and rationale.

- [ ] **Step 3: Implement results**

- Master card: player with `master.sources`; source selector; on `<video>` error switch to the next source; warning if status not complete.
- Per shot: selected video, contact sheet, last frame; score/status; current issues list; attempt rows; collapsed old 6-frame review when present; rejected badge; if no selected clip show unavailable.
- Use `textContent`; no untrusted HTML.

- [ ] **Step 4: Run static tests + manual check**

Run: `pytest tests/test_web_tasks.py -v`  
Expected: pass.

Manual: check `/tasks/rental-night-run?tab=prompts` copy button; `/tasks/rental-night-run?tab=results` play shot 1; shot 8 is red; master warning present; compat source selector visible when a compat file exists.

- [ ] **Step 5: Commit**

```bash
git add web/tasks.js web/tasks.css tests/test_web_tasks.py
git commit -m "feat: show final prompts and generation results in task center"
```

---

### Task 8: Calls tab, navigation, docs, final verification

**Files:**
- Modify: `web/tasks.js`
- Modify: `web/index.html`
- Modify: `README.md` / `docs/agent-film.md` (link/description)
- Modify: `tests/test_web_tasks.py`

**Interfaces:**
- Calls tab fetches `/api/film-tasks/<id>/calls` then `/calls/<index>` on expand.
- Existing `/` header gains a `任务中心` link to `/tasks`.

- [ ] **Step 1: Extend static checks**

Assert JS references `/calls`, `user_text`, `final_text`, `tool_calls`; `web/index.html` contains `href="/tasks"`.

- [ ] **Step 2: Implement calls tab**

- Show unavailable note when `available` is false.
- List call rows with index/kind/shot/title/time/model/tool names; clicking fetches detail and toggles a `<pre>` area with user text, assistant final text, and tool call names/inputs; loading/error states.
- Show the transcript note; don’t render HTML from transcript content.

- [ ] **Step 3: Add navigation and docs**

Add `任务中心` link to `web/index.html` header. Add a short README/docs paragraph: `/tasks` lists Agent Film runs; detail shows script, paginated shots, prompts, results, calls; read-only; no H3 needed.

- [ ] **Step 4: Full verification**

Run:
```bash
pytest -q
```
Expected: all tests pass.

Run the server on 216 (H3 off) and check:
- `/tasks` lists `rental-night-run`;
- detail tabs and pagination work;
- shot 8 shows rejected; old 6-frame review is collapsed;
- prompt copy works;
- calls tab shows 19 original calls and the note about later review passes;
- media from copied/stale paths resolves; compat fallback works when present.

- [ ] **Step 5: Commit**

```bash
git add web/tasks.js web/index.html README.md docs/agent-film.md tests/test_web_tasks.py
git commit -m "feat: add agent calls tab and task center navigation"
```

---

## Self-Review Notes

- Spec coverage: task discovery, detail assets, compat sources, safe media, calls, pages, UI tabs/pagination, docs and tests are covered by Tasks 1–8.
- Interface names are defined once: `taskboard` functions and route shapes are used consistently; tests use the same `(data_dir, repo_root)` convention.
- No task uses sidecars for reviews; legacy labeling is tested in Task 2.
- The current run’s transcript note and compat fallback are explicit in Tasks 3, 7, 8.
- Commits keep the baseline separate; the worktree is expected clean before Task 1.
