# Realizer Studio Workflow Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Add a frontend-controlled Studio where a user submits a screenplay, edits the generated shots and prompts manually or with Agent chat, generates videos one shot at a time, reviews/accepts/retries, and assembles a master.

**Architecture:** New `realizer/projects.py` models and validated change application, `realizer/project_store.py` file storage/archiving, `realizer/project_service.py` jobs and Agent/H3 orchestration, an `edit_project` Agent task, FastAPI project APIs, and a `/studio` static SPA. Existing `/`, `/tasks`, and session APIs remain unchanged; completed Studio projects write `report.json` for `/tasks`.

**Tech Stack:** Python 3.10+, FastAPI, Pydantic v2, pytest, vanilla JavaScript/CSS, existing AgentDirector/H3/inspect_clip/mix.

**Spec:** `docs/superpowers/specs/2026-12-19-realizer-studio-workflow-design.md`

## Global Constraints

- One Studio project = one `data/agent-film/<project_id>/project.json`; projects are editable drafts.
- No new Python packages, Node build step, or external CDN assets.
- Keep `/`, `/tasks`, `/api/sessions`, and `/api/shots` behavior unchanged.
- Agent/manual edits use the same bounded `ProjectChanges` schema; no arbitrary JSON Patch or filesystem access.
- Agent chat returns a preview (`reply`, `changes`, `diff`, `base_revision`) and never applies edits; application is a separate `PATCH`.
- Generated media/attempts/selection are server-owned; edits may not change them. Stale attempts cannot be accepted or mixed.
- Per-shot generation is user-triggered. Agent review is automatic and advisory; no automatic acceptance or retry.
- Technical gate is mandatory; review rejection requires explicit `override_review`.
- One active job per project; H3 generation jobs are serialized globally; editing/chat while a job is active returns 409.
- `plan_shot` records effective continuity and first-frame source; `generate` uses that record and blocks with a re-plan error if the source changed.
- Completed-project edits archive prior project/master/report and remove the active task-center snapshot; re-mix overwrites the same project id.
- Data/media paths are validated; media is restricted to video/image suffixes under the project directory.
- Tests must not call real H3/LLM/network; use fakes. H3 service is required only for actual manual generation.
- Do not print or embed API keys or base64 attachments.
- The local development machine lacks ffprobe; focused tests are the task evidence and the controller verifies the full suite on 216. Do not treat pre-existing ffprobe failures as regressions.

**Baseline:** Work continues on the task-center branch. Commit the Studio design/plan docs as a baseline before Task 1 if the tree is dirty; keep existing task-center commits.

## Review Focus

1. A stale/old attempt accepted after prompt/design changes must be rejected; `state_revision` must block it. (Task 5)
2. Character/scene/reorder/upstream-accept edits must invalidate exactly the dependent shots and their frame dependents. (Tasks 2, 5)
3. Editing a completed project must archive the old master/report, leave `complete`, and re-mix the same task entry. (Tasks 3, 6)
4. `generate` must not silently re-resolve a changed first-frame source or turn i2v into hard cut; it must require re-plan. (Task 4/5)
5. Invalid Agent `changes`, revision conflicts, and chat proposals must not mutate state; applying must require the current revision. (Tasks 2, 7, 8)

---

### Task 0: Baseline

- [ ] **Step 1: Check status and create the Studio branch if needed**

Run: `git status --short` and `git branch --show-current`.
If on `task-center` with a clean tree, create `studio-workflow` from the current head before Task 1. If the design/plan docs are untracked, commit them as the baseline (`chore: add studio workflow design and plan`). Keep task-center commits intact.

---

### Task 1: Project models and change schema

**Files:**
- Create: `realizer/projects.py`
- Create: `tests/test_projects.py`

**Interfaces:**
- Exceptions: `ProjectError(RuntimeError)`, `ProjectNotFound(ProjectError)`, `ProjectConflict(ProjectError)`, `ProjectValidationError(ProjectError)`.
- Models: `ProjectScene`, `ProjectScenePlan`, `ShotPromptPlan`, `ProjectAttempt`, `ProjectShot`, `ChatMessage`, `ProjectJob`, `ProjectMaster`, `Project`, `ScenePlanChanges`, `ShotPromptChanges`, `ShotChanges`, `NewShot`, `ProjectChanges`.
- `Project` fields: `id`, `title`, `status="draft"`, `script`, `revision=0`, `created_at`, `updated_at`, `scene_plan_stale=False`, `scene_plan=None`, `shots=[]`, `chat=[]`, `active_job=None`, `last_job=None`, `master=None`.
- `ProjectShot` fields: `id`, `scene_index`, `beat`, `characters=[]`, `duration=6`, `dialogue=[]`, `screen_text=[]`, `shot_design=""`, `prompt_brief=""`, `continuity="hard_cut"`, `from_shot=None`, `allow_static=False`, `plan=None`, `storyboard_prompt=None`, `attempts=[]`, `selected_attempt=None`, `status="needs_plan"`, `state_revision=0`, `plan_stale=False`, `stale=False`.
- `ShotPromptPlan`: `prompt`, `mode="t2v"`, `duration=6`, `ratio="16:9"`, `resolution="768P"`, `hard_cut=True`, `rationale=""`, `effective_continuity`, `first_frame_source=None`, `first_frame_attempt=None`.
- `ProjectAttempt`: `attempt`, `seed`, `clip`, `contact_sheet`, `state_revision`, `technical`, `technical_pass`, `review`, `accepted`, `error`, `created_at`.
- `ProjectChanges`: optional `title`, `script`, `scene_plan` (`ScenePlanChanges`), `shots: dict[str, ShotChanges]`, `add_shots: list[NewShot]`, `remove_shots: list[str]`, `shot_order: list[str] | None`. Extra fields forbidden.
- `ScenePlanChanges`: optional `title`, `logline`, `characters` (full list), `scenes` (full list).
- `ShotChanges`: optional `scene_index`, `beat`, `characters`, `duration`, `dialogue`, `screen_text`, `shot_design`, `prompt_brief`, `continuity`, `from_shot`, `allow_static`, `plan` (`ShotPromptChanges`), `storyboard_prompt`.
- `ShotPromptChanges`: optional `prompt`, `mode`, `duration`, `ratio`, `resolution`, `hard_cut`, `rationale`.
- `NewShot`: required `id`, `scene_index`, `beat`, `duration`, `continuity`; optional other design/plan/storyboard fields.

- [ ] **Step 1: Write model tests**

In `tests/test_projects.py` assert:
- a draft project with no scene plan/shots is valid;
- a project with shots validates unique shot ids, valid scene indexes, character references, and `from_shot` referencing an earlier shot;
- duplicate shot ids, unknown characters, invalid scene indexes, and `from_shot` to a later/unknown shot raise `ValidationError`;
- `ProjectChanges` rejects extra fields and accepts partial shot changes;
- `ShotPromptPlan`/`ProjectAttempt`/`ProjectJob` serialize and preserve defaults;
- `NewShot` requires id/scene_index/beat/duration/continuity.

- [ ] **Step 2: Run tests to see failure**

Run: `pytest tests/test_projects.py -v`  
Expected: import failure until `realizer/projects.py` exists.

- [ ] **Step 3: Implement models**

Implement Pydantic v2 models with the exact fields above. Add project-level validators for shot/character/scene/continuity rules. Keep change models `extra="forbid"`. Do not implement file storage or apply logic yet.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_projects.py -v` and `pytest -q` (local ffprobe failures are environmental; focused tests must pass).

- [ ] **Step 5: Commit**

```bash
git add realizer/projects.py tests/test_projects.py
git commit -m "feat: add studio project and change models"
```

---

### Task 2: Validated change application and invalidation

**Files:**
- Modify: `realizer/projects.py`
- Modify: `tests/test_projects.py`

**Interfaces:**
- `apply_changes(project: Project, changes: ProjectChanges) -> Project`
- `diff_changes(project: Project, changes: ProjectChanges) -> list[dict[str, Any]]` (for chat preview; `{path, before, after}` entries)
- `Project` validation must run on the resulting candidate.

- [ ] **Step 1: Write failing apply tests**

Tests must cover:
- title/script edit sets `scene_plan_stale` when a scene plan exists;
- prompt-only edit increments `state_revision`, sets `stale=True`, clears `selected_attempt`, keeps `plan_stale=False`, and leaves old attempts present with old `state_revision`;
- shot design/continuity edit sets `plan_stale=True` and invalidates that shot;
- character edit invalidates referencing shots; scene metadata edit invalidates shots in that scene;
- reordering invalidates shots whose predecessor/from_shot changed; removing a referenced shot is rejected; `shot_order` must contain every current id once;
- `add_shots` validates ids/scene indexes/continuity and appends them;
- invalid changes leave the input project unchanged and raise `ProjectValidationError`;
- a completed project receiving edits sets status away from `complete` (e.g. `scene_ready`/`editing`);
- `diff_changes` returns path/before/after entries for changed fields.

- [ ] **Step 2: Run tests to see failure**

Run: `pytest tests/test_projects.py -k "apply or diff or invalidat" -v`  
Expected: failure.

- [ ] **Step 3: Implement `apply_changes`/`diff_changes`**

Deep-copy the project, apply fields/partial shot updates/add/remove/order, run the documented invalidation rules, revalidate, and return the new project. Use `state_revision`/`plan_stale`/`stale` exactly as the design specifies. No file I/O or archiving here.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_projects.py -v`.

- [ ] **Step 5: Commit**

```bash
git add realizer/projects.py tests/test_projects.py
git commit -m "feat: apply studio project changes with invalidation"
```

---

### Task 3: Project store, archive and task-center report

**Files:**
- Create: `realizer/project_store.py`
- Create: `tests/test_project_store.py`

**Interfaces:**
- `ProjectStore(settings: Settings, repo_root: Path | None = None)`
- `create_project(title: str, script: str) -> Project`
- `load(project_id: str) -> Project` (raises `ProjectNotFound`/`ProjectError`)
- `save(project: Project) -> None` (atomic write)
- `list_projects() -> list[dict[str, Any]]` (summaries: id/title/status/updated_at/shot_count/accepted_count/cover_url)
- `project_dir(project_id: str) -> Path`
- `media_path(project_id: str, relative: str) -> Path` (allowed video/image suffixes; confinement)
- `archive(project_id: str, reason: str) -> Path | None` (copy project.json/master/report/shots into `archive/<timestamp>/`; remove active report/master when archiving a completed project)
- `write_report(project: Project) -> Path` (task-center-compatible `report.json`; only when master exists)

- [ ] **Step 1: Write failing store tests**

Use `tmp_path` and `Settings(data_dir=str(tmp_path / "data"))`. Assert:
- create/load/save/list round-trip; IDs are safe/unique; atomic writes;
- project dirs under `data/agent-film`; media paths confined and suffix-restricted;
- archive preserves old project.json/master/report/shots and removes active report/master;
- `write_report` produces fields `/tasks` can read (script, scene_plan, shots, attempts, selected, master, status `complete`, `review_method="video_path"`), and `/tasks` discovery sees it;
- missing/corrupt project.json raises `ProjectError`/`ProjectNotFound`.

- [ ] **Step 2: Run tests to see failure**

Run: `pytest tests/test_project_store.py -v` (expected import failure).

- [ ] **Step 3: Implement store**

Reuse the task-center data-root convention (absolute `REALIZER_DATA_DIR`, otherwise repository-root relative). Use atomic JSON writes, safe ids, timestamped archives, and confined media resolution. `write_report` maps Project/ProjectShot/attempts into the existing report shape and copies master paths.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_project_store.py -v` and `pytest -q`.

- [ ] **Step 5: Commit**

```bash
git add realizer/project_store.py tests/test_project_store.py
git commit -m "feat: add studio project store and archive"
```

---

### Task 4: Project service jobs, plan_scene and plan_shot

**Files:**
- Create: `realizer/project_service.py`
- Create: `tests/test_project_service.py`

**Interfaces:**
- `ProjectService(settings, *, store=None, director=None, h3_factory=None)`
- `create_project(title, script) -> Project`; `get_project(id) -> Project`; `list_projects()`; `apply_changes(id, changes, base_revision) -> Project`.
- `start_plan_scene(id, *, replace=False) -> ProjectJob`; `async plan_scene(id, *, replace=False) -> Project`.
- `start_plan_shot(id, shot_id) -> ProjectJob`; `async plan_shot(id, shot_id) -> Project`.
- `async wait_for_job(id, timeout=300) -> ProjectJob` (tests/controllers).
- Job behavior: one active job per project; `active_job`/`last_job` persisted; 409 on concurrent job; server restart cleanup marks running jobs failed.
- `plan_scene` calls `AgentDirector.plan_scene`, flattens `ScriptPlan` into `scene_plan` metadata + shots, archives existing state when `replace=True`, sets status `scene_ready`.
- `plan_shot` builds the same WorldState/shot context as AgentFilmRunner, records effective continuity + first-frame source/attempt, enforces missing-predecessor fallback rules, saves plan/storyboard, and invalidates old attempts/plans as needed.

- [ ] **Step 1: Write failing service tests**

Use a fake director with `plan_scene`/`plan_shot` and a temp store. Assert:
- start job returns active job; job runs and clears; second start 409; persisted job state; restart cleanup marks running jobs failed;
- `plan_scene` flattens characters/scenes/shots, sets status, and `replace=False` rejects existing shots while `replace=True` archives and replaces;
- `plan_shot` records effective continuity and first-frame source, handles `continue_previous` missing predecessor as hard cut with warning, rejects missing `from_shot`, and sets `plan_stale=False`;
- `plan_shot` invalidates old attempts by incrementing `state_revision`;
- `apply_changes` checks active job and revision, archives completed projects, and saves.

- [ ] **Step 2: Run tests to see failure**

Run: `pytest tests/test_project_service.py -v`.

- [ ] **Step 3: Implement job manager and plan methods**

Add an async job manager using project-level locks and `asyncio.create_task`. Implement plan_scene/plan_shot by reusing AgentDirector and the shot-context logic from AgentFilmRunner (do not duplicate H3 generation yet). Add injectable fake-friendly seams.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_project_service.py -v` and `pytest -q`.

- [ ] **Step 5: Commit**

```bash
git add realizer/project_service.py tests/test_project_service.py
git commit -m "feat: add studio project jobs and planning"
```

---

### Task 5: Per-shot generation and acceptance

**Files:**
- Modify: `realizer/project_service.py`
- Modify: `tests/test_project_service.py`

**Interfaces:**
- `start_generate(id, shot_id, *, seed=None) -> ProjectJob`; `async generate(id, shot_id, *, seed=None) -> Project`.
- `accept(id, shot_id, *, attempt=None, override_review=False) -> Project`.
- Generation requires current plan (`plan_stale=False`), uses recorded effective continuity/first-frame source, calls H3, `inspect_clip`, and `AgentDirector.review_shot`, appends an attempt with current `state_revision`, sets status `reviewed`; no auto accept/retry.
- If recorded source changed/missing, job fails with a clear re-plan error. If H3/review fails, job fails and saved media/technical data is retained.
- `accept` requires attempt `state_revision == shot.state_revision`, `technical_pass`; rejects stale/old/technical-failed attempts; review rejection/score below threshold requires `override_review=True`; sets selected/status and clears stale; accepting a new upstream attempt recursively invalidates downstream frame dependents.

- [ ] **Step 1: Write failing generation/accept tests**

Use fake H3 (create/wait/download), fake inspect, fake director review. Assert:
- generate with a current plan appends one attempt, records state_revision, review, technical, status reviewed; no auto accept; no automatic retry;
- generate with `plan_stale` or changed/missing source fails with re-plan message;
- H3/review failure produces a failed job and retains whatever clip/technical data was saved;
- stale attempt/technical-failed attempt cannot be accepted; current attempt with rejected review requires override; accepted sets selected/status;
- accepting a different upstream attempt invalidates downstream shots and their attempts;
- one active job per project and global H3 serialization.

- [ ] **Step 2: Run tests to see failure**

Run: `pytest tests/test_project_service.py -k "generate or accept or upstream" -v`.

- [ ] **Step 3: Implement generate/accept**

Reuse H3/inspect/review helper logic; inject H3 factory/inspect/review for tests. Use a global asyncio lock for generation. Implement upstream dependency invalidation and the state_revision accept checks.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_project_service.py -v` and `pytest -q`.

- [ ] **Step 5: Commit**

```bash
git add realizer/project_service.py tests/test_project_service.py
git commit -m "feat: generate and accept studio shots"
```

---

### Task 6: Mix, report and completed lifecycle

**Files:**
- Modify: `realizer/project_service.py`
- Modify: `realizer/project_store.py`
- Modify: `tests/test_project_service.py`

**Interfaces:**
- `start_mix(id) -> ProjectJob`; `async mix(id) -> Project`.
- Mix requires every shot to have a current accepted selected attempt and no `plan_stale`; builds FilmProject/FilmShot, calls `mix`, runs `inspect_clip` on master, writes master/master.jpg/report.json, sets status `complete`.
- Editing a completed project archives the old snapshot and removes active task-center report/master before applying changes; re-mix writes the same project id.
- `write_report` remains task-center-compatible.

- [ ] **Step 1: Write failing mix/lifecycle tests**

Assert:
- mix refuses missing/unaccepted/stale shots with 409/error and leaves project state intact;
- successful mix writes master and report, sets complete, and `/tasks` can discover it;
- editing a completed project archives old project/master/report, removes active report/master, leaves complete, and re-mix writes the same id;
- report shot/attempt/selected fields match the project.

- [ ] **Step 2: Run tests to see failure**

Run: `pytest tests/test_project_service.py -k "mix or complete or lifecycle" -v`.

- [ ] **Step 3: Implement mix and lifecycle**

Use `film_project.Project`/`Shot`, `film_mix.mix`, `inspect_clip`, and `ProjectStore.write_report`. Archive before edits to completed projects; ensure `/tasks` no longer sees stale active report.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_project_service.py -v` and `pytest -q`.

- [ ] **Step 5: Commit**

```bash
git add realizer/project_service.py realizer/project_store.py tests/test_project_service.py
git commit -m "feat: mix studio master and handle completed project lifecycle"
```

---

### Task 7: Agent edit_project task and chat

**Files:**
- Modify: `realizer/agent.py`
- Modify: `realizer/project_service.py`
- Modify: `tests/test_agent.py`
- Modify: `tests/test_project_service.py`

**Interfaces:**
- `AgentDirector.edit_project(project: dict[str, Any], message: str, history: list[dict[str, Any]]) -> dict[str, Any]` returns `{"reply": str, "changes": dict}`.
- Add `edit_project` to the generated system prompt with the `ProjectChanges` schema and forbidden generated-state fields.
- `ProjectService.chat(project_id, message) -> dict[str, Any]` returns `{"reply","changes","diff","base_revision"}`; validates changes against a copy; appends user/assistant messages to chat; does not apply changes; rejects while a job is active.
- Chat snapshot excludes attempts/media/status and includes editable project fields.

- [ ] **Step 1: Write failing agent/chat tests**

Use a fake runtime/director. Assert:
- `edit_project` parses `{reply, changes}`, returns empty changes for questions, and handles malformed output with a correction/retry or `AgentError`;
- the system prompt includes `edit_project`, the change schema, and forbidden fields;
- chat returns a preview with diff/base_revision, stores messages, does not mutate the project, and validates changes; invalid changes return an error/422 without applying;
- chat while a job is active returns 409;
- manual and chat changes use the same `ProjectChanges` validation.

- [ ] **Step 2: Run tests to see failure**

Run: `pytest tests/test_agent.py tests/test_project_service.py -k "edit_project or chat" -v`.

- [ ] **Step 3: Implement edit_project/chat**

Add the prompt task and method in `agent.py`; add chat in `ProjectService`; snapshot/validate/diff. Do not add new Agent CLI flags or dependencies.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_agent.py tests/test_project_service.py -v` and `pytest -q`.

- [ ] **Step 5: Commit**

```bash
git add realizer/agent.py realizer/project_service.py tests/test_agent.py tests/test_project_service.py
git commit -m "feat: add whole-project agent edit and chat preview"
```

---

### Task 8: FastAPI project routes

**Files:**
- Modify: `realizer/server.py`
- Create: `tests/test_project_api.py`

**Interfaces:**
- `create_app(settings, *, project_service=None)` (optional injection for tests; default builds ProjectService).
- Routes:
  - `GET /api/projects`; `POST /api/projects`; `GET /api/projects/{id}`; `PATCH /api/projects/{id}`.
  - `POST /api/projects/{id}/chat`; `POST /api/projects/{id}/plan-scene`;
    `POST /api/projects/{id}/shots/{shot_id}/plan`;
    `POST /api/projects/{id}/shots/{shot_id}/generate`;
    `POST /api/projects/{id}/shots/{shot_id}/accept`;
    `POST /api/projects/{id}/mix`.
  - `GET /api/projects/{id}/media/{path:path}`.
- Error mapping: not found 404, revision/job conflict 409, validation 422, H3/agent job failure reflected in job.
- No `/studio` page routes yet (Task 9).

- [ ] **Step 1: Write failing route tests**

Use `TestClient` with a temp store and a fake ProjectService. Assert create/list/detail/patch/chat/start-job/accept/media routes, status codes, injected service, no filesystem paths leaked, and existing `/api/health` still works.

- [ ] **Step 2: Run tests to see failure**

Run: `pytest tests/test_project_api.py -v`.

- [ ] **Step 3: Implement routes**

Thin adapters over ProjectService; use `ProjectError` subclasses to map 404/409/422; media via store confinement/MIME map. Do not alter existing routes.

- [ ] **Step 4: Run tests**

Run: `pytest tests/test_project_api.py -v` and `pytest -q`.

- [ ] **Step 5: Commit**

```bash
git add realizer/server.py tests/test_project_api.py
git commit -m "feat: add studio project API routes"
```

---

### Task 9: Studio shell, project list and script stage

**Files:**
- Create: `web/studio.html`, `web/studio.css`, `web/studio.js`
- Modify: `realizer/server.py` (`/studio`, `/studio/{id}`, fixed assets)
- Create: `tests/test_web_studio.py`

**Interfaces:**
- `/studio` list + new project form; `/studio/{id}` workspace; assets `/studio.css`/`/studio.js`.
- API `/api/projects` list/create; project detail.
- Script tab: title/script edit, save via PATCH; "生成分镜" starts plan-scene; job status; stale/replace warning; scene/character summary.
- Safe DOM rendering; dark responsive UI; tabs/query state.

- [ ] **Step 1: Write static tests** for files, routes, API strings, tabs, safe rendering, and node syntax when available.
- [ ] **Step 2: Implement shell/list/create/script stage; run tests/manual curl.**
- [ ] **Step 3: Commit** `feat: add studio shell and script stage`.

---

### Task 10: Studio shots and Agent chat preview/apply

**Files:**
- Modify: `web/studio.js`, `web/studio.css`, `web/studio.html`
- Modify: `tests/test_web_studio.py`

**Interfaces:**
- Shots tab: paginated editable shot cards (3/6), scene/character metadata, save via PATCH; "生成提示词" starts plan-shot job; stale badges.
- Chat panel: send `/chat`, display reply, diff preview, apply/cancel; apply via PATCH with base_revision; 409 conflict reload; disabled during jobs.
- Safe DOM; no auto apply.

- [ ] **Step 1: Write failing static/behavior tests.**
- [ ] **Step 2: Implement shots editing + chat preview/apply.**
- [ ] **Step 3: Run tests/manual check; commit** `feat: add studio shot editing and agent chat`.

---

### Task 11: Studio production stage and jobs

**Files:**
- Modify: `web/studio.js`, `web/studio.css`, `web/studio.html`
- Modify: `tests/test_web_studio.py`

**Interfaces:**
- Production tab: per-shot prompt/storyboard editor, "生成提示词", "生成视频", job polling/progress, attempts/video/contact sheet, review/issues, accept/retry, first-frame dependency warnings.
- Accept with technical gate/override; no auto accept/retry; poll project while active; disable conflicting actions.
- Safe DOM.

- [ ] **Step 1: Write failing tests.**
- [ ] **Step 2: Implement production tab and polling.**
- [ ] **Step 3: Run tests/manual check; commit** `feat: add studio production stage`.

---

### Task 12: Studio master, docs and final verification

**Files:**
- Modify: `web/studio.js`, `web/studio.css`, `web/studio.html`
- Modify: `README.md`, `docs/agent-film.md`, `web/index.html` (studio link if appropriate)
- Modify: `tests/test_web_studio.py`

**Interfaces:**
- Master tab: accepted summary, "合成成片" job, master player/poster, report link; completed project appears in `/tasks`.
- Docs: Studio workflow, read-only `/tasks`, H3 requirement for generation, no auto accept/retry.
- Navigation link from `/tasks` or `/` to `/studio`.

- [ ] **Step 1: Write tests/static checks.**
- [ ] **Step 2: Implement master tab/docs/nav.**
- [ ] **Step 3: Full local tests and manual 216 check** (create project, plan_scene, manual/chat edit, plan_shot, generate with H3, accept, mix, `/tasks` entry). H3 may be off; test non-H3 stages and mock/flag generation if needed.
- [ ] **Step 4: Commit** `feat: complete studio master and docs`.

---

## Self-Review Notes

- Spec coverage: project model, change schema, store/archive, jobs/plan, generation/accept, mix/lifecycle, Agent chat, API, Studio UI, docs/tests are mapped to Tasks 1–12.
- Interfaces use `Project`, `ProjectChanges`, `ProjectService`, `ProjectStore`, and `edit_project` consistently; later tasks consume earlier signatures.
- No task allows stale attempts, arbitrary filesystem edits, automatic retries, or sidecar review merging.
- Review Focus tests are assigned to Tasks 2, 3, 4, 5, 6, 7, 8.
- Existing `/tasks` and `/` remain unchanged; completed Studio projects write compatible reports.
