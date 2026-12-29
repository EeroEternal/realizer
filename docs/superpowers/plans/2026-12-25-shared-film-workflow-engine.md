# Shared Film Workflow Engine Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Extract one shared film-production workflow engine used by both `realizer-agent-film` (auto policy) and Studio (manual gate policy), preserving the automation and adding Studio reference/keyframe gates with first+last and first-only modes.

**Architecture:** Add `realizer/workflow/` with neutral state, ports, policies, and a stage engine. Automation and Studio become hosts that own persistence, credentials, jobs, and UI. Existing automation and Studio data remain compatible through adapters; legacy Studio shots without keyframes keep their old route until the user starts the new keyframe flow.

**Tech Stack:** Python 3.12, Pydantic v2, asyncio, existing AgentDirector/OpenCode, Seedream, Seedance/H3 clients, inspect_clip, film_performance, mix_film, FastAPI/Studio JS.

**Spec:** [docs/superpowers/specs/2026-12-25-shared-film-workflow-engine-design.md](<docs/superpowers/specs/2026-12-25-shared-film-workflow-engine-design.md>)

## Global Constraints

- Automation must keep its current stage order, reference image planning/generation/review, 3-attempt image limit, keyframe-before-plan_shot order, first+last `fl2va`, continuous-shot last-frame reuse, pause semantics, report shape, and CLI exit behavior.
- Studio policy: reference stage auto-runs after `plan_scene` and stops at `references_reviewed`; keyframes are generated one shot at a time only after an explicit user command; `plan_shot` and video generation are explicit user commands; video acceptance is explicit.
- Studio keyframe mode supports `first_last` and `first_only`. Continuous `first_only` uses the predecessor's generated last frame, else the predecessor's accepted video last frame; if neither exists, block with a clear error.
- Image review: each image gets at most 3 attempts; generation, review, and parse errors consume attempts; after 3 failures return a paused state with structured attempt history and a concrete final error. Studio must preserve retry/edit.
- `WorkflowState` is canonical for new workflow fields. Hosts persist after every image attempt, stage, and video attempt through `WorkflowStore`; Studio projects state into `Project` and updates revision/state_revision/stale fields.
- Legacy Studio projects are not destructively migrated. Existing accepted attempts remain valid; shots without keyframes retain their old `t2va/ref2va/i2v` route. New Agent reference plans reuse existing/imported actor views and do not regenerate them.
- Studio keeps existing project list, chat, actor reference panel, scene references, sound, master, and manual acceptance.
- No Studio job may start video generation automatically. Automation policy may auto-advance and auto-accept only under its existing rules.
- No new image/video provider APIs; reuse `SeedreamClient`, `AgentDirector`, `build_h3`, `inspect_clip`, `film_performance`, `mix_film`.

## Review Focus

- A Studio shot has no keyframes but has accepted legacy attempts: it must still be usable and mixable; starting the new keyframe flow must not erase those attempts.
- A continuous `first_only` shot whose predecessor has neither a generated last frame nor an accepted video last frame must block, not silently generate a replacement or use a stale frame.
- Replacing a reference after keyframes exist must mark dependent keyframes/video stale; replacing a keyframe must mark video stale; prompt-only edits must keep keyframes valid.
- A Studio reference/keyframe gate job must end without starting the next stage or video; retry/edit must target one asset and preserve other accepted assets.
- Automation image pause must retain accepted assets and per-attempt errors; a missing continuous source must pause/fail rather than fall back to `t2va`.
- OpenCode image-attachment limitations must not make `review_image` or `plan_shot` silently ignore the supplied frames.

---

### Task 1: Neutral workflow models, ports, and policies

**Files:**
- Create: `realizer/workflow/__init__.py`
- Create: `realizer/workflow/models.py`
- Create: `realizer/workflow/ports.py`
- Create: `realizer/workflow/policies.py`
- Test: `tests/test_workflow_models.py`

**Interfaces:**
- Produces:
  - `WorkflowStatus = Literal["running","awaiting_user","paused","failed","complete"]`
  - `KeyframeMode = Literal["first_last","first_only"]`
  - `WorkflowGate(stage, shot_id, reason, actions, pause)`
  - `WorkflowState(project_id, title, scene_plan, reference_plan, references, shots, status, gate, revision)`
  - `ShotState(id, scene_index, characters, continuity, from_shot, design fields, keyframes, plan, attempts, selected_attempt, status)`
  - `WorkflowResult(state, gate=None, pause=None)`
  - Ports: `ScenePlanner`, `ReferencePlanner`, `ImageGenerator`, `ImageReviewer`, `KeyframePlanner`, `ShotPlanner`, `VideoGenerator`, `VideoReviewer`, `TechnicalInspector`, `Mixer`, `WorkflowStore`
  - `AutoPolicy` and `StudioPolicy` implementing `after_references`, `after_keyframes`, `after_video`, `image_failure`, `auto_accept_video`.

- [ ] **Step 1: Write model and policy tests**

Tests assert:

```python
# WorkflowState defaults to running and has no gate.
# ShotState can hold keyframes=None for legacy shots.
# StudioPolicy.after_references returns a gate at references_reviewed.
# AutoPolicy.after_references returns no gate.
# StudioPolicy.after_keyframes returns a gate with the shot id.
# StudioPolicy.auto_accept_video is False; AutoPolicy is True.
# KeyframeMode accepts only first_last and first_only.
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_workflow_models.py -q
```

- [ ] **Step 3: Implement models and policies**

Use Pydantic v2; keep `extra="forbid"`. `WorkflowState` must serialize to JSON and accept existing reference/keyframe model dumps. Policies are pure functions/objects with no I/O.

- [ ] **Step 4: Run tests**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_workflow_models.py -q
```

- [ ] **Step 5: Commit**

```bash
git add realizer/workflow tests/test_workflow_models.py
git commit -m "feat: add shared workflow models and policies"
```

---

### Task 2: Ports and adapters to existing Realizer services

**Files:**
- Create: `realizer/workflow/adapters.py`
- Modify: `realizer/film_references.py` (reuse models; do not duplicate)
- Test: `tests/test_workflow_adapters.py`

**Interfaces:**
- Consumes: Task 1 ports; `AgentDirector`, `SeedreamClient`, `build_h3`, `inspect_clip`, `film_performance`, `mix_film`.
- Produces:
  - `AgentScenePlanner`, `AgentReferencePlanner`, `AgentKeyframePlanner`, `AgentShotPlanner`, `AgentImageReviewer`, `AgentVideoReviewer`
  - `SeedreamImageGenerator`
  - `VideoAdapter`
  - `InspectionAdapter`
  - `MixAdapter`
  - `ProjectStoreAdapter`, `RunStoreAdapter`

- [ ] **Step 1: Write adapter tests**

Use fake underlying clients and assert:

```python
# AgentReferencePlanner calls director.plan_references with the ScriptPlan.
# AgentImageReviewer passes candidate and reference paths to director.review_image.
# SeedreamImageGenerator passes prompt and reference images.
# VideoAdapter returns a generated clip path and technical/review data.
# ProjectStoreAdapter maps legacy actor_views to reference assets without deleting them.
# RunStoreAdapter writes the same report fields the current CLI produces.
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_workflow_adapters.py -q
```

- [ ] **Step 3: Implement adapters**

Adapters only translate interfaces; they must not contain workflow retry/gate logic. Reuse existing `film_references` models and Agent task methods. For image review, use the existing direct-vision fallback path; if the runtime cannot attach images, the adapter must not silently drop frames.

- [ ] **Step 4: Run tests**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_workflow_adapters.py -q
```

- [ ] **Step 5: Commit**

```bash
git add realizer/workflow/adapters.py realizer/film_references.py tests/test_workflow_adapters.py
git commit -m "feat: add workflow adapters for existing services"
```

---

### Task 3: Engine reference stage and gate behavior

**Files:**
- Create: `realizer/workflow/engine.py`
- Test: `tests/test_workflow_engine.py`

**Interfaces:**
- Consumes: Task 1 state/policies; Task 2 ports.
- Produces:
  - `WorkflowEngine(ports, policy)`
  - `async prepare_references(state) -> WorkflowResult`
  - `async retry_reference(state, asset_id) -> WorkflowResult`
  - `async plan_scene(state, script, constraints=None) -> WorkflowResult`

- [ ] **Step 1: Write failing reference-engine tests**

Test:

```python
# AutoPolicy: plan_scene -> prepare_references advances to references_reviewed internally.
# StudioPolicy: prepare_references ends at gate references_reviewed and does not plan shots.
# Reference image rejection retries with feedback up to 3 attempts, then status=paused.
# Accepted assets before a later failure remain in state.references.
# Retry targets one asset and leaves other accepted assets untouched.
# A user retry after a 3-attempt pause starts a fresh 3-attempt cycle.
# Unknown reference ids and duplicate ids fail before image generation.
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_workflow_engine.py -q
```

- [ ] **Step 3: Implement reference stage**

Use the existing image attempt helper semantics: one attempt is one generation plus one review; errors consume attempts; feedback is appended to the next prompt. `prepare_references` calls `plan_references`, generates/reviews assets in order, and returns a gate or pause. `retry_reference` operates on one asset and persists partial state after each attempt.

- [ ] **Step 4: Run tests**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_workflow_engine.py -q
```

- [ ] **Step 5: Commit**

```bash
git add realizer/workflow/engine.py tests/test_workflow_engine.py
git commit -m "feat: implement workflow reference stage"
```

---

### Task 4: Engine keyframe, prompt, video, and gate stages

**Files:**
- Modify: `realizer/workflow/engine.py`
- Modify: `realizer/workflow/ports.py` if needed
- Test: `tests/test_workflow_engine.py`

**Interfaces:**
- Produces:
  - `async generate_keyframes(state, shot_id, mode: KeyframeMode) -> WorkflowResult`
  - `async retry_keyframe(state, shot_id, frame: Literal["first","last"]) -> WorkflowResult`
  - `async plan_shot(state, shot_id) -> WorkflowResult`
  - `async generate_video(state, shot_id) -> WorkflowResult`
  - `async review_video(state, shot_id) -> WorkflowResult`
  - `async accept_video(state, shot_id) -> WorkflowResult`
  - `async mix(state) -> WorkflowResult`

- [ ] **Step 1: Write failing stage tests**

Assert:

```python
# hard-cut first_last: first and last generated and reviewed.
# hard-cut first_only: first generated, last absent.
# continuous first_last: first reused from predecessor generated last; last generated.
# continuous first_only: first reused from predecessor generated last; if absent, predecessor accepted video last.
# continuous first_only with neither source: blocked with clear error.
# plan_shot receives first frame and, when present, last frame.
# generate_video uses first-only request when no last frame.
# StudioPolicy after keyframes returns keyframes_reviewed gate.
# StudioPolicy after video review returns acceptance gate; generate_video never auto-accepts.
# AutoPolicy can auto-accept after review; StudioPolicy cannot.
# Video retry reuses the same keyframes.
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_workflow_engine.py -q
```

- [ ] **Step 3: Implement stages**

Implement dependency checks, mode selection, frame reuse, prompt planning, video generation/review, acceptance, and mix. The engine must never start video generation unless the host calls `generate_video`. Invalidate downstream artifacts as defined in the design.

- [ ] **Step 4: Run tests**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_workflow_engine.py -q
```

- [ ] **Step 5: Commit**

```bash
git add realizer/workflow/engine.py realizer/workflow/ports.py tests/test_workflow_engine.py
git commit -m "feat: implement workflow keyframe and video stages"
```

---

### Task 5: Migrate AgentFilmRunner to the shared engine

**Files:**
- Modify: `realizer/agent_film.py`
- Test: `tests/test_agent_film.py`
- Test: `tests/test_workflow_adapters.py`

**Interfaces:**
- Consumes: `WorkflowEngine`, `AutoPolicy`, adapters.
- Produces: `AgentFilmRunner` using `WorkflowEngine`; unchanged CLI/report contract.

- [ ] **Step 1: Write parity tests**

Use existing fake director/Seedream/video fixtures. Assert:

```python
# plan_scene -> references -> keyframes -> plan_shot -> video -> mix order.
# report statuses, references, keyframes, pause, and master are unchanged.
# 3-attempt image failure pauses and returns non-zero CLI.
# Missing continuous source pauses/fails, no t2va fallback.
# All automation shots use first+last fl2va.
# Automation auto-accepts only under existing rules.
# Existing CLI flags and report.json fields remain.
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_agent_film.py tests/test_workflow_adapters.py -q
```

- [ ] **Step 3: Migrate runner**

Replace duplicated orchestration in `AgentFilmRunner` with engine calls. Keep `AgentFilmPaused`/`AgentFilmError` compatibility, output paths, report serialization, H3/Seedream ownership, and CLI flags. Do not alter Studio files.

- [ ] **Step 4: Run parity tests and the full suite**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_agent_film.py tests/test_workflow_engine.py tests/test_workflow_adapters.py -q
```

Expected: PASS; full-suite ffmpeg failures are pre-existing environment failures.

- [ ] **Step 5: Commit**

```bash
git add realizer/agent_film.py tests/test_agent_film.py tests/test_workflow_adapters.py
git commit -m "refactor: run automation through shared workflow engine"
```

---

### Task 6: Studio state adapter, jobs, and gates

**Files:**
- Modify: `realizer/projects.py`
- Modify: `realizer/project_service.py`
- Modify: `realizer/server.py`
- Test: `tests/test_project_service.py`
- Test: `tests/test_project_api.py`

**Interfaces:**
- Consumes: `WorkflowEngine`, `StudioPolicy`, adapters.
- Produces:
  - Studio workflow fields on `Project`/`ProjectShot` (reference plan/assets, keyframe sets, gate, workflow status).
  - Job commands for `plan_scene`, `references`, `keyframes`, `plan_shot`, `generate`, `accept`, `mix`.
  - API fields for gate actions/retry/edit.
  - Legacy shot route preservation.

- [ ] **Step 1: Write failing Studio service/API tests**

Assert:

```python
# plan_scene + references ends at references_reviewed gate; no keyframe/video job starts.
# keyframes job runs one shot in first_last or first_only mode and ends at keyframes_reviewed.
# first_only continuous uses generated last or accepted video last; missing source blocks.
# plan_shot and generate jobs are explicit; no auto video generation.
# Retry reference/keyframe targets one asset and preserves other accepted assets.
# Legacy project with accepted t2va/ref2va/i2v attempt remains mixable.
# Existing Studio project JSON and API fields remain backward compatible.
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_project_service.py tests/test_project_api.py -q
```

- [ ] **Step 3: Implement Studio adapter and job mapping**

Map existing `Project` fields into `WorkflowState`, call engine commands, and project back. Preserve legacy actor views and accepted attempts. Add gate and workflow status to project detail API. Do not make video generation implicit.

- [ ] **Step 4: Run tests**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_project_service.py tests/test_project_api.py -q
```

- [ ] **Step 5: Commit**

```bash
git add realizer/projects.py realizer/project_service.py realizer/server.py tests/test_project_service.py tests/test_project_api.py
git commit -m "feat: connect Studio jobs to shared workflow engine"
```

---

### Task 7: Studio UI gates and manual controls

**Files:**
- Modify: `web/studio.js`
- Modify: `web/studio.css`
- Test: `tests/web_studio_behavior.test.js`
- Test: `tests/test_web_studio.py`

**Interfaces:**
- Consumes: Studio API gate/keyframe fields from Task 6.
- Produces:
  - Reference gate UI with retry/edit prompt/continue.
  - Per-shot keyframe controls: generate first+last, generate first only, retry, edit prompt.
  - Manual prompt generation and video generation controls.
  - Keyframe review/pause display.
  - No auto video generation.

- [ ] **Step 1: Write failing JS behavior tests**

Assert:

```javascript
// Reference gate appears after references job; no video generate button is auto-clicked.
// Each shot has separate keyframe buttons for first_last and first_only.
// Clicking generate keyframes posts only that shot/mode.
// Retry targets one asset/keyframe; edit prompt persists before retry.
// Continuous first_only blocked state shows a clear message.
// Plan prompt and generate video require explicit clicks.
// Existing shot switcher/attempt selector/agent diff behavior remains.
```

- [ ] **Step 2: Run tests and confirm failure**

```bash
node --test tests/web_studio_behavior.test.js
```

- [ ] **Step 3: Implement UI**

Add gate banners, per-shot keyframe controls, prompt edit/retry, and manual action buttons. Reuse the existing shot card, reference panel, and attempt selector. Do not add automatic job chains in JS.

- [ ] **Step 4: Run JS and Python Studio tests**

```bash
node --test tests/web_studio_behavior.test.js
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_web_studio.py tests/test_unified_studio.py -q
```

- [ ] **Step 5: Commit**

```bash
git add web/studio.js web/studio.css tests/web_studio_behavior.test.js tests/test_web_studio.py
git commit -m "feat: add Studio reference and keyframe gates"
```

---

### Task 8: End-to-end verification, docs, and compatibility audit

**Files:**
- Modify: `docs/agent-film.md`
- Modify: `docs/web-studio.md` or add Studio workflow docs
- Test: `tests/test_workflow_engine.py`
- Test: `tests/test_project_service.py`
- Test: `tests/web_studio_behavior.test.js`

- [ ] **Step 1: Add end-to-end fake-port and Studio tests**

Assert full auto and Studio flows, legacy project compatibility, gates, first-only, retry/edit, and no auto video generation. Include a check that Studio reference/keyframe job success at a gate does not create a master or a video attempt.

- [ ] **Step 2: Run focused tests**

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_workflow_engine.py tests/test_agent_film.py tests/test_project_service.py -q
node --test tests/web_studio_behavior.test.js
```

- [ ] **Step 3: Run full test suite**

Run the full Python suite and record environment-only ffmpeg/ffprobe failures separately. The suite must have no new failures.

- [ ] **Step 4: Real smoke**

Run one 2-shot automation smoke and one Studio smoke on 102: reference gate, per-shot keyframes first+last and first-only, manual prompt, manual video, manual accept. Verify no automatic video start.

- [ ] **Step 5: Update docs and commit**

```bash
git add docs tests
git commit -m "docs: document shared workflow and Studio gates"
```
