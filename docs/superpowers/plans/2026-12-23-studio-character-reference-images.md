# Studio 人物参考图与方案 C 实现计划

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** 在 Studio 中加入人物多视角参考图库，并让 H3 对无首帧的人物硬切镜头使用 `ref2va`，同时保留连续镜头的首帧 `fl2va` 路径。

**Architecture:** 新增 Seedream 客户端和人物参考图数据/服务层；分镜生成时动态计算 `fl2va`/`ref2va`/`t2va`，由 `OmniClient` 发送 `input_references`。参考图生成、导入、提示词编辑和失效传播都走现有 Studio 项目锁与 job 模型。

**Tech Stack:** Python 3.12、FastAPI、Pydantic v2、httpx、Pillow、pytest、vanilla JS。

**Spec:** `docs/superpowers/specs/2026-12-23-studio-character-reference-images-design.md`

## Global Constraints

- 不改自动接受/自动重拍逻辑；技术检查门槛和人工接受保持现状。
- 不引入 Node 构建、CDN、新前端框架。
- H3 参考条件使用本地 vllm-omni `input_references`；H3 服务必须以 `--task-type combined` 启动。
- 每个含人物分镜必须有当前、非 stale 的 `front` 参考图；`stale` 视图不发送给 H3。
- H3 单镜头参考图最多 12 张。连续镜头仍使用首帧，不发送参考图。
- TokenHub 图片接口固定使用 `https://ai-tokenhub.com/api/v3/images/generations`，模型 `doubao-seedream-5-5-261028`。
- 旧项目 `references.actors` 继续可读；新写入以 `references.actor_views` 为唯一真相源。

## Review Focus

- 缺少或 stale 的 `front` 必须阻止生成，不能悄悄退回 `t2va` 或发送旧参考图。
- 连续镜头必须保持原有首帧衔接，不能因为人物有参考图而切到 `ref2va`。
- `ref2va` 必须使用 `input_references`，不能误发 `input_reference`，也不能带 first frame。
- 自动参考图 job 不能覆盖/覆盖已有 prompt、不能破坏项目单 active job 约束。
- 旧 `/references` actor 上传/删除与新的 `actor_views.front` 必须保持一致，不能形成两个真相源。

---

### Task 1: Seedream 客户端与图片配置

**Files:**
- Create: `realizer/seedream.py`
- Modify: `realizer/config.py`
- Test: `tests/test_seedream.py`

**Interfaces:**
- Consumes: `Settings`
- Produces:
  - `SeedreamError(RuntimeError)`
  - `SeedreamClient(settings, client: httpx.AsyncClient | None = None)`
  - `SeedreamClient.generate(prompt: str, *, images: list[Path] | None = None, size: str | None = None) -> bytes`
  - `SeedreamClient.aclose() -> None`
  - Settings fields: `image_base_url`, `image_api_key`, `image_size`, `auto_generate_references`

- [ ] **Step 1: Write failing tests**

  `tests/test_seedream.py`:

  ```python
  def test_seedream_posts_v3_with_base64_images(tmp_path):
      # image file -> request JSON: model, prompt, size, watermark False,
      # image == ["data:image/png;base64,..."]; response URL is downloaded.
      ...

  def test_seedream_omits_image_for_text_only(tmp_path):
      # no "image" key; endpoint is /images/generations.
      ...

  def test_seedream_reports_http_errors(tmp_path):
      # 409/403 response -> SeedreamError with status and body.
      ...
  ```

- [ ] **Step 2: Run tests to verify they fail**

  Run: `pytest tests/test_seedream.py -q`
  Expected: FAIL with `ModuleNotFoundError: realizer.seedream`.

- [ ] **Step 3: Implement config and client**

  Add `Settings` fields loaded from:

  ```text
  REALIZER_IMAGE_BASE_URL=https://ai-tokenhub.com/api/v3
  REALIZER_IMAGE_API_KEY=
  REALIZER_IMAGE_SIZE=2K
  REALIZER_AUTO_GENERATE_REFERENCES=true
  ```

  `SeedreamClient` must:

  - POST `${image_base_url}/images/generations`
  - use `image_api_key or llm_api_key`
  - send `image` as data URLs only when files are supplied
  - set `watermark=false`
  - parse `data[0].url` and download via the same client
  - raise `SeedreamError` on non-2xx or missing URL

- [ ] **Step 4: Run tests to verify they pass**

  Run: `pytest tests/test_seedream.py -q`
  Expected: PASS.

- [ ] **Step 5: Commit**

  ```bash
  git add realizer/seedream.py realizer/config.py tests/test_seedream.py
  git commit -m "feat: add Seedream image generation client"
  ```

---

### Task 2: 人物参考图模型、默认视图与迁移

**Files:**
- Create: `realizer/reference_views.py`
- Modify: `realizer/projects.py`
- Test: `tests/test_project_references.py`

**Interfaces:**
- Produces:
  - `DEFAULT_REFERENCE_VIEWS`（`front`, `side`, `back`, `closeup`）
  - `ReferenceView`：`id`, `label`, `prompt`, `image`, `source`, `stale`, `generated_at`, `error`
  - `ProjectReferences.actor_views: dict[str, list[ReferenceView]]`
  - `ensure_actor_views(project, actor) -> list[ReferenceView]`
  - `default_reference_prompt(character, view_id) -> str`
  - `reference_manifest(shot, actor_views) -> str`
- Consumes: `PlanCharacter`, `ProjectShot`

- [ ] **Step 1: Write failing tests**

  `tests/test_project_references.py`:

  ```python
  def test_legacy_actor_reference_migrates_to_front_view():
      # ProjectReferences(actors={"Wang": "references/actor-Wang.png"})
      # -> actor_views["Wang"] has 4 views; front.image/source imported.

  def test_default_views_and_prompt_are_stable():
      # 4 expected ids; prompt contains character and view label.

  def test_reference_manifest_orders_actors_and_views():
      # shot.characters order; front,side,back,closeup; max 12.
  ```

- [ ] **Step 2: Run tests to verify they fail**

  Run: `pytest tests/test_project_references.py -q`
  Expected: FAIL for missing models/helpers.

- [ ] **Step 3: Implement**

  - Add `ReferenceView`, `DEFAULT_REFERENCE_VIEWS`, `ProjectReferences.actor_views`.
  - Add a `Project` validator that migrates legacy `references.actors` into a `front` view and creates default views for characters in `scene_plan`.
  - Keep `references.actors` only as legacy read compatibility.
  - Add the 4 view defaults and prompt template.

- [ ] **Step 4: Run tests**

  Run: `pytest tests/test_project_references.py tests/test_projects.py -q`
  Expected: PASS.

- [ ] **Step 5: Commit**

  ```bash
  git add realizer/reference_views.py realizer/projects.py tests/test_project_references.py
  git commit -m "feat: add actor reference views and migration"
  ```

---

### Task 3: 参考图导入、提示词编辑与失效传播

**Files:**
- Modify: `realizer/project_service.py`
- Modify: `realizer/server.py`
- Modify: `tests/test_unified_studio.py`
- Create/Modify: `tests/test_project_references.py`

**Interfaces:**
- `ProjectService.update_reference_prompt(project_id, actor, view_id, prompt) -> Project`
- `ProjectService.import_reference_view(project_id, actor, view_id, image_bytes) -> Project`
- `ProjectService.delete_reference_view(project_id, actor, view_id) -> Project`
- `ProjectService._invalidate_reference_users(project, actor) -> None`
- `ProjectService._mark_generated_views_stale(project, actors) -> None`
- Routes:
  - `PATCH /api/projects/{id}/references/actors/{actor}/views/{view}`
  - `POST /api/projects/{id}/references/actors/{actor}/views/{view}/import`
  - `DELETE /api/projects/{id}/references/actors/{actor}/views/{view}`

- [ ] **Step 1: Write failing tests**

  Tests must cover:

  ```python
  def test_front_import_updates_actor_views_and_reference_urls()
  def test_legacy_actor_reference_upload_updates_front_view()
  def test_reference_prompt_update_is_preserved()
  def test_front_import_marks_dependent_views_stale()
  def test_reference_change_invalidates_hard_cut_attempts_and_downstream()
  def test_reference_change_does_not_invalidate_continuous_shot()
  def test_character_description_change_marks_generated_views_stale_but_keeps_imported()
  ```

- [ ] **Step 2: Run tests to verify they fail**

  Run: `pytest tests/test_project_references.py tests/test_unified_studio.py -q`
  Expected: FAIL for missing service/routes.

- [ ] **Step 3: Implement service and routes**

  - `update_reference_prompt`: validate actor/view; update prompt, revision, updated_at; no image invalidation.
  - `import_reference_view`: validate image bytes; save under `references/<actor>-<view>.<ext>`; set `source=imported`, `stale=False`; clear error; call invalidation.
  - `delete_reference_view`: remove view image binding; source/image/stale cleared; invalidate.
  - Legacy `/references` actor upload/delete delegates to the front view; never creates a second source.
  - `_invalidate_reference_users`: for hard-cut shots where the effective first frame is absent, increment `state_revision`, clear selected attempt/frame, mark stale, and call `_invalidate_frame_dependents`.
  - Character description changes mark generated views stale; imported views stay current.

- [ ] **Step 4: Run tests**

  Run: `pytest tests/test_project_references.py tests/test_unified_studio.py -q`
  Expected: PASS.

- [ ] **Step 5: Commit**

  ```bash
  git add realizer/project_service.py realizer/server.py tests/test_unified_studio.py tests/test_project_references.py
  git commit -m "feat: manage actor reference views in Studio"
  ```

---

### Task 4: Seedream 参考图生成 job 与自动生成

**Files:**
- Modify: `realizer/project_service.py`
- Modify: `realizer/server.py`
- Test: `tests/test_project_references.py`
- Test: `tests/test_unified_studio.py`

**Interfaces:**
- `ProjectService.start_generate_references(project_id, actor: str | None = None, views: list[str] | None = None) -> ProjectJob`
- `ProjectService._generate_references(project, actor, views) -> Project`
- Route: `POST /api/projects/{id}/references/actors/{actor}/generate`
- Auto trigger after successful `plan_scene` when `settings.auto_generate_references` and `settings.image_model`

- [ ] **Step 1: Write failing tests**

  Tests must cover:

  ```python
  def test_generate_references_front_first_then_dependent_views()
  def test_generate_references_uses_front_as_image_input()
  def test_generate_references_preserves_edited_prompts()
  def test_generate_references_survives_seedream_failure_per_view()
  def test_plan_scene_auto_queues_reference_job()
  def test_reference_job_respects_one_active_job()
  ```

- [ ] **Step 2: Run tests to verify they fail**

  Run: `pytest tests/test_project_references.py -q`
  Expected: FAIL.

- [ ] **Step 3: Implement**

  - Add job kind `references`.
  - `_generate_references`:
    - ensure views; skip views that already have current images unless explicitly requested
    - generate `front` first; for `side/back/closeup`, pass the current `front` file to `SeedreamClient.generate`
    - download/save with per-view errors; do not fail the whole job for one view
    - mark dependents stale when front changes; update `source`, `generated_at`, `error`
  - Save only the affected project fields; keep prompts and imported images.
  - Auto queue after plan_scene only when no active job and no missing view? Use missing-view check.
  - Image generation uses `SeedreamClient`; no H3 lock.

- [ ] **Step 4: Run tests**

  Run: `pytest tests/test_project_references.py tests/test_unified_studio.py -q`
  Expected: PASS.

- [ ] **Step 5: Commit**

  ```bash
  git add realizer/project_service.py realizer/server.py tests/test_project_references.py tests/test_unified_studio.py
  git commit -m "feat: generate actor reference images with Seedream"
  ```

---

### Task 5: H3 `ref2va` 客户端与方案 C 路由

**Files:**
- Modify: `realizer/h3.py`
- Modify: `realizer/project_service.py`
- Test: `tests/test_director_and_h3.py`
- Test: `tests/test_project_service.py`

**Interfaces:**
- `OmniClient.create(plan: ShotPlan)` accepts `plan.reference_images`; sends `task=ref2va`, multipart `input_references`, no first frame.
- Local limit constant `OMNI_MAX_REFERENCE_IMAGES = 12`.
- `ProjectService._generation_inputs(project, shot)` returns:
  - `mode: "fl2va" | "ref2va" | "t2va"`
  - `first_frame: Path | None`
  - `reference_images: list[Path]`
  - `reference_manifest: str`
- `ProjectAttempt.generation_mode`, `ProjectAttempt.reference_images`

- [ ] **Step 1: Write failing tests**

  Tests:

  ```python
  def test_omni_client_ref2va_uses_input_references_not_first_frame()
  def test_shot_generation_uses_ref2va_for_character_hard_cut()
  def test_shot_generation_keeps_fl2va_for_continue_previous()
  def test_explicit_reference_first_frame_keeps_fl2va()
  def test_shot_generation_uses_t2va_without_characters_and_first_frame()
  def test_missing_front_reference_blocks_generation()
  def test_stale_views_are_not_sent_to_h3()
  def test_more_than_12_references_is_rejected()
  ```

- [ ] **Step 2: Run tests to verify they fail**

  Run: `pytest tests/test_director_and_h3.py tests/test_project_service.py -q`
  Expected: FAIL.

- [ ] **Step 3: Implement**

  - `OmniClient.create`: set `task_name` from first frame/references; add `input_references` multipart files; reject both first frame and refs; enforce 12.
  - `ProjectService._validate_generate`: character shots require current `front`.
  - `ProjectService._generation_inputs`: dynamic route; exclude stale views; build manifest; cap check.
  - `_generate`: construct `ShotPlan` with `mode="r2v"` and `reference_images` for ref2va; pass manifest in prompt suffix; record attempt metadata.
  - Add tests/fixture helper for `wang` front reference so existing generation tests keep passing.

- [ ] **Step 4: Run tests**

  Run: `pytest tests/test_director_and_h3.py tests/test_project_service.py -q`
  Expected: PASS.

- [ ] **Step 5: Commit**

  ```bash
  git add realizer/h3.py realizer/project_service.py tests/test_director_and_h3.py tests/test_project_service.py
  git commit -m "feat: route hard-cut character shots to H3 ref2va"
  ```

---

### Task 6: 参考图评审、Studio API 与前端

**Files:**
- Modify: `realizer/agent.py`
- Modify: `realizer/server.py`
- Modify: `web/studio.js`
- Test: `tests/test_project_api.py`
- Test: `tests/test_unified_studio.py`
- Test: `tests/test_project_service.py`

**Interfaces:**
- `AgentDirector.review_shot(... reference_images: list[Path] | None = None)` adds paths to review payload.
- `_project_detail` exposes `references_urls.actor_views` and front-derived `references_urls.actors`.
- UI: reference card per actor, four view rows, prompt textarea, generate/import buttons; shot panel shows reference status and effective H3 mode.

- [ ] **Step 1: Write failing tests**

  Tests:

  ```python
  def test_review_shot_receives_character_reference_paths()
  def test_project_detail_exposes_actor_view_urls()
  def test_generate_disabled_reason_for_missing_front_reference()
  def test_studio_js_contains_reference_view_controls()
  ```

- [ ] **Step 2: Run tests to verify they fail**

  Run: `pytest tests/test_project_api.py tests/test_unified_studio.py -q`
  Expected: FAIL.

- [ ] **Step 3: Implement**

  - Pass current reference paths to review; do not change review acceptance schema.
  - Add actor-view URLs and front-derived legacy actor URLs.
  - In `web/studio.js`, extend the references panel with four views, editable prompt, generate/import; show missing front and effective H3 mode in shot cards.
  - Keep `reference_first_frame` selector for explicit first-frame override.

- [ ] **Step 4: Run tests**

  Run: `pytest tests/test_project_api.py tests/test_unified_studio.py -q`
  Expected: PASS.

- [ ] **Step 5: Commit**

  ```bash
  git add realizer/agent.py realizer/server.py web/studio.js tests/test_project_api.py tests/test_unified_studio.py tests/test_project_service.py
  git commit -m "feat: show and review actor reference images in Studio"
  ```

---

### Task 7: 文档、H3 启动配置与真实验证

**Files:**
- Modify: `docs/agent-film.md`（如需）
- Modify: `/home/userlist/zxs/ModalPerf/tools/h3_grab.sh`（102 上的部署脚本）
- Test: 手工 smoke

- [ ] **Step 1: Update H3 startup**

  In the 102 grab/start script, set `H3_TASK_TYPE=combined` for the H3 child; document that `fl2va`-only service cannot serve `ref2va`. Ensure `.env` has `REALIZER_IMAGE_MODEL=doubao-seedream-5-5-261028`, `REALIZER_IMAGE_BASE_URL=https://ai-tokenhub.com/api/v3` and reuses the TokenHub key.

- [ ] **Step 2: Run unit and server tests**

  ```bash
  .venv/bin/python -m pytest -q
  ```

  Expected: all pass.

- [ ] **Step 3: Seedream smoke**

  Generate one `front` view for a real character with TokenHub; verify image URL is downloaded into project media and `source=generated`.

- [ ] **Step 4: H3 combined smoke**

  Start H3 with `H3_TASK_TYPE=combined`; generate a hard-cut character shot; verify request uses `task=ref2va`, `input_references`, and produces a clip; verify a continuation shot still uses `fl2va`.

- [ ] **Step 5: UI smoke**

  In `/studio`: plan scene, see reference cards, edit a reference prompt, import a view, confirm the missing-front gate, generate a hard-cut shot, accept manually.

- [ ] **Step 6: Commit**

  ```bash
  git add docs/agent-film.md
  git commit -m "docs: document character reference workflow"
  ```

---

## Execution note

The real H3 `combined` ref2va smoke requires the external H3 service to be running. It is not part of unit tests; the automated suite must mock H3 and Seedream except for the dedicated smoke.
