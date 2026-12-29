# Agent Film Image References and fl2va Keyframes Implementation Plan

> **For agentic workers:** REQUIRED SUB-SKILL: Use superpowers:subagent-driven-development (recommended) or superpowers:executing-plans to implement this plan task-by-task. Steps use checkbox (`- [ ]`) syntax for tracking.

**Goal:** Upgrade `realizer-agent-film` so it plans and generates reviewed character/scene references, generates/reuses reviewed first and last keyframes per shot, and renders every shot with Seedance `fl2va` using both frames.

**Architecture:** Extend `AgentFilmRunner` with a reference-image stage after `plan_scene` and a keyframe stage before each shot's `plan_shot`. New image planning/review types and image-generation/retry logic live in `realizer/film_references.py`; `AgentDirector` gets `plan_references`, `plan_keyframes`, and `review_image` tasks; `plan_shot` receives the generated first/last frames as visual inputs. Studio code is untouched.

**Tech Stack:** Python 3.12, Pydantic v2, asyncio, existing `SeedreamClient`, existing Seedance/Sand/MiniMax/mock video clients, existing OpenCode `AgentDirector` runtime.

**Spec:** [docs/superpowers/specs/2026-12-24-agent-film-image-keyframes-design.md](<docs/superpowers/specs/2026-12-24-agent-film-image-keyframes-design.md>)

## Global Constraints

- Character references are planned by the Agent per role: not fixed to four; views such as front/back/side/closeup are examples, and the Agent may add or omit views as the script needs, but every character in the script must have at least one reference view.
- Scene references are planned by the Agent per scene; a scene may have multiple images, but every scene in the script must have at least one reference image.
- Every generated image is reviewed by the LLM. Each image gets at most 3 attempts total; after the third failed attempt the whole run pauses and writes `report.json`.
- Image generation errors, review-call errors, and unparseable review replies each consume an attempt and are recorded.
- Keyframes come before `plan_shot`: first/last frames are generated or reused, reviewed, then `plan_shot` receives them and writes a prompt describing the motion between them.
- Hard-cut shots and the first shot generate both first and last frames. `continue_previous` and `from_shot` reuse the referenced shot's generated last frame as their first frame and generate only their last frame.
- Every video plan carries both `first_frame` and `last_frame`; internal `ShotPlan.mode` is `"i2v"`; the report's effective video mode is `"fl2va"`.
- Keyframes are fixed for the shot. Video retakes reuse them; only video (and, when needed, the video prompt) is regenerated. Do not regenerate keyframes on retake.
- A paused run is terminal for this iteration; no resume and no reuse of an existing output directory.
- Provider capability is checked before `plan_scene`; allowed providers are `seedance`, `sand`, `minimax`, and `mock`. Local `omni` must fail before any image spend.
- Keyframes use the video aspect ratio/resolution derived from `h3_ratio`/`h3_resolution`; reference images use `image_size`.
- Keyframe reference selection is hard-validated: each on-screen character contributes at least one reference image and the shot's scene contributes at least one; the reviewer receives the deduplicated per-shot relevant catalog (required anchors plus Agent-selected refs) plus the candidate, never the whole film catalog. A single image request has at most 10 reference images, including the first frame supplied to last-frame generation.
- Do not modify Studio files: `realizer/projects.py`, `realizer/project_service.py`, `web/studio.js`, `web/studio.css`.

## Review Focus

- Seedream rejects an explicit keyframe size, returns non-image bytes, or times out: the run must record a failed attempt and eventually pause, not write a corrupt frame or proceed.
- A keyframe plan omits a required character/scene reference, names an unknown reference id, or requests a first frame for a continuous shot: code must auto-add required refs or fail clearly before generation.
- A continuous shot has no prior generated last frame (missing source, failed earlier shot, or `from_shot` points at an unproduced shot): pause with a clear message; never fall back to generating a first frame or to `t2v`.
- `review_image` returns malformed JSON or times out: consume an attempt, retry up to three total, then pause with the last review/error in the report.
- A provider without last-frame support (local Omni) is configured: fail before `plan_scene` and before any image cost, naming the provider and the unsupported capability.

---

### Task 1: Image planning/review models and Agent tasks

**Files:**
- Create: `realizer/film_references.py` (models and exceptions only in this task)
- Modify: `realizer/agent.py` (system prompt tasks, imports, methods)
- Test: `tests/test_agent.py` (new task tests)

**Interfaces:**
- Produces:
  - `ImageReview(accepted: bool, score: float, issues: list[str], feedback: str | None)`
  - `ReferenceImageSpec(id: str, prompt: str, reference_ids: list[str])`
  - `CharacterReferencePlan(character_id: str, views: list[ReferenceImageSpec])`
  - `SceneReferencePlan(scene_index: int, images: list[ReferenceImageSpec])`
  - `ReferencePlan(characters: list[CharacterReferencePlan], scenes: list[SceneReferencePlan])`
  - `KeyframePlan(first_frame_prompt: str | None, last_frame_prompt: str, reference_image_ids: list[str])`
  - `class ImageStageError(RuntimeError)` and `class ImageStagePaused(RuntimeError)` with `stage`, `owner`, `attempts`, `review` attributes.
  - `AgentDirector.plan_references(plan: ScriptPlan) -> ReferencePlan`
  - `AgentDirector.plan_keyframes(*, shot: PlanShot, shot_context: dict[str, Any], references: list[dict[str, Any]], first_frame_source: str) -> KeyframePlan`
  - `AgentDirector.review_image(*, image_path: Path, prompt: str, references: Sequence[Path], context: dict[str, Any], kind: str, attempt: int, policy: dict[str, Any] | None = None) -> ImageReview`

- [ ] **Step 1: Write failing Agent task tests**

Add to `tests/test_agent.py`:

```python
def test_agent_plan_references_returns_character_views_and_scene_images():
    settings = Settings(agent_model="test", h3_provider="mock")
    runtime = FakeRuntime(response=json.dumps({
        "characters": [{"character_id": "wang_miao", "views": [
            {"id": "front", "prompt": "front portrait", "reference_ids": []},
            {"id": "side", "prompt": "side view", "reference_ids": ["character:wang_miao:front"]},
        ]}],
        "scenes": [{"scene_index": 0, "images": [
            {"id": "wide", "prompt": "night desk wide", "reference_ids": []}
        ]}],
    }))
    director = AgentDirector(settings, runtime=runtime)
    plan = asyncio.run(director.plan_references(ScriptPlan(title="t", characters=[], scenes=[])))
    assert plan.characters[0].views[1].reference_ids == ["character:wang_miao:front"]
    assert plan.scenes[0].images[0].id == "wide"
    assert '"task": "plan_references"' in runtime.calls[-1][0]
```

Add tests for `plan_keyframes` (continuous first prompt `None`, required last prompt) and `review_image` (candidate and references are attached as files; JSON review is parsed).

- [ ] **Step 2: Run the new tests and confirm they fail**

Run:

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_agent.py -q
```

Expected: import/attribute failures for the new models and methods.

- [ ] **Step 3: Implement the models and Agent methods**

In `film_references.py`, define the Pydantic models above, with `ImageReview.score` constrained to `0..100`. Define `ImageStageError` and `ImageStagePaused`; give the paused exception `stage`, `owner`, `attempts`, and `review` attributes.

In `agent.py`, add the three methods with the same two-attempt parse-retry pattern used by `plan_scene`/`review_shot`. Payloads must include:

- `plan_references`: `{"task": "plan_references", "script_plan": plan.model_dump(mode="json"), "models": model_info(...)}`.
- `plan_keyframes`: `{"task": "plan_keyframes", "shot": shot.model_dump(mode="json"), "shot_context": shot_context, "references": references, "first_frame_source": first_frame_source, "models": model_info(...)}`.
- `review_image`: `{"task": "review_image", "image_path": ..., "prompt": ..., "reference_image_paths": [...], "context": ..., "kind": ..., "attempt": ..., "policy": ...}`; pass candidate and reference files to `runtime.run(files=...)`.

Add the three tasks to the Agent system prompt, including the rule that keyframes are generated before the video prompt and `plan_shot` must use them.

- [ ] **Step 4: Run the Agent task tests**

Run the same command; expected PASS.

- [ ] **Step 5: Commit**

```bash
git add realizer/film_references.py realizer/agent.py tests/test_agent.py
git commit -m "feat: add agent image planning and review tasks"
```

---

### Task 2: Reference image generation, review, and retry

**Files:**
- Modify: `realizer/film_references.py`
- Test: `tests/test_film_references.py` (new)

**Interfaces:**
- Produces:
  - `ReferenceAsset(id: str, kind: Literal["character", "scene"], owner: str, prompt: str, references: list[str], path: str, review: ImageReview)`
  - `generate_reference_images(*, plan: ReferencePlan, director: Any, seedream: Any, out_dir: Path, threshold: float, max_attempts: int = 3, script_plan: ScriptPlan | None = None, on_asset: Callable[[ReferenceAsset], None] | None = None) -> list[ReferenceAsset]`

- [ ] **Step 1: Write failing reference-generation tests**

Use a fake Seedream whose `generate(prompt, images=...)` records calls and returns valid Pillow-encoded PNG/JPEG bytes (not signature-only fakes), and a fake director whose `review_image(...)` returns scripted `ImageReview`s. Tests must assert:

```python
# A plan with two character views and two scene images:
# - generation is called in plan order
# - second character view receives the first view path as a reference
# - each accepted asset is written under out_dir
# - asset.references contains the referenced global ids
# - unknown reference id raises ImageStageError before generating

# Three rejected reviews for the same image:
# - exactly three generation calls and three review calls occur
# - the review feedback is appended to the next image prompt
# - ImageStagePaused is raised with stage/owner/attempts/review

# Generation or review exceptions:
# - an exception on one attempt is recorded and consumes that attempt
# - three consecutive failures raise ImageStagePaused
```

- [ ] **Step 2: Run the tests and confirm they fail**

Run:

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_film_references.py -q
```

Expected: `generate_reference_images` not found.

- [ ] **Step 3: Implement the reference pipeline**

Implement `generate_reference_images` in `film_references.py`:

- Validate that every character in the plan has at least one view and every scene has at least one image; reject duplicates and unknown ids with `ImageStageError`.
- Walk `plan.characters` then `plan.scenes` in order.
- Global ids: `character:<character_id>:<view_id>`, `scene:<scene_index>:<image_id>`.
- Reject duplicate/unknown `reference_ids` with `ImageStageError`.
- Call `seedream.generate(prompt, images=[Path(asset.path) for each referenced asset])`.
- Decode and verify bytes with Pillow before writing or reviewing; derive `.png`/`.jpg`/`.webp` from the decoded format and treat invalid payloads as failed attempts.
- Validate identifier components, use a sanitized slug plus a stable hash of the full global id, and reject output-path collisions before generation. Preserve each attempt as `<safe_id>-attempt-NN.<ext>` and copy the accepted attempt to `<safe_id>.<ext>`.
- Call `director.review_image(image_path=..., prompt=..., references=..., context=..., kind=..., attempt=attempt, policy={"accept_score_min": threshold})`; context includes the full source `PlanCharacter`/`PlanScene`.
- Accept only `review.accepted and review.score >= threshold`.
- On rejection, append `review.feedback` to the next prompt and retry. After `max_attempts`, raise `ImageStagePaused(stage="reference", owner=id, attempts=..., review=last_review)`.
- Treat generation/review exceptions as failed attempts and include the error in the attempts list.

- [ ] **Step 4: Run the tests**

Run the same command; expected PASS.

- [ ] **Step 5: Commit**

```bash
git add realizer/film_references.py tests/test_film_references.py
git commit -m "feat: generate and review reference images"
```

---

### Task 3: Insert the reference stage into AgentFilmRunner

**Files:**
- Modify: `realizer/agent_film.py`
- Test: `tests/test_agent_film.py`

**Interfaces:**
- Consumes: `ReferencePlan`, `ReferenceAsset`, `generate_reference_images`, `ImageStagePaused`.
- Produces:
  - `AgentFilmRunner(..., seedream: Any | None = None)`
  - `AgentFilmPaused(AgentFilmError)` with a `pause: dict[str, Any]` payload.
  - `AgentFilmRunner._prepare_references(plan: ScriptPlan) -> list[ReferenceAsset]`
  - `AgentFilmRunner.report["references"]`

- [ ] **Step 1: Write failing runner tests**

Add tests using `MockH3`, a fake `Seedream`, and a fake director with `plan_references`/`review_image`. Assert:

- `plan_scene` is followed by `plan_references` and image generation before any shot plan.
- `report["references"]` contains accepted assets and attempts.
- A reference image that fails three reviews produces `report["status"] == "paused"`, a `report["pause"]` block, and no `master.mp4`.
- `Settings(h3_provider="omni")` raises `AgentFilmError` before `plan_scene` and before any `seedream.generate` call.
- The fake provider `mock` and Seedance-capable providers pass the guard.

- [ ] **Step 2: Run the new tests and confirm they fail**

Run:

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_agent_film.py -q
```

Expected: failures for missing `seedream` parameter, reference report, and paused status.

- [ ] **Step 3: Implement the reference stage**

- Add `seedream: Any | None = None` to the constructor; create `SeedreamClient(self.settings)` when omitted and close it if owned.
- Add `_provider_supports_fl2va(settings)` and run it before `plan_scene`; allowed: `seedance`, `sand`, `minimax`, `mock`; reject `omni` with a clear message.
- In `run`, after `plan_scene`, call `_prepare_references(plan)` and save `report["references"]`.
- `_prepare_references` calls `director.plan_references(plan)` then `generate_reference_images(...)`; catch `ImageStagePaused` and raise `AgentFilmPaused` with `pause` details.
- In `run`, catch `AgentFilmPaused` before the general exception handler; set `status="paused"`, write `pause`, save the report, and return the report.

- [ ] **Step 4: Run the tests**

Run the same command; expected PASS.

- [ ] **Step 5: Commit**

```bash
git add realizer/agent_film.py tests/test_agent_film.py
git commit -m "feat: generate reviewed references in automated flow"
```

---

### Task 4: Keyframe generation and review module

**Files:**
- Modify: `realizer/film_references.py`
- Test: `tests/test_film_references.py`

**Interfaces:**
- Produces:
  - `KeyframeAsset(first_frame: str, last_frame: str, first_source: str, last_source: str, first_prompt: str | None, last_prompt: str, reference_image_ids: list[str], attempts: list[dict[str, Any]])`
  - `keyframe_size(settings: Settings) -> str` (returns explicit `WIDTHxHEIGHT` matching the provider's effective video resolution and concrete ratio, e.g. `"1344x768"` for 768P 16:9, `"2560x1440"` for supported MiniMax 2K, and `"1920x1080"` for Sand 16:9)
  - `generate_shot_keyframes(*, shot_id: str, plan: KeyframePlan, shot_context: dict[str, Any], references: list[ReferenceAsset], first_frame_source: str, first_frame: Path | None, out_dir: Path, director: Any, seedream: Any, threshold: float, size: str, max_attempts: int = 3, on_progress: Callable[[dict[str, Any]], None] | None = None) -> KeyframeAsset`

- [ ] **Step 1: Write failing keyframe tests**

Test cases:

```python
# hard-cut shot:
# - first and last images are generated and reviewed
# - last generation receives first frame plus character/scene refs
# - KeyframeAsset.first_source == "generated"
# - both files exist under out_dir

# continuous shot with first_frame supplied:
# - only last image is generated
# - first_source == "previous" or "from_shot"
# - no first-frame generation call occurs

# continuous shot with first_frame=None:
# - ImageStageError before any image generation

# first or last image fails review three times:
# - ImageStagePaused(stage="first_frame" or "last_frame", ...)

# malformed review JSON or review timeout:
# - counts as a failed image attempt and can lead to ImageStagePaused after three
```

- [ ] **Step 2: Run tests and confirm they fail**

Run:

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_film_references.py -q
```

Expected: `generate_shot_keyframes` not found.

- [ ] **Step 3: Implement the keyframe pipeline**

Implement `generate_shot_keyframes` with the same 3-attempt generation/review helper used for references:

- If `first_frame_source in {"previous", "from_shot"}`: require `first_frame` to exist; do not generate or review the first frame.
- Otherwise: require `plan.first_frame_prompt`; generate and review the first frame.
- Generate/review both frames using the same supplied per-shot curated references; the last frame also receives the accepted first frame. Enforce the 10-image request limit before generating either frame.
- Pass `size=size` to every `seedream.generate` call so keyframes match the video aspect ratio.
- Preserve attempts as `first-attempt-NN.<ext>` / `last-attempt-NN.<ext>` and copy accepted attempts to stable `first.<ext>` / `last.<ext>` paths. Emit partial keyframe report state after every attempt and carry full attempt history plus the terminal error on pause.
- On failure after 3 attempts, raise `ImageStagePaused` with the appropriate stage and owner.

- [ ] **Step 4: Run the tests**

Run the same command; expected PASS.

- [ ] **Step 5: Commit**

```bash
git add realizer/film_references.py tests/test_film_references.py
git commit -m "feat: generate and review shot keyframes"
```

---

### Task 5: Run keyframes before plan_shot and route every shot through fl2va

**Files:**
- Modify: `realizer/agent_film.py`
- Modify: `realizer/agent.py` (`_plan_shot` frame attachments and system prompt)
- Test: `tests/test_agent_film.py`, `tests/test_agent.py`

**Interfaces:**
- Consumes: `KeyframePlan`, `KeyframeAsset`, `generate_shot_keyframes`, `AgentDirector.plan_keyframes`, `AgentDirector.plan_shot`.
- Produces:
  - `_plan_for_shot(..., first_frame: Path, last_frame: Path, keyframe_paths: list[Path])`
  - `report["shots"][i]["keyframes"]`
  - `report["shots"][i]["plan"]["first_frame"]`, `["last_frame"]`, `["mode"] == "i2v"`
  - `report["shots"][i]["effective_video_mode"] == "fl2va"`

- [ ] **Step 1: Write failing flow tests**

Add assertions to `tests/test_agent_film.py`:

- Hard-cut shot: `seedream.generate` called twice for first/last; `plan_shot` call receives both frame paths as files; plan has both frames; mode is `i2v`.
- `continue_previous`: first frame equals the previous shot's generated `last` file; seedream is not called for that first frame; last is generated; both are sent to video.
- `from_shot`: first frame equals the named shot's generated last file.
- All video plans have `first_frame` and `last_frame`; `MockH3` receives both; report effective mode is `fl2va`.
- Video retake after a rejected review does not call `seedream.generate` again; the keyframe files remain unchanged.
- A missing previous last frame pauses; it does not generate a replacement first frame.
- If `plan_keyframes.reference_image_ids` omits a shot character or the scene image, the code adds at least one reference for each required owner; generation and review receive the full deduplicated per-shot curated catalog, including Agent-selected off-screen continuity refs but excluding unselected off-screen/other-scene assets.

- [ ] **Step 2: Run tests and confirm they fail**

Run:

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_agent_film.py tests/test_agent.py -q
```

Expected: failures for keyframe plan calls, first/last frame fields, and files passed to `plan_shot`.

- [ ] **Step 3: Reorder the shot loop**

In `_produce`:

1. Resolve `first_frame`:
   - `hard_cut`: `None`
   - `continue_previous`: previous shot's generated last keyframe; error/pause if absent
   - `from_shot`: named shot's generated last keyframe; error/pause if absent
2. Call `director.plan_keyframes(...)` with the full shot character/scene context, lightweight global reference catalog metadata, and first-frame source. The global catalog is for planning only.
3. Resolve the keyframe reference set: deduplicate `plan_keyframes.reference_image_ids`, then add at least one reference for every character in `shot.characters` and at least one scene reference for the shot's scene. Return the corresponding **per-shot relevant asset list**; unselected off-screen characters and other scenes are excluded.
4. Call `generate_shot_keyframes(..., references=curated_shot_references, size=keyframe_size(self.settings))` with that full per-shot curated catalog (not the film catalog); catch `ImageStagePaused`, persist its attempt history/partial frames/concrete error, and raise `AgentFilmPaused`; then call `_plan_for_shot` with the generated/reused first and last frames.
5. Set `plan.mode = "i2v"`, `plan.first_frame`, `plan.last_frame`; set `hard_cut` from the shot's continuity.
6. Store `last_frames[shot.id] = generated_last_frame`; do not use extracted video last frames for future first frames.
7. Keep video retries inside the existing attempt loop; do not call keyframe generation there.

In `_plan_for_shot`, remove the t2v/i2v continuity-mode validation; instead pass `keyframe_paths` to `plan_shot` and force the final plan's mode/frames after parsing.

In `AgentDirector._plan_shot`, attach both `keyframe_paths` as files when present and include them in the payload; update the system prompt so `plan_shot` writes a prompt that starts at the first frame and ends at the last.

- [ ] **Step 4: Run the tests**

Run the same command; expected PASS. Update existing `FakeDirector` fixtures to implement `plan_references`, `plan_keyframes`, and `review_image`.

- [ ] **Step 5: Commit**

```bash
git add realizer/agent_film.py realizer/agent.py tests/test_agent_film.py tests/test_agent.py
git commit -m "feat: generate keyframes before video prompts and use fl2va"
```

---

### Task 6: Report/CLI pause behavior, end-to-end tests, and documentation

**Files:**
- Modify: `realizer/agent_film.py` (report and CLI exit)
- Modify: `docs/agent-film.md` (workflow and commands)
- Test: `tests/test_agent_film.py`

**Interfaces:**
- Consumes: `AgentFilmPaused`, `report["references"]`, `report["shots"][i]["keyframes"]`.
- Produces: report status `"paused"`, CLI non-zero exit code on paused/failed runs, documented new flow.

- [ ] **Step 1: Write failing report/CLI tests**

Assert:

- `report["status"] == "paused"` includes `pause.stage`, `pause.owner`, `pause.attempts`, `pause.attempt_history`, `pause.review`, and the concrete terminal `pause.error`; accepted reference assets and partial keyframes remain in the report.
- Paused runs return a report without `master.mp4` and do not run `mix`.
- `main([...])` returns non-zero when the runner report is paused.
- The report contains `references` and each shot's `keyframes` with `first_source`, `last_source`, and review attempts.

- [ ] **Step 2: Run tests and confirm they fail**

Run:

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_agent_film.py -q
```

Expected: missing pause/report fields and CLI status handling.

- [ ] **Step 3: Implement report and CLI behavior**

- In `run`, catch `AgentFilmPaused` separately, set `status="paused"`, write `pause`, save, and return the report.
- In `main`, return `1` when `report.get("status") != "complete"`.
- Include references and keyframes in the saved report as described in the spec.
- Update `docs/agent-film.md` with the new stages, reference-image behavior, fl2va requirement, and pause semantics.

- [ ] **Step 4: Run focused and full tests**

Run:

```bash
PYTHONPATH=. /home/dlb/ssh/.scratch/realizer-216/.venv/bin/python -m pytest tests/test_agent_film.py tests/test_agent.py tests/test_film_references.py -q
```

Expected: PASS. Then run the full suite and record any environment-only ffprobe/ffmpeg failures separately.

- [ ] **Step 5: Live smoke run (after tests pass)**

On 102 with the real Seedream/Seedance configuration, run a short two-shot script with an output directory that does not exist. Confirm:

- reference images and their review attempts exist;
- shot 1 generates first/last frames; shot 2 reuses shot 1's last frame as first;
- both shots' videos are generated with `fl2va` first/last frames;
- report status is `complete`, or a failed image review produces `status="paused"` with the failing image recorded.

Do not commit generated media or reports.

- [ ] **Step 6: Commit**

```bash
git add realizer/agent_film.py docs/agent-film.md tests/test_agent_film.py
git commit -m "docs: document reference and keyframe automation flow"
```
