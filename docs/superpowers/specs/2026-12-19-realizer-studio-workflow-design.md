# Realizer Studio Workflow — Design

Date: 2026-12-19  
Status: proposed for approval

## Intent

Turn the Agent Film pipeline from a CLI-driven flow plus read-only task center into a
frontend-controlled production workspace ("Studio"):

1. submit a screenplay;
2. have the Agent decompose it into characters, scenes and shots;
3. display the shot designs, with manual editing and Agent-chat editing;
4. let the user edit and generate each shot's video prompt;
5. let the user generate videos one shot at a time, inspect the Agent review, and
   accept or retry;
6. assemble the final master from the accepted takes.

Editing must work two ways: direct forms in the frontend, and conversation with the
Agent where the Agent proposes changes. The Agent can edit the whole project:
screenplay, title, characters, scenes, shot designs, continuity, prompts and
storyboards.

The existing `/tasks` task center stays as the read-only history view. The Studio is
the new authoring surface.

## Goals

- A persistent project with an editable screenplay, scene plan, shot list and
  per-shot prompt/plan state.
- Stage-by-stage frontend control: `plan_scene`, shot-design editing, per-shot
  `plan_shot`, per-shot video generation, review, accept/retry, master assembly.
- Manual edits via forms and Agent edits via a chat panel.
- Agent chat can modify the whole project; proposed changes are shown as a diff and
  applied only after explicit confirmation.
- Per-shot generation is user-triggered. The Agent review is shown automatically,
  but there is no automatic acceptance or automatic retry.
- Generated takes are retained for comparison; editing a shot invalidates stale
  takes without deleting them.
- Completed Studio projects write a `report.json` compatible with `/tasks`, so the
  task center remains the history view.
- Reuse `AgentDirector` (`plan_scene`, `plan_shot`, `review_shot`), the H3 client,
  `inspect_clip`, and `film_mix.mix`. No new Python dependencies or Node build.
- Add no multi-user/auth layer; this is a local single-user tool like the existing
  Realizer UI.

## Non-goals

- Automatic retry or automatic acceptance.
- Starting/stopping the H3 server from the UI.
- Video editing, trimming, subtitles, audio mixing controls, ASR, OCR.
- Multiple simultaneous generations or distributed workers.
- Real-time collaboration or CRDTs.
- Automatic transcript capture for future Agent calls (the task-center limitation
  remains).
- Migrating the existing interactive `/` studio into the Studio.

## Anti-goals

- Do not let the Agent edit arbitrary files or paths outside the project document.
- Do not overwrite a project's existing takes when re-planning without archiving.
- Do not block the FastAPI event loop for H3 generation or Agent calls.
- Do not present stale takes as current accepted results.
- Do not silently apply Agent changes; always preview first.
- Do not break `/`, `/tasks`, or existing session APIs.

## Current State / Reuse

- `AgentDirector.plan_scene(script, constraints)` returns `ScriptPlan`.
- `AgentDirector.plan_shot(world, intent, context)` returns a `DirectorDecision`
  with `plan` and `storyboard_prompt`; `AgentFilmRunner._plan_for_shot` enforces
  continuity and calls it.
- `AgentFilmRunner._generate_and_review` generates an H3 take, runs
  `inspect_clip`, calls `AgentDirector.review_shot`, and records technical/review
  data. It is tied to the automatic runner, so Studio needs a project service that
  reuses the same steps without automatic retry.
- `build_h3(settings)`, `clamp_plan`, `inspect_clip`, `mix` and `FilmProject` are
  reusable.
- `/tasks` reads `data/agent-film/*/report.json`; completed Studio projects will be
  written there too.
- Existing `/` is the interactive world/session studio; it is untouched.

## Approaches Considered

A. New project state + step APIs + new `/studio` SPA (chosen).
   Reuses AgentDirector/H3/mix, keeps the task center read-only, gives explicit
   human control, and supports structured Agent patches.
B. Reuse the interactive `Engine`/SQLite sessions.
   Wrong data model: Engine is a world-state single-shot loop, not a screenplay/
   shot-plan project. Would require rewriting existing session semantics.
C. Separate React/Vite frontend + new service.
   More build/deploy complexity for a local single-user tool; rejected.

## Data Model

Projects live under `data/agent-film/<project_id>/`:

```text
data/agent-film/<project_id>/
  project.json              # editable state (atomic writes)
  archive/<timestamp>/      # prior project.json and shots/ when re-planning
  shots/<shot_id>/
    attempt-XX.mp4
    attempt-XX.jpg
    selected-last.jpg
  master.mp4
  master.jpg
  report.json               # written at completion, compatible with /tasks
```

`project.json` shape (conceptual; exact Pydantic models in `realizer/projects.py`):

```json
{
  "id": "slug-20261219-...",
  "title": "第六周",
  "status": "draft|scene_ready|generating|complete|failed",
  "script": "...",
  "revision": 7,
  "created_at": 0,
  "updated_at": 0,
  "scene_plan_stale": false,
  "scene_plan": {
    "title": "...",
    "logline": "...",
    "characters": [{ "id": "wang_miao", "name": "...", "...": "..." }],
    "scenes": [{ "heading": "...", "location": "...", "time_of_day": "...",
                 "weather": "...", "style": "...", "objects": [] }]
  },
  "shots": [{
    "id": "shot_1",
    "scene_index": 0,
    "beat": "...",
    "characters": ["wang_miao"],
    "duration": 8,
    "dialogue": [],
    "screen_text": [],
    "shot_design": "...",
    "prompt_brief": "...",
    "continuity": "hard_cut|continue_previous|from_shot",
    "from_shot": null,
    "allow_static": false,
    "plan": {
      "prompt": "...", "mode": "t2v|i2v|r2v", "duration": 8,
      "ratio": "16:9", "resolution": "768P", "hard_cut": true,
      "rationale": "...",
      "effective_continuity": "hard_cut|continue_previous|from_shot",
      "first_frame_source": "shot_1|null",
      "first_frame_attempt": 1
    },
    "storyboard_prompt": "...",
    "attempts": [{
      "attempt": 1, "seed": 1101, "clip": "shots/shot_1/attempt-01.mp4",
      "contact_sheet": "shots/shot_1/attempt-01.jpg",
      "state_revision": 3,
      "technical": {}, "technical_pass": true, "review": {}, "accepted": false,
      "error": null, "created_at": 0
    }],
    "selected_attempt": null,
    "status": "needs_plan|planned|generating|reviewed|accepted|failed",
    "state_revision": 3,
    "plan_stale": false,
    "stale": false
  }],
  "chat": [{ "role": "user|assistant", "content": "...", "at": 0 }],
  "active_job": null,
  "last_job": null,
  "master": null
}
```

- `scene_plan.scenes` carries scene metadata only; shot order and designs live in
  `shots[]`. `scene_index` maps a shot to its scene. This avoids duplicating shot
  data between scenes and the shot list.
- `plan` is the editable prompt plan (no generated media paths). Actual first/last
  frames are derived at generation time from accepted attempts and continuity.
- `attempts` and `selected_attempt` are server-owned generation state; Agent edits
  and manual edits may not change them.
- `revision` increments on every applied editable change and on job completion.
  Chat history writes do not increment `revision`.
- `scene_plan_stale` is set when the screenplay changes after a plan exists.
- `shot.stale` is set when that shot's design or prompt changes after a take
  exists; all existing attempts remain on disk and visible, but a stale shot cannot
  contribute to the master until a current take is accepted.
- A shot's `status` is separate from the Agent's review `accepted` flag. Review
  rejection is not the same as a technical generation failure.
- `state_revision` is the shot's visual-state version. Every visual design/prompt/
  continuity change increments it; attempts record the version they were generated
  against. Acceptance requires `attempt.state_revision == shot.state_revision`;
  old attempts remain viewable for reference but cannot be accepted or used in the
  master. `stale` is the UI-facing derived flag (selected attempt is old or no
  current accepted attempt exists).
- `plan_stale` means the design/scene/character context changed after the current
  plan was written; the UI should ask for a fresh `plan_shot` before generation.
  Prompt-only edits do not set `plan_stale`; they increment `state_revision`.

## Project Changes / Edit Schema

Manual edits and Agent proposals use the same structured `ProjectChanges` object.
It is not arbitrary JSON Patch; it is a bounded document diff.

```json
{
  "title": "...",
  "script": "...",
  "scene_plan": {
    "title": "...", "logline": "...",
    "characters": [/* full replacement */],
    "scenes": [/* full replacement */]
  },
  "shots": {
    "shot_2": {
      "scene_index": 0, "beat": "...", "characters": ["wang_miao"], "duration": 8,
      "dialogue": [], "screen_text": [], "shot_design": "...",
      "prompt_brief": "...", "continuity": "hard_cut",
      "from_shot": null, "allow_static": false,
      "plan": { "prompt": "...", "mode": "t2v", "duration": 8,
                "ratio": "16:9", "resolution": "768P",
                "hard_cut": true, "rationale": "..." },
      "storyboard_prompt": "..."
    }
  },
  "add_shots": [/* full shot designs, including id and scene_index */],
  "remove_shots": ["shot_3"],
  "shot_order": ["shot_1", "shot_2"]
}
```

Rules:
- All fields are optional; omitted fields are unchanged. `shots` values are partial
  shot updates. `scene_plan.characters`/`scenes` are full replacements when present.
- `add_shots` must have unique IDs and valid `scene_index`; `remove_shots` must
  refer to existing IDs; `shot_order` must contain exactly the current IDs once.
- The server applies changes to a copy, validates character references, continuity
  (`from_shot` must reference an earlier shot), duplicate IDs, and scene indexes,
  then computes a preview/diff. Invalid changes are rejected with 422 and no state
  change.
- The Agent/manual changes may not include `id` (except added shots), `attempts`,
  `selected_attempt`, `status`, `stale`, `chat`, `revision`, `active_job`, `master`.
- Changing `script` sets `scene_plan_stale`; it does not automatically invalidate
  shots, but the UI warns that the plan may no longer reflect the screenplay.
- Changing a character invalidates every shot referencing that character; changing
  a scene's metadata invalidates every shot in that scene; changing a shot's
  visual design/continuity invalidates that shot; reordering invalidates shots whose
  predecessor/from_shot dependency changed (a full reorder may invalidate all
  dependent shots); adding/removing shots invalidates only affected dependencies.
  Invalidation increments the affected shot's `state_revision`, clears its selected
  attempt, and sets `stale`. Character/scene/shot-design changes also set
  `plan_stale`; prompt-only edits do not.
- Accepting a different upstream attempt invalidates downstream shots that used
  that shot's frame as their first frame, recursively. Those shots get a new
  `state_revision` and `plan_stale`, because their recorded first-frame source has
  changed.
- A shot with `plan_stale` cannot be generated until `plan_shot` is run again.
  A shot with no current accepted attempt cannot contribute to the master.
- Agent chat never applies changes itself. It returns `{reply, changes}`; the
  frontend previews the diff and calls `PATCH /api/projects/{id}` with
  `base_revision` to apply. Manual forms call the same endpoint.

## Project Service / Generation

A new `realizer/projects.py` owns models, storage, validation, jobs and the
project service. It reuses AgentDirector/H3/inspect/mix but does not run the
automatic retry loop.

### Jobs

- `active_job` in `project.json` has `id`, `kind`, `shot_id`, `status`
  (`queued|running|succeeded|failed`), `started_at`, `finished_at`, `error`.
- One active job per project; editing/chat/apply while a job is active returns
  409. Generation jobs are serialized globally with an `asyncio.Lock` because H3
  serves one take at a time.
- Jobs are `asyncio` tasks launched by the API. The frontend polls
  `GET /api/projects/{id}` (about every 2 s) and shows progress.
- On server restart, any persisted `queued`/`running` job is marked `failed`
  ("interrupted by server restart"); partial files are left for inspection.
- `plan_scene`, `plan_shot`, `generate`, and `mix` are jobs. `chat` is synchronous
  (it returns a proposal; no project state mutation except chat history) and is
  rejected while a job is active.

### Stage actions

- `plan_scene`: requires a script; calls `AgentDirector.plan_scene` with the same
  constraints as AgentFilmRunner; flattens the returned `ScriptPlan` into
  `scene_plan` metadata + `shots[]`. If shots/attempts already exist, requires
  `replace=true`; the old `project.json` and `shots/` are copied to
  `archive/<timestamp>/` before replacement. Status becomes `scene_ready`.
- `plan_shot`: for one shot, builds the same shot context/world state as
  AgentFilmRunner, enforces continuity, calls `AgentDirector.plan_shot`, and saves
  `plan` and `storyboard_prompt`. It records the effective continuity and the
  first-frame source/attempt used at plan time. It does not generate video. A
  missing accepted first frame for `continue_previous` is treated as a hard cut
  with a warning; a missing `from_shot` frame is an error. The plan is rejected if
  the recorded source is not an accepted attempt.
- `generate`: requires a current `plan` with `plan_stale=false`; it uses the
  plan's recorded effective continuity and first-frame source/attempt. It does not
  re-resolve a different predecessor or silently turn an i2v plan into a hard cut.
  If the recorded source is no longer an accepted attempt (for example the upstream
  shot was re-accepted), the job fails with a clear "re-plan this shot" error.
  Otherwise it clamps the plan, calls H3, `inspect_clip`, and
  `AgentDirector.review_shot`; appends an attempt with the shot's current
  `state_revision`; sets status `reviewed`; never auto-accepts or auto-retries.
  If H3/review fails, the job fails and any saved clip/technical data is retained;
  the UI shows the error. The request may include an optional seed; otherwise the
  next attempt seed is derived deterministically.
- `accept`: sync. Requires an existing attempt whose `state_revision` equals the
  shot's current `state_revision` and whose `technical_pass` is true; stale/old
  attempts cannot be accepted. It sets `selected_attempt` and status `accepted`,
  clears `stale`. If the Agent review rejected the take or score is below the
  configured threshold, the request must include `override_review=true`; the UI
  shows a warning/confirmation. A technical failure cannot be accepted.
- `mix`: requires every shot to have a current (`state_revision`-matching)
  accepted selected attempt and no `plan_stale`; builds `FilmProject`, calls `mix`,
  runs `inspect_clip` on the master, writes `master.mp4`, `master.jpg`, and a
  task-center-compatible `report.json`, and sets project status `complete`. If any
  shot is not ready, 409.
- `retry` is not a separate backend action: the user clicks Generate again (new
  attempt) or edits the prompt and generates.

## Agent Chat / Edit Task

Add an `edit_project` task to `AgentDirector` and its generated system prompt.

- Method: `AgentDirector.edit_project(project_snapshot, message, history)`.
- Input payload: editable project snapshot (title, script, scene_plan, shots with
  design/plan/storyboard; no attempts/media/status), the user's message, and recent
  chat history. Skills can be loaded if prompt editing needs them.
- Output: exactly one JSON object:

```json
{
  "reply": "简短说明",
  "changes": { /* ProjectChanges; empty object if no edit */ }
}
```

- The Agent may change the whole project: script, title, characters, scenes, shot
  designs, continuity, prompts, storyboards, add/remove/reorder shots.
- The server validates `changes` against the current project before returning it.
  If invalid, the chat returns an error/no changes; the user can rephrase. The chat
  response includes a server-computed `diff` for preview.
- Chat history is stored in `project.json`; messages do not change `revision`.
- The system prompt documents the `ProjectChanges` shape and forbidden fields. The
  Agent must not invent media paths or mutate generated state.

## API Surface

New pages:
- `GET /studio` and `GET /studio/{project_id}` -> `web/studio.html`
- fixed `GET /studio.css`, `GET /studio.js`

New project APIs (all JSON; paths under the project directory):
- `GET /api/projects` -> project summaries
- `POST /api/projects` `{title?, script}` -> create draft
- `GET /api/projects/{project_id}` -> full project state + media URLs + active/last
  job + chat + diff-ready data
- `PATCH /api/projects/{project_id}` `{base_revision, changes}` -> validate/apply
- `POST /api/projects/{project_id}/chat` `{message}` -> `{reply, changes, diff,
  base_revision}` (no apply)
- `POST /api/projects/{project_id}/plan-scene` `{replace?: bool}` -> job
- `POST /api/projects/{project_id}/shots/{shot_id}/plan` -> job
- `POST /api/projects/{project_id}/shots/{shot_id}/generate` `{seed?}` -> job
- `POST /api/projects/{project_id}/shots/{shot_id}/accept` `{attempt?,
  override_review?}` -> accepted state
- `POST /api/projects/{project_id}/mix` -> job
- `GET /api/projects/{project_id}/media/{path}` -> project files (video/image only,
  same suffix/path confinement as `/tasks`)

Conflict/error rules:
- revision mismatch -> 409; job active -> 409; validation -> 422; unknown project/
  shot/attempt -> 404; H3/agent failure -> job failed with message.
- Media never returns arbitrary files; project IDs and paths are validated.
- No DELETE/project-removal API in v1.

## Frontend

New static `web/studio.html`, `web/studio.css`, `web/studio.js` (no build step).
`/studio` is the project list + new-project form; `/studio/<id>` is the workspace.

Workspace:
- Header: title, status, revision, H3/job status, save/refresh, link back to
  `/studio` and `/tasks`.
- Tabs (URL query): `script`, `shots`, `production`, `master`.
  - `script`: title/script editor; "生成分镜" button; scene/character summary;
    stale warning and confirmation when replacing an existing plan.
  - `shots`: scene/character metadata and paginated shot-design cards (3 per page,
    3/6 selector; page in URL). Editable fields: beat, characters, duration,
    dialogue, screen text, shot design, prompt brief, continuity, from_shot;
    "生成提示词" per shot; manual save via ProjectChanges. Stale badges.
  - `production`: per-shot cards with editable `plan.prompt`/`storyboard_prompt`,
    "生成提示词", "生成视频", job progress, attempts/video/contact sheet, Agent
    review, "接受"/"重拍"; disabled until the shot has a plan; first-frame
    dependencies explained. Manual prompt save is immediate on confirmation.
  - `master`: accepted-shot summary, "合成成片", master player/poster, report link.
- Persistent Agent chat panel (right side on desktop, below on mobile):
  - message list, input, send; loading state; errors.
  - Agent reply plus `changes` diff preview; "应用修改"/"取消"; applying uses the
    current `base_revision`; conflict shows 409 and a reload action.
  - Chat can edit the whole project; the user can ask to change any shot, prompt,
    script, scene, or character. No automatic apply.
- Polling: while a job is active, poll project detail and refresh job/attempt
  state; disable conflicting actions. Stop polling when the job ends.
- Safe rendering: all project/agent text via `textContent`/DOM APIs; media URLs
  same-origin and path-restricted.
- Editing while a job is active is disabled; manual save is explicit; chat is
  disabled while a job runs.
- Responsive dark UI consistent with `/tasks`; accessible controls and focus.

## Task Center Integration

- Studio projects live in `data/agent-film/<id>/`; while in progress they have
  `project.json` but no `report.json`, so `/tasks` ignores them.
- On `mix`, write `report.json` (script, scene_plan, shots, attempts, selected,
  master, status `complete`, review method `video_path`) and `master.mp4/jpg`.
  `/tasks` then lists the completed project as a run.
- The Studio project remains the editable draft; `/tasks` is read-only.

## Completed Project Lifecycle

- A completed project remains editable. On the first edit after completion, the
  current `project.json`, `master.mp4`, `master.jpg`, and `report.json` are copied
  into `archive/<timestamp>/`; the active `report.json`/master files are removed
  (or renamed out of the task-center scan path), and project status leaves
  `complete` (for example to `scene_ready`/`editing`). This keeps `/tasks` from
  presenting a stale completed version as current.
- Re-mixing writes a new active `master.mp4`, `master.jpg`, and `report.json` for
  the same project id. `/tasks` then shows the new completed version; old versions
  remain in the project's `archive/`. It does not create a second task id.
- `project.json` remains the editable source of truth; the active `report.json` is
  a derived, read-only snapshot for `/tasks`.

## Continuity and Invalidation Rules

- `plan_shot` records `effective_continuity` and the exact first-frame source
  (shot id + attempt) at plan time. `generate` uses that record; it never silently
  substitutes a different predecessor or converts i2v to hard cut.
- `continue_previous` with no accepted predecessor at plan time is planned as a
  hard cut with a warning; a later accepted predecessor does not change that plan.
  Re-run `plan_shot` to switch to i2v.
- `from_shot` with no accepted source is an error; the user must accept the source
  or edit continuity.
- Changing an upstream accepted attempt invalidates all downstream shots that used
  its frame, recursively; those shots need a new plan and generation.
- Editing a prompt/storyboard only increments the shot's `state_revision` and marks
  its attempts stale; it does not require a new `plan_shot`. Editing shot design,
  continuity, character metadata, or scene metadata also sets `plan_stale` and
  requires `plan_shot` before generation.
- Removing a shot that another shot references is rejected; the user must edit the
  references first. Removed-shot media remains on disk but is no longer referenced.

## Security / Concurrency / Robustness

- Project IDs validated; all media reads confined to the project directory and
  allowed suffixes; no arbitrary filesystem access.
- Agent changes validated against models; no direct file edits.
- One project-level lock; one active job per project; global H3 generation lock.
- Atomic project JSON writes (temp + replace); archive before destructive
  re-plan; media files never overwritten by a different shot without an archived
  old project/shots directory.
- Chat/agent edits and manual edits require `base_revision`; stale proposals fail.
- H3/Agent errors are job errors; project state remains inspectable.
- No secrets in project JSON; no base64 media in JSON.

## Testing

- Project model/change tests: apply partial changes; validate character/scene/
  continuity references; add/remove/reorder; revision conflicts; stale flags;
  script edit; archived re-plan; forbidden fields.
- Service/job tests with fake Agent/H3/inspect: plan_scene flatten; plan_shot
  continuity; generate attempts; no auto accept/retry; accept technical/override
  rules; mix preconditions; server-restart job cleanup.
- Agent `edit_project` tests with a fake runtime: valid JSON, empty changes,
  invalid changes rejected, whole-project edits, chat history.
- API route tests with TestClient: project create/list/detail/patch/chat/jobs/
  accept/mix/media; 409/422/404 paths; media confinement.
- Frontend static/behavior tests: tabs, pagination, prompt editing, chat preview/
  apply, stale/accept states; safe DOM.
- Manual 216 verification: create project, plan_scene, edit a shot manually and
  via chat, plan_shot, generate one shot with H3, accept/retry, mix; verify a
  completed project appears in `/tasks`. H3 service is required only for actual
  generation.

## Risks / Limitations

- H3 generation can take minutes; jobs/polling and a global serialization lock are
  required. H3 must be started separately.
- Agent-proposed whole-project edits can be large or invalid; validation and
  preview/apply are mandatory.
- Project state can become stale after manual/Agent edits; the UI must make stale
  takes obvious.
- Re-planning is destructive by design but archives the old project/shots first.
- Agent chat is synchronous; long model calls may take tens of seconds.
- No automatic retry/acceptance by design; the user controls every shot.
- No multi-user/concurrent editing; one active job per project.

## Builder-Check Decisions

1. Stale/pre-edit attempts cannot be accepted. Attempts record `state_revision`;
   only an attempt generated against the current shot state can be accepted. Old
   attempts remain visible for comparison.
2. Invalidation propagation is explicit: character edits affect referencing shots;
   scene metadata edits affect shots in that scene; reorder/add/remove affect
   dependent shots; accepting a different upstream attempt recursively invalidates
   downstream frame dependents. Prompt-only edits increment only that shot.
3. Completed projects archive their prior project/master/report when edited; active
   task-center files are removed, status leaves `complete`, and re-mixing overwrites
   the same project's current report/master. Old versions stay in `archive/`.
4. Generation uses the plan's recorded effective continuity/first-frame source and
   blocks with a "re-plan" error if that source changed; it does not silently
   re-resolve or fall back to a hard cut. `plan_shot` itself applies the documented
   missing-predecessor fallback.

## Settled Decisions

- Project storage under `data/agent-film/<project_id>/`; completed projects write
  `report.json` for `/tasks`.
- Agent and manual edits use the same `ProjectChanges` schema; Agent proposals are
  previewed and applied via `PATCH` with `base_revision`.
- The Agent may edit the whole project, but not generated media/attempt/selection
  state.
- Per-shot generation is manual; Agent review is automatic and advisory; technical
  gate is mandatory; review rejection needs explicit override to accept.
- No automatic retry or acceptance.
- Re-planning archives prior project state/shots.
- H3 generation is serialized globally; one active job per project.
- The existing `/tasks` and `/` remain unchanged.
