# Shared Film Workflow Engine Design

## Intent

Extract the duplicated film-production orchestration currently split between:

- `realizer/agent_film.py` (`AgentFilmRunner`, automatic CLI)
- `realizer/project_service.py` (`ProjectService`, Studio)

into one shared workflow engine. The automation CLI and Studio become two hosts with different control policies over the same stages, state, image generation, image review, keyframe generation, prompt planning, video generation, video review, acceptance, and mixing.

The automation flow must keep its current behavior. Studio gains the same image/reference/keyframe flow, but pauses at explicit user gates and starts video generation only when the user asks.

## Goals

- One stage graph and one state model for the automated and Studio paths.
- One reference-image stage: Agent plans character/scene references, Seedream generates, LLM reviews, retries up to 3 times.
- One keyframe stage: Agent plans first/last prompts, Seedream generates first and/or last, LLM reviews.
- One shot stage: `plan_shot` receives the generated/reused frames and writes the video prompt from them.
- One video stage: every shot uses first-frame (`fl2va`) semantics; last frame is optional in Studio.
- One review/acceptance/retry model with policy-specific behavior.
- Automation: automatically advance and retry; pause only on the agreed image-review failure.
- Studio: after reference review passes, stop at a gate; keyframes are generated one shot at a time after an explicit user command; first+last or first-only is selectable; prompt generation and video generation are manual; video acceptance is manual.
- Automation `report.json`, Studio `project.json`, and the task-center report remain compatible.
- Studio keeps its existing project list, chat, actor reference panel, scene references, sound, master, and manual acceptance features.

## Non-Goals

- No UI redesign beyond the new stages and gates.
- No rewrite of the chat/edit_project workflow.
- No change to sound mixing, color grading, or performance-analysis policy.
- No one-shot migration of existing Studio projects; legacy data is adapted.
- No new image or video provider APIs.

## Approaches Considered

### A. Add the new stages only to `ProjectService`

Fastest to Studio, but leaves the automatic and Studio flows as two parallel orchestrators. Rejected because the stated direction is B.

### B. Shared workflow engine with policy hosts (selected)

Create `realizer/workflow/` for state, stage execution, ports, and policies. `AgentFilmRunner` and `ProjectService` become hosts:

- `AutoPolicy`: runs stages until complete, auto-retries video, auto-accepts, pauses on image failure.
- `StudioPolicy`: exposes explicit commands and returns user gates after image review; never starts video automatically.

### C. Studio shells out to the automatic CLI

Rejected: it cannot provide per-shot manual keyframes, first-only mode, editing, or Studio-native retries.

## Extracted Boundaries

```text
realizer/workflow/
  models.py       # neutral workflow state, references, keyframes, attempts, reviews, gates
  ports.py        # Protocols for Agent, image, video, review, inspection, mix, store
  policies.py     # AutoPolicy, StudioPolicy
  engine.py       # stage execution and gate decisions
  adapters.py     # adapters to AgentDirector, SeedreamClient, build_h3, review_image,
                  # inspect_clip, film_performance, mix_film, project/report stores
```

The engine is deterministic orchestration. It never creates an HTTP server, CLI process, or UI. It calls ports and returns `WorkflowState` plus a `WorkflowGate` or `WorkflowError`.

### Domain state

```text
WorkflowState
  project_id
  title
  scene_plan
  reference_plan
  references: list[ReferenceAsset]
  shots: list[ShotState]
  status: running | awaiting_user | paused | failed | complete
  gate: WorkflowGate | null
  revision

ReferenceAsset
  id, kind (character|scene), owner, view
  prompt, reference_ids
  path
  review: ImageReview | null
  attempts: list[ImageAttempt]

ShotState
  id, scene_index, characters, continuity, from_shot
  design fields
  keyframes: KeyframeSet | null
  plan: ShotPlan | null
  attempts: list[VideoAttempt]
  selected_attempt
  status: needs_keyframes | keyframes_reviewed | needs_prompt | prompt_ready
          | needs_video | video_reviewed | accepted | failed

KeyframeSet
  mode: first_last | first_only
  first_frame, last_frame
  first_source: generated | previous | from_shot | previous_video
  last_source: generated | none
  first_prompt, last_prompt
  reference_ids
  first_review, last_review
  attempts
```

`ReferenceAsset`, `KeyframeSet`, and `ShotState` are neutral: they do not contain Studio-only chat/sound/color fields.

### Ports

```python
class ScenePlanner(Protocol): ...
class ReferencePlanner(Protocol): ...
class ImageGenerator(Protocol): ...
class ImageReviewer(Protocol): ...
class KeyframePlanner(Protocol): ...
class ShotPlanner(Protocol): ...
class VideoGenerator(Protocol): ...
class VideoReviewer(Protocol): ...
class TechnicalInspector(Protocol): ...
class Mixer(Protocol): ...
class WorkflowStore(Protocol): ...
```

Adapters:

- `AgentDirector` → `ScenePlanner`, `ReferencePlanner`, `KeyframePlanner`, `ShotPlanner`, `ImageReviewer`, `VideoReviewer`.
- `SeedreamClient` → `ImageGenerator`.
- `build_h3` → `VideoGenerator`.
- `inspect_clip` / `film_performance` → `TechnicalInspector`.
- `mix_film` → `Mixer`.
- `ProjectStore` / run-report store → `WorkflowStore`.

The engine receives already-constructed ports. Hosts own credentials, event loops, persistence, and process lifetime.

## Stage Graph

```text
plan_scene
  → plan_references
  → generate_references
  → review_references
  → per shot:
      plan_keyframes
      → generate_keyframes(mode=first_last|first_only)
      → review_keyframes
      → plan_shot
      → generate_video
      → review_video
      → accept_video
  → mix
```

Each stage has a command and a result. Stages do not call one another directly; the host or policy invokes the next command after inspecting the returned state/gate.

### Reference stage

- `plan_scene` is unchanged.
- `plan_references` uses the Agent's `ReferencePlan` output.
- Every character in the plan has at least one reference view; every scene has at least one image; Agent may add views/images.
- `generate_references` generates each image with Seedream and reviews it with the image reviewer.
- One image gets at most 3 attempts. A generation error, review error, or parse error consumes an attempt.
- On failure after 3 attempts the state becomes `paused` with a structured pause payload; no later stage runs.
- On success the reference stage is complete and returns a gate (Studio) or continues (automation).
- Studio auto-queues the reference stage after `plan_scene` when image generation is configured; it then stops at `references_reviewed`.

### Keyframe stage

- Keyframes are generated before `plan_shot`.
- `plan_keyframes` returns first/last prompts and selected reference ids.
- `generate_keyframes` supports:
  - `first_last`: hard-cut/first shots generate both; continuous shots reuse the previous generated last frame as first and generate only last.
  - `first_only`: generate or reuse first only; no last frame.
- `first_only` is a Studio-only choice. Automation always uses `first_last` for all shots.
- Continuous `first_only` uses the previous shot's generated last frame when available; otherwise it uses the previous shot's accepted video last frame. If neither exists, the command is blocked. No last frame is generated for the current shot.
- Keyframes are fixed for the shot. Video retries do not regenerate them; prompt-only replans receive the same frames.
- Studio allows per-shot gates: any shot may be worked on, but a continuous/from_shot first-frame dependency must exist before its keyframes can be generated.
- Image review has the same 3-attempt pause behavior.

### Shot and video stage

- `plan_shot` runs after keyframes and receives the first/last frame paths and images.
- The prompt must describe motion from first to last; the frames are the visual authority.
- `generate_video` sends `ShotPlan` to the video adapter. `fl2va` means first frame, with optional last frame:
  - automation always sends first+last;
  - Studio `first_last` sends first+last;
  - Studio `first_only` sends first only.
- `review_video` uses the existing technical gate and Agent review.
- `accept_video` is explicit. Automation policy may auto-accept; Studio policy requires a user command.
- Video retries use the existing max-retry policy; Studio retries are user-triggered.

## Policies

### AutoPolicy

- Runs `plan_scene` → references → each shot → mix automatically.
- Auto-accepts video only under the existing score/technical rules.
- Retries rejected video up to the configured limit.
- Pauses the whole run on image review failure after 3 attempts.
- Never starts a second shot while the current shot is paused/failed.
- Produces the existing automation `report.json` shape, with references/keyframes/pause fields.

### StudioPolicy

- After `plan_scene`, auto-queues the reference stage, generates and reviews references, then returns `awaiting_user` at gate `references_reviewed`.
- The user may:
  - retry a reference image;
  - edit its prompt and retry;
  - continue to the next shot.
- Keyframes are generated one shot at a time only after an explicit user command; each shot has its own gate.
- The user chooses `first_last` or `first_only`.
- After keyframe review passes, return `awaiting_user` at gate `keyframes_reviewed`.
- The user may retry/edit a keyframe, regenerate with another mode, or continue.
- `plan_shot` and `generate_video` are explicit user commands; no automatic video generation. The Studio `generate` job covers generation plus the existing video review; acceptance remains a separate user command.
- Video acceptance is explicit.
- Reference/keyframe image failure after 3 attempts returns `paused` with retry/edit actions, not an automatic skip.

## Studio Integration

`ProjectService` remains the API/job host. Its job kinds map to engine commands:

```text
plan_scene          → plan_scene
references          → plan_references + generate_references + review_references
keyframes           → plan_keyframes + generate_keyframes + review_keyframes
plan_shot           → plan_shot
generate            → generate_video
accept              → accept_video
mix                 → mix
```

New Studio state is stored alongside the existing project fields:

- reference plan and accepted/reviewed reference assets;
- per-shot keyframe sets, modes, prompts, reviews, attempts;
- workflow gate and stage status.

The existing `Project`/`ProjectShot`/`ProjectAttempt` fields remain readable. The adapter maps legacy `references.actor_views` into reference assets; new projects use the shared reference plan. Existing manual reference import/prompt editing remains available.

Studio job status remains `queued/running/succeeded/failed`; a successful image stage that needs user input ends the job with `succeeded` and sets a workflow gate (`awaiting_user`). The UI shows the gate and the retry/edit/continue actions.

## Automation Integration

`AgentFilmRunner` becomes a host:

- builds ports from `Settings`;
- runs `WorkflowEngine` under `AutoPolicy`;
- writes `report.json` and per-shot files from `WorkflowState`;
- preserves CLI flags, output layout, pause status, and non-zero exit.

The automatic flow must keep the current stage order, 3-attempt image review, first/last frames, continuous-shot reuse, `fl2va`, and pause semantics.

## Migration Order

1. Add `realizer/workflow/` with neutral models, ports, policy interfaces, and fake-port tests. No runtime behavior change.
2. Move the existing reference/keyframe logic into adapters/engine operations; keep `film_references.py` as a compatibility shim until callers migrate.
3. Migrate `AgentFilmRunner` to the engine; compare reports/tests with the current automation. Automation remains the reference behavior.
4. Migrate `ProjectService` reference/keyframe/shot/video stages to the engine; add Studio gates, per-shot keyframe commands, and first-only mode.
5. Remove duplicated orchestration only after both hosts pass parity tests.

## Builder-check Decisions

- Legacy Studio projects are not destructively migrated. Shots without keyframes keep their existing `t2va`/`ref2va`/`i2v` route and remain acceptable/mixable; the new keyframe/fl2va path applies when the user generates keyframes or starts a new shot. Legacy accepted attempts remain valid.
- Existing actor views and imported images are reused as manually accepted references; they are not regenerated or LLM-reviewed just because the new engine is enabled. New Agent-planned reference images are generated and reviewed. Legacy actor views remain visible; costumes stay Studio-only in this phase.
- `WorkflowState` is canonical for new workflow fields. The host persists through `WorkflowStore` after each image attempt, stage, and video attempt; Studio adapters project into `Project` and update revision/state-revision/stale fields. Automation writes `report.json` from the same state.
- Studio has per-shot gates; the UI can select any shot, but dependency checks block a continuous shot whose first-frame source is missing. `WorkflowGate` is attached to the project or shot.
- Studio retry/edit is asset-level. A user-triggered retry after a 3-attempt pause starts a fresh 3-attempt cycle; prompt edits are host/UI writes and then retry. Image-stage jobs that end at a gate report `succeeded` and the workflow state reports `awaiting_user`/`paused`.
- Invalidation: replacing a reference makes dependent keyframes/video stale; changing a keyframe or mode makes video attempts stale; changing shot design/continuity makes keyframes and video stale; changing only the video prompt invalidates prompt/video but keeps keyframes. Legacy shot routes are invalidated by their existing Studio rules.
- Automation keeps its existing pause for a missing continuous-shot source; the new engine preserves that failure. The “pause only on image failure” statement is corrected: missing source is also a pause/failure condition.
- Continuous `first_only` first-frame sourcing is resolved as option 2: generated predecessor last frame, then accepted video last frame, then blocked.
- Studio's existing `auto_generate_references` is retained for the new reference stage, but it only fills missing reference assets and never overwrites imported/manual assets.

## Resolved Question

For `first_only` on a continuous/from_shot shot, the first frame uses the predecessor's generated last frame when present, otherwise the predecessor's accepted video last frame; if neither exists, the command is blocked. `first_only` remains available for hard cuts and continuous shots, but no last frame is generated for the current shot.

## Compatibility and Risks

- Studio's legacy actor reference library and new reference plan can coexist during migration; do not silently delete user-imported views.
- `report.json` and `project.json` must remain backward compatible; new fields are additive.
- The engine must not hold request-scoped credentials or event loops.
- OpenCode image attachment limitations: image review may use the direct vision chat fallback; this is an adapter detail, not engine policy.
- The engine must not start video generation on its own; only the host/policy decides to invoke `generate_video`.
- `first_only` changes video requests; automation must never use it unless explicitly configured.

## Testing Strategy

- Fake ports prove stage order, gates, retries, pause, and policy differences without external APIs.
- Engine tests cover:
  - reference planning, generation, review, 3-attempt pause;
  - hard-cut/continuous/from_shot first-frame reuse;
  - first-only and first+last keyframes;
  - plan_shot receives frames;
  - video retries reuse fixed keyframes;
  - automation auto-accept vs Studio manual gate;
  - legacy Studio project adaptation.
- Automation parity tests assert the existing report shape and CLI behavior.
- Studio tests assert manual gates, no automatic video generation, first-only mode, and retry/edit.
- A real 2-shot smoke verifies Seedream + direct image review + Seedance `fl2va` + manual Studio gates.
