# Realizer Task Center Frontend — Design

Date: 2026-12-18  
Status: proposed for approval

## Intent

Add a read-only **task center** to Realizer for inspecting completed or
in-progress Agent Film runs. A "task" is one complete Agent Film run: one
screenplay produces one `report.json`, one set of shot plans, one set of
generated takes, and one set of agent calls.

The user needs to open a run and see, in order:

1. the original screenplay;
2. the decomposed shot designs, paginated (not one giant list);
3. the final video prompt actually sent to the video model;
4. the delivered/accepted generation results (video, score, review, attempts);
5. the agent calls made during the run.

The existing `/` page remains the interactive world/session studio. The task
center is a new read-only surface at `/tasks` and `/tasks/<run>`.

## Goals

- Discover all Agent Film runs that have a readable `report.json`.
- List tasks with title, status, shot counts, scores, cover, script excerpt.
- Detail each task with tabs: overview, shot designs, video prompts, results,
  agent calls.
- Paginate shot designs client-side, with page state in the URL.
- Stream the master and per-shot clips/contact sheets/last frames from the
  run directory through a path-restricted media endpoint.
- Keep the task data read-only and keep the existing session studio untouched.
- Add no new Python runtime dependencies and no Node/build step.
- Work when optional files are missing: `script.txt`, `scene_plan.json`,
  `agent_transcript.json`, and `video_model_prompts.json` are optional.
  `video_path_reviews.json` and `report_6frame.json` are audit artifacts and
  are not read by the task center.

## Non-goals

- Creating, starting, stopping, or retrying runs from the task center.
- Editing prompts, shots, or reviews.
- Multi-user accounts/authentication; this is a local single-user tool like
  the existing Realizer UI.
- Automatic call-transcript capture for future runs. The calls tab consumes an
  existing `agent_transcript.json` when present; the current run already has
  one.
- Audio transcription, screen-text OCR, or other new review capabilities.
- Live progress streaming; a manual refresh/reload is acceptable for v1.

## Anti-goals

- Do not inline base64 images or large JSON blobs into the task list.
- Do not expose arbitrary filesystem paths through the media endpoint.
- Do not change existing `/` behavior, existing session APIs, or the engine.
- Do not present the old 6-frame review as the current review when the report
  has a newer review. Keep it only as explicitly labeled historical data.

## Existing Project Facts

- Backend: FastAPI app in `realizer/server.py`; `create_app(settings)` builds
  the app and `WEB_DIR` points at the repository `web/` directory.
- Existing frontend: one static `web/index.html` (vanilla JS/CSS) using
  `/api/sessions` endpoints. No build step or frontend framework.
- Data root: `REALIZER_DATA_DIR`, default `data`, is interpreted relative to the
  repository root (`web/..`) for task discovery; Agent Film runs live under
  `data/agent-film/<run>/`.
- Run files: `report.json` (canonical), `script.txt`, `scene_plan.json`,
  `master.mp4`, `master.jpg`, `shot-XXX/attempt-XX.mp4`, `attempt-XX.jpg`,
  `selected-last.jpg`, optional `agent_transcript.json`,
  `video_model_prompts.json`, `video_path_reviews.json`.
- `report.json` contains: `title`, `status`, `created_at`, `script`,
  `scene_plan` (characters/scenes/logline), `shots[]` with `plan`,
  `storyboard_prompt`, `attempts[]`, `selected`, `status`, `selected_attempt`;
  each attempt has `clip`, `contact_sheet`, `technical`, `review`, `accepted`;
  the report also contains `master` with `clip_path` and `contact_sheet_path`.
- The current run (`rental-night-run`) is `status: needs_retake`; `shot_8` is
  rejected by the video-path review, while `review_6frame` retains the old
  review. The UI must show this honestly.

## Approaches Considered

A. Server-rendered task pages (FastAPI/Jinja or Python-built HTML). Simple,
   but interactive tabs, video, pagination and expandable calls still need
   handwritten JS; less clean for this data-heavy view.

B. Static task-center SPA + JSON API (chosen). `web/tasks.html` +
   `web/tasks.js` + `web/tasks.css`; FastAPI adds task JSON and media routes.
   Reuses the existing FastAPI/vanilla-JS stack and matches `web/index.html`.
   No Node build chain.

C. Independent React/Vite app. Best componentization, but adds a Node build
   and a separate serving/deploy story to a Python-only repository. Rejected
   as too heavy for this read-only internal view.

## Chosen Design (B)

### Backend

Add a small read-model module, `realizer/taskboard.py`, with no FastAPI
dependency. It discovers/serializes runs and resolves safe media paths.
Register routes in `realizer/server.py`.

#### Task discovery

- Root: `Path(settings.data_dir)` if absolute, otherwise `<repository root>/<settings.data_dir>`; task root is that data root plus `agent-film`. This is independent of the server process CWD.
- A task is a direct child directory containing a readable `report.json`.
- Task id is the directory name. Validate `^[A-Za-z0-9._-]+$` and resolve
  under the root; reject `.`/`..` and paths outside the root.
- Skip malformed task directories in the list, returning an `errors` array
  with directory names/messages. Log a warning; do not make the whole list
  fail.
- Sort by `report.created_at` descending, then id descending.

#### Endpoints

`GET /tasks` and `GET /tasks/{task_id}`
- Serve `web/tasks.html` for both. Client-side routing reads the pathname.
- `/tasks` is the list; `/tasks/<run>` is the detail. No server-side rendering.

`GET /api/film-tasks`
- Returns:
  ```json
  {
    "tasks": [{
      "id": "rental-night-run",
      "title": "第六周",
      "status": "needs_retake",
      "created_at": 1797566832.133,
      "provider": "omni",
      "review_method": "video_path",
      "shot_count": 9,
      "accepted_count": 8,
      "rejected_count": 1,
      "average_score": 76.1,
      "master_url": "/api/film-tasks/rental-night-run/media/master.mp4",
      "master_sources": [{"label": "原版", "url": "..."},
                         {"label": "兼容版", "url": "..."}],
      "cover_url": "/api/film-tasks/rental-night-run/media/master.jpg",
      "script_excerpt": "...",
      "script": "full script is NOT in list responses"
    }],
    "errors": []
  }
  ```
- `accepted_count`/`rejected_count` use each shot's current `status`. For the
  existing compact list contract, `rejected_count` includes both `rejected` and
  `failed`; the UI labels this as a combined “未通过/失败” count, while detail
  distinguishes review rejection from generation/technical failure.
- `average_score` averages the selected/current attempt review score; `null`
  if none.
- `cover_url` prefers `master.jpg`, otherwise the first selected contact
  sheet. `master_url` exists only if the master clip file exists.
- `master_sources`: optional playback alternatives for the master (original
  first, then a discovered compat encode) for browsers that reject the
  original.
- `script_excerpt`: first ~180 characters of the report script/script.txt.

`GET /api/film-tasks/{task_id}`
- Returns the full read model:
  ```json
  {
    "id": "...", "title": "...", "status": "...", "created_at": ...,
    "provider": "...", "review_method": "...",
    "script": "...", "script_source": "report|script.txt",
    "scene_plan": {"title": "...", "logline": "...", "characters": [], "scenes": []},
    "master": {"url": "...", "poster_url": "...", "duration_s": 71.292,
               "passed": true, "status_note": "...",
               "sources": [{"label": "原版", "url": "..."},
                           {"label": "兼容版", "url": "..."}]} | null,
    "shots": [ShotDetail...],
    "calls": {"available": true, "count": 19, "source": "agent_transcript.json",
              "note": "..."},
    "prompt_translation_available": true
  }
  ```
- `ShotDetail` includes:
  - `shot_id`, `index`, `scene_index`, `scene_heading`, `beat`, `duration`,
    `continuity`, `from_shot`, `characters`, `dialogue`, `screen_text`,
    `shot_design`, `prompt_brief`, `status`, `plan`, `storyboard_prompt`,
    `prompt_zh` (optional), `review`, `review_6frame` (optional),
    `accepted`, `selected_attempt`, `attempts`, `first_frame_url`,
    `last_frame_url`, `selected`.
  - `plan.prompt` is the actual final video prompt; `mode`, `duration`,
    `first_frame`, `last_frame`, `rationale` are kept.
  - `attempts[]`: `attempt`, `seed`, `task`, `clip_url`,
    `contact_sheet_url`, `last_frame_url`, `sources`, `technical`,
    `technical_pass`, `review`, `review_6frame`, `accepted`, `error`.
  - `selected`: the current selected attempt's asset URLs, `sources`, and
    review.
  - `sources`: `[{label: "原版", url}, {label: "兼容版", url}]`; the compat
    entry is discovered next to the recorded clip (see below).
  - `review` is the current report review, not a synthesized old one;
    `review_6frame` is exposed only when present.
- Asset paths in `report.json` may be relative or absolute. Convert a path to
  a media URL only if it exists and resolves inside the run directory;
  otherwise return `null`. Never return a filesystem path to the browser.

`GET /api/film-tasks/{task_id}/calls`
- Returns `{"available": false, "calls": []}` if no transcript.
- If `agent_transcript.json` exists, read `calls` and return summaries:
  `index`, `kind`, `shot_id`, `title`, `agent`, `model`, `time_created`,
  `session_id`, `tool_names`, `user_chars`, `final_chars`.
- The detail response's `calls` block says available/count/source/note so the
  UI can show an empty state without guessing.

`GET /api/film-tasks/{task_id}/calls/{index}`
- Returns one full call from the transcript: `user_text`, `assistant_texts`,
  `tool_calls`, `final_text`, plus metadata. Attachments/base64 were already
  omitted from the transcript; do not add them.
- 404 if the index is missing.

`GET /api/film-tasks/{task_id}/media/{path:path}`
- Resolve under the run directory; return 404 for missing files and 400/404
  for traversal or invalid names.
- Allowed suffixes only: `.mp4`, `.webm`, `.jpg`, `.jpeg`, `.png`, `.webp`,
  `.gif`. The compat/fallback discovery also uses only these suffixes.
- Use `FileResponse` with the MIME type; no JSON/text files, no directory
  listings, no symlink escape.
- URLs returned by the API use relative media paths; the frontend encodes
  each segment.

#### Data mapping notes

- Current report review wins. Old 6-frame review remains accessible as
  `review_6frame`; do not merge it into current issues.
- **The task center reads reviews only from `report.json`.** It does not merge
  `video_path_reviews.json` or `report_6frame.json`; those are audit/export
  artifacts. If a report has only a 6-frame review and no `review_method`, its
  `review` is still the report's current review and is shown with a
  "legacy/unmarked" badge rather than being hidden. A new review must be
  written into `report.json` by the producer.
- Chinese prompt reference comes from `video_model_prompts.json`
  (`shots[].h3_prompt_zh`) when the file exists; label it "参考译文（未发送）".
- Keep `report.status` values verbatim; UI maps `needs_retake`, `complete`,
  `stopped`, etc. to badges.
- The transcript is optional. For the current run, it is the original
  19-call transcript; the report's current reviews are from the later
  video-path pass. The calls tab must show the transcript source and a note
  that it may not include later review calls. The Results tab is the
  authoritative current review view. Automatic future capture is out of scope.
- A recorded asset path may be relative or absolute and may retain the build
  host's prefix after the run was copied. Resolve it without using the server
  CWD: locate the run directory name in the path and join the remaining suffix
  under the actual run directory; then try the recorded path directly under
  the run directory, data root, and repository root. Accept only a resolved
  file inside the run directory. Example:
  `data/agent-film/rental-night-run/shot-001/attempt-01.mp4` and
  `/home/dlb/realizer/data/agent-film/rental-night-run/master.mp4` both resolve
  to files in the task's actual run directory. Copied/moved runs therefore
  keep their media when filenames and relative layout are preserved.
- Compat playback is optional and discovered by conventional names next to
  the primary file: for `master.mp4`, look for `master-compat.mp4`; for
  `shot-001/attempt-01.mp4`, look for `shot-001/attempt-01-compat.mp4` and
  `shot-001/attempt-01.webm`. Add them as additional `sources` after the
  original; never replace or hide the original. The UI switches to the next
  source on a playback error and offers a visible source selector.

### Frontend

Files: `web/tasks.html`, `web/tasks.js`, `web/tasks.css`. No framework/build.

#### Task list (`/tasks`)

- Dark theme consistent with `web/index.html`.
- Header: "Realizer / 任务中心", link back to `/`.
- Cards: cover (`master.jpg` or first contact sheet), title, status badge,
  created date, `accepted/total` shots, average score, provider/review
  method, script excerpt.
- Clicking a card navigates to `/tasks/<id>`.
- Empty state and error state. A manual "刷新" button is enough.

#### Task detail (`/tasks/<id>`)

- Header: back to tasks, title, status badge, task id, created, provider,
  current review method, script summary.
- Tabs, with tab in URL query (`?tab=...`):
  - `overview` (default): full initial script in a readable pre-wrap panel;
    character cards; scene headings; run stats; master card/preview; warning
    when `status` is not `complete`.
  - `shots`: paginated shot-design cards. Default page size 3; page size
    selector 3/6. Page controls (first/prev/next/last, "第 x / y 页"). Each
    card shows shot id, status badge, scene heading, duration/continuity,
    beat, characters, shot design, prompt brief, dialogue/screen text, and a
    collapsible storyboard. Page = URL query (`?tab=shots&page=2`).
  - `prompts`: per-shot accordion with the final `plan.prompt` in a
    monospace block and a copy button; mode/duration/seed; optional Chinese
    reference; storyboard prompt; rationale. Copy uses the English
    `plan.prompt` by default and labels the Chinese block as reference-only.
  - `results`: master player/status at top; one card per shot with the
    selected clip player, contact sheet, last frame, review score/status,
    current issues, attempt list, and a collapsed old 6-frame review when
    present. Rejected shots (for example `shot_8`) get a red badge and a
    visible warning; an incomplete master gets a warning banner.
  - `calls`: call table/list from `/calls`; each row expands by fetching
    `/calls/{index}` and displays user message, final reply, and tool-call
    names/inputs in scrollable `<pre>` blocks. Show the source/note when the
    transcript is present; show an empty state when absent. Do not render
    untrusted HTML; use `textContent`/DOM APIs.
- Deep links: tabs and shot pages are encoded in query params; browser
  back/forward should work. Invalid page values clamp to the last page.
- Responsive: single-column cards on narrow screens; tabs scroll horizontally.
- Accessibility: semantic buttons, visible focus, labels, alt text for
  images, video controls, copy feedback.

### Security and robustness

- Task id/path validation as above; media only from the task run directory.
- All JSON reads tolerate missing optional files and malformed review fields.
- Escape all user/agent content (script, prompts, issues, transcript text) as
  text. Never inject it with `innerHTML`.
- Large files are streamed via `FileResponse`; task list responses contain no
  video/transcript payloads.
- Read-only: no POST/PUT/DELETE routes for tasks.
- No H3 service is required to browse tasks.

## Resolved Builder-Check Questions

1. **Review sources:** `report.json` is the only review source. Sidecar
   `video_path_reviews.json` / `report_6frame.json` files are not merged. If a
   report has no `review_method`, its review is shown as current with a
   legacy/unmarked badge.
2. **Asset paths:** relative or absolute recorded paths are resolved by
   matching the run directory name and joining the suffix under the actual
   run directory, with fallbacks under the run dir, data root, and repository
   root. Task discovery and resolution do not depend on the process CWD;
   copied/moved runs work when the relative layout is preserved.
3. **Compat playback:** optional `-compat.mp4` / `.webm` variants are
   discovered next to the original and exposed as additional playback sources.
   The original remains default; the UI falls back on a play error and shows a
   source selector.

These are implementation calls, not open questions.

## Testing

- `tests/test_taskboard.py`:
  - discovers only directories with readable `report.json`;
  - sorting and summarization (accepted/rejected/average score);
  - task detail maps current review, optional old review, assets, and master;
  - missing optional files do not fail;
  - task id validation and traversal attempts fail;
  - media resolution rejects outside paths and disallowed suffixes;
  - a copied/moved run with stale absolute/relative report paths still
    resolves its media;
  - compat files are discovered as additional sources, not replacements;
  - a report with only a legacy review is labeled as current-with-legacy, and
    sidecar files are not merged;
  - calls list/detail from a fixture transcript, and unavailable state.
- Route-level tests with FastAPI `TestClient` (using a temp data dir) for
  `/tasks`, `/tasks/<id>`, `/api/film-tasks`, detail, calls and media.
- Manual test on 216:
  - start `uvicorn realizer.server:app` on a spare port (no H3 needed);
  - `/tasks` lists `rental-night-run` with `needs_retake`;
  - `/tasks/rental-night-run` shows script, 9 shots with paging, prompts,
    shot_8 rejected, master warning, and the 19-call transcript;
  - verify videos play and copy/expand behavior.
- No regression of the existing 117 tests; keep `/` and session APIs intact.

## Files to Touch

- Add: `realizer/taskboard.py`.
- Add: `web/tasks.html`, `web/tasks.js`, `web/tasks.css`.
- Add: tests for task board and routes.
- Modify: `realizer/server.py` (routes + `/tasks` pages).
- Modify: `web/index.html` (small "任务中心" link in the header; no other
  behavior changes).
- Optional docs: README/docs Agent Film mention the task center.

## Risks / Limitations

- Calls tab is only as complete as `agent_transcript.json`; the current run's
  transcript predates the video-path re-review. The UI labels this rather
  than pretending the call list is the current review history.
- The task list scans the filesystem; many/large runs will not be indexed by
  a database in v1. A manual refresh is acceptable.
- Video playback depends on browser codec support; the task center discovers
  optional compat encodes and falls back automatically, but a browser may
  still be unable to decode every source.
- Absolute paths from reports may point outside the run directory; those
  assets must be shown as unavailable, not streamed.
- No live updates while a run is in progress; reload to refresh.

## Open Decisions Settled by This Design

- Task granularity: one full Agent Film run per task.
- Frontend architecture: static vanilla JS SPA + FastAPI JSON/media API.
- Pagination: client-side, 3 shots per page by default, URL query state.
- Current vs old review: current report review is primary; old 6-frame review
  is historical and collapsed.
- Calls: optional `agent_transcript.json`; no automatic recording in v1.
- Security: read-only, path-restricted media, no arbitrary filesystem access.
