---
name: script-to-storyboard
description: "Break a screenplay, outline, or scene description into scenes, a shot list, storyboard cards, and shot-to-shot continuity. Use when planning a film or short-drama script before writing video prompts."
---

# Script to Storyboard

## Mission

Turn a literary screenplay, story outline, or scene description into a production-ready scene breakdown, shot list, storyboard design, and continuity map.

This skill owns the **storyboard/design layer** only. It defines what each shot must show, why it exists, how long it lasts, and how it connects to the next shot. It does **not** write final video-model prompts — hand the storyboard off to `universal-cinematic-video-prompting` for prompt composition and model adaptation.

## Inputs

Accept any combination of:

- Full screenplay or an excerpt (properly formatted or prose-style).
- Treatment, story outline, logline, or one-paragraph scene description.
- Optional constraints: target runtime, shot count, episode length, aspect ratio, genre/style, production format (short drama, ad, MV, animation), available locations/cast, reference images, and video-model limits (for example 4–12 seconds per generated clip).

If the input is prose rather than a formatted screenplay:

- Treat paragraphs as action and quoted lines as dialogue.
- Preserve user-supplied dialogue, names, and on-screen text verbatim.
- Do not invent plot, characters, locations, props, or lines.
- Mark genuinely inferred visual details as decisions, not script facts.

If a required constraint is missing, state a conservative assumption and proceed; ask only when the missing choice changes the entire structure (for example a 15-second ad vs a 10-minute short film).

## Outputs

1. **Scene breakdown** — scene headings, location, time, weather, characters present, scene objective, dramatic beats, entry/exit state.
2. **Continuity bible** — characters, locations, props with stable, filmable descriptions.
3. **Shot list** — ordered shots with function, size, angle, camera, action, duration, dialogue, and continuity mode.
4. **Storyboard cards** — one compact production card per shot (composition, blocking, performance, camera, lighting, sound, end state, risks).
5. **Continuity map** — explicit connections between shots (`hard_cut`, `continue_previous`, `from_shot`) plus screen-direction, eyeline, prop, lighting, and time continuity.
6. **Feasibility notes** — duration fit, action density, AI-generation risks, and post-production items.

Use Markdown tables and cards by default. If the caller asks for JSON, follow the schema in `references/storyboard-templates.md`.

## Core principles

1. **Faithfulness first.** Every shot must trace back to a script beat. Never add plot twists, extra characters, invented dialogue, or unrequested text.
2. **One shot, one job.** A shot has one dramatic function and one continuous action. Split instead of overloading.
3. **Cut on change.** Change shot size, angle, subject, or information when something in the story changes; avoid redundant coverage.
4. **Write only what a camera can see or hear.** Translate inner states into observable behavior: "her hand tightens on the cup" rather than "she feels anxious".
5. **Respect screen geography.** Maintain the 180-degree axis, screen direction, eyelines, and the 30-degree rule across cuts unless a deliberate violation is the point.
6. **Duration honesty.** Count the time needed for the action, movement, dialogue, and reactions. If it does not fit, split the shot; do not compress.
7. **Separate design from model syntax.** Keep this layer model-independent. Do not emit H3 tags, model parameters, or API syntax here.
8. **Plan for generation reality.** Keep generated clips short, action-simple, and character-light enough to survive AI video generation; flag what belongs in post-production.

## Workflow

### Phase 1 — Read and extract

1. Read the full text before planning any shot; the cast and payoff are often set up early and paid off late.
2. Extract:
   - title, logline, tone, genre, style references;
   - all characters (including voices on phone, people in photos/messages, and characters mentioned but not seen);
   - locations, times of day, weather, seasons;
   - props that change hands, state, or meaning;
   - dialogue and on-screen text verbatim;
   - key actions, reveals, decisions, and emotional turns.
3. Build a chronological beat list; label each beat with its dramatic purpose (setup, escalation, turn, reveal, reaction, transition, payoff).

### Phase 2 — Build the continuity bible

For each **character** record:

- `id` (stable slug), `name`, gender, age presentation;
- **ethnicity / nationality and skin tone — mandatory for every character**, including characters who only appear in photos, messages, phone calls, silhouettes, or background. Put it explicitly at the start of `appearance` (for example `中国东亚女性，肤色偏白，……` or `中国东亚男性，肤色中等偏黄，……`). If the script does not specify ethnicity, derive one conservative consistent default from the story's language and setting (a Chinese-language contemporary story defaults to 中国人/东亚人) and apply it across the whole cast. Never leave it blank, vague, or only give it to the lead.
- appearance: after ethnicity/nationality and skin tone, face, hair, build, distinguishing features;
- costume: exact colors, layers, accessories, condition;
- props carried; voice/behavior notes; relationships and speaking style.

For each **location** record:

- geography and spatial layout (entrances, exits, key furniture, window/light sources);
- fixed background elements;
- time of day, weather, lighting direction, color palette;
- where characters can enter, exit, and stand; screen-left/screen-right layout.

For each **prop** record:

- appearance, owner, which hand, state at each appearance, and whether its state carries meaning.

Keep descriptions concrete and repeatable. These entries are reused verbatim in every shot that needs them.

### Phase 3 — Scene breakdown

Split the script at changes of location, time, POV, or scene objective. For each scene define:

- `heading`, `location`, `time_of_day`, `weather`, `style`, `objects`;
- scene objective: what a character wants in this scene;
- entry state and exit state (what changed);
- dramatic beats in order, with the turn or reveal marked;
- pacing: which beats are compressed, held, or given a reaction pause.

### Phase 4 — Beat-to-shot decomposition

Convert each scene beat into shots:

1. **Identify shot-worthy beats.** A beat is an action, reaction, reveal, decision, line exchange, or transition that changes information or emotion.
2. **Assign one function per shot**:
   - establish/orient; advance action; reveal information; show reaction; insert detail; cover dialogue; transition; payoff.
3. **Choose coverage** appropriate to the scene scale:
   - establishing wide → master/medium → medium close-up or over-the-shoulder → close-up/reaction → insert or cutaway;
   - do not cover every line with the same framing; cut when power, focus, or information shifts.
4. **Split rules.** Create a new shot when:
   - a new speaker changes the balance of the scene;
   - new visual information must be read (a prop, message, injury, arrival);
   - a character moves to a new area or a new angle is needed;
   - the action cannot fit the clip duration;
   - time jumps or an insert is required.
5. **Avoid** multiple unrelated actions, complex blocking plus dialogue plus a big camera move in one short clip, and shots that repeat the same information with no new angle or meaning.

### Phase 5 — Design each shot (storyboard card)

For every shot specify:

| Field | Content |
|---|---|
| `id` | stable shot id, e.g. `shot_1` |
| `scene` | scene reference |
| `beat` | what happens in this shot, one sentence |
| `function` | dramatic/narrative purpose |
| `shot_size` | EWS / WS / MWS / MS / MCU / CU / ECU |
| `angle_lens` | eye-level / high / low / Dutch / OTS / POV; wide, normal, telephoto; depth of field |
| `composition` | subject placement, headroom, lead room, foreground/background, negative space |
| `blocking` | start position, movement path, end position, facing, eyeline, distance |
| `performance` | expression, gaze, gesture, posture, timing, reaction |
| `camera` | one dominant move (static, pan, tilt, truck, dolly, pedestal, crane, orbit, zoom, focus pull, handheld), speed, endpoint |
| `lighting` | source and direction, soft/hard, contrast, color palette, atmosphere |
| `sound` | dialogue, physical SFX, ambience, music (mark post-only items) |
| `duration` | seconds + pacing rationale |
| `dialogue` | verbatim lines with speaker |
| `screen_text` | verbatim on-screen text, if any |
| `continuity` | `hard_cut` / `continue_previous` / `from_shot` + `from_shot` id |
| `end_state` | final composition, pose, prop state, eyeline, emotion |
| `risks` | likely generation problems; post-production fallback |

Rules for shot design:

- Give each shot at most **one dominant camera movement**; specify translation, rotation, zoom, and focus separately.
- State the **end state** explicitly — the next shot may need to match it.
- Keep the number of active characters low in AI-generated shots; crowd or background figures are atmosphere, not performers.
- Prefer performance over explanation: reactions, glances, and small gestures carry emotion.
- Treat readable screen text, logos, and complex lip-synced dialogue as post-production items unless the target pipeline explicitly supports them.

### Phase 6 — Design continuity

Choose the continuity mode for every shot:

- **`hard_cut`** — new location, time, POV, or an insert that intentionally breaks spatial continuity. No first frame is inherited.
- **`continue_previous`** — continuous action or same setup. The previous shot's last frame becomes this shot's first frame; the action must start from the previous end state.
- **`from_shot`** — return to an earlier setup after an insert or cutaway. The referenced earlier shot's last frame becomes this shot's first frame; only reference an earlier shot id.

Maintain and check:

- **axis and screen direction** — keep characters on the same side of the line; moving left-to-right stays left-to-right across the cut;
- **eyeline match** — look direction and height match the next shot;
- **30-degree rule** — change angle by at least ~30° when cutting on the same subject;
- **action continuity** — motion continues across the cut (action match) or the cut happens on a clear change;
- **prop and costume state** — hand, side, damage, wetness, open/closed;
- **lighting, weather, time** — consistent within a scene; flag transitions;
- **end state → start state** — for `continue_previous`/`from_shot`, the new shot's starting positions and pose must be reachable from the referenced shot's end state;
- **model memory** — assume the video model remembers nothing between clips; restate critical facts and supply references.

### Phase 7 — Mandatory self-review gate (must pass before delivery)

The self-review is a required second pass over the **final serialized output**
(the complete JSON / cards as they will be returned), never over an outline or
mental draft. Never deliver the first draft.

**Operating protocol (execute in order)**
1. Serialize the complete draft output exactly as it will be returned.
2. Re-read that final serialized text from start to finish.
3. Audit all 8 categories below in order. In your working notes/reasoning,
   write one explicit line per category:
   `[category name] PASS` or `[category name] FAIL: <concrete defect>`.
   A category with no explicit PASS/FAIL line counts as FAIL (gate incomplete).
4. If any category is FAIL, list the concrete defects, fix the root cause and
   every dependent field, re-serialize the complete output, then restart the
   gate at category 1. Do not return while any FAIL, unchecked category, or
   newly introduced defect remains.
5. Return only after all 8 categories show PASS on the final serialized text.
6. Keep PASS/FAIL lines in internal working notes only; for strict JSON
   callers, return only the final JSON object with no added keys.

**Blocking defects (any one fails the gate)**
- Two fields or sentences contradict each other: `beat` vs `shot_design` vs
  `prompt_brief`, character notes vs actions, `objects` vs hands/positions,
  `location` vs lighting, `logline` vs what actually happens or is said.
- An action, gesture, device interaction, screen UI, physical event, or
  timing is impossible, anachronistic, or unexplained.
- A prop, document, message, photo, screen, or device changes owner,
  provenance, hand, or state without an explicit transition.
- Any character entry lacks an explicit ethnicity/nationality and skin tone in
  `appearance`, or a shot showing that character omits it from the description.
- A "never / always / only" rule in notes, `style`, `objects`, or dialogue is
  violated by any shot.
- Dialogue or on-screen text is paraphrased, translated, dropped, duplicated,
  or attributed to the wrong speaker/source.
- A `continue_previous` / `from_shot` start state is unreachable from the
  referenced end state, or the reference/framing claims conflict.
- A shot's duration cannot fit its actions, lines, pauses, reactions, and
  camera move.

**Mechanical checks (must be performed in the relevant category, not skipped)**
- Enumerate every entry in `characters` and verify it states an explicit
  ethnicity/nationality and skin tone in `appearance` — including photo-only,
  screen-only, voice-only, and background characters. Missing, vague, or
  lead-only ethnicity is a defect.
- Enumerate every `左/右/前/后` phrase in the final text and resolve it as
  frame-relative or character-relative using that shot's stated camera position.
- Enumerate every device/UI action and verify real-world direction and
  semantics: when a finger drags a list the content follows the finger (finger
  up → later items scroll in from the bottom; finger down → earlier items);
  app switching vs in-app swipe (swipe down must not be claimed to exit an
  app); tap required to open a detail page; typing time for a typed message;
  one notification per delivery.
- Enumerate every `始终/从不/唯一/只/必须/每次` rule in notes, `style`,
  `objects`, and dialogue, and verify it against every shot.
- List every prop/device/document and trace owner, hand, and state at each shot
  boundary.
- Count spoken characters/words per second plus pauses, reactions, and camera
  moves against each shot's duration.
- List every sound event with its single cause and moment; flag duplicates or
  impossible sources.

**Audit checklist (run all 8 categories; record PASS/FAIL for each)**
1. **Schema and faithfulness** — ids unique and ordered; `from_shot` refers
   only to an earlier shot; required fields present; every character entry
   states ethnicity/nationality and skin tone in `appearance` (no blank or
   lead-only ethnicity); every beat traces to the script; nothing invented;
   dialogue and `screen_text` exact.
2. **Story and field consistency** — logline matches only the events and lines
   that actually occur; each `beat` agrees with its `shot_design` and
   `prompt_brief`; no summary contradicts a detail.
3. **Spatial geography** — every left/right/front/back phrase is labeled
   frame-relative (画面左/右) or character-relative (人物左/右) and converted
   with that shot's camera position. Re-check handedness, readable text
   orientation, eyelines, screen direction, and profile/top-down/OTS geometry.
   A prop side stated in character notes must hold in every shot claiming it.
4. **Props, devices, and screen content** — owner, provenance, hand, and state
   at start/end of each shot; how a photo/message/document came to be on that
   device; UI matches the claimed app (a gallery cannot contain a chat message
   below a photo); sender/recipient clear; gestures technically correct; no
   duplicate notification/sound.
5. **Continuity and time** — `hard_cut` / `continue_previous` / `from_shot`
   semantics; reachable start state from the referenced end state; whether the
   referenced shot's camera setup matches the new shot's framing claim; prop,
   costume, lighting, weather, and time continuity; time gaps plausible.
6. **Duration, dialogue, and sound** — spoken text + pauses + reactions +
   camera moves fit the duration; no duplicate ringtone/notification/SFX; no
   sound from an impossible source or contradicting an earlier event.
7. **Lighting and style** — source count, side, color, and direction stay
   consistent across shots after accounting for camera orientation (including
   top-down and OTS shots); scene `style` rules do not contradict moves/looks
   used in the shots.
8. **Handoff readiness** — every risk/post-production item flagged;
   `allow_static` true only for an intentional locked-off insert; no
   model-specific prompt syntax leaked into the storyboard.

If a fact is not in the script, make one conservative consistent assumption
and apply it everywhere; never leave two conflicting readings in the plan.

## Duration and feasibility heuristics

Use these as starting points, then adjust to the material and target model:

- **Generated clip length**: typically 4–12 seconds per continuous shot (follow the target model's limit).
- **Simple physical action** (sit, turn, pick up, walk a few steps): ~2–5 seconds.
- **Camera move** adds time: a slow push or pull ~4–8 seconds; an orbit or crane ~6–10 seconds; add a settle at the end.
- **Dialogue**: roughly 4–5 Chinese characters or 2.5–3 English words per second of speech, plus 0.5–1.5 seconds for pauses and reactions. One short exchange per clip.
- **Emotional hold**: 1–3 seconds of reaction or stillness, not an empty shot.
- If a beat needs more time than the clip allows, **split it** into a second shot or move nonvisual content to sound/edit.
- Keep active speaking characters per generated shot small; avoid simultaneous complex actions by multiple characters.

## Handoff to Universal Cinematic Video Prompting

For each shot, pass:

- the storyboard card fields (especially function, composition, blocking, camera, performance, lighting, sound, duration, end state);
- the relevant character, location, and prop entries from the continuity bible verbatim;
- continuity mode, `from_shot` reference, previous end state / first-frame reference;
- target duration and model limits;
- dialogue/screen text verbatim and post-production notes.

Let the prompting skill decide phrasing, reference labels, and model-specific serialization.

## References

- `references/storyboard-templates.md` — scene breakdown table, shot list columns, storyboard card, continuity ledger, JSON schema, and a worked example.
- `references/coverage-and-continuity.md` — shot-function/coverage quick reference, duration rules, continuity failure modes, and AI-generation feasibility notes.
