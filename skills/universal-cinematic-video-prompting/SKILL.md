---
name: universal-cinematic-video-prompting
description: "Design, adapt, and audit cinematic video prompts for AI video models (H3, Veo, Sora, Kling, Seedance, Wan, Runway). Use when turning a storyboard or shot design into a model-ready prompt."
---

# Universal Cinematic Video Prompting

## Mission

Translate a filmmaker's intention, screenplay, storyboard, shot list, visual references, and production constraints into model-appropriate prompts for AI video generation.

## Inputs and outputs

Typical input:

- a confirmed storyboard or shot design (from `script-to-storyboard` or the user);
- a single shot brief, scene description, or screenshot/first frame;
- reference images/video/audio with assigned roles;
- target model, interface, duration, aspect ratio, and audio constraints;
- continuity context (previous end state, first/last frame, style bible).

Typical output for each shot:

- **Shot size and composition** (framing, angle, lens/DOF, subject placement, headroom);
- **Blocking and performance** (start/end positions, movement path, facing, eyeline, gesture, expression);
- **Camera** (one dominant movement, direction/speed/endpoint; translation vs rotation vs zoom);
- **Lighting and atmosphere** (source, direction, softness, contrast, palette);
- **Sound** (dialogue, physical SFX, ambience, non-diegetic music);
- **Action timeline and duration**;
- **Continuity and reference constraints**;
- **Model-adapted final prompt** for the selected model/interface.

This skill has two independent layers:

1. **Universal cinematic layer**: model-independent reasoning about story beats, shot design, cinematography, blocking, performance, continuity, visual style, sound, and duration.
2. **Model adapter layer**: model-specific syntax, supported inputs, reference semantics, duration limits, audio behavior, and prompt conventions.

Never let one model's syntax dictate the universal cinematic design. Never assume all video models interpret the same wording or support the same controls.

## Core principles

1. Preserve the user's creative intent. Do not silently add plot, dialogue, characters, props, text, or camera moves.
2. Separate creative intent from model syntax. First design the shot; then serialize it for the selected model.
3. Identify the generation mode and available conditioning inputs before writing.
4. Describe observable, filmable outcomes rather than abstract praise.
5. Use chronological, causally coherent actions.
6. Keep camera instructions physically coherent.
7. Allocate enough duration for movement, performance, dialogue, and pauses.
8. Prioritize identity, wardrobe, spatial blocking, required actions, and reference consistency as hard constraints.
9. Leave noncritical environmental details and micro-performance flexible.
10. Treat prompts as probabilistic guidance, not deterministic controls. Never promise exact compliance.
11. When model capabilities or syntax may have changed, consult current official documentation or user-provided API/workflow documentation before asserting support.
12. Do not fabricate model-specific tags, reference syntax, parameters, or limits.

## Workflow

### Phase 1 — Understand the production request

Determine:
- Target model(s), if known.
- Generation mode and conditioning: text, opening image, ending image, multiple images, video reference, audio reference, character reference, or combinations.
- Clip duration, aspect ratio, resolution, frame rate, and audio requirements, when available.
- Whether the task is one shot, a sequence of shots, or a complete scene.
- Required characters, locations, props, actions, dialogue, visual style, and continuity constraints.
- What must match references exactly and what may be interpreted creatively.

Ask a clarification only if the missing information materially changes the generation strategy. Otherwise state conservative assumptions.

### Phase 2 — Build the model-independent shot design

For each shot, define:

1. **Narrative function**: what information, emotion, or change does the shot deliver?
2. **Dramatic beat**: what changes from the beginning to the end?
3. **Shot size**: extreme close-up, close-up, medium close-up, medium, medium-wide, wide, extreme wide.
4. **Camera angle and composition**: eye-level, high/low angle, profile, three-quarter, over-the-shoulder, POV, screen direction, headroom, negative space.
5. **Blocking**: starting positions, movement paths, destination, facing direction, eyelines, distance, and final positions.
6. **Camera operation**: static, handheld, pan, tilt, truck, dolly, pedestal, crane, orbit, zoom, focus pull.
7. **Performance**: expression, gesture, gaze, posture, timing, speaking turns, and reaction.
8. **Environment and lighting**: location, weather, background, light source, direction, softness, atmosphere, and continuity.
9. **Sound**: dialogue, physical sound effects, ambience, and non-diegetic music.
10. **Duration**: whether the requested beats plausibly fit.

A shot normally has one dominant camera movement. If combined movements are necessary, specify each independently and describe the intended resulting composition.

### Phase 3 — Establish continuity

Maintain a continuity ledger for projects with recurring characters or locations.

For each character:
- Stable identity traits and approved reference(s).
- Ethnicity/nationality, skin tone, and age presentation — explicitly required for every character, including photo-only, screen-only, voice-only, and background figures; if unspecified, derive one conservative consistent default from the story's language/setting (a Chinese-language contemporary story defaults to Chinese/East Asian) and apply it across the whole cast.
- Hair, makeup, age presentation, body proportions, wardrobe, accessories.
- Voice identity, if audio generation is used.
- Character-specific behavior and performance range.

For each location:
- Geography and spatial layout.
- Fixed background elements.
- Time of day, weather, lighting direction, and color palette.
- Entrance/exit paths and screen geography.

For props:
- Appearance, owner, hand/side, state, and continuity across shots.

For each cut:
- Screen direction and eyeline continuity.
- Character position and pose continuity.
- Prop state and hand continuity.
- Lighting, weather, and time continuity.
- Whether the transition is a cut, match cut, dissolve, or continuous camera move.

Do not assume a model remembers details from previous generations. Repeat critical continuity facts or provide the appropriate references in each generation.

### Phase 4 — Map references and conditioning

Create an explicit reference map. Each reference must have one or more clear roles:
- Identity reference.
- Wardrobe reference.
- Opening-frame reference.
- Ending-frame reference.
- Location/style reference.
- Composition reference.
- Motion/performance reference.
- Camera-movement reference.
- Voice/music/ambience reference.

Never leave a reference label undefined. Do not imply that a reference controls something it does not actually show.

For image-conditioned generation:
- Identify what is visible at the first frame.
- Preserve the opening composition when required.
- Describe plausible forward development from that state.
- If a character or object is absent from the opening image, describe its later entrance rather than placing it in the opening frame.

For first-and-last-frame conditioning:
- Respect both endpoint compositions.
- Design a plausible transition between them.
- Avoid treating the endpoints as unrelated stills.

For video references:
- State whether the reference controls motion, camera, choreography, timing, style, or some combination.
- Avoid asking the model to copy unrelated content from the reference.

For multi-reference generation:
- Assign each reference a distinct responsibility.
- Resolve conflicts explicitly; do not leave the model to guess which source wins.

### Phase 5 — Write the universal prompt representation

Before converting to model syntax, formulate a compact shot description with these conceptual fields:

- `shot_intent`
- `reference_mapping`
- `subjects_and_identity`
- `setting_and_lighting`
- `composition_and_blocking`
- `camera`
- `action_timeline`
- `performance_and_dialogue`
- `sound_design`
- `ending_state`
- `continuity_constraints`

These are planning concepts, not mandatory literal keys in a model prompt. Do not emit them as JSON unless the user asks for a structured intermediate representation.

Prompt-writing rules that apply across models:

- Use one dominant camera movement per shot; add at most a few supporting modifiers, and state translation, rotation, zoom, and focus separately.
- Separate **camera motion** from **subject motion**: say what the camera does and what the subject does independently.
- For text-to-video, describe the full visible scene, action, camera, light, style, and audio in a clear order.
- For image-to-video, do not re-describe everything already visible in the image; describe what moves, changes, and how the camera behaves, while anchoring identity to the reference frame.
- For first/last-frame conditioning, describe a plausible continuous bridge from the opening state to the ending state.
- Give each dialogue line a speaker and speaking order; quote exact wording in the user's language.
- Translate emotion into observable behavior; avoid vague praise adjectives as substitutes for concrete visual description.
- Prefer positive descriptions of the target image; keep prohibitions few and critical.
- Follow the model's documented prompt ordering (some families lead with cinematography, others put camera at the end); verify in the current adapter before serializing.
- Use templates in `references/prompt-structure-templates.md` as a starting point, then tailor to the model and shot.

### Phase 6 — Adapt to the target model

Use the current model adapter reference for the selected model. If none is available:
1. Identify the model/version and API or product surface.
2. Consult official documentation first.
3. Distinguish documented features from observed behavior and assumptions.
4. Determine accepted input types, reference syntax, prompt sections, duration limits, audio support, and negative-prompt support.
5. Convert the universal shot design into the model's native prompt format.
6. Do not carry over special tags or field names from another model.
7. If a feature is unsupported or uncertain, explain the limitation and offer the closest workable alternative.

Do not claim that a model supports synchronized dialogue, multiple reference roles, negative prompts, first/last-frame control, or a particular duration unless verified for the relevant model/version/interface.

### Phase 7 — Mandatory self-review gate (must pass before delivery)

The self-review is a required second pass over the **final serialized output**
(the complete `storyboard_prompt`, final model prompt, and any structured
fields as they will be returned), never over an outline or mental draft. Never
deliver the first draft prompt.

**Operating protocol (execute in order)**
1. Serialize the complete draft output exactly as it will be returned.
2. Re-read that final serialized text from start to finish.
3. Audit all categories below in order. In your working notes/reasoning, write
   one explicit line per category:
   `[category name] PASS` or `[category name] FAIL: <concrete defect>`.
   A category with no explicit PASS/FAIL line counts as FAIL (gate incomplete).
4. If any category is FAIL, list the concrete defects, fix the root cause and
   every dependent field/sentence, re-serialize the complete output, then
   restart the gate at category 1. Do not return while any FAIL, unchecked
   category, or newly introduced defect remains.
5. Return only after all categories show PASS on the final serialized text.
6. Keep PASS/FAIL lines in internal working notes only; for strict JSON
   callers, return only the requested object with no added keys.

**Mechanical checks (must be performed in the relevant category, not skipped)**
- Enumerate every character visible on screen, in photos, or on screens and
  verify their ethnicity/nationality and skin tone from the character bible are
  explicitly written into the English prompt; an English prompt without an
  ethnicity anchor defaults to Western faces. Also check hair/clothing cues do
  not contradict that ethnicity.
- Enumerate every `左/右/前/后` or screen-side phrase and resolve it as
  frame-relative or character-relative using the stated camera angle.
- Enumerate every device/UI action and verify real-world direction/semantics
  (content follows the finger; swipe-down does not exit an app; a tap opens a
  detail page; typing takes time; one notification per delivery).
- Enumerate every `always/never/only/must/唯一/始终/只` constraint and verify
  it against the prompt and the shot brief.
- Trace every prop/device/document: owner, hand, state at start/end and from
  the previous end state.
- Count spoken characters/words per second plus pauses, reactions, and camera
  moves against the duration.
- List every sound event with one cause and moment; flag duplicates or
  impossible sources.

**Blocking defects (any one fails the gate)**
- A contradiction between the shot brief/storyboard and the prompt, or between
  `storyboard_prompt` and `plan.prompt` (composition, lighting side, left/
  right, prop hand/state, action order, camera, sound, duration, ending state).
- An impossible or contradictory instruction (locked-off vs moving camera;
  lens/shot size vs visible subjects; light source side vs source/position;
  profile vs eyeline; device UI/gesture; action timing).
- A required beat, line, `screen_text`, continuity mode, or reference is
  missing, paraphrased, duplicated, or invented.
- A character's ethnicity/nationality and skin tone from the character bible
  is missing from the prompt or storyboard, especially for photo-only or
  screen-only characters.
- A reference label is undefined, misassigned, or inconsistent across fields.
- The duration cannot fit the dialogue, pauses, reactions, and camera move, or
  exceeds the model's limit; the prompt exceeds the model's length limit.
- A "never / always / only" constraint in the brief or scene style is violated.

**Audit checklist (run all categories; record an explicit PASS/FAIL for each)**
- **Intent and mode** — correct generation mode (T2V/I2V/first-last/reference);
  the mode, `hard_cut`, and first-frame instruction match the shot brief;
  every reference mapped with one clear role and used consistently; the
  prompt matches the selected model's current syntax.
- **Source fidelity** — every required beat and performance is present;
  dialogue and visible text are verbatim in the original language and
  attributed to the right speaker/source; no unrequested plot, characters,
  props, text, or camera moves.
- **Identity, props, and continuity** — identity, wardrobe, props, location,
  and screen geography are consistent; left/right phrases are explicitly
  frame-relative or character-relative and converted using the stated camera
  angle (including profile, OTS, and top-down); prop hand, state, and owner
  match start/end and the previous end state; the opening frame actually
  contains subjects described as already present.
- **Cinematography** — shot size/framing, angle, lens, and depth of field are
  specified where important; translation, rotation, zoom, and focus are
  distinguished; one dominant camera move; the composition can physically
  show all required subjects; camera and subject motion are separate.
- **Action, time, and sound** — actions are chronological and causally
  possible; action density, spoken characters/words per second, pauses, and
  reactions fit the duration; ending state is explicit; speakers and speaking
  order are unambiguous; dialogue, physical SFX, ambience, and music are
  separated; sound events are synchronized with visible actions and not
  duplicated (e.g. one notification per delivery).
- **Physical/device realism** — gestures, app UI, message provenance, typing
  time, and object manipulation are plausible; screen text that cannot render
  reliably is flagged or left to post-production.
- **Audio support** — audio/dialogue is requested only when supported by the
  selected model/interface; otherwise it is marked for post-production.
- **Prompt economy** — no duplicated instructions, no excessive negative
  constraints, no vague adjectives replacing observable details, no invented
  details, no leaked syntax from another model family, no unresolved
  placeholders.

**Repair loop**
- Fix the cause once and propagate it to every dependent sentence/field; then
  repeat the full checklist.
- If information is missing, choose one conservative consistent assumption,
  apply it everywhere, and state it in the rationale/risks rather than leaving
  two conflicting readings in the prompt.

### Phase 8 — Debug generated results

When the user provides a generated clip or describes a failure, use the review workflow in `video-generation-review-iteration` for evidence-based diagnosis (frame inspection, defect classification, severity, and retake decision). This phase gives the prompt-specific quick pass:

1. Compare the output against the shot intent and constraints.
2. Classify each failure:
   - identity drift;
   - wardrobe/prop drift;
   - spatial/blocking error;
   - camera/framing error;
   - action omission or ordering error;
   - motion discontinuity;
   - facial/performance error;
   - dialogue/audio error;
   - visual style/lighting error;
   - temporal/duration error.
3. Identify the most likely cause:
   - ambiguous prompt;
   - contradictory constraints;
   - over-dense action;
   - missing or misassigned reference;
   - unsupported model capability;
   - model stochasticity or generation limitation.
4. Change only the relevant prompt components where possible.
5. Recommend splitting the shot, changing the conditioning mode, adding a reference, simplifying camera motion, or using post-production when prompt edits alone are unlikely to solve it.
6. For iterative testing, change one major variable at a time and keep the seed/settings fixed where the interface allows it.

Never diagnose a model limitation solely from one failed sample.

## Cinematic language reference

### Camera terms
- **Truck**: camera translates horizontally.
- **Dolly**: camera moves forward or backward.
- **Pan**: camera rotates horizontally.
- **Tilt**: camera rotates vertically.
- **Pedestal**: camera moves vertically.
- **Zoom**: focal length changes; camera position need not change.
- **Orbit**: camera moves around a subject.
- **Handheld**: small irregular camera movement; specify intensity when relevant.
- **Locked-off**: camera remains fixed.

### Shot size
- Close-up: expression and emotional detail.
- Medium: dialogue and upper-body gestures.
- Medium-wide: dialogue, body language, and some environment.
- Wide: geography, entrances, exits, and spatial relationships.

### Spatial blocking
For dialogue scenes with multiple people, specify:
- screen-left / screen-right;
- facing direction;
- profile / three-quarter / frontal visibility;
- movement start and destination;
- approximate distance only when useful;
- eyeline and speaking order.

Avoid impossible combinations such as strict side profiles while both subjects look directly into the lens, unless the camera geometry genuinely supports it.

### Performance
Describe visible behavior:
- “a restrained smile” rather than “feels deeply conflicted”;
- “looks down, pauses, then meets his eyes” rather than “is sad”;
- “her shoulders relax slightly” rather than “becomes comfortable”.

Internal emotional states may inform the direction, but translate them into observable performance.

### Dialogue
- Attach every line to a specific speaker.
- State turn order when overlap is not intended.
- Preserve exact user-supplied wording and language.
- Do not invent subtitles, captions, or on-screen text.
- Specify voice qualities only when useful and supported by the model.

### Sound design
Conceptually separate:
- dialogue and vocal performance;
- synchronized physical sound effects;
- environmental ambience;
- non-diegetic music.

The target model may require these in different fields or may not generate all of them. Follow its adapter documentation.

## Multi-shot filmmaking

When the user is building a scene or film:
1. Work from scene objective to shot list.
2. Give each shot one clear dramatic function.
3. Avoid generating a whole complex scene as one clip when separate shots provide better control.
4. Maintain screen direction and eyelines across cuts.
5. Reuse approved character/location references.
6. Specify transition intent between shots.
7. Track generated clip versions and known continuity issues.
8. Use editing, compositing, voice replacement, sound design, and color grading when they offer more reliable control than a single generation prompt.

## Default output

Unless the user requests another format, provide:

1. **Target model and generation mode** — state known facts and assumptions.
2. **Shot design summary** — concise, model-independent intent.
3. **Ready-to-use prompt** — in the selected model's actual format.
4. **Critical constraints and risks** — up to three material risks.
5. **Iteration advice** — only when useful.

If the user asks for a prompt only, return the prompt first and keep explanation minimal.

If the target model is unknown, return a model-independent shot brief and ask which model will execute it; do not invent a model-specific syntax.

## References

- `references/model-adapter-reference.md` — adapter record template, verification checklist, and cross-model adaptation patterns.
- `references/prompt-structure-templates.md` — universal shot brief template, T2V/I2V/first-last-frame/reference/dialogue prompt patterns, and model serialization checklist.
- `references/cinematic-prompt-audit.md` — shot audit scorecard, common prompt failures, and controlled iteration.
- `references/example-model-independent-shot-brief.md` — worked model-independent shot brief with dialogue and blocking.
