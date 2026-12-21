---
name: video-generation-review-iteration
description: "Review AI video takes against the storyboard and prompt: diagnose identity, action, and visual defects and give concrete prompt or retake fixes. Use after generation or when a take fails QC."
---

# Video Generation Review & Iteration

## Mission

Evaluate an AI-generated video take against its storyboard, shot brief, prompt, references, and continuity constraints. Report what deviated, classify and prioritize defects, identify the most likely cause, and recommend a concrete next action: accept, retake with a new seed, revise the prompt, re-plan/split the shot, fix in post-production, or escalate.

This skill is evidence-first: inspect the actual video frames, not just the prompt or a single thumbnail. Do not claim a defect you did not observe, and do not reject a take for issues that belong to post-production unless the pipeline policy requires it.

## Inputs

- **Storyboard / shot brief**: beat, narrative function, composition, blocking, camera, performance, lighting, sound, duration, end state, continuity mode, dialogue.
- **Prompt(s)**: final model prompt, universal shot brief, reference mapping.
- **Generated video**: file path (inspect the full clip), duration, resolution, fps.
- **References**: first frame, last frame, character/location reference images, previous shot end frame.
- **Technical report**, if available: duration, audio track, exposure/luma, motion score, seam PSNR, decode errors.
- **Acceptance policy**: pass threshold, mandatory technical gate, items excluded from automatic judgment (for example exact small screen text or audio content).
- **Attempt history**: previous attempts, seeds, prompt changes, scores, remaining issues.

## Outputs

1. **Verdict and score** — accept / seed-only retake / prompt revision and retake / re-plan or split shot / post-production fix / escalate.
2. **Execution deviations** — shot intent vs what the clip actually shows, with timecodes/frames.
3. **Character consistency issues** — identity, face, hair, age, body, wardrobe, accessories, voice.
4. **Action errors** — missing, extra, wrong-order, wrong-direction, physically impossible, or incomplete actions.
5. **Visual defects** — anatomy, morphing, warping, flicker, blur, noise, composition, lighting, text artifacts.
6. **Root cause** — prompt ambiguity, contradiction, overload, missing/misassigned reference, wrong mode, model limitation, or stochasticity.
7. **Revision suggestions** — concrete minimal prompt edits (`prompt_feedback`), retake settings, or post-production alternative.
8. **Machine-readable summary** when the caller/pipeline requires it:

```json
{
  "accepted": false,
  "score": 55,
  "issues": ["brief description of each material issue"],
  "needs_prompt_revision": true,
  "prompt_feedback": "specific prompt changes to apply"
}
```

## Workflow

### Phase 1 — Inspect evidence

1. Confirm the video plays/decodes; record duration, resolution, fps, and whether an audio stream exists.
2. Extract frames across the whole clip, not only a pre-made contact sheet:
   - at least 1 frame per second plus exact first and last frames;
   - denser sampling around fast action, cuts, hand interactions, and the claimed ending beat;
   - inspect key frames at full resolution (face, hands, props, text, background geometry).
3. Compare the opening frame with the supplied first frame / reference; compare the last frame with the intended end state and next-shot continuity needs.
4. Check technical metrics: black/corrupted frames, freeze/near-static, exposure, duration mismatch, audio presence, seam continuity (PSNR) for image-conditioned shots.
5. If audio exists and policy allows evaluating it, check sync, speaker ownership, and gross audio/video mismatch. If policy marks audio content out of scope, record it as "not evaluated" rather than a defect.
6. Sample systematically; do not infer motion from three frames.

Quick frame-sampling commands (when shell/ffmpeg is available):

```bash
ffprobe -v error -show_entries format=duration:stream=codec_type,width,height,r_frame_rate,nb_frames -of json clip.mp4
ffmpeg -y -i clip.mp4 -vf "fps=2,scale=480:-1,tile=4x4" contact_2fps.jpg
ffmpeg -y -ss 3.5 -i clip.mp4 -frames:v 1 frame_03.5.jpg
```

### Phase 2 — Compare expected vs observed

Build a compact expected/observed table before judging:

| Dimension | Expected (from brief/prompt) | Observed in clip | Match? |
|---|---|---|---|
| Shot size / composition | | | |
| Subject identity / wardrobe | | | |
| Blocking / screen direction | | | |
| Action sequence / end state | | | |
| Camera movement | | | |
| Lighting / environment | | | |
| Prop state / continuity | | | |
| Duration / pacing | | | |
| Sound / dialogue | | | |

Quote the expected requirement from the brief or prompt in one short phrase; describe the observed frame evidence with timecodes.

### Phase 3 — Score the take

Score across dimensions (0–100 overall is a synthesized judgment, not an average that can hide critical failures):

| Dimension | Weight | What to check |
|---|---|---|
| Technical integrity | gate | decodable, correct duration, no black/corrupt/freeze, audio/seam sanity |
| Brief & story execution | 20 | required beat, action complete and ordered, ending state |
| Composition & framing | 10 | shot size, subject placement, headroom, lens/DOF, readability |
| Camera execution | 10 | move type, direction, speed, stability, endpoint, no extra moves |
| Blocking & spatial continuity | 10 | positions, eyeline, screen direction, 180° axis, reachable start |
| Character identity & wardrobe | 20 | face, hair, age, body, costume, accessories across frames and vs reference |
| Action & motion physics | 15 | natural motion, no foot sliding, teleporting, missing/extra motion |
| Anatomy & visual artifacts | 10 | hands, limbs, faces, morphing, warping, flicker, noise, blur, text |
| Lighting & environment continuity | 5 | source/direction, time, weather, background stability, palette |
| Audio (if in scope) | gate/5 | presence, sync, dialogue ownership, gross mismatch |

Score anchors:

- **90–100** — matches the brief; no material defects; ready to use.
- **75–89** — minor defects only; usable, or a small polish/retake would improve it.
- **60–74** — noticeable defects; acceptable only if noncritical to the scene.
- **40–59** — major deviation from the brief or continuity; revise and retake.
- **0–39** — unusable; wrong subject/action/scene, severe artifacts, or failed technical gate.

Acceptance rules:

- The technical gate is mandatory; if it fails, reject regardless of visual score.
- Any **critical** defect forces rejection regardless of score.
- Accept only when the policy score threshold is met and no critical defect remains.
- Do not reject for out-of-scope post-production items (small unreadable text, unverified audio) when policy excludes them; note them as post-production tasks.

### Phase 4 — Classify defects and severity

For every defect record: category, severity, timecode/frame, observable evidence, likely cause, and proposed fix.

Severity:

- **Critical** — unusable: black/corrupt/frozen clip, wrong scene or subject, missing required action, identity swap, severe morphing, wrong duration, wrong aspect.
- **Major** — clearly visible and breaks meaning or continuity: wardrobe/costume change, wrong camera move, screen-direction flip, extra/missing limb, wrong prop, action out of order, lighting time-of-day contradiction.
- **Minor** — noticeable on inspection, does not break comprehension: slight hand/face artifact, small background instability, subtle expression mismatch.
- **Cosmetic** — polish only; never reject alone.

Categories to evaluate explicitly:

1. **Shot execution deviation** — wrong shot size/angle, missing composition element, wrong lens/DOF, wrong location/time/weather.
2. **Character consistency** — face/identity drift, age change, hair/costume/accessory change or disappearance, body proportion change, voice mismatch, identity swap between characters.
3. **Action errors** — required action omitted, delayed, repeated, reordered, wrong direction, extra unrelated action, wrong object/hand, incomplete ending state, physically impossible motion.
4. **Camera errors** — no movement when requested, wrong movement type/direction, unstable/jittery motion, overshoot, unexpected orbit/zoom, field-of-view jump.
5. **Spatial/blocking continuity** — teleporting, wrong position at start/end, eyeline mismatch, axis flip, crossing the line, scale/geography errors.
6. **Visual defects** — extra/fused limbs or fingers, facial warping, morphing, texture swimming, flicker, banding, blur, noise, compression blocks, garbled text/logos, duplicated subjects.
7. **Technical defects** — failed decode, black/blank frames, freeze, truncation, wrong duration/fps/resolution, missing/desynced audio, seam discontinuity with the first frame.

Detailed cause→fix catalog: `references/review-rubric.md`.

### Phase 5 — Determine the root cause

Before proposing a fix, choose the most likely cause(s) and state evidence for them:

- **Prompt ambiguity** — the prompt did not say what was required, or used vague/abstract wording.
- **Prompt contradiction** — competing camera moves, impossible blocking, conflicting references, over-stuffed duration.
- **Overloaded shot** — too many actions, speakers, characters, camera moves, or beat changes for the duration.
- **Reference issue** — missing identity/location reference; reference roles unassigned or conflicting; first frame does not match the described opening.
- **Mode/conditioning mismatch** — T2V used where I2V/first-frame continuity was needed, or continuity not carried forward.
- **Duration/model limit** — the requested action needs longer than the clip, or the model does not support the feature.
- **Model limitation or stochasticity** — capability gap, or a sound prompt with a bad sample.

Do not label stochasticity until the prompt is clear, consistent, and within model capability. Do not label a model limitation from a single sample.

### Phase 6 — Choose the next action

Use this decision order:

1. **Technical gate failed?** → fix the technical cause (corrupt generation, duration, audio, seam) or escalate; do not prompt-revise for corruption.
2. **Critical or major brief deviation?** → prompt revision, or re-plan/split the shot if the brief itself is impossible in one clip.
3. **Identity/wardrobe/prop continuity drift?** → strengthen references and identity anchors; prefer I2V/reference conditioning; reduce camera/action load; if persistent, split or lock the shot.
4. **Action error?** → rewrite one continuous chronological action; remove extra business; extend or split duration; specify start/end states.
5. **Camera error?** → use one dominant movement; state direction/speed/end frame; simplify or lock off; remove competing moves.
6. **Spatial/blocking error?** → state screen-left/right, facing, eyeline, start/end positions, and axis; simplify blocking.
7. **Visual artifact only, brief otherwise met?** → assess severity; if minor/cosmetic and policy allows, accept; if major, reduce motion/subjects, shorten clip, add a cleaner reference, or switch model.
8. **Out-of-scope text/audio/post items?** → note for post-production; do not force prompt retries if policy excludes them.
9. **Prompt is clear and constraints valid, failure looks random?** → retake with a **new seed**, same prompt.
10. **Same failure after two targeted attempts or no improvement?** → stop prompt-only iteration; split the shot, change conditioning mode, change model, move to post-production, or escalate to the user.

Revision guidance:

- Change **one major variable at a time** (action, camera, reference, duration, or seed) so the cause of improvement is attributable.
- Preserve what worked; do not rewrite the whole prompt for one defect.
- Keep `prompt_feedback` concrete, observable, and minimal — state the target behavior positively and tie it to the defect.
- If the brief itself is impossible (too many beats, unreadable text, precise dialogue lip-sync in an unsupported model), say so and recommend re-planning/post-production rather than looping retakes.

### Phase 7 — Report and log

Default Markdown report structure:

```markdown
## Verdict
Accept / Revise prompt + retake / Seed-only retake / Re-plan shot / Post-production / Escalate

## Score
XX / 100 — threshold: YY; technical gate: pass/fail

## Evidence inspected
- video: path, duration, resolution, fps, audio present
- frames sampled: ...
- references: ...
- technical report: ...

## Defects
| # | Category | Severity | Timecode | Evidence | Likely cause | Fix |
|---|---|---|---|---|---|---|

## What worked (preserve)
- ...

## Root cause
...

## Prompt feedback / next attempt
... (exact concrete edits; whether to change seed or keep it)

## Post-production notes
...

## Machine-readable summary
{ "accepted": ..., "score": ..., "issues": [...], "needs_prompt_revision": ..., "prompt_feedback": ... }
```

Log every attempt: attempt number, seed, prompt version/diff, score, new/resolved defects, decision. When the pipeline only accepts JSON, return the compact five-field object and fold the concrete defect details into `issues`.

## Hard rules

- Inspect the actual video; never fabricate observations from the prompt alone.
- Cite frame evidence/timecodes for material defects.
- Never accept a take whose required beat or ending state is missing.
- Never reject solely for cosmetic or policy-excluded post-production issues.
- Never repeat an identical failed attempt more than twice without changing a variable or escalating.
- Prefer splitting a shot, simplifying the camera/action, or post-production over endlessly lengthening a prompt.
- Keep the user's original dialogue/language intact in any prompt feedback.

## References

- `references/review-rubric.md` — dimension rubric, scoring anchors, defect catalog with causes and fixes, frame inspection checklist.
- `references/iteration-playbook.md` — decision tree, prompt-revision patterns by defect, A/B protocol, attempt log template.
