# Cinematic Video Prompt Audit and Debugging

## Shot audit scorecard

Score each item 0 (missing/conflicting), 1 (partially clear), or 2 (clear):

- Generation mode and conditioning references
- Narrative purpose and dramatic beat
- Subject identity and wardrobe
- Spatial blocking and eyelines
- Shot size and composition
- Camera movement and physical coherence
- Chronological action
- Duration feasibility
- Performance and dialogue ownership/order
- Sound design separation
- Ending state and continuity

The score measures prompt clarity, not predicted model quality.

## Mandatory self-review gate

A drafted prompt is never final. Before delivery, re-read the complete output
(the shot brief, `storyboard_prompt`, and the final model prompt) against every
scorecard item and the checks below.

**Blocking (any one means the result does NOT pass; revise and re-audit):**

- Any contradiction inside one field or between fields: camera static vs
  moving; framing vs subject count; left/right written from the frame vs the
  character; light source side vs source position; prop hand/owner/state;
  action order; ending state; duration; sound event or duplicated notification.
- Any impossible instruction: profile + direct-to-camera eyeline, top-down
  handedness error, invalid device gesture/UI, message typed in an impossible
  time, unreadable required screen text.
- Missing, paraphrased, duplicated, or invented beat, dialogue, screen text,
  continuity mode, or reference; undefined/misassigned reference label.
- Duration cannot fit scripts/pauses/action/camera move, or exceeds model
  limits; prompt length/format violates the adapter.
- Output includes extra keys or audit commentary when the caller requested a
  strict schema/JSON.

**Non-blocking:** optional polish, preference for a different lens or beat
emphasis that does not contradict the brief.

**Procedure:**

1. Serialize the complete draft output exactly as it will be returned.
2. Re-read that final serialized text (shot brief, `storyboard_prompt`, and
   final model prompt) from start to finish.
3. Audit every category and record an explicit line in your working notes:
   `[category] PASS` or `[category] FAIL: <concrete defect>`. A category
   without an explicit PASS/FAIL line counts as FAIL (gate incomplete).
   Mechanical scans are required, not optional: enumerate every visible or
   photo/screen character and verify ethnicity/nationality + skin tone is
   explicit in the English prompt; enumerate all left/right phrases and resolve
   them by camera angle; enumerate device/UI actions and check real direction/
   semantics; enumerate all always/never/only rules; trace prop owner/hand/
   state; count dialogue/action against duration; list sound events with one
   cause/moment.
4. Fix causes once and propagate to all dependent fields/sentences; re-
   serialize and restart the gate at the first category.
5. Deliver only after all categories show PASS on the final serialized text.
   If a required fact is missing, choose one conservative consistent
   assumption and state it in rationale/risks.

## Common failures

### Overloaded action
A short clip requests entrances, a complex camera move, turns, dialogue, emotional changes, and a final hold.

Repair: simplify camera movement, remove nonessential actions, extend duration, or split into multiple shots.

### Ambiguous camera movement
“Move sideways to show the profile” does not say whether the camera trucks, pans, or both.

Repair: state translation and rotation separately, or use a locked-off camera if the final composition matters more than the move.

### Impossible composition
The prompt asks for two simultaneous profiles while both people face the lens.

Repair: define the camera axis, body orientation, face visibility, and eyelines consistently.

### Reference mismatch
A subject absent from the opening image is described as already present.

Repair: describe a later entrance and its screen direction.

### Dialogue overlap
Multiple speakers have lines but no order.

Repair: explicitly state speaking turns and pauses.

### Prompt overconstraint
Many repeated “never”, “must not”, and “do not” rules compete with the desired image.

Repair: describe the positive target and retain only critical prohibitions.

### Model-specific syntax leakage
A prompt uses tags or fields from a different model.

Repair: return to the universal shot brief, then serialize using the correct current adapter.

### Unsupported capability
A prompt asks for synchronized speech, multiple reference roles, or a specific camera control that the selected model/interface may not support.

Repair: verify documentation, use a supported workaround, or move the task to post-production.

## Controlled iteration

For A/B testing:
- keep reference assets and generation settings fixed;
- change one major prompt variable at a time;
- compare the same evaluation dimensions;
- retain the best version and record the reason for the change.
