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
