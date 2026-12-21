# Iteration Playbook

## 1. Decision tree

```
Technical gate failed?
├─ yes → fix technical cause (decode, duration, audio, seam) or escalate. Do not loop prompt edits.
└─ no
   Required beat / action / ending state missing or wrong?
   ├─ yes
   │  ├─ impossible within clip/duration/model? → split shot / re-plan
   │  └─ prompt unclear/overloaded? → revise prompt (simplify to one action, state end state, adjust duration)
   └─ no
      Identity / wardrobe / prop / spatial continuity issue?
      ├─ yes → strengthen references + anchors, prefer I2V/ref mode, reduce load; persistent → split/lock/post
      └─ no
         Camera or framing issue?
         ├─ yes → one move with direction/speed/endpoint; state shot size/composition
         └─ no
            Visual artifact only?
            ├─ minor/cosmetic and policy allows → accept
            └─ major → reduce motion/characters, shorten clip, change reference/quality/model
               Prompt valid, same failure likely random?
               ├─ yes → same prompt, NEW seed
               └─ no → targeted prompt revision, one variable
                  After 2 attempts with no improvement? → split, change mode/model, post-production, or escalate
```

## 2. Prompt revision patterns

### Identity / wardrobe lock
- Add a concise identity anchor: hair, face shape, age, build, signature clothing/accessory.
- Use the reference image/first frame as identity source; reference it explicitly in the model's syntax.
- Remove conflicting wardrobe words; keep one costume description.
- Reduce moving camera and number of simultaneous actions.

### Action simplification
- Replace multi-step action with one continuous verb chain: "sets the cup down, turns toward the window, stops".
- Delete background business and extra character actions.
- State start state, end state, and which hand/object moves.
- If still over-dense, split into two shots or extend duration within the model's limit.

### Camera correction
- Keep one dominant move; state translation vs rotation vs zoom separately.
- Add direction, speed, and terminal composition: "slow dolly-in, ending in a medium close-up".
- Remove competing phrases (e.g., orbit + zoom + pan).
- If composition matters more than motion, switch to locked-off.

### Blocking and spatial correction
- Write explicit screen-left/right, facing direction, eyeline, and start/end positions.
- Keep both characters on the same side of the axis; reference previous end frame when continuing.
- Simplify blocking to one movement path per shot.

### Duration and split
- Use realistic timing: camera move + action + settle + dialogue/pause.
- If requirement exceeds clip length, split at a natural change (speaker change, reveal, movement).
- Use a cutaway or insert to bridge time instead of compressing action.

### Reference and continuity correction
- Assign each reference exactly one role; resolve conflicts explicitly.
- Ensure the first-frame description matches what is actually visible; describe later entrances rather than claiming presence.
- For `continue_previous` / `from_shot`, start from the previous end state and repeat critical continuity facts.
- Use I2V when continuity is required; do not rely on T2V to remember previous clips.

### Negative constraints
- Prefer describing the desired positive target.
- Keep at most a few critical prohibitions; repeated "never/do not" lists often compete with the target image.
- Move unsupported or out-of-scope requirements (readable text, exact lip-sync) to post-production.

## 3. Controlled A/B protocol

- Change **one** major variable per attempt: action, camera, reference, duration, or seed.
- Testing a prompt change: keep seed and settings fixed where the interface allows, so the change is attributable.
- Testing stochasticity: keep the prompt fixed and change only the seed.
- Compare the same rubric dimensions and sampled frames across attempts.
- Keep the best take and record why the previous one was rejected.
- Roll back a change that lowers the score or introduces new critical/major defects.
- Stop rules:
  - accept when technical gate + threshold + no critical defect;
  - after at most 2 targeted prompt revisions with no improvement, change strategy (split, re-plan, mode/model, post-production) or escalate;
  - never run unbounded identical retries.

## 4. Attempt log template

| Attempt | Seed | Prompt version / change | Technical | Score | New defects | Resolved defects | Decision |
|---|---|---|---|---|---|---|---|
| 1 | 1101 | baseline | pass | 55 | action reversed; hand warp | — | revise prompt |
| 2 | 1101 | simplified action, explicit end state | pass | 78 | minor finger blur | action reversed | accept / polish |

Prompt change notes:

- Keep a one-line rationale per change tied to evidence.
- Preserve accepted elements verbatim (composition, lighting, wardrobe) when revising other components.

## 5. Escalation report

When stopping without acceptance, provide:

- best take path and its score;
- remaining critical/major defects with timecodes;
- attempts made and changes tested;
- why prompt iteration is unlikely to solve it (model capability, duration limit, brief impossible as written);
- recommended alternative: split shot, change conditioning mode, change model, composite/post-production, or revise the storyboard.
