# Review Rubric and Defect Catalog

## 1. Inspection checklist

### Technical

- Video decodes cleanly; no black/blank/corrupted frames.
- Duration matches the requested/planned duration within tolerance.
- Resolution, aspect ratio, and fps match the pipeline requirement.
- Motion present when required; no unintended near-static clip (static allowed only for intentional locked-off inserts).
- Audio stream exists when required; duration/sync within tolerance.
- Image-conditioned shots: opening frame matches the supplied first frame; seam continuity is acceptable (check PSNR/visual jump).
- Last frame is usable as the next shot's start frame.

### Visual and performance

- Shot size, angle, subject placement, headroom/lead room match the brief.
- Face, hair, age, body, costume, accessories consistent across the clip and with references.
- All required characters present; no extra, duplicated, or missing character.
- Required actions present, complete, in order, and in the right direction; no extra action.
- Start and end states match the brief; end state supports next-shot continuity.
- Camera movement type, direction, speed, and endpoint match; no unwanted movement.
- Eyelines, screen direction, positions, and axis consistent with the previous/next shot.
- Prop state (hand, open/closed, wet/dry, damage) matches.
- Hands, fingers, limbs, faces, teeth, ears anatomically plausible throughout.
- No morphing, texture swimming, warping, teleporting, foot sliding, or body-part merging.
- Background stable and continuous; no flicker, popping, drifting set, or impossible geometry.
- Lighting source/direction, time of day, weather, color palette consistent.
- Text/logos/signs not garbled if visible (or explicitly out of scope).
- Audio/dialogue/lip-sync in scope items.

## 2. Scoring anchors by dimension

### Brief & story execution (20)
- 18–20: every required beat, action, and end state is present and clear.
- 12–17: core beat present; one minor action nuance missing or slightly late.
- 6–11: significant part of the action missing, reordered, or wrong; ending state wrong.
- 0–5: wrong beat or shot purpose not delivered.

### Character identity & wardrobe (20)
- 18–20: matches reference consistently in every sampled frame.
- 12–17: recognizable; minor detail drift (hair strand, accessory detail) not affecting continuity.
- 6–11: noticeable costume/hair/face change or mismatch during the clip.
- 0–5: identity swap, wrong character, severe face morph or age change.

### Action & motion physics (15)
- 13–15: natural, continuous, physically plausible, correct direction and timing.
- 9–12: mostly natural; minor stiffness or slight timing miss.
- 5–8: clear physics error, sliding, wrong direction, or partial action.
- 0–4: action absent, impossible, or unrelated to brief.

### Composition & framing (10)
- 9–10: matches shot size/composition, readable subject, correct lens feel.
- 6–8: close, with a noticeable framing deviation.
- 3–5: wrong shot size or composition element missing.
- 0–2: subject cut off/unreadable or wrong framing.

### Camera execution (10)
- 9–10: intended movement, direction, speed, endpoint; stable.
- 6–8: approximate movement with slight deviation.
- 3–5: wrong movement type/direction or distracting instability.
- 0–2: movement absent, chaotic, or contradicts brief.

### Blocking & spatial continuity (10)
- 9–10: positions, eyelines, screen direction, axis correct and continuous.
- 6–8: minor position/timing mismatch, continuity still readable.
- 3–5: axis flip, eyeline mismatch, or wrong position/side.
- 0–2: geography broken; teleporting or impossible blocking.

### Anatomy & visual artifacts (10)
- 9–10: clean; no distracting artifacts.
- 6–8: minor artifact on close inspection only.
- 3–5: obvious hand/face/warping/flicker artifact.
- 0–2: severe deformation, duplicated/fused body parts, unusable image.

### Lighting & environment continuity (5)
- 5: matches source, direction, time, weather, palette, and background.
- 3–4: minor deviation.
- 1–2: clear lighting/time/weather contradiction or unstable background.
- 0: wrong environment/time or unreadable lighting.

### Audio (if in scope; gate/5)
- Presence and sync; speaker ownership; no missing/truncated audio; gross mismatch.
- If policy excludes audio content, record "not evaluated" and do not deduct.

## 3. Defect catalog: cause → fix

| Defect | Likely cause | Prompt/revision fix | Other options |
|---|---|---|---|
| Identity/face drift | no reference; conflicting description; long clip; heavy motion | use identity reference/I2V; add concise stable identity anchors; reduce camera/action | split shot; lock off; choose model with stronger identity controls |
| Wardrobe/hair change | wardrobe not restated; low reference priority; long motion | restate exact costume/accessories per clip; assign wardrobe reference role | use reference conditioning; cut around change |
| Wrong action order / omitted action | overloaded timeline; ambiguous verbs; too short duration | write one chronological action with verbs; remove extra business; extend or split duration | split into two shots |
| Extra/irrelevant action | vague action or model improvisation | state exact action and end state; state "only" the required action; simplify scene | shorten clip; lock camera |
| Wrong action direction | direction not specified | state direction (left-to-right, toward/away camera); tie to screen geography | flip shot / adjust blocking |
| Extra/missing limbs, fused fingers | hands busy; multiple characters; complex object handling | keep hands still or out of key action; avoid small props; reduce characters | use insert/cutaway; post fix |
| Foot sliding / floating motion | movement path vague; camera tracking mismatch | specify path, ground contact, speed; reduce walking distance | use cut or static framing |
| Camera absent/wrong/chaotic | conflicting or vague camera clause | one dominant move; state type, direction, speed, endpoint; remove competing moves | lock off; use static insert |
| Framing/size mismatch | shot size omitted; subject too far | lead with shot size, subject placement, lens/DOF, aspect | adjust composition reference |
| Screen-direction/axis flip | side/facing not specified; missing previous frame | state screen-left/right and facing; supply previous last frame; keep 180° side | insert cutaway; re-shoot both sides |
| Start frame mismatch | prompt/description contradicts reference | align first-frame description with reference; remove absent subjects; describe later entrance | use I2V instead of T2V; regenerate keyframe |
| End state wrong/unusable | ending not specified | state final composition/pose/prop state; make it reachable from start | split action across shots |
| Background warping/texture swimming | heavy camera motion; complex geometry | reduce camera travel; simplify background; specify stable horizon/vanishing point | shorter duration; locked-off |
| Flicker/blur/noise | model/quality/duration; fast motion | simplify motion, reduce duration, avoid fast pans | higher-quality mode/model; post denoise |
| Garbled text/logos | model cannot render text reliably | remove readability requirement; keep text out of focus/minimize | post-production overlay |
| Lip-sync/dialogue mismatch | unsupported feature or ambiguous speaker | only request if supported; explicit speaker/turn order and short line | dub/ADR; off-screen dialogue; post lip-sync |
| Missing/desynced audio | unsupported or separate track | verify audio capability; separate fields per model | add audio in post |
| Seam jump/PSNR low | first frame not respected; mode mismatch | anchor identity/composition to first frame; use I2V; reduce initial motion | regenerate first frame; cut on action |
| Wrong duration/truncation | model limit or excess action | fit action to duration; split shot; verify model limits | trim/extend in post |
| Near-static drift | no camera or subject motion specified | state explicit subject motion and camera behavior | mark as intentional static insert if appropriate |

## 4. Severity examples

- **Critical**: wrong character, missing required beat, black/frozen clip, severe face/body morph across the whole clip, wrong location/time, unfinishable ending state.
- **Major**: costume changes mid-clip, screen-direction flip, hand absent/fused, required action reversed, camera does opposite move, obvious background collapse.
- **Minor**: brief finger glitch, one-frame flicker, slight expression difference, small background object drift.
- **Cosmetic**: grain difference, tiny color shift, imperceptible micro-timing.

## 5. Acceptance checklist

- [ ] Technical gate passed (mandatory).
- [ ] No critical defects.
- [ ] Required beat, action order, and ending state present.
- [ ] Identity/wardrobe/prop continuity acceptable.
- [ ] Screen direction/eyeline/axis consistent.
- [ ] Score meets policy threshold.
- [ ] Out-of-scope items recorded as post-production notes, not hidden defects.
- [ ] Decision and evidence recorded in attempt log.
