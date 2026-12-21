# Coverage and Continuity Quick Reference

## Shot functions

| Function | Typical size | Purpose | Watch out for |
|---|---|---|---|
| Establish | EWS / WS | place, time, scale, geography | avoid empty travel; give the shot a change or reveal |
| Orient / master | WS / MWS | spatial relationship of characters to space | keep entrances/exits and key objects visible |
| Advance action | MS / MWS | visible action or movement | one action per shot; no competing business |
| Cover dialogue | MS / MCU / OTS | speaker, listener, power balance | cut on speaker change or reaction, not mechanically |
| Reveal | CU / Insert | new information: letter, phone, wound, object | place the object clearly; avoid unreadable text |
| Reaction | MCU / CU | emotional response to previous shot | time it after the cause; give a held beat |
| Insert / cutaway | ECU / CU | detail, emphasis, time bridge | locked-off is acceptable here (`allow_static`) |
| Transition | any | time/place change, match cut | match shape, motion, color, or sound when intended |
| Payoff | WS / CU | resolve setup or emotional arc | do not add new information here |

## Coverage rhythm

- New scene: establish/orient before close detail, unless a deliberate cold open.
- Dialogue: alternate speaker coverage with listener reactions; do not use identical framing on both sides unless symmetry is intentional.
- Tension: shorten shot lengths and tighten framing as stakes rise; hold longer for aftermath.
- Action: wider/clearer for geography, closer/faster for impact; avoid cutting mid-action unless creating a deliberate jolt.
- End of scene: land on the changed state (reaction, object, empty space) rather than explaining it.

## Duration cheat sheet

| Content | Starting duration |
|---|---|
| Locked-off insert / single detail | 3–5s |
| Simple gesture or turn | 2–4s |
| Short line of dialogue | 3–5s + pause |
| Two-line exchange | 6–10s |
| Slow push / pull | 4–8s |
| Orbit / crane / complex blocking | 6–10s |
| Emotional hold | 2–4s |

These are starting points. If the action plus camera plus dialogue cannot fit, split the shot.

## Continuity failure modes

| Failure | Symptom | Prevention |
|---|---|---|
| Axis flip | character jumps from frame-left to frame-right across the cut | lock the line of action; state screen-left/right and facing in every card |
| Eyeline mismatch | looks up-left, next shot looks down-right | record eyeline direction and height in the ledger |
| Jump cut | same framing and subject with no meaningful change | change angle ≥30°, size, or subject; or insert a cutaway |
| Action reset | hand is down at end of shot 1, already up at start of shot 2 | write `end_state` and start the next card from it |
| Prop teleport | cup switches hand or disappears | record prop hand and state per shot |
| Costume/weather drift | coat disappears, rain stops, night becomes dusk | restate in each card; supply references |
| Unreachable start | `continue_previous` shot starts somewhere the previous end frame cannot support | verify end state → start state pairing |
| Model memory assumption | video model forgets character detail between clips | repeat critical traits or use references/first frames |
| Time-of-day drift | background lighting contradicts scene time | lock light source, direction, and palette in the bible |
| Frame/character side mix-up | "lamp frame-left" + "cold light on her left shoulder" in the same frontal shot; top-down left/right contradicts handedness | label every side as 画面左/右 or 人物左/右 and convert using that shot's camera position |
| Prop/device provenance gap | a photo from someone else's phone, or a message from nowhere, appears on the protagonist's phone | state owner, how it got there, which app/UI, sender/recipient, and hand/state in every shot |
| Impossible UI/gesture | chat message shown inside a gallery; swipe down switches apps; scroll lands on a detail page; message typed in <1 s | describe a physically valid gesture and realistic timing; tap to open a detail page; verify app UI |
| Duplicate sound event | notification tone repeats for the same already-delivered message | tie each sound event to one cause and one moment |
| Note vs action conflict | notes say "phone always in right hand" but a shot uses both hands for paper | treat notes as hard constraints or revise the note globally during self-review |
| Summary vs content conflict | logline says "只说了「没什么」" while dialogue has four lines | derive logline from the final shot list, not vice versa |
| Missing ethnicity anchor | secondary/photo-only characters have no ethnicity or skin tone; English video prompts default them to Western faces | every character's `appearance` starts with ethnicity/nationality + skin tone (including photo-only/voice-only); carry it into every shot description |

## Self-review gate (storyboard)

Run the gate on the **final serialized output**, after drafting and again after
every repair. It is not complete unless every category has an explicit PASS/
FAIL line in your working notes; a missing line counts as FAIL. Return only
when all categories PASS.

1. Serialize the complete output exactly as it will be returned, then re-read
   that final text from start to finish.
2. Category 1 — schema and faithfulness: no invented facts, exact dialogue/
   `screen_text`, valid ids and `from_shot`; **every** character entry states
   ethnicity/nationality and skin tone in `appearance` (no blank or lead-only
   ethnicity).
3. Category 2 — story/field consistency: `beat` ↔ `shot_design` ↔
   `prompt_brief`, notes ↔ actions, `objects` ↔ hands/holders, `style` ↔
   camera moves, `location` ↔ lighting side, `logline` ↔ actual events.
4. Category 3 — geography: for every shot, camera side/height → frame-left/
   right → character's left/right; verify handedness, text orientation,
   eyelines, light direction; enumerate every `左/右/前/后` phrase.
5. Category 4 — props/devices/UI: trace owner, provenance, hand and state at
   every shot boundary; verify app UI and real gesture direction (content
   follows the finger; swipe-down cannot exit an app; a tap opens a detail
   page; typing takes time; one notification per delivery); enumerate every
   `始终/从不/唯一/只/必须/每次` rule and check every shot.
6. Category 5 — continuity/time: `from_shot`/`continue_previous` reachable
   start state, framing claim vs referenced setup, prop/costume/light/weather/
   time, plausible time gaps.
7. Category 6 — duration/sound: count spoken characters or words per second
   plus pauses/reactions/camera moves against duration; list each sound event
   with one cause and moment; no duplicates or impossible sources.
8. Category 7 — lighting/style; Category 8 — handoff flags (`allow_static`,
   risks, no model syntax).
9. If any category fails: list concrete defects, fix the root cause and all
   dependent fields, re-serialize, then restart at step 1.

Blocking = any contradiction, impossibility, missing required beat/line,
unreachable continuity, or unsupported "always/never" violation. Stylistic
preferences are non-blocking.

## AI-generation feasibility flags

Mark these early so the pipeline can route them:

- **Readable text / logos / UI** — usually post-production overlay; avoid requiring exact legibility in generated frames.
- **Complex lip-synced dialogue** — check model support; otherwise plan dubbing or off-screen dialogue.
- **Crowds and multiple interacting characters** — raise identity/morph risk; use background extras and keep performers to one or two.
- **Fast action, stunts, fight choreography** — split into short, clear beats or move to live action/post.
- **Hands manipulating small objects** — minimize finger detail or use inserts and cutaways.
- **Large camera moves with complex blocking** — reduce to one dominant move or lock off.
- **Identity-critical close-ups** — require a reference image or a continuity frame; do not rely on text description alone.
- **Silent / still shots** — permitted only as intentional locked-off inserts; flag `allow_static`.
