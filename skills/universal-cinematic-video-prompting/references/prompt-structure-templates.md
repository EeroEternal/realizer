# Prompt Structure Templates

These are model-independent scaffolds. Always serialize into the selected model's current documented format; use `h3-prompt-writing` for MiniMax H3-family syntax.

## 1. Universal shot brief (working step)

```markdown
Shot intent:
Reference mapping:
Subjects and identity:
Setting and lighting:
Composition and blocking:
Camera (translation / rotation / zoom / focus):
Action timeline (start → middle → end):
Performance and dialogue:
Sound (dialogue / SFX / ambience / music):
Ending state:
Continuity constraints:
Duration:
```

## 2. Text-to-video scaffold

```
[Shot size and framing], [angle, lens, depth of field].
[Subject: identity, wardrobe, distinguishing details] [continuous action in chronological order].
[Setting: location, time, weather, key background elements].
[Lighting: source, direction, quality, color palette].
[One dominant camera movement with direction, speed, and endpoint].
[Style: film look, texture, grade, aspect ratio].
[Audio: ambience, synchronized SFX, dialogue with speaker, music].
```

Example:

> Medium close-up, eye-level, 50mm, shallow depth of field. A woman in a damp grey trench coat lifts a folded letter and reads it, her fingers beginning to tremble. A small rented room at night, rain running down the window behind her, warm desk lamp on the left, cool blue window light on the right. Slow dolly-in one step over seven seconds, ending on her face. Cinematic 35mm film look, soft grain, muted teal-and-amber palette. Rain on glass, paper rustle, distant traffic; no music.

## 3. Image-to-video scaffold

Do not re-describe the still. Anchor what stays fixed, then describe motion and change.

```
Starting from the provided image / <Picture 1>:
[Subject] [specific motion or change], while [identity/wardrobe/background anchors stay unchanged].
[Secondary motion: hair, fabric, rain, smoke, light shift].
[Camera behavior: locked-off, slow push, pan, orbit; direction and endpoint].
[Optional new event entering frame and where it comes from].
[Audio, if supported].
```

Example:

> Starting from the provided image: the woman lowers her eyes to the letter and her jaw tightens; her hands begin to tremble slightly. Rain streaks continue down the window, lamp light stays warm on the left. Locked-off camera with a very slow push-in toward her face. Quiet rain ambience and paper rustle.

Rules:

- Put the conditioning reference first and state what must remain unchanged.
- Describe only what moves, changes, or enters/leaves; avoid re-inventing the scene.
- Keep motion simple enough for the clip duration.

## 4. First-and-last-frame scaffold

```
Opening frame shows: [state A]. Ending frame shows: [state B].
Continuous action from A to B: [chronological bridge].
Subject continuity: [identity/wardrobe/prop anchors that must not change].
Camera: [movement that can plausibly carry A to B].
Lighting/time continuity: [what stays constant; any motivated change].
```

Rules: both endpoints are hard constraints; design a causally plausible middle; do not describe them as two unrelated stills.

## 5. Multi-reference scaffold

```
Reference roles:
- <ref 1>: identity of [character] (face, hair, build)
- <ref 2>: wardrobe / costume for [character]
- <ref 3>: location layout and lighting
- <ref 4>: composition or camera-motion reference
Conflict rule: [which reference wins for which attribute].

Shot: [size/framing]. [Subject] [action]. [Camera]. [Lighting]. [Sound].
```

Assign one clear responsibility per reference. Never use an undefined reference label.

## 6. Dialogue and sound scaffold

```
Speaker order:
1. [Speaker A], [voice quality if useful]: "[exact line]"
   [visible action / expression during the line]
2. [pause or reaction beat]
3. [Speaker B]: "[exact line]"
Sound: [room tone / ambience]; [synchronized SFX tied to visible action]; [music: none / description].
```

Rules: attach every line to a speaker; preserve exact wording and language; mark pauses and reactions; don't require subtitles or readable on-screen text unless the pipeline supports it.

## 7. Camera-motion clause checklist

Write the camera clause so it cannot be read as two conflicting moves:

- **One dominant move**: static, pan, tilt, truck, dolly, pedestal, crane, orbit, zoom, focus pull, handheld.
- **Direction and endpoint**: "slow dolly-in toward her face, ending in close-up".
- **Separate mechanisms**: "camera trucks left while keeping the subject centered" (translation) vs "camera pans left" (rotation) vs "lens zooms in" (focal length).
- **Speed/feel**: slow, steady, gradual ease; avoid stacking fast + slow + orbit + zoom.
- **What stays fixed**: "horizon level, subject in right third".

## 8. Model serialization checklist

Before emitting the final prompt:

- [ ] Target model, version, and interface identified.
- [ ] Current official syntax/conventions verified (or limitation stated).
- [ ] Generation mode correct: T2V / I2V / first-last / reference / video-to-video.
- [ ] Every reference label defined and used consistently.
- [ ] Prompt ordering follows the model's guidance (camera-first vs camera-last, etc.).
- [ ] Duration, aspect ratio, resolution within model limits.
- [ ] Audio/dialogue only requested if supported; otherwise moved to post-production.
- [ ] No syntax leaked from another model family.
- [ ] Prompt length within limit; no unresolved placeholders.
- [ ] Critical constraints present; noncritical details left flexible.
