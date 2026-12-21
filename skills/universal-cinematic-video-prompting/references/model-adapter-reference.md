# Model Adapter Reference

This file is a template and verification checklist. It is not a claim that every listed model supports every feature.

## Adapter record

For each model and version, maintain:

- Model name and exact version.
- Product surface/API/endpoint.
- Official documentation URL and date checked.
- Generation modes: text, image, first/last frame, multi-reference, video reference.
- Input media limits and accepted formats.
- Prompt syntax and section/field requirements.
- Duration, aspect ratio, resolution, and frame-rate constraints.
- Audio generation and dialogue/lip-sync capabilities.
- Negative-prompt support and semantics.
- Character/reference consistency controls.
- Known limitations and observed failure patterns.
- Verified examples.

## Initial model checklist

| Model family | Verify before writing |
|---|---|
| MiniMax H3 | T2VA/I2VA/FL2VA/L2VA/Ref2VA availability, official section syntax, reference markers, audio/dialogue behavior, duration limits |
| Seedance | Current version, image/video references, multi-shot behavior, audio support, prompt conventions, duration limits |
| Google Veo | Current version, image/reference inputs, scene extension or first/last frame features, audio generation, prompt controls |
| OpenAI Sora | Current product/API availability, image/video input support, duration and aspect ratio controls, audio behavior, editing/storyboard features |
| Kling | Current model/version, image-to-video and reference modes, camera controls, audio/dialogue support, duration |
| Wan | Model variant, text/image-to-video workflow, supported resolution/duration, conditioning and audio components |
| Runway | Current model, reference inputs, camera/motion controls, audio support, API/product differences |
| Luma | Current model, reference modes, keyframe support, camera/motion controls, duration and audio |

## Evidence policy

- Prefer official documentation, official API references, and official examples.
- Separate product UI capabilities from API capabilities; they may differ.
- Mark undocumented observations as “empirical” rather than “officially supported”.
- Record the exact version because capabilities change.
- If no current documentation is available, say so and avoid definitive syntax claims.

## Common adaptation patterns

These patterns are widely reported across current video models. Treat them as starting hypotheses, not guarantees; confirm against the model's current official guidance before finalizing a prompt.

| Dimension | Common pattern | What to verify |
|---|---|---|
| Prompt order | Some families lead with cinematography then subject/action/context/style; others build subject/environment/action/lighting/style first and put camera last | Official prompt guide for the exact model/version |
| Camera density | 2–3 camera modifiers and one dominant movement often work better than stacked conflicting moves | Whether the model supports combined moves |
| Motion split | State camera motion and subject motion separately; a prompt that specifies neither often yields near-static drift | Model's motion-control features / camera presets |
| Image-to-video | Describe motion, change, and camera behavior rather than re-describing the still | Whether the model accepts first frame, multiple refs, or last frame |
| Multi-shot in one clip | Some models can follow labeled multi-shot prompts; others blur or skip cuts | Official multi-shot / storyboard support |
| Dialogue & sound | Some models generate synced audio/dialogue natively; others are silent | Audio support for the exact model + interface |
| Negative prompts | Supported by some APIs, ignored or replaced by positive description in others | API field availability and semantics |
| Duration/aspect | Limits vary by model, version, and product surface | Current limits; avoid assuming a UI limit equals API limit |
| Reference roles | Reference-image syntax and semantics differ; roles may be limited | How many refs, what they control, how to label them |

## Prompt ordering notes

- **Camera-first order** (cinematography → subject → action → context → style/ambience → audio) is commonly recommended for models whose guides emphasize cinematic language first. Good when camera and framing drive the shot.
- **Camera-last order** (subject → environment → action → lighting → style → camera movement) is commonly recommended when the model should build the scene before moving through it; useful if camera instructions overwhelm a half-built scene.
- If a take shows the camera move overriding scene content, try moving the camera clause to the end; if framing is ignored, try leading with the camera and shot size.
- Keep one ordering convention per project unless A/B testing order as a single variable.

## Cross-model quick checklist

Before serializing for any model:

1. Mode: T2V, I2V, first/last frame, multi-reference, or video reference?
2. Inputs: how many images/videos, what does each control, what syntax labels them?
3. Prompt structure: required sections/fields, ordering, length limit?
4. Motion: does the model distinguish camera vs subject motion? Presets vs prose?
5. Audio: native audio, dialogue/lip-sync, or silent? Separate fields?
6. Duration/aspect/resolution/fps limits.
7. Negative prompt: accepted, ignored, or unsupported?
8. Consistency controls: reference images, character locks, seeds, extensions?
9. Failure modes observed for this version; mark as empirical.
10. If uncertain: state the assumption and offer the closest supported alternative.
