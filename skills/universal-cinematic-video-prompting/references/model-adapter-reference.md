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
