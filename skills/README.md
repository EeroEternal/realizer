# Bundled prompt-writing skills

These skills are installed into `.opencode/skills/` when the Realizer agent
director starts (`REALIZER_DIRECTOR=agent`).

| Skill | Source | Notes |
|---|---|---|
| `h3-prompt-writing` | [MiniMax-AI/MiniMax-H3 `skills/h3-prompt-writing`](https://github.com/MiniMax-AI/MiniMax-H3/tree/main/skills/h3-prompt-writing) | H3-native prompt structure (`integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`), plus `references/base-en.txt` and `references/ref-en.txt`. |
| `universal-cinematic-video-prompting` | User-provided attachment | Model-agnostic cinematic shot design, model-adapter reference, prompt audit and example shot brief. |
| `seedance-2-6-flash` | User-provided attachment | Doubao Seedance 2.6 Flash prompt engineering: task classification, multimodal reference roles, first/last frame, continuity, sound, limits and review. Installed automatically when `REALIZER_H3_PROVIDER=seedance`; the H3 skill is not installed in that mode. |
| `cinematic-image-prompt` | Adapted from [zy-cinematic-realism](https://github.com/popopo-99/zy-cinematic-realism) | Model-neutral cinematic image prompt method: story moment, witness camera, spatial layers, motivated light, material truth, reference roles and continuity. Installed whenever an image model is configured. |
| `seedream-prompt` | Seedream prompt guidance, adapted for Realizer | Seedream 5.0/5.5 image prompt rules: natural language, reference roles, exact quoted text, locked edit regions and one-change-at-a-time repair. Installed when the configured image model is Seedream. |

`h3-prompt-writing` is the portable prompt-writing skill from the H3
repository; the repository's other eight skills are MiniMax Hub style skills and
are not required by this project.

Realizer's `opencode.json` configures the `tokenhub` provider. The API key is
read from the `REALIZER_LLM_API_KEY` environment variable at call time.
