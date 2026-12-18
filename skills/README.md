# Bundled prompt-writing skills

These skills are installed into `.opencode/skills/` when the Realizer agent
director starts (`REALIZER_DIRECTOR=agent`).

| Skill | Source | Notes |
|---|---|---|
| `h3-prompt-writing` | [MiniMax-AI/MiniMax-H3 `skills/h3-prompt-writing`](https://github.com/MiniMax-AI/MiniMax-H3/tree/main/skills/h3-prompt-writing) | H3-native prompt structure (`integrated_multimodal_description`, `overall_soundscape`, `non_diegetic_music`), plus `references/base-en.txt` and `references/ref-en.txt`. |
| `universal-cinematic-video-prompting` | User-provided attachment | Model-agnostic cinematic shot design, model-adapter reference, prompt audit and example shot brief. |

`h3-prompt-writing` is the portable prompt-writing skill from the H3
repository; the repository's other eight skills are MiniMax Hub style skills and
are not required by this project.

Realizer's `opencode.json` configures the `tokenhub` provider. The API key is
read from the `REALIZER_LLM_API_KEY` environment variable at call time.
