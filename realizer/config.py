"""Environment-driven settings for Realizer.

Every knob is read from the environment so the same code runs against the
official MiniMax H3 API, a self-hosted H3 gateway, or the offline mock.
"""

from __future__ import annotations

import os
from pathlib import Path

from pydantic import BaseModel, Field


def _env(*names: str, default: str = "") -> str:
    for name in names:
        value = os.environ.get(name)
        if value:
            return value
    return default


def _env_float(name: str, default: float) -> float:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return float(raw)
    except ValueError:
        return default


def _env_int(name: str, default: int) -> int:
    raw = os.environ.get(name)
    if not raw:
        return default
    try:
        return int(raw)
    except ValueError:
        return default


def _env_bool(name: str, default: bool) -> bool:
    raw = os.environ.get(name)
    if raw is None:
        return default
    return raw.strip().lower() in {"1", "true", "yes", "on"}


class Settings(BaseModel):
    """Runtime configuration. See `.env.example` for the variable names."""

    # --- H3 realizer -------------------------------------------------------
    h3_provider: str = Field(default="minimax", description="minimax | sand | omni | seedance | mock")
    h3_api_key: str = ""
    h3_base_url: str = "https://api.minimax.cn/v2"
    h3_model: str = "MiniMax-H3"
    h3_resolution: str = "768P"
    h3_ratio: str = "16:9"
    h3_duration: int = 6
    # Upper bound for a single shot, applied after the model's own limit.
    # Keeps a long session from being eaten by a few 15-second clips.
    h3_max_duration: int = 15
    h3_poll_interval: float = 3.0
    h3_poll_timeout: float = 900.0
    # Backoff base for retrying free calls (query / download).
    h3_retry_delay: float = 2.0
    h3_aigc_watermark: bool = False
    h3_audio: bool = True
    h3_prompt_expansion: str = ""
    # "task" nests the task in query responses; "flat" returns task fields at
    # the top level and includes `usage` (measured seconds and image counts),
    # which is what turns the cost estimate into a measured figure.
    h3_response_format: str = "flat"

    # --- Sand AI (Ark-compatible endpoint) ---------------------------------
    # Same content[] + role shape as H3, different paths and field names.
    sand_api_key: str = ""
    sand_base_url: str = "https://api.sand.ai/compatible/ark/api/v3"
    sand_model: str = "magi-2"
    # The docs ask for one poll every 10 s per generation.
    sand_poll_interval: float = 10.0
    # Only sent when true; the endpoint rejects unknown create fields.
    sand_enhance_prompt: bool = False

    # --- TokenHub Seedance 2.6 Flash ---------------------------------------
    # TokenHub's Ark-compatible durable task API. The image/video model uses
    # the same TokenHub account key as the LLM; a dedicated key can override.
    seedance_api_key: str = ""
    seedance_base_url: str = "https://ai-tokenhub.com/api/v3"
    seedance_model: str = "doubao-seedance-2-6-flash-261215"
    seedance_poll_interval: float = 10.0
    seedance_generate_audio: bool = True
    seedance_watermark: bool = False

    # --- Local vLLM-Omni H3 endpoint ----------------------------------------
    omni_base_url: str = "http://127.0.0.1:8003"
    omni_steps: int = 4
    omni_flow_shift: float = 6.0

    # --- Director LLM (OpenAI-compatible chat completions) -----------------
    director: str = Field(default="auto", description="auto | agent | llm | rule")
    llm_base_url: str = "https://api.openai.com/v1"
    llm_api_key: str = ""
    llm_model: str = "gpt-4o-mini"
    llm_timeout: float = 60.0
    # MiniMax M-series thinking depth (low/medium/high/xhigh/max). Empty means
    # do not send the field.
    llm_reasoning_effort: str = ""
    # Send the previous clip's last frame to the director so it can correct a
    # text state that has drifted away from the picture.
    llm_vision: bool = True
    studio_vision_model: str = "realizer-vision"
    studio_vision_schema: bool = False
    # After each clip, ask the director whether the new frame contradicts the
    # recorded world state. Runs in the background; LLM tokens only.
    llm_drift_check: bool = True

    # --- Agent Director (external CLI runtime) -----------------------------
    # Which agent runtime drives the LLM director: ``opencode`` or ``command``.
    agent_type: str = Field(
        default="opencode", description="external agent runtime: opencode | command"
    )
    # Agent profile passed to the runtime (OpenCode --agent / generated agent id).
    agent_profile: str = "director"
    # Model id in provider/model form, e.g. ``tokenhub/deepseek-v4-1-flash-261214``.
    # Empty lets the runtime/agent config pick its own default.
    agent_model: str = ""
    # CLI executable for the runtime (name on PATH or an absolute path).
    agent_cli: str = "opencode"
    # Working directory the agent CLI runs in. Empty means the repository root,
    # so project-local opencode.json, .opencode/agents and .opencode/skills load.
    agent_workdir: str = ""
    agent_timeout: float = 300.0
    # Maximum agent/tool steps for one OpenCode turn.
    agent_steps: int = 64
    # OpenCode private server for each call instead of the shared background service.
    agent_standalone: bool = True
    # Comma-separated skills installed into the runtime on director startup.
    agent_skills: str = "h3-prompt-writing,universal-cinematic-video-prompting"
    # Shell command template for REALIZER_AGENT_TYPE=command. Placeholders:
    # {prompt_file} {system_file} {model} {agent} {files}
    agent_command: str = ""
    # Optional label for the image-generation model advertised in the system
    # prompt. Empty means the vision-capable agent LLM is the image model.
    image_model: str = ""

    # --- Seedream image generation (actor reference views) -----------------
    # TokenHub serves Seedream under /api/v3; the key falls back to the LLM key.
    image_base_url: str = "https://ai-tokenhub.com/api/v3"
    image_api_key: str = ""
    image_size: str = "2K"
    auto_generate_references: bool = True

    # --- Storage / loop ----------------------------------------------------
    data_dir: str = "data"
    # One in-flight generation per session: the next shot must be planned from
    # the finished clip's last frame, so parallel shots would break continuity.
    max_pending_shots: int = 1
    # Optional hard cap on estimated list-price spend per session, in USD.
    # 0 disables the guard.
    budget_usd: float = 0.0
    # Continuity probe: warn when a clip's first frame scores below this PSNR
    # against the frame it was supposed to continue from. Measured seams sit at
    # 31-37 dB and a hard cut lands near 10-15 dB, so 25 dB catches subtle
    # drift without false alarms.
    seam_psnr_warn: float = 25.0

    @classmethod
    def from_env(cls) -> Settings:
        try:  # optional: lets a local .env work without exporting anything
            from dotenv import load_dotenv

            load_dotenv()
        except ImportError:
            pass
        return cls(
            h3_provider=_env("REALIZER_H3_PROVIDER", default="minimax"),
            h3_api_key=_env("REALIZER_H3_API_KEY", "MINIMAX_API_KEY"),
            h3_base_url=_env(
                "REALIZER_H3_BASE_URL", default="https://api.minimax.cn/v2"
            ),
            h3_model=_env("REALIZER_H3_MODEL", default="MiniMax-H3"),
            h3_resolution=_env("REALIZER_H3_RESOLUTION", default="768P"),
            h3_ratio=_env("REALIZER_H3_RATIO", default="16:9"),
            h3_duration=_env_int("REALIZER_H3_DURATION", 6),
            h3_max_duration=_env_int("REALIZER_H3_MAX_DURATION", 15),
            h3_poll_interval=_env_float("REALIZER_H3_POLL_INTERVAL", 3.0),
            h3_poll_timeout=_env_float("REALIZER_H3_POLL_TIMEOUT", 900.0),
            h3_retry_delay=_env_float("REALIZER_H3_RETRY_DELAY", 2.0),
            h3_aigc_watermark=_env_bool("REALIZER_H3_AIGC_WATERMARK", False),
            h3_audio=_env_bool("REALIZER_H3_AUDIO", True),
            h3_prompt_expansion=_env("REALIZER_H3_PROMPT_EXPANSION"),
            h3_response_format=_env("REALIZER_H3_RESPONSE_FORMAT", default="flat"),
            sand_api_key=_env("REALIZER_SAND_API_KEY", "SAND_API_KEY"),
            sand_base_url=_env(
                "REALIZER_SAND_BASE_URL",
                default="https://api.sand.ai/compatible/ark/api/v3",
            ),
            sand_model=_env("REALIZER_SAND_MODEL", default="magi-2"),
            sand_poll_interval=_env_float("REALIZER_SAND_POLL_INTERVAL", 10.0),
            sand_enhance_prompt=_env_bool("REALIZER_SAND_ENHANCE_PROMPT", False),
            seedance_api_key=_env("REALIZER_SEEDANCE_API_KEY", "SEEDANCE_API_KEY"),
            seedance_base_url=_env(
                "REALIZER_SEEDANCE_BASE_URL",
                default="https://ai-tokenhub.com/api/v3",
            ),
            seedance_model=_env(
                "REALIZER_SEEDANCE_MODEL",
                default="doubao-seedance-2-6-flash-261215",
            ),
            seedance_poll_interval=_env_float("REALIZER_SEEDANCE_POLL_INTERVAL", 10.0),
            seedance_generate_audio=_env_bool("REALIZER_SEEDANCE_GENERATE_AUDIO", True),
            seedance_watermark=_env_bool("REALIZER_SEEDANCE_WATERMARK", False),
            omni_base_url=_env("REALIZER_OMNI_BASE_URL", default="http://127.0.0.1:8003"),
            omni_steps=_env_int("REALIZER_OMNI_STEPS", 4),
            omni_flow_shift=_env_float("REALIZER_OMNI_FLOW_SHIFT", 6.0),
            director=_env("REALIZER_DIRECTOR", default="auto"),
            llm_base_url=_env("REALIZER_LLM_BASE_URL", default="https://api.openai.com/v1"),
            llm_api_key=_env("REALIZER_LLM_API_KEY", "OPENAI_API_KEY"),
            llm_model=_env("REALIZER_LLM_MODEL", default="gpt-4o-mini"),
            llm_timeout=_env_float("REALIZER_LLM_TIMEOUT", 60.0),
            llm_reasoning_effort=_env("REALIZER_LLM_REASONING_EFFORT"),
            studio_vision_schema=_env_bool("REALIZER_STUDIO_VISION_SCHEMA", False),
            studio_vision_model=_env("REALIZER_STUDIO_VISION_MODEL", default="realizer-vision"),
            llm_vision=_env_bool("REALIZER_LLM_VISION", True),
            llm_drift_check=_env_bool("REALIZER_LLM_DRIFT_CHECK", True),
            agent_type=_env("REALIZER_AGENT_TYPE", default="opencode"),
            agent_profile=_env("REALIZER_AGENT_PROFILE", default="director"),
            agent_model=_env("REALIZER_AGENT_MODEL"),
            agent_cli=_env("REALIZER_AGENT_CLI", default="opencode"),
            agent_workdir=_env("REALIZER_AGENT_WORKDIR"),
            agent_timeout=_env_float("REALIZER_AGENT_TIMEOUT", 300.0),
            agent_steps=_env_int("REALIZER_AGENT_STEPS", 64),
            agent_standalone=_env_bool("REALIZER_AGENT_STANDALONE", True),
            agent_skills=_env(
                "REALIZER_AGENT_SKILLS",
                default="h3-prompt-writing,universal-cinematic-video-prompting",
            ),
            agent_command=_env("REALIZER_AGENT_COMMAND"),
            image_model=_env("REALIZER_IMAGE_MODEL"),
            image_base_url=_env(
                "REALIZER_IMAGE_BASE_URL", default="https://ai-tokenhub.com/api/v3"
            ),
            image_api_key=_env("REALIZER_IMAGE_API_KEY"),
            image_size=_env("REALIZER_IMAGE_SIZE", default="2K"),
            auto_generate_references=_env_bool("REALIZER_AUTO_GENERATE_REFERENCES", True),
            data_dir=_env("REALIZER_DATA_DIR", default="data"),
            max_pending_shots=_env_int("REALIZER_MAX_PENDING_SHOTS", 1),
            budget_usd=_env_float("REALIZER_BUDGET_USD", 0.0),
            seam_psnr_warn=_env_float("REALIZER_SEAM_PSNR_WARN", 25.0),
        )

    @property
    def data_path(self) -> Path:
        path = Path(self.data_dir)
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def clips_dir(self) -> Path:
        path = self.data_path / "clips"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def frames_dir(self) -> Path:
        path = self.data_path / "frames"
        path.mkdir(parents=True, exist_ok=True)
        return path

    @property
    def db_path(self) -> Path:
        return self.data_path / "realizer.db"
