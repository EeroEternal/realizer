"""List-price cost estimation, used as a spend guard.

Prices are the official international list prices per second of output video
(https://platform.minimax.io/docs/pricing/overview, read 2026-12-11) plus Sand
AI's real-time price for magi-2
(https://platform.sand.ai/docs/model-pricing/, read 2026-12-11). They are
estimates: the console is the source of truth, and the first 5 input images of
a MiniMax task are free, so a first-frame continuation adds no input cost.
"""

from __future__ import annotations

from .config import Settings
from .world import Shot, ShotPlan

USD_PER_SECOND: dict[str, dict[str, float]] = {
    "MiniMax-H3": {"480P": 0.038, "768P": 0.08, "2K": 0.13},
    "MiniMax-H3-Highspeed": {"480P": 0.04, "768P": 0.06},
    "MiniMax-H3-Lite": {"480P": 0.025, "768P": 0.04},
    "MiniMax-H3-Max": {"480P": 0.05, "768P": 0.08},
    "MiniMax-H3-Max-Turbo": {"480P": 0.025, "768P": 0.04},
    "MiniMax-H3-MG": {"768P": 0.04, "2K": 0.10},
    "MiniMax-H3-NC": {"480P": 0.022, "768P": 0.03},
    # Sand AI real-time price; the offline batch price ($0.05/s) is not used here.
    "magi-2": {"1080p": 0.08},
}

# Flagship models: the first 5 input images of a task are free, the rest are
# billed per image. Extended (third-party) models are not modelled here.
FREE_INPUT_IMAGES = 5
USD_PER_INPUT_IMAGE: dict[str, float] = {
    "MiniMax-H3": 0.04,
    "MiniMax-H3-Highspeed": 0.03,
    "MiniMax-H3-Lite": 0.02,
}

# Statuses that mean a task was actually submitted and may have been billed.
BILLABLE = {"submitted", "running", "ready"}


def _billable(shot: Shot) -> bool:
    """A shot costs money once it has a task id, whatever happened later.

    Failed and superseded shots are counted conservatively: the task may have
    been accepted and billed even though we never used the result.
    """
    return shot.status in BILLABLE or (shot.task_id is not None and shot.status != "planned")


def active_model(settings: Settings) -> str:
    """The model that actually renders, which depends on the provider."""
    if settings.h3_provider == "sand":
        return settings.sand_model
    if settings.h3_provider == "seedance":
        return settings.seedance_model
    return settings.h3_model


def default_resolution(settings: Settings) -> str:
    """The resolution a plan falls back to when it does not name one."""
    if settings.h3_provider == "sand":
        return "1080p"
    if settings.h3_provider == "seedance":
        return "720p"
    return settings.h3_resolution


def usd_per_second(settings: Settings) -> float | None:
    """List price for the active model at its default resolution."""
    prices = USD_PER_SECOND.get(active_model(settings))
    if not prices:
        return None
    return prices.get(default_resolution(settings), min(prices.values()))


def estimate_shot_cost(plan: ShotPlan, settings: Settings) -> float:
    """Estimated USD for one shot at list price (output video only)."""
    if settings.h3_provider not in {"minimax", "sand"}:
        return 0.0
    prices = USD_PER_SECOND.get(active_model(settings))
    if not prices:
        return 0.0
    resolution = plan.resolution or default_resolution(settings)
    price = prices.get(resolution)
    if price is None:
        price = min(prices.values())
    duration = plan.duration or settings.h3_duration
    return round(price * float(duration), 4)


def cost_from_usage(usage: dict | None, settings: Settings, resolution: str | None = None) -> float | None:
    """Cost from the measured `usage` block of a flat task response.

    Only MiniMax reports usage; Sand's Ark response has none, so its cost stays
    a list-price estimate.
    """
    if settings.h3_provider != "minimax" or not usage:
        return None
    prices = USD_PER_SECOND.get(active_model(settings))
    if not prices:
        return None
    price = prices.get(resolution or settings.h3_resolution, min(prices.values()))
    seconds = float(usage.get("output_seconds") or 0)
    images = int(usage.get("input_image_count") or 0)
    per_image = USD_PER_INPUT_IMAGE.get(active_model(settings), 0.0)
    extra_images = max(0, images - FREE_INPUT_IMAGES) if per_image else 0
    return round(seconds * price + extra_images * per_image, 4)


def estimate_session_cost(shots: list[Shot], settings: Settings) -> float:
    """Session cost, preferring measured usage over the list-price estimate."""
    total = 0.0
    for shot in shots:
        if not _billable(shot):
            continue
        if shot.cost_usd is not None:
            total += shot.cost_usd
        else:
            total += estimate_shot_cost(shot.plan, settings)
    return round(total, 4)
