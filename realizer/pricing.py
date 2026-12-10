"""List-price cost estimation, used as a spend guard.

Prices are the official international list prices per second of output video
(https://platform.minimax.io/docs/pricing/overview, read 2026-12-11). They are
estimates: the console is the source of truth, and the first 5 input images of
a task are free, so a first-frame continuation adds no input cost.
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
}

# Statuses that mean a task was actually submitted and may have been billed.
BILLABLE = {"submitted", "running", "ready"}


def estimate_shot_cost(plan: ShotPlan, settings: Settings) -> float:
    """Estimated USD for one shot at list price (output video only)."""
    if settings.h3_provider != "minimax":
        return 0.0
    prices = USD_PER_SECOND.get(settings.h3_model)
    if not prices:
        return 0.0
    resolution = plan.resolution or settings.h3_resolution
    price = prices.get(resolution)
    if price is None:
        price = min(prices.values())
    duration = plan.duration or settings.h3_duration
    return round(price * float(duration), 4)


def estimate_session_cost(shots: list[Shot], settings: Settings) -> float:
    return round(
        sum(estimate_shot_cost(s.plan, settings) for s in shots if s.status in BILLABLE), 4
    )
