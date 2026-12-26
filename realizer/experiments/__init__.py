"""Issue #18 Controlled Experiment & Ablation Suite (3 scenes x 4 seeds x 3 strategies = 36 clips)."""

from .ablation_runner import (
    DEFAULT_SEEDS,
    ISSUE18_SCENES,
    ExperimentThresholds,
    build_blind_pack,
    build_round1_matrix,
    build_spatiotemporal_matrix,
    run_ablation_suite,
    summarize_paired_results,
)

__all__ = [
    "DEFAULT_SEEDS",
    "ISSUE18_SCENES",
    "ExperimentThresholds",
    "build_blind_pack",
    "build_round1_matrix",
    "build_spatiotemporal_matrix",
    "run_ablation_suite",
    "summarize_paired_results",
]
