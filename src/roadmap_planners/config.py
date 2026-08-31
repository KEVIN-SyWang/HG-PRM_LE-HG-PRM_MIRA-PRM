from __future__ import annotations

import json
from dataclasses import asdict, dataclass, fields
from pathlib import Path
from typing import Any


@dataclass(frozen=True)
class PlannerConfig:
    """Configuration used by the public MIRA-PRM implementation.

    The defaults are conservative research defaults inherited from the supplied
    project code. They are intended to provide a reproducible starting point,
    not universal optimal parameters for every map resolution or robot model.
    """

    # Common roadmap parameters. Mission/end points count toward ``n_points``.
    n_points: int = 420
    k_neighbors: int = 10

    # MIRA-PRM: probability-mass allocation among the uniform component and
    # the geometry, mission-flow, and inspection priors.
    epsilon_uniform: float = 0.15
    geometry_weight: float = 0.24
    mission_weight: float = 0.54
    inspection_weight: float = 0.22
    mission_sigma: float = 7.0
    inspection_sigma: float = 10.0
    inspection_clearance_scale: float = 10.0
    inspection_open_floor: float = 0.28
    inspection_mission_overlap_suppression: float = 0.72
    guide_downsample_factor: int = 3
    mission_bottleneck_gain: float = 0.70

    # MIRA-PRM: evidence-gated online refinement.
    feedback_enabled: bool = True
    feedback_mean_gap_ratio_threshold: float = 0.55
    feedback_gap_quantile_ratio_threshold: float = 0.85
    feedback_gap_point_ratio_threshold: float = 0.55
    feedback_gap_fraction_threshold: float = 0.18
    feedback_path_deviation_ratio_threshold: float = 0.85
    feedback_detour_threshold: float = 1.08
    feedback_sparsity_threshold: float | None = None
    feedback_gap_quantile_threshold: float | None = None
    feedback_path_deviation_threshold: float | None = None
    feedback_score_threshold: float = 0.12
    feedback_first_visit_score_boost: float = 0.10
    feedback_severe_support_excess: float = 0.55
    feedback_min_budget: int = 6
    refinement_budget: int = 36
    refinement_radius: int = 10
    max_refinement_rounds: int = 2
    max_total_refinement_nodes: int | None = 180
    max_feedback_growth_ratio: float | None = 0.50
    max_refinements_per_segment: int = 3
    feedback_cooldown_queries: int = 1
    feedback_min_relative_improvement: float = 0.006
    feedback_min_sparsity_improvement: float = 0.04

    # MIRA-PRM: local repair after occupancy-grid changes.
    local_repair_budget: int = 60
    local_repair_min_budget: int = 8
    local_repair_margin: int = 10


def load_config(path: str | Path) -> PlannerConfig:
    """Load a ``PlannerConfig`` from a JSON file.

    Unknown keys are rejected instead of being silently ignored. This makes
    configuration changes auditable and prevents misspelled parameters from
    producing apparently valid but unintended runs.
    """
    path = Path(path)
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    allowed = {field.name for field in fields(PlannerConfig)}
    unknown = sorted(set(data) - allowed)
    if unknown:
        raise ValueError(f"Unknown configuration keys: {', '.join(unknown)}")
    return PlannerConfig(**data)


def save_config(config: PlannerConfig, path: str | Path) -> None:
    """Write a configuration to JSON using stable, human-readable formatting."""
    path = Path(path)
    path.write_text(json.dumps(asdict(config), indent=2) + "\n", encoding="utf-8")
