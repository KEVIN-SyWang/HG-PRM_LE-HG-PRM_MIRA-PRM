from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, List, Optional, Tuple

Point = Tuple[int, int]  # (row, col)
Path = List[Point]


@dataclass
class QueryResult:
    path: Optional[Path]
    planning_time: float
    success: bool
    expansions: int = 0
    nodes_added: int = 0
    stretch: float = float("nan")
    metadata: dict[str, Any] = field(default_factory=dict)
    planning_cpu_time: float = 0.0


@dataclass
class MissionResult:
    algorithm: str
    success: bool
    total_planning_time: float
    build_time: float
    query_time: float
    total_path_length: float
    mean_query_time: float
    graph_builds: int
    initial_nodes: int
    final_nodes: int
    added_nodes: int
    mean_stretch: float
    expansions: int
    segment_results: list[QueryResult] = field(default_factory=list)
    evaluation_time: float = 0.0
    preprocess_time: float = 0.0
    amortized_time: float = 0.0
    completed_queries: int = 0
    total_raw_path_length: float = float("nan")
    mean_reference_ratio: float = float("nan")
    mean_path_turning: float = float("nan")
    mean_turn_count: float = float("nan")
    mean_total_turning: float = float("nan")
    mean_min_clearance: float = float("nan")
    graph_edges: int = 0
    collision_checks: int = 0
    candidate_attempts: int = 0
    rejected_candidates: int = 0
    deterministic_bridge_nodes: int = 0
    stochastic_refinement_nodes: int = 0
    bridge_recovery_attempts: int = 0
    bridge_recovery_successes: int = 0
    setup_time: float = 0.0
    setup_cpu_time: float = 0.0
    query_cpu_time: float = 0.0
    total_planning_cpu_time: float = 0.0
    evaluation_cpu_time: float = 0.0
    postprocess_time: float = 0.0
    metric_evaluation_time: float = 0.0
    reference_evaluation_time: float = 0.0
    timing_schema: str = "external_dual_clock"
    timing_complete: bool = True
    success_fraction: float = 0.0
    mission_min_clearance: float = float("nan")
    mean_clearance_p05: float = float("nan")
    mean_clearance: float = float("nan")
    collision_cells: int = 0
    invalid_segments: int = 0
    clearance_cells_checked: int = 0
    logical_collision_checks: int = 0
    collision_cache_hits: int = 0
    sampled_peak_rss_mb: float = float("nan")
