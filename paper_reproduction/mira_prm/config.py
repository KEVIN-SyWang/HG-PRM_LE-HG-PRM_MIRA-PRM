from __future__ import annotations

from dataclasses import dataclass, replace
from pathlib import Path


@dataclass(frozen=True)
class PlannerConfig:
    # Roadmap budget used by the publication profile.  Route endpoints are
    # included in, rather than added on top of, this total.
    n_points: int = 420
    k_neighbors: int = 10
    # Exact probability-mass allocation.  Each prior is converted to a PDF
    # before mixing, so these values are auditable mixture weights rather than
    # arbitrary peak-normalized image coefficients.
    epsilon_uniform: float = 0.15
    geometry_weight: float = 0.24
    mission_weight: float = 0.54
    inspection_weight: float = 0.22
    mission_sigma: float = 7.0
    inspection_sigma: float = 10.0
    # Inspection support is intentionally complementary to mission-flow.
    # Endpoints in constrained locations receive more mass, while regions
    # already strongly covered by mission-flow are suppressed to prevent
    # duplicated probability mass.
    inspection_clearance_scale: float = 10.0
    inspection_open_floor: float = 0.28
    inspection_mission_overlap_suppression: float = 0.72
    guide_downsample_factor: int = 3
    mission_bottleneck_gain: float = 0.70
    feedback_enabled: bool = True
    # Evidence-gated feedback parameters.  Spatial diagnostics are normalized
    # by the initial roadmap's nominal 2-D support spacing
    # sqrt(free_cells / initial_nodes), making the trigger portable across map
    # resolution and node-count changes.  The full-resolution A* oracle is
    # never consulted by the planner.
    feedback_mean_gap_ratio_threshold: float = 0.55
    feedback_gap_quantile_ratio_threshold: float = 0.85
    feedback_gap_point_ratio_threshold: float = 0.55
    feedback_gap_fraction_threshold: float = 0.18
    feedback_path_deviation_ratio_threshold: float = 0.85
    feedback_detour_threshold: float = 1.08
    # Optional absolute-pixel overrides. ``None`` keeps scale-normalized
    # behavior; explicit values exist only for reproducing archived runs.
    feedback_sparsity_threshold: float | None = None
    feedback_gap_quantile_threshold: float | None = None
    feedback_path_deviation_threshold: float | None = None
    feedback_score_threshold: float = 0.12
    # Reuse-aware gate: a successful first visit must show stronger
    # evidence before spending refinement budget. Failures and severe support
    # gaps remain immediately eligible. This preserves the strong repeated-
    # query learning behavior while reducing one-off static-query overhead.
    feedback_first_visit_score_boost: float = 0.10
    feedback_severe_support_excess: float = 0.55
    feedback_min_budget: int = 6
    refinement_budget: int = 36
    refinement_radius: int = 10
    max_refinement_rounds: int = 2
    max_total_refinement_nodes: int | None = 180
    # Second guard against graph bloat.  The effective global cap is the
    # smaller of the absolute cap above and this fraction of the initial map.
    max_feedback_growth_ratio: float | None = 0.50
    max_refinements_per_segment: int = 3
    feedback_cooldown_queries: int = 1
    feedback_min_relative_improvement: float = 0.006
    feedback_min_sparsity_improvement: float = 0.04
    local_repair_budget: int = 60
    local_repair_min_budget: int = 8
    local_repair_margin: int = 10
    # k-nearest PRM*: in 2-D the theoretical lower coefficient is
    # e(1+1/d) ~= 4.08.  Keep a small safety margin rather than using the
    # under-connected legacy value 2.2.
    prm_star_gamma: float = 4.5
    # Public-description HG-PRM reimplementation parameters.  The sampler
    # uses only start/goal Euclidean heuristic information (no structure map),
    # while graph search uses a dynamic heuristic weight that decays to A*.
    hg_uniform_floor: float = 0.18
    hg_corridor_power: float = 2.0
    hg_goal_mix: float = 0.25
    hg_search_weight: float = 0.65
    rrt_step_size: float = 7.0
    rrt_goal_sample_rate: float = 0.08
    rrt_iterations: int = 4500

    # Clean-room IAPF baseline adapted from Huang et al., Robot 47(5), 2025.
    iapf_attraction_gain: float = 1.0
    iapf_repulsion_gain: float = 120.0
    iapf_influence_radius: float = 18.0
    iapf_safety_clearance: float = 2.0
    iapf_sine_exponent: float = 2.0
    iapf_large_step: float = 3.5
    iapf_small_step: float = 1.25
    iapf_goal_tolerance: float = 2.0
    iapf_max_iterations: int = 5000
    iapf_stall_window: int = 10
    iapf_force_epsilon: float = 0.08

    # Clean-room 2-D MMD-RRT adaptation from Yang et al., MST 36 076203.
    mmd_initial_step: float = 7.0
    mmd_step_min: float = 2.0
    mmd_step_max: float = 12.0
    mmd_density_radius_multiplier: float = 2.0
    mmd_density_threshold: float = 0.50
    mmd_goal_sample_rate: float = 0.12
    # Source Eq. (8): late-stage target sampling probability eps/(eps+d)
    # once the active frontier enters a target-near region.
    mmd_target_epsilon: float = 12.0
    mmd_target_boost_distance: float = 42.0
    mmd_goal_perturb_sigma: float = 3.0
    mmd_gaussian_base_sigma: float = 8.0
    mmd_frontier_mix: float = 0.65
    mmd_step_growth: float = 0.60
    mmd_step_shrink: float = 0.65
    mmd_goal_tolerance: float = 6.0
    mmd_iterations: int = 4500


@dataclass(frozen=True)
class ExperimentConfig:
    mode: str = "quick"
    results_root: Path = Path("results")
    seed_base: int = 20260821

    @property
    def planner(self) -> PlannerConfig:
        if self.mode == "paper":
            return PlannerConfig()
        return replace(
            PlannerConfig(),
            n_points=220,
            k_neighbors=9,
            refinement_budget=18,
            feedback_min_budget=4,
            max_total_refinement_nodes=72,
            local_repair_budget=30,
            rrt_iterations=1200,
            iapf_max_iterations=1800,
            mmd_iterations=1600,
        )

    @property
    def n_missions(self) -> int:
        # The reference LE-HG-PRM study uses 50 paired tasks.  Matching that
        # independent-task count makes the publication profile defensible and
        # leaves quick mode intentionally small for engineering checks only.
        return 50 if self.mode == "paper" else 1

    @property
    def n_seeds(self) -> int:
        return 12 if self.mode == "paper" else 1

    @property
    def algorithms(self) -> list[str]:
        # Backward-compatible alias for the core mission-scale policy.
        from .baselines import algorithms_for
        return algorithms_for("exp1_mission_scale")

    @property
    def n_cross_family_missions(self) -> int:
        return 30 if self.mode == "paper" else 1

    @property
    def n_cross_family_seeds(self) -> int:
        return 8 if self.mode == "paper" else 1

    @property
    def extended_algorithms(self) -> list[str]:
        from .baselines import algorithms_for
        return algorithms_for("exp7_extended_benchmark")
