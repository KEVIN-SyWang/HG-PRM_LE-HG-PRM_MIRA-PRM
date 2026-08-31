from __future__ import annotations

from dataclasses import replace
import unittest
from unittest.mock import patch

import numpy as np

from mira_prm.algorithms.mira_prm import MIRAPRM
from mira_prm.algorithms.prm_family import ReusablePRM, SingleQueryPRM
from mira_prm.config import ExperimentConfig
from mira_prm.environments.bess_maps import apply_closure, get_bess_map
from mira_prm.environments.missions import (
    forced_dynamic_mission,
    generate_mission,
    nested_missions,
)
from mira_prm.experiments_common import (
    astar_query,
    evaluate_against_grid_reference,
    run_mission,
)
from mira_prm.geometry import path_collision_free
from mira_prm.priors import combined_sampling_distribution
from mira_prm.types import QueryResult


def _small_config(**updates):
    base = replace(
        ExperimentConfig("quick").planner,
        n_points=60,
        k_neighbors=8,
        feedback_enabled=False,
    )
    return replace(base, **updates)


def test_new_prm_names_and_graph_build_semantics():
    assert SingleQueryPRM.name == "PRM-Rebuild"
    assert ReusablePRM.name == "PRM"
    configured = ExperimentConfig("quick").algorithms
    assert "PRM" in configured
    assert "PRM-Rebuild" in configured
    assert "PRM-Reuse" not in configured
    assert "PRM-SQ" not in configured

    grid = np.ones((20, 20), dtype=np.uint8)
    route = [(1, 1), (3, 16), (16, 16), (16, 3)]
    cfg = _small_config()

    rebuilt = run_mission("PRM-Rebuild", grid, route, cfg, seed=17)
    reusable = run_mission("PRM", grid, route, cfg, seed=17)

    assert rebuilt.algorithm == "PRM-Rebuild"
    assert reusable.algorithm == "PRM"
    assert rebuilt.success and reusable.success
    assert rebuilt.graph_builds == len(route) - 1
    assert reusable.graph_builds == 1
    assert rebuilt.build_time == 0.0
    assert reusable.build_time > 0.0
    assert reusable.total_planning_time >= reusable.build_time


def test_prior_mixture_uses_configured_probability_mass():
    grid = np.ones((2, 2), dtype=np.uint8)
    geometry = np.zeros_like(grid, dtype=float)
    mission = np.zeros_like(grid, dtype=float)
    inspection = np.zeros_like(grid, dtype=float)
    # Deliberately different amplitudes: only support and configured mass should
    # matter after each active component is converted to a PDF.
    geometry[0, 0] = 7.0
    mission[0, 1] = 11.0
    inspection[1, 0] = 5.0

    probability = combined_sampling_distribution(
        grid,
        geometry,
        mission,
        inspection,
        epsilon_uniform=0.20,
        geometry_weight=0.20,
        mission_weight=0.50,
        inspection_weight=0.30,
    )

    assert np.isclose(probability.sum(), 1.0)
    assert np.isclose(probability[0, 0], 0.05 + 0.80 * 0.20)
    assert np.isclose(probability[0, 1], 0.05 + 0.80 * 0.50)
    assert np.isclose(probability[1, 0], 0.05 + 0.80 * 0.30)
    assert np.isclose(probability[1, 1], 0.05)


def test_nested_missions_are_strict_prefixes_of_one_maximum_mission():
    env = get_bess_map("cross_zone")
    counts = [2, 4, 6, 8]
    missions = nested_missions(env, counts, "cross_zone", seed=912, mission_id=5)
    maximum = missions[max(counts)]

    for count in counts:
        mission = missions[count]
        assert mission.mission_id == 5
        assert mission.start == maximum.start
        assert mission.targets == maximum.targets[:count]
        assert mission.target_names == maximum.target_names[:count]


def test_alternating_pattern_strictly_switches_sides_without_fallback():
    env = get_bess_map("cross_zone")
    mission = generate_mission(env, 8, "alternating", seed=2468)

    assert len(mission.target_names) == 8
    assert len(set(mission.target_names)) == 8
    zones = [env.service_zones[name] for name in mission.target_names]
    assert all(zone == "battery" for zone in zones[0::2])
    assert all(
        zone not in {"battery", "transition"} for zone in zones[1::2]
    )


def test_reference_ratio_is_not_clipped_and_astar_uses_common_postprocess():
    grid = np.ones((5, 5), dtype=np.uint8)
    query = QueryResult([(0, 0), (0, 2)], 0.0, True)
    deliberately_long_reference = QueryResult(
        [(0, 0), (2, 0), (2, 2)], 0.0, True
    )

    with patch(
        "mira_prm.experiments_common.astar_query",
        return_value=deliberately_long_reference,
    ):
        evaluate_against_grid_reference(query, grid, (0, 0), (0, 2))

    assert np.isclose(query.metadata["reference_ratio"], 0.5)
    assert np.isclose(query.stretch, 0.5)
    assert query.stretch < 1.0

    astar = astar_query(grid, (0, 0), (4, 4))
    assert "raw_path_length" in astar.metadata
    assert "executed_path_length" in astar.metadata
    assert (
        astar.metadata["executed_path_length"]
        <= astar.metadata["raw_path_length"] + 1e-12
    )


def test_full_rebuild_resets_graph_resident_growth_counters():
    grid = np.ones((25, 25), dtype=np.uint8)
    route = [(2, 2), (22, 22), (2, 22)]
    planner = MIRAPRM(
        grid,
        route,
        _small_config(),
        np.random.default_rng(71),
        feedback_enabled=False,
    )
    builds_before = planner.graph_builds
    planner.feedback_added = 7
    planner.repair_added = 5
    planner.total_added = 12
    planner.segment_state[((2, 2), (22, 22))] = {"visits": 3}

    metadata = planner.full_rebuild(grid.copy())

    assert planner.feedback_added == 0
    assert planner.repair_added == 0
    assert planner.total_added == 0
    assert planner.segment_state == {}
    assert planner.graph_builds == builds_before + 1
    assert metadata["nodes_added"] == planner.initial_nodes
    assert len(planner.rm) == planner.initial_nodes


def test_feedback_does_not_spend_budget_on_repeated_high_quality_query():
    grid = np.ones((25, 25), dtype=np.uint8)
    start, goal = (2, 2), (22, 22)
    cfg = replace(
        ExperimentConfig("quick").planner,
        n_points=120,
        k_neighbors=12,
        refinement_budget=12,
        max_total_refinement_nodes=40,
    )
    planner = MIRAPRM(
        grid,
        [start, goal, start, goal],
        cfg,
        np.random.default_rng(123),
    )

    queries = [planner.query(start, goal) for _ in range(5)]

    assert all(query.success for query in queries)
    assert any(query.nodes_added == 0 for query in queries)
    assert planner.feedback_added < cfg.max_total_refinement_nodes


def test_disabled_feedback_does_not_compute_query_guides():
    grid = np.ones((25, 25), dtype=np.uint8)
    start, goal = (2, 2), (22, 22)
    planner = MIRAPRM(
        grid,
        [start, goal],
        _small_config(),
        np.random.default_rng(81),
        use_mission_prior=False,
        use_inspection_prior=False,
        feedback_enabled=False,
    )
    with patch(
        "mira_prm.algorithms.mira_prm.coarse_guide_path",
        side_effect=AssertionError("disabled feedback requested a guide"),
    ):
        query = planner.query(start, goal)
    assert query.success
    assert query.metadata["feedback_reason"] == "disabled"


def test_repeated_difficult_segment_is_capped_before_global_budget_exhaustion():
    grid = np.ones((25, 25), dtype=np.uint8)
    start, goal = (2, 2), (22, 22)
    cfg = replace(
        ExperimentConfig("quick").planner,
        n_points=40,
        k_neighbors=5,
        feedback_sparsity_threshold=0.0,
        feedback_detour_threshold=0.0,
        feedback_score_threshold=0.0,
        feedback_min_budget=4,
        refinement_budget=10,
        max_total_refinement_nodes=40,
        max_refinements_per_segment=1,
    )
    planner = MIRAPRM(
        grid,
        [start, goal, start, goal],
        cfg,
        np.random.default_rng(321),
    )

    queries = [planner.query(start, goal) for _ in range(5)]

    assert queries[0].nodes_added > 0
    assert all(query.nodes_added == 0 for query in queries[1:])
    assert planner.feedback_added < cfg.max_total_refinement_nodes


def test_dynamic_closure_invalidates_old_path_and_local_repair_recovers():
    env = get_bess_map("dynamic")
    mission = forced_dynamic_mission(env, "gate_lower")
    route = mission.route_points
    # The forced mission defines query five as the closure-critical segment.
    start, goal = route[4], route[5]
    cfg = replace(
        ExperimentConfig("quick").planner,
        n_points=160,
        feedback_enabled=False,
        local_repair_budget=20,
    )
    planner = MIRAPRM(
        env.grid,
        route,
        cfg,
        np.random.default_rng(2026),
        feedback_enabled=False,
    )

    old_query = planner.query(start, goal)
    changed_grid, changed_mask = apply_closure(env, "gate_lower")

    assert old_query.success
    assert not path_collision_free(changed_grid, old_query.path)

    repair = planner.local_repair(changed_grid, changed_mask)
    repaired_query = planner.query(start, goal)

    assert repair["edges_removed"] > 0
    assert repair["guides_invalidated"] > 0
    assert repaired_query.success
    assert path_collision_free(changed_grid, repaired_query.path)


def load_tests(loader, standard_tests, pattern):
    """Expose the module-level regressions to the stdlib unittest runner."""
    suite = unittest.TestSuite()
    for name, value in sorted(globals().items()):
        if name.startswith("test_") and callable(value):
            suite.addTest(unittest.FunctionTestCase(value, description=name))
    return suite
