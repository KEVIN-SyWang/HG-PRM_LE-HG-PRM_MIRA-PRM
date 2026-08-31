from __future__ import annotations

import unittest
from dataclasses import replace
from unittest.mock import patch

import numpy as np

from mira_prm.algorithms.mira_prm import MIRAPRM
from mira_prm.algorithms.rrt_star import RRTStarPlanner
from mira_prm.config import ExperimentConfig
from mira_prm.environments.bess_maps import get_bess_map
from mira_prm.environments.bess_maps import apply_closure
from mira_prm.environments.missions import generate_mission
from mira_prm.experiments_common import (
    clear_evaluation_caches,
    evaluate_against_grid_reference,
)
from mira_prm.geometry import path_collision_free
from mira_prm.priors import conservative_coarse_grid
from mira_prm.types import QueryResult


class CoarseGuideTests(unittest.TestCase):
    def test_coarse_grid_is_conservative_and_smaller(self):
        grid = np.ones((9, 12), dtype=np.uint8)
        grid[1, 1] = 0
        coarse = conservative_coarse_grid(grid, factor=3)
        self.assertEqual(coarse.shape, (3, 4))
        self.assertEqual(coarse[0, 0], 0)
        self.assertLess(coarse.size, grid.size)

    def test_guide_retries_finer_conservative_scale(self):
        grid = np.zeros((12, 12), dtype=np.uint8)
        grid[4:6, :] = 1
        start, goal = (4, 0), (4, 11)
        cfg = replace(
            ExperimentConfig("quick").planner,
            n_points=10,
            guide_downsample_factor=3,
            max_total_refinement_nodes=0,
        )
        planner = MIRAPRM(
            grid, [start, goal], cfg, np.random.default_rng(7)
        )

        guide = planner._guide_path(start, goal)

        self.assertTrue(guide)
        self.assertTrue(path_collision_free(grid, guide))
        self.assertEqual(planner.guide_factor_lookup[(start, goal)], 2)

    def test_guide_never_uses_a_discontinuous_filtered_chord(self):
        grid = np.zeros((9, 9), dtype=np.uint8)
        grid[1, 1:8] = 1
        grid[1:8, 7] = 1
        start, goal = (1, 1), (7, 7)
        cfg = replace(
            ExperimentConfig("quick").planner,
            n_points=10,
            guide_downsample_factor=3,
            max_total_refinement_nodes=0,
        )
        planner = MIRAPRM(
            grid, [start, goal], cfg, np.random.default_rng(11)
        )

        self.assertEqual(planner._guide_path(start, goal), [])
        self.assertIsNone(planner.guide_factor_lookup[(start, goal)])

    def test_evaluation_oracle_cannot_change_planner_decisions(self):
        cfg = replace(
            ExperimentConfig("quick").planner,
            n_points=90,
            feedback_sparsity_threshold=4.0,
            refinement_budget=12,
            max_total_refinement_nodes=24,
        )
        env = get_bess_map("bottleneck")
        route = generate_mission(env, 4, "cross_zone", 123).route_points
        first = MIRAPRM(env.grid, route, cfg, np.random.default_rng(77))
        second = MIRAPRM(env.grid, route, cfg, np.random.default_rng(77))
        start, goal = route[0], route[1]
        successful_reference = QueryResult(
            [start, goal], 999.0, True
        )
        failed_reference = QueryResult(None, 999.0, False)
        query_a = first.query(start, goal)
        query_b = second.query(start, goal)
        clear_evaluation_caches()
        with patch(
            "mira_prm.experiments_common.astar_query",
            return_value=successful_reference,
        ):
            evaluate_against_grid_reference(query_a, env.grid, start, goal)
        clear_evaluation_caches()
        with patch(
            "mira_prm.experiments_common.astar_query",
            return_value=failed_reference,
        ):
            evaluate_against_grid_reference(query_b, env.grid, start, goal)
        self.assertEqual(query_a.success, query_b.success)
        self.assertEqual(query_a.path, query_b.path)
        self.assertEqual(query_a.nodes_added, query_b.nodes_added)
        self.assertNotEqual(query_a.stretch, query_b.stretch)
        self.assertLess(query_a.planning_time, 999.0)

    def test_feedback_obeys_global_node_cap(self):
        cfg = replace(
            ExperimentConfig("quick").planner,
            n_points=30,
            feedback_sparsity_threshold=0.0,
            refinement_budget=20,
            max_total_refinement_nodes=7,
            max_refinement_rounds=2,
        )
        env = get_bess_map("bottleneck")
        route = generate_mission(env, 4, "cross_zone", 456).route_points
        planner = MIRAPRM(
            env.grid, route, cfg, np.random.default_rng(88)
        )
        for start, goal in zip(route[:-1], route[1:]):
            planner.query(start, goal)
        self.assertLessEqual(planner.feedback_added, 7)
        self.assertLessEqual(len(planner.rm), planner.initial_nodes + 7)

    def test_map_change_invalidates_only_affected_guide_lazily(self):
        env = get_bess_map("dynamic")
        start = env.service_points["BAT-1"]
        goal = env.service_points["PCS-1"]
        cfg = ExperimentConfig("quick").planner
        planner = MIRAPRM(
            env.grid, [start, goal], cfg, np.random.default_rng(91)
        )
        old_guide = list(planner.guide_lookup[(start, goal)])
        changed_grid, changed_mask = apply_closure(env, "gate_upper")
        metadata = planner.local_repair(changed_grid, changed_mask)
        self.assertEqual(metadata["guides_invalidated"], 1)
        self.assertNotIn((start, goal), planner.guide_lookup)
        query = planner.query(start, goal)
        self.assertTrue(query.success)
        self.assertTrue(path_collision_free(changed_grid, query.path))
        self.assertNotEqual(planner.guide_lookup[(start, goal)], old_guide)


class RRTStarTests(unittest.TestCase):
    def test_rrt_star_uses_full_iteration_budget_and_safe_path(self):
        grid = np.ones((30, 30), dtype=np.uint8)
        cfg = replace(
            ExperimentConfig("quick").planner,
            rrt_iterations=80,
            rrt_step_size=4.0,
            rrt_goal_sample_rate=0.2,
        )
        planner = RRTStarPlanner(
            grid, cfg, np.random.default_rng(101)
        )
        query = planner.query((2, 2), (27, 27))
        self.assertTrue(query.success)
        self.assertEqual(query.metadata["iterations"], 80)
        self.assertTrue(path_collision_free(grid, query.path))

    def test_classical_rrt_stops_at_direct_first_solution(self):
        from mira_prm.algorithms.rrt_star import RRTPlanner

        grid = np.ones((20, 20), dtype=np.uint8)
        planner = RRTPlanner(
            grid, ExperimentConfig("quick").planner, np.random.default_rng(3)
        )
        query = planner.query((2, 2), (17, 17))
        self.assertTrue(query.success)
        self.assertEqual(query.metadata["iterations_executed"], 0)
        self.assertEqual(query.metadata["first_solution_iteration"], 0)
        self.assertEqual(query.metadata["termination_policy"], "first_solution")

    def test_rrt_star_selects_goal_against_final_rewired_costs(self):
        costs = [0.0, 10.0, 7.0]
        candidates = {1: 1.0, 2: 2.0}
        parent, cost = RRTStarPlanner._select_best_goal_candidate(
            candidates, costs
        )
        self.assertEqual(parent, 2)
        self.assertEqual(cost, 9.0)
        costs[1] = 4.0
        parent, cost = RRTStarPlanner._select_best_goal_candidate(
            candidates, costs
        )
        self.assertEqual(parent, 1)
        self.assertEqual(cost, 5.0)


if __name__ == "__main__":
    unittest.main()
