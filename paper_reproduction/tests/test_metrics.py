from __future__ import annotations

from dataclasses import replace
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

from mira_prm.config import ExperimentConfig
from mira_prm.experiments_common import execute_segment, run_mission
from mira_prm.geometry import (
    attach_evaluation_metrics,
    path_clearance_profile,
    path_grid_cells,
    path_min_clearance,
)
from mira_prm.types import QueryResult


def test_clearance_uses_all_segment_cells_not_only_vertices():
    grid = np.ones((20, 20), dtype=np.uint8)
    grid[9, 10] = 0
    path = [(10, 2), (10, 18)]

    assert path_min_clearance(path, grid) == 1.0
    assert min(distance_transform_edt(grid > 0)[point] for point in path) > 8.0


def test_diagonal_corner_supercover_is_shared_with_collision_semantics():
    grid = np.ones((5, 5), dtype=np.uint8)
    grid[1, 2] = 0
    path = [(1, 1), (2, 2)]

    assert (1, 2) in path_grid_cells(path)
    profile = path_clearance_profile(path, grid)
    assert profile["minimum"] == 0.0
    assert profile["collision_cells"] >= 1
    assert profile["invalid_segments"] == 1


def test_precomputed_clearance_and_internal_clearance_match():
    grid = np.ones((12, 14), dtype=np.uint8)
    grid[4:7, 7] = 0
    path = [(2, 2), (3, 11), (9, 11)]
    field = distance_transform_edt(grid > 0)

    direct = path_clearance_profile(path, grid)
    cached = path_clearance_profile(path, grid, clearance_field=field)
    assert direct == cached


def test_attach_evaluation_metrics_marks_safe_path_positive_clearance():
    grid = np.ones((8, 8), dtype=np.uint8)
    grid[0, :] = 0
    query = QueryResult([(2, 2), (6, 6)], 0.0, True)
    attach_evaluation_metrics(query, grid)

    assert query.metadata["executed_min_clearance"] > 0
    assert query.metadata["collision_cells"] == 0
    assert query.metadata["invalid_segments"] == 0


def test_execute_segment_overrides_fake_internal_time(monkeypatch):
    grid = np.ones((8, 8), dtype=np.uint8)

    def fake_segment(start, goal):
        return QueryResult([start, goal], 999.0, True)

    query = execute_segment(fake_segment, grid, (1, 1), (6, 6))
    assert 0.0 <= query.planning_time < 1.0
    assert query.metadata["legacy_internal_planning_time"] == 999.0
    assert query.planning_cpu_time >= 0.0


def test_reference_evaluation_delay_does_not_enter_planning(monkeypatch):
    import mira_prm.experiments_common as common

    grid = np.ones((8, 8), dtype=np.uint8)

    def fake_segment(start, goal):
        time.sleep(0.002)
        return QueryResult([start, goal], 0.0, True)

    original = common.evaluate_against_grid_reference

    def delayed(*args, **kwargs):
        time.sleep(0.03)
        return original(*args, **kwargs)

    monkeypatch.setattr(common, "evaluate_against_grid_reference", delayed)
    query = common.execute_segment(fake_segment, grid, (1, 1), (6, 6))
    assert query.planning_time < 0.02
    assert query.metadata["evaluation_time"] >= 0.0


def test_mission_total_is_exact_external_setup_plus_query_dual_clock():
    grid = np.ones((18, 18), dtype=np.uint8)
    route = [(2, 2), (15, 15), (2, 15)]
    cfg = replace(
        ExperimentConfig("quick").planner,
        n_points=45,
        k_neighbors=6,
        feedback_enabled=False,
    )

    result = run_mission("PRM", grid, route, cfg, seed=11)
    assert result.timing_schema == "external_dual_clock"
    assert result.timing_complete
    assert result.total_planning_time == result.setup_time + result.query_time
    assert (
        result.total_planning_cpu_time
        == result.setup_cpu_time + result.query_cpu_time
    )
    assert result.evaluation_time >= result.metric_evaluation_time


def test_iapf_constructor_is_in_authoritative_setup_time():
    grid = np.ones((16, 16), dtype=np.uint8)
    result = run_mission(
        "IAPF",
        grid,
        [(2, 2), (13, 13)],
        replace(ExperimentConfig("quick").planner, iapf_max_iterations=20),
        seed=5,
    )
    assert result.setup_time > 0.0
    assert result.preprocess_time > 0.0
    assert result.total_planning_time >= result.setup_time
