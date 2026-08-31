from __future__ import annotations

import numpy as np

from roadmap_planners import HGPRM, LEHGPRM, MIRAPRM, PlannerConfig, hg_prm, le_hg_prm


def demo_grid() -> np.ndarray:
    grid = np.ones((80, 80), dtype=np.uint8)
    grid[8:65, 28:33] = 0
    grid[32:42, 28:33] = 1
    grid[18:72, 52:57] = 0
    grid[47:58, 52:57] = 1
    return grid


def test_hg_prm_original_interface_runs() -> None:
    grid = demo_grid()
    np.random.seed(11)
    path, planning_time, node_count, auxiliary = hg_prm(
        grid,
        (6, 6),
        (72, 72),
        n_points=260,
        k_neighbors=9,
    )
    assert path is not None
    assert planning_time >= 0.0
    assert node_count > 0
    assert auxiliary == []

    planner = HGPRM(grid, (6, 6), (72, 72))
    assert all(
        planner.collision_check(a, b)
        for a, b in zip(path[:-1], path[1:])
    )


def test_le_hg_prm_original_interface_runs() -> None:
    grid = demo_grid()
    np.random.seed(11)
    path, planning_time, node_count, sampled_points = le_hg_prm(
        grid,
        (6, 6),
        (72, 72),
        n_points=260,
        k_neighbors=9,
    )
    assert path is not None
    assert planning_time >= 0.0
    assert node_count > 0
    assert len(sampled_points) == node_count

    planner = LEHGPRM(grid, (6, 6), (72, 72))
    assert all(
        planner.ultra_fast_collision_check(a, b)
        for a, b in zip(path[:-1], path[1:])
    )


def test_le_hg_prm_preserves_original_probability_constants() -> None:
    grid = np.ones((100, 100), dtype=np.uint8)
    planner = LEHGPRM(grid, (10, 10), (90, 90))

    # A broad central point is assigned the original wide-space value before
    # endpoint influence is applied. Far from both endpoints, that value stays 0.1.
    assert np.isclose(planner.sampling_probs[50, 50], 0.1, atol=1e-6)


def test_mira_reuses_one_persistent_roadmap() -> None:
    grid = demo_grid()
    mission = [(6, 6), (6, 72), (72, 72), (72, 8)]
    config = PlannerConfig(
        n_points=180,
        k_neighbors=9,
        refinement_budget=16,
        max_total_refinement_nodes=40,
        local_repair_budget=20,
    )
    planner = MIRAPRM(
        grid,
        mission_points=mission,
        config=config,
        rng=np.random.default_rng(11),
    )

    initial_graph_builds = planner.graph_builds
    for source, target in zip(mission[:-1], mission[1:]):
        result = planner.query(source, target)
        assert result.success
        assert result.path is not None

    assert planner.graph_builds == initial_graph_builds == 1


def test_mira_local_repair_interface() -> None:
    grid = demo_grid()
    mission = [(6, 6), (6, 72), (72, 72)]
    config = PlannerConfig(
        n_points=180,
        k_neighbors=9,
        refinement_budget=16,
        max_total_refinement_nodes=40,
        local_repair_budget=20,
    )
    planner = MIRAPRM(
        grid,
        mission_points=mission,
        config=config,
        rng=np.random.default_rng(4),
    )

    changed_grid = grid.copy()
    changed_grid[20:24, 40:44] = 0
    changed_mask = changed_grid != grid
    info = planner.local_repair(changed_grid, changed_mask)

    required = {
        "repair_time",
        "edges_checked",
        "edges_removed",
        "nodes_added",
        "guides_invalidated",
    }
    assert required.issubset(info)
    assert info["repair_time"] >= 0.0
