"""Minimal runnable example for HG-PRM, LE-HG-PRM, and MIRA-PRM."""

from __future__ import annotations

import numpy as np

from roadmap_planners import MIRAPRM, PlannerConfig, hg_prm, le_hg_prm, path_length


def make_demo_map() -> np.ndarray:
    """Create a small binary occupancy grid with two constrained passages."""
    grid = np.ones((100, 100), dtype=np.uint8)
    grid[10:80, 30:36] = 0
    grid[42:54, 30:36] = 1
    grid[20:90, 64:70] = 0
    grid[58:70, 64:70] = 1
    return grid


def summarize_tuple(name: str, result) -> None:
    path, planning_time, node_count, _ = result
    length = path_length(path) if path is not None else float("inf")
    print(
        f"{name:10s} | success={str(path is not None):5s} "
        f"| nodes={node_count:4d} | length={length:8.2f} "
        f"| time={planning_time:.4f} s"
    )


def main() -> None:
    grid = make_demo_map()
    start = (8, 8)
    goal = (90, 90)

    # The original HG-PRM and LE-HG-PRM implementations use NumPy's global
    # random state. Reset the seed before each run for a reproducible example.
    np.random.seed(7)
    summarize_tuple(
        "HG-PRM",
        hg_prm(grid, start, goal, n_points=300, k_neighbors=8),
    )

    np.random.seed(7)
    summarize_tuple(
        "LE-HG-PRM",
        le_hg_prm(grid, start, goal, n_points=300, k_neighbors=8),
    )

    # MIRA-PRM uses one persistent roadmap for the ordered mission.
    mission = [start, (8, 90), goal, (90, 10)]
    config = PlannerConfig(
        n_points=240,
        k_neighbors=10,
        refinement_budget=18,
        max_total_refinement_nodes=72,
    )
    mira = MIRAPRM(
        grid,
        mission_points=mission,
        config=config,
        rng=np.random.default_rng(7),
    )

    for index, (source, target) in enumerate(
        zip(mission[:-1], mission[1:]), start=1
    ):
        result = mira.query(source, target)
        length = path_length(result.path) if result.path is not None else float("inf")
        print(
            f"MIRA leg {index} | success={str(result.success):5s} "
            f"| length={length:8.2f} | time={result.planning_time:.4f} s"
        )


if __name__ == "__main__":
    main()
