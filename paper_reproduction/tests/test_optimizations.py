from __future__ import annotations

from unittest.mock import patch

import numpy as np
from scipy.spatial import KDTree

import mira_prm.experiments_common as common
from mira_prm.geometry import collision_free
from mira_prm.priors import conservative_coarse_grid
from mira_prm.roadmap import Roadmap
from mira_prm.types import QueryResult


def _legacy_coarse(grid: np.ndarray, factor: int) -> np.ndarray:
    height, width = grid.shape
    result = np.zeros(
        (
            int(np.ceil(height / factor)),
            int(np.ceil(width / factor)),
        ),
        dtype=np.uint8,
    )
    for row in range(result.shape[0]):
        for column in range(result.shape[1]):
            block = grid[
                row * factor : min((row + 1) * factor, height),
                column * factor : min((column + 1) * factor, width),
            ]
            result[row, column] = int(block.size > 0 and np.all(block > 0))
    return result


def test_vectorized_coarse_grid_is_bit_exact_on_partial_blocks():
    rng = np.random.default_rng(717)
    for shape in ((19, 23), (20, 24), (31, 17)):
        grid = (rng.random(shape) > 0.23).astype(np.uint8)
        for factor in range(2, 7):
            assert np.array_equal(
                conservative_coarse_grid(grid, factor),
                _legacy_coarse(grid, factor),
            )


def test_batched_kdtree_build_matches_scalar_neighbors_without_ties():
    rng = np.random.default_rng(919)
    grid = np.ones((80, 90), dtype=np.uint8)
    points = [tuple(map(int, point)) for point in rng.integers((2, 2), (78, 88), size=(55, 2))]
    points = list(dict.fromkeys(points))
    k = 7

    roadmap = Roadmap(grid)
    roadmap.add_points(points)
    roadmap.connect_all(k)
    actual = {
        (min(first, second), max(first, second))
        for first, neighbors in roadmap.adj.items()
        for second in neighbors
        if first < second
    }

    tree = KDTree(np.asarray(points, dtype=float))
    expected: set[tuple[int, int]] = set()
    for first, point in enumerate(points):
        _, indices = tree.query(np.asarray(point, dtype=float), k=k + 1)
        for second in np.atleast_1d(indices).tolist():
            second = int(second)
            if first != second and collision_free(grid, point, points[second]):
                expected.add((min(first, second), max(first, second)))
    assert actual == expected


def test_reference_cache_reuses_reverse_query_and_grid_change_invalidates():
    grid = np.ones((12, 12), dtype=np.uint8)
    start, goal = (2, 2), (9, 9)
    real = common.astar_query
    common.clear_evaluation_caches()

    with patch("mira_prm.experiments_common.astar_query", wraps=real) as wrapped:
        first = QueryResult([start, goal], 0.0, True)
        common.evaluate_against_grid_reference(first, grid, start, goal)
        reverse = QueryResult([goal, start], 0.0, True)
        common.evaluate_against_grid_reference(reverse, grid, goal, start)
        assert wrapped.call_count == 1
        assert reverse.metadata["reference_cache_hit"] is True

        changed = grid.copy()
        changed[5, 4] = 0
        third = QueryResult([start, goal], 0.0, True)
        common.evaluate_against_grid_reference(third, changed, start, goal)
        assert wrapped.call_count == 2
        assert third.metadata["reference_cache_hit"] is False
