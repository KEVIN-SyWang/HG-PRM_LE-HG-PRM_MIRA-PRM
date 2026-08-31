from __future__ import annotations

import unittest

import numpy as np

from mira_prm.algorithms.astar_grid import astar_grid
from mira_prm.algorithms.prm_family import sample_from_distribution
from mira_prm.geometry import collision_free, path_collision_free, supercover_line
from mira_prm.roadmap import Roadmap


class CollisionTests(unittest.TestCase):
    def test_corner_cutting_is_collision(self):
        grid = np.ones((3, 3), dtype=np.uint8)
        grid[0, 1] = 0
        self.assertFalse(collision_free(grid, (0, 0), (1, 1)))
        query = astar_grid(grid, (0, 0), (1, 1))
        self.assertTrue(query.success)
        self.assertGreaterEqual(len(query.path or []), 3)
        self.assertTrue(path_collision_free(grid, query.path))

    def test_supercover_visits_side_cells_at_corner(self):
        cells = supercover_line((0, 0), (2, 2))
        self.assertIn((0, 1), cells)
        self.assertIn((1, 0), cells)
        self.assertIn((1, 2), cells)
        self.assertIn((2, 1), cells)

    def test_supercover_is_symmetric(self):
        for r0 in range(5):
            for c0 in range(5):
                for r1 in range(5):
                    for c1 in range(5):
                        forward = set(supercover_line((r0, c0), (r1, c1)))
                        backward = set(supercover_line((r1, c1), (r0, c0)))
                        self.assertEqual(forward, backward)

    def test_collision_free_rejects_out_of_bounds_segment(self):
        grid = np.ones((3, 3), dtype=np.uint8)
        self.assertFalse(collision_free(grid, (-1, 0), (1, 0)))

    def test_complete_path_validation(self):
        grid = np.ones((4, 4), dtype=np.uint8)
        grid[1, 2] = 0
        self.assertTrue(path_collision_free(grid, [(0, 0), (0, 3)]))
        self.assertFalse(path_collision_free(grid, [(0, 0), (2, 3)]))
        self.assertFalse(path_collision_free(grid, None))

    def test_roadmap_rejects_endpoint_blocked_after_map_change(self):
        grid = np.ones((3, 3), dtype=np.uint8)
        roadmap = Roadmap(grid)
        roadmap.add_points([(0, 0), (0, 2)])
        roadmap.connect_all(1)
        changed = grid.copy()
        changed[0, 0] = 0
        roadmap.copy_grid(changed)
        self.assertFalse(roadmap.astar((0, 0), (0, 2)).success)


class SamplingTests(unittest.TestCase):
    def test_reserved_points_are_unique_and_total_size_is_exact(self):
        grid = np.ones((10, 10), dtype=np.uint8)
        reserved = [(1, 1), (1, 1), (2, 2)]
        points = sample_from_distribution(
            grid, 20, np.random.default_rng(7), reserved=reserved
        )
        self.assertEqual(len(points), 20)
        self.assertEqual(len(set(points)), 20)
        self.assertIn((1, 1), points)
        self.assertIn((2, 2), points)

    def test_blocked_reserved_point_is_rejected(self):
        grid = np.ones((3, 3), dtype=np.uint8)
        grid[1, 1] = 0
        with self.assertRaises(ValueError):
            sample_from_distribution(
                grid, 3, np.random.default_rng(1), reserved=[(1, 1)]
            )


if __name__ == "__main__":
    unittest.main()
