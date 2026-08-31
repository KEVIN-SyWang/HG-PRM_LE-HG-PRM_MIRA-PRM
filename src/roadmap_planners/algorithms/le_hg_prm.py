"""LE-HG-PRM implementation adapted from the authors' original research code.

The algorithmic behavior in this module follows the supplied original
``LE-HG-PRM/algorithms/le_hg_prm.py`` source. Public-release changes are
limited to English documentation, type annotations, naming clarity, and
package cleanup. The sampling probability assignment order, endpoint influence
field, collision cache, Bresenham traversal, adaptive neighborhood rule, A*
search, local shortcut window, original defaults, and timing placement are
preserved.
"""

from __future__ import annotations

import math
import time
from typing import TypeAlias

import networkx as nx
import numpy as np
from scipy.ndimage import binary_erosion, distance_transform_edt
from scipy.spatial import KDTree

Point: TypeAlias = tuple[int, int]
Path: TypeAlias = list[Point]


class LEHGPRM:
    """LE-HG-PRM planner using the authors' original implementation logic.

    Parameters
    ----------
    map_data:
        Two-dimensional binary occupancy grid. Free cells should be positive
        (the original experiments used ``1``) and obstacles should be ``0``.
    start, goal:
        Grid coordinates in ``(row, column)`` order.
    """

    name = "LE-HG-PRM"

    def __init__(self, map_data: np.ndarray, start: Point, goal: Point) -> None:
        self.map_data = np.array(map_data, dtype=np.float32)
        self.start = (int(start[0]), int(start[1]))
        self.goal = (int(goal[0]), int(goal[1]))
        self.height, self.width = map_data.shape

        map_size = max(self.height, self.width)
        self.base_step_size = max(3, map_size // 100)

        self._features_computed = False
        self._cache: dict[tuple[Point, Point], bool] = {}

        # The original source performs this preprocessing in __init__, before
        # plan() starts its reported planning timer. That behavior is retained.
        self._compute_environment_features()

    def _compute_environment_features(self) -> None:
        """Compute and cache the environment features used by LE-HG-PRM."""
        if self._features_computed:
            return

        self.distance_field = distance_transform_edt(self.map_data)

        narrow_threshold = max(3, min(self.height, self.width) // 50)
        wide_threshold = max(10, min(self.height, self.width) // 20)

        self.narrow_mask = (
            (self.distance_field < narrow_threshold) & (self.map_data > 0.5)
        )
        self.wide_mask = (
            (self.distance_field > wide_threshold) & (self.map_data > 0.5)
        )

        kernel = np.ones((3, 3), np.uint8)
        self.channel_mask = binary_erosion(
            self.map_data > 0.5,
            structure=kernel,
            iterations=1,
        )

        self._compute_sampling_probabilities()
        self._features_computed = True

    def _compute_sampling_probabilities(self) -> None:
        """Build the sampling probability field exactly as in the source.

        Important: the assignment sequence is intentionally preserved:
        free-space base -> narrow -> channel -> wide -> endpoint influence.
        Later assignments overwrite earlier values where masks overlap.
        """
        self.sampling_probs = np.zeros_like(self.map_data, dtype=np.float32)

        free_mask = self.map_data > 0.5
        self.sampling_probs[free_mask] = 0.2
        self.sampling_probs[self.narrow_mask] = 0.8
        self.sampling_probs[self.channel_mask] = 0.6
        self.sampling_probs[self.wide_mask] = 0.1

        start_influence = self._create_influence_field(
            self.start, radius=40, strength=0.7
        )
        goal_influence = self._create_influence_field(
            self.goal, radius=40, strength=0.7
        )

        influence = np.maximum(start_influence, goal_influence)
        self.sampling_probs = np.maximum(self.sampling_probs, influence)

    def _create_influence_field(
        self,
        center: Point,
        radius: int = 30,
        strength: float = 0.7,
    ) -> np.ndarray:
        """Create the original truncated Gaussian endpoint influence field."""
        y_indices, x_indices = np.ogrid[: self.height, : self.width]
        dist_sq = (
            (y_indices - center[0]) ** 2
            + (x_indices - center[1]) ** 2
        )

        influence = strength * np.exp(
            -dist_sq / (2 * (radius / 3) ** 2)
        )
        influence[dist_sq > radius**2] = 0
        return influence

    def intelligent_sampling(self, n_points: int = 400) -> list[Point]:
        """Sample nodes without replacement according to the probability field."""
        points: list[Point] = [self.start, self.goal]
        added_points = set(points)

        free_points = np.argwhere(self.map_data > 0.5)
        free_points_tuples = [
            (int(point[0]), int(point[1])) for point in free_points
        ]

        if len(free_points_tuples) <= n_points:
            return free_points_tuples

        probs: list[float] = []
        for point in free_points_tuples:
            x, y = point
            if point in added_points:
                probs.append(0)
            else:
                probs.append(float(self.sampling_probs[x, y]))

        total_prob = sum(probs)
        if total_prob > 0:
            normalized_probs = [prob / total_prob for prob in probs]
            n_to_sample = min(
                n_points - 2,
                len(free_points_tuples) - 2,
            )

            if n_to_sample > 0:
                indices = np.random.choice(
                    len(free_points_tuples),
                    n_to_sample,
                    p=normalized_probs,
                    replace=False,
                )
                for idx in indices:
                    point = free_points_tuples[idx]
                    if point not in added_points:
                        points.append(point)
                        added_points.add(point)

        return points

    def ultra_fast_collision_check(self, p1: Point, p2: Point) -> bool:
        """Cached collision check using the original Bresenham traversal."""
        cache_key = (p1, p2) if p1 < p2 else (p2, p1)
        if cache_key in self._cache:
            return self._cache[cache_key]

        x1, y1 = p1
        x2, y2 = p2

        if not (
            0 <= x1 < self.height
            and 0 <= y1 < self.width
            and 0 <= x2 < self.height
            and 0 <= y2 < self.width
        ):
            self._cache[cache_key] = False
            return False

        if self.map_data[x1, y1] <= 0.5 or self.map_data[x2, y2] <= 0.5:
            self._cache[cache_key] = False
            return False

        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        x, y = x1, y1
        sx = -1 if x1 > x2 else 1
        sy = -1 if y1 > y2 else 1

        if dx > dy:
            err = dx / 2.0
            while x != x2:
                if self.map_data[x, y] <= 0.5:
                    self._cache[cache_key] = False
                    return False
                err -= dy
                if err < 0:
                    y += sy
                    err += dx
                x += sx
        else:
            err = dy / 2.0
            while y != y2:
                if self.map_data[x, y] <= 0.5:
                    self._cache[cache_key] = False
                    return False
                err -= dx
                if err < 0:
                    x += sx
                    err += dy
                y += sy

        if self.map_data[x, y] <= 0.5:
            self._cache[cache_key] = False
            return False

        self._cache[cache_key] = True
        return True

    def build_optimized_roadmap(
        self,
        points: list[Point],
        k_neighbors: int = 8,
    ) -> tuple[nx.Graph, dict[int, Point]]:
        """Build the roadmap with the original region-adaptive neighbor count."""
        graph = nx.Graph()
        node_dict: dict[int, Point] = {}

        for index, point in enumerate(points):
            graph.add_node(index, pos=point)
            node_dict[index] = point

        if len(points) > 0:
            kd_tree = KDTree(points)

            for index, point in enumerate(points):
                dynamic_k = k_neighbors
                x, y = point
                if 0 <= x < self.height and 0 <= y < self.width:
                    if self.narrow_mask[x, y]:
                        dynamic_k = min(
                            k_neighbors * 2,
                            len(points) - 1,
                        )
                    elif self.channel_mask[x, y]:
                        dynamic_k = min(
                            int(k_neighbors * 1.5),
                            len(points) - 1,
                        )

                distances, indices = kd_tree.query(
                    point,
                    k=min(dynamic_k + 1, len(points)),
                )

                for _, neighbor_idx in zip(
                    distances[1:], indices[1:]
                ):
                    if neighbor_idx == index:
                        continue

                    neighbor_point = points[neighbor_idx]
                    if self.ultra_fast_collision_check(
                        point, neighbor_point
                    ):
                        weight = math.sqrt(
                            (point[0] - neighbor_point[0]) ** 2
                            + (point[1] - neighbor_point[1]) ** 2
                        )
                        graph.add_edge(
                            index,
                            neighbor_idx,
                            weight=weight,
                        )

        return graph, node_dict

    def find_optimal_path(
        self,
        graph: nx.Graph,
        node_dict: dict[int, Point],
        points: list[Point],
    ) -> Path | None:
        """Run the original Euclidean-heuristic A* roadmap search."""
        start_idx = None
        goal_idx = None
        for index, point in enumerate(points):
            if point == self.start:
                start_idx = index
            if point == self.goal:
                goal_idx = index

        if start_idx is None or goal_idx is None:
            return None

        try:
            def heuristic(u: int, v: int) -> float:
                p1 = node_dict[u]
                p2 = node_dict[v]
                return math.sqrt(
                    (p2[0] - p1[0]) ** 2
                    + (p2[1] - p1[1]) ** 2
                )

            path_nodes = nx.astar_path(
                graph,
                start_idx,
                goal_idx,
                heuristic=heuristic,
                weight="weight",
            )
            return [node_dict[index] for index in path_nodes]

        except nx.NetworkXNoPath:
            return None

    def aggressive_path_optimization(self, path: Path | None) -> Path | None:
        """Apply the original local look-ahead path shortcutting procedure."""
        if path is None or len(path) < 3:
            return path

        optimized = [path[0]]
        index = 0

        while index < len(path) - 1:
            best_j = index + 1
            max_search = min(10, len(path) - index - 1)

            for candidate in range(
                index + 2,
                index + max_search + 1,
            ):
                if candidate >= len(path):
                    break

                if self.ultra_fast_collision_check(
                    optimized[-1], path[candidate]
                ):
                    best_j = candidate

            optimized.append(path[best_j])
            index = best_j

        return optimized

    def plan(
        self,
        n_points: int = 400,
        k_neighbors: int = 8,
    ) -> tuple[Path | None, float, int, list[Point]]:
        """Run the original LE-HG-PRM planning pipeline.

        The reported timer begins after constructor preprocessing, matching the
        supplied source code exactly.
        """
        self._cache.clear()
        start_time = time.time()

        try:
            points = self.intelligent_sampling(n_points)
            graph, node_dict = self.build_optimized_roadmap(
                points, k_neighbors
            )
            raw_path = self.find_optimal_path(
                graph, node_dict, points
            )

            if raw_path:
                final_path = self.aggressive_path_optimization(raw_path)
                total_time = time.time() - start_time
                return final_path, total_time, len(points), points

            total_time = time.time() - start_time
            return None, total_time, len(points), points

        except Exception as exc:  # Preserves the original fail-soft interface.
            total_time = time.time() - start_time
            print(f"LE-HG-PRM planning error: {exc}")
            return None, total_time, 0, []


def le_hg_prm(
    map_data: np.ndarray,
    start: Point,
    goal: Point,
    n_points: int = 500,
    k_neighbors: int = 10,
    learning_rate: float = 0.01,
    **kwargs,
) -> tuple[Path | None, float, int, list[Point]]:
    """Functional interface matching the authors' original LE-HG-PRM code.

    ``learning_rate`` and additional keyword arguments are retained only for
    compatibility with the original experiment interface. The supplied source
    does not use them inside the LE-HG-PRM planning logic.
    """
    del learning_rate, kwargs
    planner = LEHGPRM(map_data, start, goal)
    return planner.plan(n_points=n_points, k_neighbors=k_neighbors)


__all__ = ["LEHGPRM", "le_hg_prm"]
