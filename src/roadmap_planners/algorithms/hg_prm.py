"""HG-PRM implementation adapted from the authors' original research code.

The planning logic in this module is intentionally kept aligned with the
original ``HG-PRM/hg_prm.py`` source supplied by the authors. Public-release
changes are limited to English documentation, package imports, type hints, and
minor removal of unused imports. Sampling, graph construction, collision
checking, A* search, path shortcutting, defaults, and timing placement are not
redesigned here.
"""

from __future__ import annotations

import time
from typing import TypeAlias

import networkx as nx
import numpy as np
from scipy.spatial import KDTree

Point: TypeAlias = tuple[int, int]
Path: TypeAlias = list[Point]


class HGPRM:
    """Heuristic-Guided Probabilistic Roadmap planner.

    Parameters
    ----------
    map_data:
        Two-dimensional binary occupancy grid. The original implementation
        uses ``1`` for free cells and ``0`` for obstacles.
    start, goal:
        Grid coordinates in ``(row, column)`` order.
    """

    name = "HG-PRM"

    def __init__(self, map_data: np.ndarray, start: Point, goal: Point) -> None:
        self.map_data = map_data
        self.start = tuple(start)
        self.goal = tuple(goal)
        self.height, self.width = map_data.shape

    def adaptive_sampling(self, n_points: int = 500) -> list[Point]:
        """Sample roadmap nodes from free space.

        This preserves the original source behavior: the start and goal are
        inserted first, and the remaining nodes are sampled without replacement
        from cells whose occupancy value is exactly ``1``.
        """
        points: list[Point] = [self.start, self.goal]

        free_space_points = np.column_stack(np.where(self.map_data == 1))
        if len(free_space_points) > n_points - 2:
            indices = np.random.choice(
                len(free_space_points), n_points - 2, replace=False
            )
            for idx in indices:
                points.append(tuple(free_space_points[idx]))
        else:
            for point in free_space_points:
                points.append(tuple(point))

        return points

    def build_roadmap(
        self, points: list[Point], k_neighbors: int = 8
    ) -> nx.Graph:
        """Construct the k-nearest-neighbor roadmap."""
        graph = nx.Graph()

        for index, point in enumerate(points):
            graph.add_node(index, pos=point)

        tree = KDTree(points)

        for index, point in enumerate(points):
            _, indices = tree.query(
                point, k=min(k_neighbors + 1, len(points))
            )

            for neighbor_idx in indices[1:]:
                if neighbor_idx == index:
                    continue

                neighbor_point = points[neighbor_idx]
                if self.collision_check(point, neighbor_point):
                    distance = np.linalg.norm(
                        np.array(point) - np.array(neighbor_point)
                    )
                    graph.add_edge(index, neighbor_idx, weight=distance)

        return graph

    def collision_check(self, point1: Point, point2: Point) -> bool:
        """Check a segment using the original Bresenham grid traversal."""
        x1, y1 = int(point1[0]), int(point1[1])
        x2, y2 = int(point2[0]), int(point2[1])

        points = self._get_line_points(x1, y1, x2, y2)
        for x, y in points:
            if (
                x < 0
                or x >= self.height
                or y < 0
                or y >= self.width
                or self.map_data[x, y] == 0
            ):
                return False
        return True

    @staticmethod
    def _get_line_points(
        x1: int, y1: int, x2: int, y2: int
    ) -> list[Point]:
        """Return Bresenham line cells between two grid coordinates."""
        points: list[Point] = []
        dx = abs(x2 - x1)
        dy = abs(y2 - y1)
        x, y = x1, y1
        sx = -1 if x1 > x2 else 1
        sy = -1 if y1 > y2 else 1

        if dx > dy:
            err = dx / 2.0
            while x != x2:
                points.append((x, y))
                err -= dy
                if err < 0:
                    y += sy
                    err += dx
                x += sx
        else:
            err = dy / 2.0
            while y != y2:
                points.append((x, y))
                err -= dx
                if err < 0:
                    x += sx
                    err += dy
                y += sy

        points.append((x, y))
        return points

    def find_path(self, graph: nx.Graph, points: list[Point]) -> Path | None:
        """Run A* on the roadmap with the Euclidean heuristic."""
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
            path_nodes = nx.astar_path(
                graph,
                start_idx,
                goal_idx,
                heuristic=lambda u, v: np.linalg.norm(
                    np.array(points[u]) - np.array(points[v])
                ),
                weight="weight",
            )
            return [points[index] for index in path_nodes]
        except nx.NetworkXNoPath:
            return None

    def optimize_path(self, path: Path | None) -> Path | None:
        """Apply the original farthest-visible shortcutting step."""
        if path is None or len(path) < 3:
            return path
        return self._shortcut_path(path)

    def _shortcut_path(self, path: Path) -> Path:
        """Greedily connect each retained node to the farthest visible node."""
        if len(path) < 3:
            return path

        optimized = [path[0]]
        index = 0

        while index < len(path) - 1:
            next_idx = index + 1
            for candidate in range(len(path) - 1, index, -1):
                if self.collision_check(path[index], path[candidate]):
                    next_idx = candidate
                    break
            optimized.append(path[next_idx])
            index = next_idx

        return optimized

    def plan(
        self, n_points: int = 400, k_neighbors: int = 6
    ) -> tuple[Path | None, float, int, list]:
        """Run the original HG-PRM planning pipeline.

        Returns
        -------
        path, planning_time, node_count, auxiliary_data
            The fourth value is kept as an empty list to preserve the original
            function interface used by the authors' experiment code.
        """
        start_time = time.time()

        try:
            points = self.adaptive_sampling(n_points)
            graph = self.build_roadmap(points, k_neighbors)
            raw_path = self.find_path(graph, points)

            if raw_path:
                final_path = self.optimize_path(raw_path)
                total_time = time.time() - start_time
                return final_path, total_time, len(points), []

            total_time = time.time() - start_time
            return None, total_time, len(points), []

        except Exception as exc:  # Preserves the original fail-soft interface.
            print(f"Planning error: {exc}")
            return None, 0, 0, []


def hg_prm(
    map_data: np.ndarray,
    start: Point,
    goal: Point,
    n_points: int = 400,
    k_neighbors: int = 6,
) -> tuple[Path | None, float, int, list]:
    """Functional interface matching the authors' original HG-PRM code."""
    planner = HGPRM(map_data, start, goal)
    return planner.plan(n_points=n_points, k_neighbors=k_neighbors)


__all__ = ["HGPRM", "hg_prm"]
