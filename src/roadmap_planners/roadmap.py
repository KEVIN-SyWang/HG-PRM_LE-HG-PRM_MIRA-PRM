from __future__ import annotations

import heapq
import math
from dataclasses import dataclass

import numpy as np
from scipy.spatial import KDTree

from .geometry import bbox_overlaps, collision_free, edge_bbox, euclidean
from .types import Path, Point, QueryResult


@dataclass
class EdgeInfo:
    weight: float
    bbox: tuple[int, int, int, int]


class Roadmap:
    """Mutable undirected roadmap with stable, append-only point indices.

    A map update may deactivate a sample but never renumber it, so cached
    segment state can safely retain node identifiers. Adjacency entries are
    symmetric, the KD-tree contains active nodes only, and replacing the grid
    clears the collision cache before any edge is reused or revalidated.
    """

    def __init__(self, grid: np.ndarray):
        self.grid = grid
        self.points: list[Point] = []
        self.active: list[bool] = []
        self.index: dict[Point, int] = {}
        self.adj: dict[int, dict[int, EdgeInfo]] = {}
        self._tree: KDTree | None = None
        self._tree_indices: list[int] = []
        self._collision_cache: dict[tuple[Point, Point], bool] = {}
        self.collision_checks = 0
        self.collision_cache_hits = 0

    def copy_grid(self, grid: np.ndarray) -> None:
        """Install an updated occupancy grid without changing node indices."""

        self.grid = grid
        self._collision_cache.clear()
        # Keep indices stable but deactivate samples swallowed by a newly
        # occupied region.  Their incident edges cannot remain traversable.
        for index, point in enumerate(self.points):
            now_active = bool(grid[point] > 0)
            if self.active[index] and not now_active:
                for neighbor in list(self.adj[index]):
                    self.adj[neighbor].pop(index, None)
                self.adj[index].clear()
            self.active[index] = now_active
        self._tree = None
        self._tree_indices = []

    def __len__(self) -> int:
        return len(self.points)

    @property
    def active_count(self) -> int:
        return int(sum(self.active))

    @property
    def edge_count(self) -> int:
        return int(sum(len(nbrs) for nbrs in self.adj.values()) // 2)

    @property
    def component_count(self) -> int:
        remaining = {i for i, enabled in enumerate(self.active) if enabled}
        count = 0
        while remaining:
            count += 1
            seed = remaining.pop()
            stack = [seed]
            while stack:
                current = stack.pop()
                for neighbor in self.adj[current]:
                    if self.active[neighbor] and neighbor in remaining:
                        remaining.remove(neighbor)
                        stack.append(neighbor)
        return count

    def add_point(self, p: Point) -> int:
        p = (int(p[0]), int(p[1]))
        if p in self.index:
            index = self.index[p]
            if self.grid[p] > 0 and not self.active[index]:
                self.active[index] = True
                self._tree = None
            return index
        idx = len(self.points)
        self.points.append(p)
        self.active.append(bool(self.grid[p] > 0))
        self.index[p] = idx
        self.adj[idx] = {}
        self._tree = None
        return idx

    def add_points(self, points: list[Point]) -> list[int]:
        return [self.add_point(p) for p in points]

    def _is_free(self, a: Point, b: Point) -> bool:
        key = (a, b) if a <= b else (b, a)
        if key not in self._collision_cache:
            self.collision_checks += 1
            self._collision_cache[key] = collision_free(self.grid, a, b)
        else:
            self.collision_cache_hits += 1
        return self._collision_cache[key]

    def segment_is_free(self, a: Point, b: Point) -> bool:
        """Return a cached collision-check result for one straight segment.

        This public wrapper is used by planners whose post-processing stage
        intentionally shares collision checks with roadmap construction.
        """
        return self._is_free(a, b)

    def rebuild_tree(self) -> None:
        self._tree_indices = [i for i, enabled in enumerate(self.active) if enabled]
        if self._tree_indices:
            self._tree = KDTree(
                np.asarray([self.points[i] for i in self._tree_indices], dtype=float)
            )
        else:
            self._tree = None

    def nearest_distances(
        self, points: list[Point], indices: list[int] | None = None
    ) -> np.ndarray:
        if not points:
            return np.asarray([], dtype=float)
        if indices is None:
            if self._tree is None:
                self.rebuild_tree()
            tree = self._tree
        else:
            valid = [i for i in indices if 0 <= i < len(self.points) and self.active[i]]
            tree = (
                KDTree(np.asarray([self.points[i] for i in valid], dtype=float))
                if valid
                else None
            )
        if tree is None:
            return np.full(len(points), np.inf, dtype=float)
        distance, _ = tree.query(np.asarray(points, dtype=float), k=1)
        return np.asarray(distance, dtype=float)

    def component_indices(self, point: Point) -> list[int]:
        index = self.index.get(point)
        if index is None or not self.active[index]:
            return []
        seen = {index}
        stack = [index]
        while stack:
            current = stack.pop()
            for neighbor in self.adj[current]:
                if self.active[neighbor] and neighbor not in seen:
                    seen.add(neighbor)
                    stack.append(neighbor)
        return sorted(seen)

    def connect_indices(self, indices: list[int], k_neighbors: int, adaptive_k=None) -> int:
        """Connect active indices with symmetric collision-checked k-NN edges."""

        if len(self.points) < 2:
            return 0
        if self._tree is None:
            self.rebuild_tree()
        added = 0
        assert self._tree is not None
        active_indices = [i for i in indices if self.active[i]]
        if not active_indices:
            return 0
        k_values = {
            i: min(
                max(
                    1,
                    int(
                        adaptive_k(self.points[i], k_neighbors)
                        if adaptive_k
                        else k_neighbors
                    ),
                ),
                len(self.points) - 1,
            )
            for i in active_indices
        }
        query_k = min(max(k_values.values()) + 1, len(self._tree_indices))
        distances, neighbors = self._tree.query(
            np.asarray([self.points[i] for i in active_indices], dtype=float),
            k=query_k,
        )
        distances = np.atleast_2d(distances)
        neighbors = np.atleast_2d(neighbors)
        for row, i in enumerate(active_indices):
            if not self.active[i]:
                continue
            p = self.points[i]
            k = k_values[i]
            ordered = sorted(
                zip(
                    np.atleast_1d(distances[row]).tolist(),
                    np.atleast_1d(neighbors[row]).tolist(),
                ),
                key=lambda item: (float(item[0]), int(item[1])),
            )
            for _, tree_index in ordered[: min(k + 1, len(ordered))]:
                j = self._tree_indices[int(tree_index)]
                if i == j or j in self.adj[i]:
                    continue
                q = self.points[j]
                if self._is_free(p, q):
                    w = euclidean(p, q)
                    info = EdgeInfo(w, edge_bbox(p, q))
                    self.adj[i][j] = info
                    self.adj[j][i] = info
                    added += 1
        return added

    def connect_all(self, k_neighbors: int, adaptive_k=None) -> int:
        self.rebuild_tree()
        return self.connect_indices(
            list(range(len(self.points))), k_neighbors, adaptive_k=adaptive_k
        )

    def connect_new_points(
        self, new_indices: list[int], k_neighbors: int, adaptive_k=None
    ) -> int:
        self.rebuild_tree()
        return self.connect_indices(new_indices, k_neighbors, adaptive_k=adaptive_k)

    def ensure_endpoint(self, p: Point, k_neighbors: int, adaptive_k=None) -> int:
        existed = p in self.index
        idx = self.add_point(p)
        if not existed or not self.adj[idx]:
            self.connect_new_points([idx], k_neighbors, adaptive_k=adaptive_k)
        return idx

    def astar(self, start: Point, goal: Point) -> QueryResult:
        import time
        t0 = time.perf_counter()
        h, w = self.grid.shape
        if not (0 <= start[0] < h and 0 <= start[1] < w and 0 <= goal[0] < h and 0 <= goal[1] < w):
            return QueryResult(None, time.perf_counter() - t0, False)
        if self.grid[start] <= 0 or self.grid[goal] <= 0:
            return QueryResult(None, time.perf_counter() - t0, False)
        if start not in self.index or goal not in self.index:
            return QueryResult(None, time.perf_counter() - t0, False)
        s, g = self.index[start], self.index[goal]
        if not self.active[s] or not self.active[g]:
            return QueryResult(None, time.perf_counter() - t0, False)
        pq = [(0.0, 0.0, s)]
        costs = {s: 0.0}
        parent: dict[int, int] = {}
        closed = set()
        expansions = 0
        while pq:
            _, gc, u = heapq.heappop(pq)
            if u in closed:
                continue
            closed.add(u)
            expansions += 1
            if u == g:
                ids = [u]
                while u != s:
                    u = parent[u]
                    ids.append(u)
                ids.reverse()
                return QueryResult([self.points[i] for i in ids], time.perf_counter() - t0, True, expansions=expansions)
            for v, info in self.adj[u].items():
                if not self.active[v]:
                    continue
                ng = gc + info.weight
                if ng < costs.get(v, float("inf")):
                    costs[v] = ng
                    parent[v] = u
                    h = euclidean(self.points[v], goal)
                    heapq.heappush(pq, (ng + h, ng, v))
        return QueryResult(None, time.perf_counter() - t0, False, expansions=expansions)


    def astar_dynamic_weight(self, start: Point, goal: Point, extra_weight: float) -> QueryResult:
        """Roadmap A* with a goal-decaying heuristic weight.

        ``extra_weight=0`` is ordinary A*. For positive values the heuristic
        is strongest far from the goal and continuously decays toward one as
        path cost accumulates. HG-PRM uses this search rule; MIRA-PRM uses the
        standard roadmap A* method.
        """
        import time
        t0 = time.perf_counter()
        height, width = self.grid.shape
        if not (
            0 <= start[0] < height and 0 <= start[1] < width
            and 0 <= goal[0] < height and 0 <= goal[1] < width
        ):
            return QueryResult(None, time.perf_counter() - t0, False)
        if self.grid[start] <= 0 or self.grid[goal] <= 0:
            return QueryResult(None, time.perf_counter() - t0, False)
        if start not in self.index or goal not in self.index:
            return QueryResult(None, time.perf_counter() - t0, False)
        start_id, goal_id = self.index[start], self.index[goal]
        if not self.active[start_id] or not self.active[goal_id]:
            return QueryResult(None, time.perf_counter() - t0, False)

        queue = [(0.0, 0.0, start_id)]
        costs = {start_id: 0.0}
        parent: dict[int, int] = {}
        closed = set()
        expansions = 0
        while queue:
            _, g_cost, node = heapq.heappop(queue)
            if node in closed:
                continue
            closed.add(node)
            expansions += 1
            if node == goal_id:
                ids = [node]
                while node != start_id:
                    node = parent[node]
                    ids.append(node)
                ids.reverse()
                return QueryResult(
                    [self.points[index] for index in ids],
                    time.perf_counter() - t0,
                    True,
                    expansions=expansions,
                )
            for neighbor, info in self.adj[node].items():
                if not self.active[neighbor]:
                    continue
                next_g = g_cost + info.weight
                if next_g >= costs.get(neighbor, float("inf")):
                    continue
                costs[neighbor] = next_g
                parent[neighbor] = node
                h_cost = euclidean(self.points[neighbor], goal)
                progress_weight = 1.0 + max(0.0, float(extra_weight)) * (
                    h_cost / max(next_g + h_cost, 1e-12)
                )
                heapq.heappush(
                    queue,
                    (next_g + progress_weight * h_cost, next_g, neighbor),
                )
        return QueryResult(
            None, time.perf_counter() - t0, False, expansions=expansions
        )

    def invalidate_edges_in_bbox(self, bbox: tuple[int, int, int, int]) -> tuple[int, int]:
        """Recheck only edges whose cached bounding boxes overlap a map edit."""

        candidates = []
        seen = set()
        for u, nbrs in self.adj.items():
            for v, info in nbrs.items():
                key = (min(u, v), max(u, v))
                if key in seen:
                    continue
                seen.add(key)
                if bbox_overlaps(info.bbox, bbox):
                    candidates.append((u, v))
        removed = 0
        for u, v in candidates:
            if not collision_free(self.grid, self.points[u], self.points[v]):
                self.adj[u].pop(v, None)
                self.adj[v].pop(u, None)
                removed += 1
        return len(candidates), removed
