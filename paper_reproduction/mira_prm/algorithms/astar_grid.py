from __future__ import annotations

import heapq
import math
import time

import numpy as np

from ..types import Point, QueryResult


MOVES = [
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, math.sqrt(2)), (-1, 1, math.sqrt(2)),
    (1, -1, math.sqrt(2)), (1, 1, math.sqrt(2)),
]


def _octile(a: Point, b: Point) -> float:
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (math.sqrt(2) - 1) * min(dr, dc)


def astar_grid(grid: np.ndarray, start: Point, goal: Point) -> QueryResult:
    t0 = time.perf_counter()
    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    h, w = grid.shape
    if not (0 <= start[0] < h and 0 <= start[1] < w):
        return QueryResult(None, time.perf_counter() - t0, False)
    if not (0 <= goal[0] < h and 0 <= goal[1] < w):
        return QueryResult(None, time.perf_counter() - t0, False)
    if grid[start] <= 0 or grid[goal] <= 0:
        return QueryResult(None, time.perf_counter() - t0, False)

    pq = [(0.0, 0.0, start)]
    g = {start: 0.0}
    parent: dict[Point, Point] = {}
    closed = set()
    expansions = 0
    while pq:
        _, gc, cur = heapq.heappop(pq)
        if cur in closed:
            continue
        closed.add(cur)
        expansions += 1
        if cur == goal:
            path = [cur]
            while cur != start:
                cur = parent[cur]
                path.append(cur)
            path.reverse()
            return QueryResult(path, time.perf_counter() - t0, True, expansions=expansions)

        r, c = cur
        for dr, dc, cost in MOVES:
            nr, nc = r + dr, c + dc
            nxt = (nr, nc)
            if not (0 <= nr < h and 0 <= nc < w) or grid[nxt] <= 0:
                continue
            if dr != 0 and dc != 0:
                if grid[r + dr, c] <= 0 or grid[r, c + dc] <= 0:
                    continue
            ng = gc + cost
            if ng < g.get(nxt, float("inf")):
                g[nxt] = ng
                parent[nxt] = cur
                heapq.heappush(pq, (ng + _octile(nxt, goal), ng, nxt))

    return QueryResult(None, time.perf_counter() - t0, False, expansions=expansions)
