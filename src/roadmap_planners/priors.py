from __future__ import annotations

import math

import numpy as np
from scipy.ndimage import distance_transform_edt, gaussian_filter

from .geometry import bresenham_line
from .types import Point


# Private 8-connected A* used only to create conservative coarse mission guides.
# It is intentionally not exported as a standalone planner.
_GRID_MOVES = [
    (-1, 0, 1.0), (1, 0, 1.0), (0, -1, 1.0), (0, 1, 1.0),
    (-1, -1, math.sqrt(2.0)), (-1, 1, math.sqrt(2.0)),
    (1, -1, math.sqrt(2.0)), (1, 1, math.sqrt(2.0)),
]


def _octile(a: Point, b: Point) -> float:
    dr, dc = abs(a[0] - b[0]), abs(a[1] - b[1])
    return max(dr, dc) + (math.sqrt(2.0) - 1.0) * min(dr, dc)


def _grid_astar(grid: np.ndarray, start: Point, goal: Point):
    import heapq
    from .types import QueryResult

    start = (int(start[0]), int(start[1]))
    goal = (int(goal[0]), int(goal[1]))
    height, width = grid.shape
    if not (0 <= start[0] < height and 0 <= start[1] < width):
        return QueryResult(None, 0.0, False)
    if not (0 <= goal[0] < height and 0 <= goal[1] < width):
        return QueryResult(None, 0.0, False)
    if grid[start] <= 0 or grid[goal] <= 0:
        return QueryResult(None, 0.0, False)

    queue = [(0.0, 0.0, start)]
    costs = {start: 0.0}
    parent: dict[Point, Point] = {}
    closed: set[Point] = set()
    expansions = 0
    while queue:
        _, g_cost, current = heapq.heappop(queue)
        if current in closed:
            continue
        closed.add(current)
        expansions += 1
        if current == goal:
            path = [current]
            while current != start:
                current = parent[current]
                path.append(current)
            path.reverse()
            return QueryResult(path, 0.0, True, expansions=expansions)

        row, col = current
        for dr, dc, step_cost in _GRID_MOVES:
            nr, nc = row + dr, col + dc
            nxt = (nr, nc)
            if not (0 <= nr < height and 0 <= nc < width) or grid[nxt] <= 0:
                continue
            # Prevent diagonal corner cutting.
            if dr != 0 and dc != 0:
                if grid[row + dr, col] <= 0 or grid[row, col + dc] <= 0:
                    continue
            next_g = g_cost + step_cost
            if next_g < costs.get(nxt, float("inf")):
                costs[nxt] = next_g
                parent[nxt] = current
                heapq.heappush(queue, (next_g + _octile(nxt, goal), next_g, nxt))

    return QueryResult(None, 0.0, False, expansions=expansions)


def normalize_on_free(x: np.ndarray, grid: np.ndarray) -> np.ndarray:
    y = np.asarray(x, dtype=float).copy()
    y[grid <= 0] = 0.0
    maximum = y.max()
    if maximum > 0:
        y /= maximum
    return y


def geometry_prior(
    grid: np.ndarray, clearance_field: np.ndarray | None = None
) -> np.ndarray:
    distance = (
        distance_transform_edt(grid > 0)
        if clearance_field is None
        else np.asarray(clearance_field, dtype=float)
    )
    score = np.zeros_like(distance, dtype=float)
    valid = grid > 0
    score[(distance >= 2) & (distance < 5)] = 1.0
    score[(distance >= 5) & (distance < 12)] = 0.78
    score[(distance >= 12) & (distance < 24)] = 0.48
    score[distance >= 24] = 0.30
    score[(distance < 2) | (~valid)] = 0.0
    return normalize_on_free(gaussian_filter(score, 1.2), grid)


def conservative_coarse_grid(grid: np.ndarray, factor: int = 4) -> np.ndarray:
    """Downsample occupancy while never declaring a partly blocked block free."""
    if factor < 2:
        raise ValueError("guide downsample factor must be at least 2")
    if grid.ndim != 2:
        raise ValueError("guide grid must be two-dimensional")
    height, width = grid.shape
    coarse_height = math.ceil(height / factor)
    coarse_width = math.ceil(width / factor)
    # Padding with free cells preserves the original partial-edge-block
    # semantics: only in-bounds cells decide whether the final block is free.
    padded = np.ones(
        (coarse_height * factor, coarse_width * factor), dtype=bool
    )
    padded[:height, :width] = grid > 0
    blocks = padded.reshape(
        coarse_height, factor, coarse_width, factor
    )
    return blocks.all(axis=(1, 3)).astype(np.uint8)


def _nearest_free_cell(grid: np.ndarray, point: Point) -> Point | None:
    free = np.argwhere(grid > 0)
    if len(free) == 0:
        return None
    target = np.asarray(point, dtype=float)
    index = int(np.argmin(np.sum((free - target) ** 2, axis=1)))
    return int(free[index, 0]), int(free[index, 1])


def coarse_guide_path(
    grid: np.ndarray, start: Point, goal: Point, factor: int = 4
) -> list[Point]:
    """Build a cheap, non-exact guide on a conservative coarse occupancy map.

    This guide is a sampling/refinement hint and is never returned as the
    final planned path.
    """
    coarse = conservative_coarse_grid(grid, factor)
    return _coarse_guide_from_prebuilt(grid, coarse, start, goal, factor)


def _coarse_guide_from_prebuilt(
    grid: np.ndarray,
    coarse: np.ndarray,
    start: Point,
    goal: Point,
    factor: int,
) -> list[Point]:
    coarse_start = _nearest_free_cell(
        coarse, (int(start[0] // factor), int(start[1] // factor))
    )
    coarse_goal = _nearest_free_cell(
        coarse, (int(goal[0] // factor), int(goal[1] // factor))
    )
    if coarse_start is None or coarse_goal is None:
        return []
    query = _grid_astar(coarse, coarse_start, coarse_goal)
    if not query.success or not query.path:
        return []
    height, width = grid.shape
    guide: list[Point] = []
    for row, col in query.path:
        fine = (
            min(row * factor + factor // 2, height - 1),
            min(col * factor + factor // 2, width - 1),
        )
        if grid[fine] > 0 and (not guide or fine != guide[-1]):
            guide.append(fine)
    return guide


def mission_flow_prior(
    grid: np.ndarray,
    route_points: list[Point],
    sigma: float = 7.0,
    coarse_factor: int = 4,
    bottleneck_gain: float = 0.0,
    clearance_field: np.ndarray | None = None,
) -> tuple[np.ndarray, list[list[Point]]]:
    """Return an ordered mission-flow field and one guide per query.

    Repeated transitions add repeated mass, so the field represents mission
    demand rather than a binary union of guide tubes.  A bounded clearance
    factor emphasizes structurally critical gates without eliminating broad
    free-space support.  Repeated and reversed query pairs reuse a guide.
    """
    flow_impulses = np.zeros_like(grid, dtype=float)
    guide_paths: list[list[Point]] = []
    clearance = (
        distance_transform_edt(grid > 0)
        if clearance_field is None
        else np.asarray(clearance_field, dtype=float)
    )
    if bottleneck_gain > 0:
        # 1 in open space and up to (1 + gain) near constrained passages.
        point_weights = 1.0 + bottleneck_gain * np.exp(-clearance / 6.0)
    else:
        point_weights = None
    guide_cache: dict[tuple[Point, Point], list[Point]] = {}
    coarse = conservative_coarse_grid(grid, coarse_factor)
    for start, goal in zip(route_points[:-1], route_points[1:]):
        if (start, goal) in guide_cache:
            guide = guide_cache[(start, goal)]
        elif (goal, start) in guide_cache:
            guide = list(reversed(guide_cache[(goal, start)]))
        else:
            guide = _coarse_guide_from_prebuilt(
                grid, coarse, start, goal, factor=coarse_factor
            )
            guide_cache[(start, goal)] = guide
        guide_paths.append(guide)
        if guide:
            for first, second in zip(guide[:-1], guide[1:]):
                for row, col in bresenham_line(first, second):
                    if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1]:
                        flow_impulses[row, col] += (
                            float(point_weights[row, col])
                            if point_weights is not None
                            else 1.0
                        )
            for row, col in guide:
                flow_impulses[row, col] += (
                    float(point_weights[row, col])
                    if point_weights is not None
                    else 1.0
                )
    flow = gaussian_filter(flow_impulses, sigma=max(1.0, sigma))
    return normalize_on_free(flow, grid), guide_paths


def inspection_prior(
    grid: np.ndarray,
    points: list[Point],
    sigma: float = 10.0,
    *,
    clearance_scale: float = 10.0,
    open_floor: float = 0.28,
    mission_field: np.ndarray | None = None,
    overlap_suppression: float = 0.72,
    clearance_field: np.ndarray | None = None,
) -> np.ndarray:
    """Endpoint-support prior complementary to the mission-flow field.

    An unconditional endpoint Gaussian can duplicate mission-flow mass in open
    areas. Constrained endpoints therefore receive stronger
    impulses according to local clearance, while cells already strongly covered
    by the mission-flow field are softly suppressed.  The floor preserves
    support for every required inspection pose, so this is not an endpoint
    removal heuristic.
    """
    values = np.zeros_like(grid, dtype=float)
    clearance = (
        distance_transform_edt(grid > 0)
        if clearance_field is None
        else np.asarray(clearance_field, dtype=float)
    )
    scale = max(float(clearance_scale), 1e-6)
    floor = float(np.clip(open_floor, 0.0, 1.0))
    for row, col in points:
        if 0 <= row < grid.shape[0] and 0 <= col < grid.shape[1] and grid[row, col] > 0:
            constrained = math.exp(-float(clearance[row, col]) / scale)
            endpoint_weight = floor + (1.0 - floor) * constrained
            values[row, col] += endpoint_weight
    field = gaussian_filter(values, sigma=max(1.0, sigma))
    if mission_field is not None and overlap_suppression > 0:
        m = normalize_on_free(mission_field, grid)
        suppression = 1.0 - float(np.clip(overlap_suppression, 0.0, 0.95)) * m
        field *= np.clip(suppression, 0.05, 1.0)
    return normalize_on_free(field, grid)


def combined_sampling_distribution(
    grid: np.ndarray,
    geometry: np.ndarray,
    mission: np.ndarray,
    inspection: np.ndarray,
    epsilon_uniform: float,
    geometry_weight: float,
    mission_weight: float,
    inspection_weight: float,
) -> np.ndarray:
    """Mix priors using their configured *probability mass*.

    Converting each active field to a probability density before mixing makes
    the configured convex weights equal to actual probability mass. Mixing
    independently peak-normalized images would make the effective mass depend
    on each field's spatial footprint.
    """
    free = grid > 0
    uniform = np.zeros_like(grid, dtype=float)
    uniform[free] = 1.0
    uniform = uniform / max(uniform.sum(), 1.0)

    def as_pdf(field: np.ndarray) -> np.ndarray | None:
        out = np.asarray(field, dtype=float).copy()
        out[~free] = 0.0
        total = float(out.sum())
        return out / total if total > 0 else None

    components = []
    for weight, field in (
        (geometry_weight, geometry),
        (mission_weight, mission),
        (inspection_weight, inspection),
    ):
        pdf = as_pdf(field)
        if weight > 0 and pdf is not None:
            components.append((float(weight), pdf))
    if not components:
        return uniform
    active_weight = sum(weight for weight, _ in components)
    task = sum(weight * pdf for weight, pdf in components) / active_weight
    probability = epsilon_uniform * uniform + (1.0 - epsilon_uniform) * task
    probability[~free] = 0
    return probability / max(probability.sum(), 1e-12)
