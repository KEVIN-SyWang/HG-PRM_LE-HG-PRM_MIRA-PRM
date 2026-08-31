from __future__ import annotations

import math
import time
from typing import Iterable

import numpy as np

from .types import Path, Point


SQRT2 = math.sqrt(2.0)


def euclidean(a: Point, b: Point) -> float:
    return math.hypot(a[0] - b[0], a[1] - b[1])


def bresenham_line(a: Point, b: Point) -> list[Point]:
    r0, c0 = map(int, a)
    r1, c1 = map(int, b)
    points: list[Point] = []
    dr = abs(r1 - r0)
    dc = abs(c1 - c0)
    sr = 1 if r0 < r1 else -1
    sc = 1 if c0 < c1 else -1
    err = dr - dc
    r, c = r0, c0
    while True:
        points.append((r, c))
        if r == r1 and c == c1:
            break
        e2 = 2 * err
        if e2 > -dc:
            err -= dc
            r += sr
        if e2 < dr:
            err += dr
            c += sc
    return points


def supercover_line(a: Point, b: Point) -> list[Point]:
    """Return every grid cell touched by a segment between two cell centres.

    At an exact corner crossing both side-adjacent cells are included.  This
    gives roadmap edges the same no-corner-cutting semantics as grid A*.
    """
    r0, c0 = map(int, a)
    r1, c1 = map(int, b)
    dr, dc = r1 - r0, c1 - c0
    nr, nc = abs(dr), abs(dc)
    sr = 0 if dr == 0 else (1 if dr > 0 else -1)
    sc = 0 if dc == 0 else (1 if dc > 0 else -1)
    r, c = r0, c0
    ir = ic = 0
    points: list[Point] = [(r, c)]
    seen = {(r, c)}

    def append(p: Point) -> None:
        if p not in seen:
            points.append(p)
            seen.add(p)

    while ir < nr or ic < nc:
        # Compare the next horizontal/vertical boundary-crossing times using
        # integer arithmetic to avoid floating-point corner ambiguities.
        lhs = (1 + 2 * ir) * nc
        rhs = (1 + 2 * ic) * nr
        if lhs == rhs:
            # The segment passes exactly through a grid corner.  Requiring
            # both side cells prevents diagonal motion through touching walls.
            if sr:
                append((r + sr, c))
            if sc:
                append((r, c + sc))
            r += sr
            c += sc
            ir += 1
            ic += 1
            append((r, c))
        elif lhs < rhs:
            r += sr
            ir += 1
            append((r, c))
        else:
            c += sc
            ic += 1
            append((r, c))
    return points


def collision_free(grid: np.ndarray, a: Point, b: Point) -> bool:
    if grid.ndim != 2:
        raise ValueError("collision grid must be two-dimensional")
    h, w = grid.shape
    for r, c in supercover_line(a, b):
        if not (0 <= r < h and 0 <= c < w) or grid[r, c] <= 0:
            return False
    return True


def path_collision_free(grid: np.ndarray, path: Path | None) -> bool:
    """Validate all vertices and segments of a returned path."""
    if not path:
        return False
    if len(path) == 1:
        return collision_free(grid, path[0], path[0])
    return all(collision_free(grid, a, b) for a, b in zip(path[:-1], path[1:]))


def path_length(path: Path | None) -> float:
    if not path or len(path) < 2:
        return float("inf") if path is None else 0.0
    return float(sum(euclidean(a, b) for a, b in zip(path[:-1], path[1:])))


def path_turning(path: Path | None) -> float:
    if not path or len(path) < 3:
        return 0.0
    total = 0.0
    n = 0
    for i in range(1, len(path) - 1):
        v1 = np.asarray(path[i], dtype=float) - np.asarray(path[i - 1], dtype=float)
        v2 = np.asarray(path[i + 1], dtype=float) - np.asarray(path[i], dtype=float)
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 1e-12 and n2 > 1e-12:
            x = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            total += math.acos(x)
            n += 1
    return total / max(n, 1)


def path_turn_count(path: Path | None, threshold_degrees: float = 5.0) -> int:
    """Count executed direction changes larger than a small numerical threshold."""
    if not path or len(path) < 3:
        return 0
    threshold = math.radians(float(threshold_degrees))
    count = 0
    for i in range(1, len(path) - 1):
        v1 = np.asarray(path[i], dtype=float) - np.asarray(path[i - 1], dtype=float)
        v2 = np.asarray(path[i + 1], dtype=float) - np.asarray(path[i], dtype=float)
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 1e-12 and n2 > 1e-12:
            cosine = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            if math.acos(cosine) > threshold:
                count += 1
    return count


def path_total_turning(path: Path | None) -> float:
    """Total absolute turning angle in radians."""
    if not path or len(path) < 3:
        return 0.0
    total = 0.0
    for i in range(1, len(path) - 1):
        v1 = np.asarray(path[i], dtype=float) - np.asarray(path[i - 1], dtype=float)
        v2 = np.asarray(path[i + 1], dtype=float) - np.asarray(path[i], dtype=float)
        n1, n2 = np.linalg.norm(v1), np.linalg.norm(v2)
        if n1 > 1e-12 and n2 > 1e-12:
            cosine = float(np.clip(np.dot(v1, v2) / (n1 * n2), -1.0, 1.0))
            total += math.acos(cosine)
    return float(total)


def path_grid_cells(path: Path | None) -> list[Point]:
    """Return the ordered supercover cells touched by the complete path.

    Adjacent segments share one endpoint; that endpoint is emitted once.  The
    function deliberately uses the same no-corner-cutting rasterization as the
    collision checker, so safety and clearance have one geometric contract.
    """

    if not path:
        return []
    if len(path) == 1:
        return [(int(path[0][0]), int(path[0][1]))]
    cells: list[Point] = []
    for index, (first, second) in enumerate(zip(path[:-1], path[1:])):
        segment = supercover_line(first, second)
        cells.extend(segment if index == 0 else segment[1:])
    return cells


def path_clearance_profile(
    path: Path | None,
    grid: np.ndarray,
    *,
    clearance_field: np.ndarray | None = None,
) -> dict[str, float | int]:
    """Evaluate full-segment clearance in grid-cell units.

    ``minimum`` is the primary safety endpoint.  The 5th percentile and mean
    describe the lower tail and typical path exposure without hiding a single
    collision.  Occupied and out-of-bounds cells are counted explicitly.
    """

    if not path:
        return {
            "minimum": float("nan"),
            "p05": float("nan"),
            "mean": float("nan"),
            "cells_checked": 0,
            "collision_cells": 0,
            "invalid_segments": 0,
            "out_of_bounds_cells": 0,
        }
    if grid.ndim != 2:
        raise ValueError("clearance grid must be two-dimensional")
    if clearance_field is None:
        from scipy.ndimage import distance_transform_edt

        clearance_field = distance_transform_edt(grid > 0)
    field = np.asarray(clearance_field, dtype=float)
    if field.shape != grid.shape:
        raise ValueError("clearance field shape must match grid")

    height, width = grid.shape
    cells = path_grid_cells(path)
    values: list[float] = []
    collision_cells = 0
    out_of_bounds = 0
    for row, col in cells:
        if not (0 <= row < height and 0 <= col < width):
            out_of_bounds += 1
            collision_cells += 1
            values.append(0.0)
        else:
            value = float(field[row, col])
            values.append(value)
            if grid[row, col] <= 0:
                collision_cells += 1

    invalid_segments = 0
    for first, second in zip(path[:-1], path[1:]):
        if not collision_free(grid, first, second):
            invalid_segments += 1
    array = np.asarray(values, dtype=float)
    return {
        "minimum": float(np.min(array)) if array.size else float("nan"),
        "p05": float(np.percentile(array, 5)) if array.size else float("nan"),
        "mean": float(np.mean(array)) if array.size else float("nan"),
        "cells_checked": int(array.size),
        "collision_cells": int(collision_cells),
        "invalid_segments": int(invalid_segments),
        "out_of_bounds_cells": int(out_of_bounds),
    }


def path_min_clearance(
    path: Path | None,
    grid: np.ndarray,
    *,
    clearance_field: np.ndarray | None = None,
) -> float:
    """Minimum clearance over every supercover cell touched by every segment."""

    return float(
        path_clearance_profile(
            path, grid, clearance_field=clearance_field
        )["minimum"]
    )


def greedy_smooth(path: Path | None, grid: np.ndarray) -> Path | None:
    if path is None or len(path) < 3:
        return path
    out = [path[0]]
    i = 0
    while i < len(path) - 1:
        chosen = i + 1
        for j in range(len(path) - 1, i + 1, -1):
            if collision_free(grid, path[i], path[j]):
                chosen = j
                break
        out.append(path[chosen])
        i = chosen
    return out


def apply_common_postprocessing(query, grid: np.ndarray):
    """Apply the same collision-checked shortcut rule to every planner.

    Both raw and executed-path metrics are retained.  This removes the previous implementation
    bias where roadmap methods were smoothed but grid A* was not.
    """
    if query.metadata.get("_common_postprocessed", False):
        return query
    started = time.perf_counter()
    raw = path_length(query.path)
    raw_turning = path_turning(query.path)
    if query.success:
        query.path = greedy_smooth(query.path, grid)
    query.metadata["raw_path_length"] = raw
    query.metadata["raw_path_turning"] = raw_turning
    query.metadata["executed_path_length"] = path_length(query.path)
    query.metadata["executed_path_turning"] = path_turning(query.path)
    query.metadata["executed_turn_count"] = path_turn_count(query.path)
    query.metadata["executed_total_turning"] = path_total_turning(query.path)
    query.metadata["postprocess_time"] = time.perf_counter() - started
    query.metadata["_common_postprocessed"] = True
    return query


def attach_evaluation_metrics(
    query,
    grid: np.ndarray,
    *,
    clearance_field: np.ndarray | None = None,
):
    """Attach collision and full-segment clearance metrics outside planning time."""

    started = time.perf_counter()
    profile = path_clearance_profile(
        query.path, grid, clearance_field=clearance_field
    )
    query.metadata.update(
        {
            "executed_path_length": path_length(query.path),
            "executed_path_turning": path_turning(query.path),
            "executed_turn_count": path_turn_count(query.path),
            "executed_total_turning": path_total_turning(query.path),
            "executed_min_clearance": profile["minimum"],
            "executed_clearance_p05": profile["p05"],
            "executed_mean_clearance": profile["mean"],
            "clearance_cells_checked": profile["cells_checked"],
            "collision_cells": profile["collision_cells"],
            "invalid_segments": profile["invalid_segments"],
            "out_of_bounds_cells": profile["out_of_bounds_cells"],
            "metric_evaluation_time": time.perf_counter() - started,
            "clearance_schema": "full_segment_supercover_edt",
        }
    )
    return query


def edge_bbox(a: Point, b: Point) -> tuple[int, int, int, int]:
    return min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])


def bbox_overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    return not (a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2])


def changed_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    pts = np.argwhere(mask)
    if len(pts) == 0:
        return None
    return int(pts[:, 0].min()), int(pts[:, 0].max()), int(pts[:, 1].min()), int(pts[:, 1].max())


def unique_points(points: Iterable[Point]) -> list[Point]:
    seen = set()
    out = []
    for p in points:
        q = (int(p[0]), int(p[1]))
        if q not in seen:
            seen.add(q)
            out.append(q)
    return out
