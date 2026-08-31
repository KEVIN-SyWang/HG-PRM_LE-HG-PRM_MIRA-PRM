from __future__ import annotations

import math
import time

import numpy as np

from .types import Path, Point


SQRT2 = math.sqrt(2.0)


def euclidean(a: Point, b: Point) -> float:
    """Return Euclidean distance in grid-cell coordinates."""
    return math.hypot(a[0] - b[0], a[1] - b[1])


def bresenham_line(a: Point, b: Point) -> list[Point]:
    """Rasterize a line between integer grid points."""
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
    """Return every grid cell touched by a segment between two cell centers.

    At an exact corner crossing both side-adjacent cells are included. This
    gives roadmap edges the same no-corner-cutting semantics as 8-connected
    grid search.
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

    def append(point: Point) -> None:
        if point not in seen:
            points.append(point)
            seen.add(point)

    while ir < nr or ic < nc:
        # Compare the next horizontal/vertical boundary crossing times using
        # integer arithmetic to avoid floating-point corner ambiguity.
        lhs = (1 + 2 * ir) * nc
        rhs = (1 + 2 * ic) * nr
        if lhs == rhs:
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
    """Return whether the entire segment lies in free space."""
    if grid.ndim != 2:
        raise ValueError("collision grid must be two-dimensional")
    height, width = grid.shape
    for row, col in supercover_line(a, b):
        if not (0 <= row < height and 0 <= col < width) or grid[row, col] <= 0:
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
    """Return total polyline length; ``None`` represents an infinite failure."""
    if not path or len(path) < 2:
        return float("inf") if path is None else 0.0
    return float(sum(euclidean(a, b) for a, b in zip(path[:-1], path[1:])))


def path_turning(path: Path | None) -> float:
    """Return the mean absolute turning angle in radians."""
    if not path or len(path) < 3:
        return 0.0
    total = 0.0
    count = 0
    for index in range(1, len(path) - 1):
        first = np.asarray(path[index], dtype=float) - np.asarray(path[index - 1], dtype=float)
        second = np.asarray(path[index + 1], dtype=float) - np.asarray(path[index], dtype=float)
        first_norm, second_norm = np.linalg.norm(first), np.linalg.norm(second)
        if first_norm > 1e-12 and second_norm > 1e-12:
            cosine = float(np.clip(np.dot(first, second) / (first_norm * second_norm), -1.0, 1.0))
            total += math.acos(cosine)
            count += 1
    return total / max(count, 1)


def path_turn_count(path: Path | None, threshold_degrees: float = 5.0) -> int:
    """Count direction changes larger than a small numerical threshold."""
    if not path or len(path) < 3:
        return 0
    threshold = math.radians(float(threshold_degrees))
    count = 0
    for index in range(1, len(path) - 1):
        first = np.asarray(path[index], dtype=float) - np.asarray(path[index - 1], dtype=float)
        second = np.asarray(path[index + 1], dtype=float) - np.asarray(path[index], dtype=float)
        first_norm, second_norm = np.linalg.norm(first), np.linalg.norm(second)
        if first_norm > 1e-12 and second_norm > 1e-12:
            cosine = float(np.clip(np.dot(first, second) / (first_norm * second_norm), -1.0, 1.0))
            if math.acos(cosine) > threshold:
                count += 1
    return count


def path_total_turning(path: Path | None) -> float:
    """Return the total absolute turning angle in radians."""
    if not path or len(path) < 3:
        return 0.0
    total = 0.0
    for index in range(1, len(path) - 1):
        first = np.asarray(path[index], dtype=float) - np.asarray(path[index - 1], dtype=float)
        second = np.asarray(path[index + 1], dtype=float) - np.asarray(path[index], dtype=float)
        first_norm, second_norm = np.linalg.norm(first), np.linalg.norm(second)
        if first_norm > 1e-12 and second_norm > 1e-12:
            cosine = float(np.clip(np.dot(first, second) / (first_norm * second_norm), -1.0, 1.0))
            total += math.acos(cosine)
    return float(total)


def greedy_smooth(path: Path | None, grid: np.ndarray) -> Path | None:
    """Shortcut a path greedily while preserving collision freedom."""
    if path is None or len(path) < 3:
        return path
    output = [path[0]]
    index = 0
    while index < len(path) - 1:
        chosen = index + 1
        for candidate in range(len(path) - 1, index + 1, -1):
            if collision_free(grid, path[index], path[candidate]):
                chosen = candidate
                break
        output.append(path[chosen])
        index = chosen
    return output


def apply_common_postprocessing(query, grid: np.ndarray):
    """Apply a deterministic collision-checked shortcut rule to planner output."""
    if query.metadata.get("_common_postprocessed", False):
        return query
    started = time.perf_counter()
    raw_length = path_length(query.path)
    raw_turning = path_turning(query.path)
    if query.success:
        query.path = greedy_smooth(query.path, grid)
    query.metadata["raw_path_length"] = raw_length
    query.metadata["raw_path_turning"] = raw_turning
    query.metadata["executed_path_length"] = path_length(query.path)
    query.metadata["executed_path_turning"] = path_turning(query.path)
    query.metadata["executed_turn_count"] = path_turn_count(query.path)
    query.metadata["executed_total_turning"] = path_total_turning(query.path)
    query.metadata["postprocess_time"] = time.perf_counter() - started
    query.metadata["_common_postprocessed"] = True
    return query


def edge_bbox(a: Point, b: Point) -> tuple[int, int, int, int]:
    """Return the axis-aligned bounding box of one roadmap edge."""
    return min(a[0], b[0]), max(a[0], b[0]), min(a[1], b[1]), max(a[1], b[1])


def bbox_overlaps(a: tuple[int, int, int, int], b: tuple[int, int, int, int]) -> bool:
    """Return whether two axis-aligned bounding boxes overlap."""
    return not (a[1] < b[0] or b[1] < a[0] or a[3] < b[2] or b[3] < a[2])


def changed_bbox(mask: np.ndarray) -> tuple[int, int, int, int] | None:
    """Return the minimal bounding box containing all changed cells."""
    points = np.argwhere(mask)
    if len(points) == 0:
        return None
    return (
        int(points[:, 0].min()),
        int(points[:, 0].max()),
        int(points[:, 1].min()),
        int(points[:, 1].max()),
    )
