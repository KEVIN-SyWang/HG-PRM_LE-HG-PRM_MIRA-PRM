from __future__ import annotations

import numpy as np

from .types import Point


def sample_from_distribution(
    grid: np.ndarray,
    n: int,
    rng: np.random.Generator,
    p: np.ndarray | None = None,
    reserved: list[Point] | None = None,
) -> list[Point]:
    """Sample unique free-space roadmap points without replacement.

    Parameters
    ----------
    grid:
        Two-dimensional occupancy grid. Values greater than zero are free.
    n:
        Total number of returned points, including ``reserved`` points.
    rng:
        NumPy random generator used for reproducible sampling.
    p:
        Optional cell-wise sampling mass. It is normalized over free cells.
    reserved:
        Endpoints or mission points that must be included in the roadmap.

    Notes
    -----
    Weighted sampling uses the Gumbel top-k trick, which gives sampling
    without replacement and produces nested prefixes when the same random
    seed is reused across different roadmap budgets.
    """
    height, width = grid.shape
    clean_reserved: list[Point] = []
    reserved_seen: set[Point] = set()
    for raw in reserved or []:
        point = (int(raw[0]), int(raw[1]))
        if not (0 <= point[0] < height and 0 <= point[1] < width) or grid[point] <= 0:
            raise ValueError(f"reserved roadmap point is outside free space: {point}")
        if point not in reserved_seen:
            clean_reserved.append(point)
            reserved_seen.add(point)

    free = np.argwhere(grid > 0)
    if reserved_seen:
        keep = np.fromiter(
            ((int(row), int(col)) not in reserved_seen for row, col in free),
            dtype=bool,
            count=len(free),
        )
        free = free[keep]
    if len(free) == 0:
        return clean_reserved

    probabilities = None
    if p is not None:
        probabilities = np.asarray(p[free[:, 0], free[:, 1]], dtype=float)
        total = float(probabilities.sum())
        probabilities = probabilities / total if total > 0 else None

    k = min(max(0, int(n) - len(clean_reserved)), len(free))
    sampled: list[Point] = []
    if k > 0:
        uniform_keys = np.clip(rng.random(len(free)), 1e-15, 1.0 - 1e-15)
        if probabilities is None:
            scores = uniform_keys
        else:
            with np.errstate(divide="ignore"):
                scores = np.log(probabilities) - np.log(-np.log(uniform_keys))
        indices = np.argsort(scores, kind="stable")[-k:]
        sampled = [
            (int(free[index, 0]), int(free[index, 1]))
            for index in np.atleast_1d(indices)
        ]

    output: list[Point] = []
    seen: set[Point] = set()
    for point in clean_reserved + sampled:
        if point not in seen:
            output.append(point)
            seen.add(point)
    return output
