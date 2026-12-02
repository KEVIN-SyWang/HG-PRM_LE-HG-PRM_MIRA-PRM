"""Exact checker for integer-coordinate paths on a binary occupancy grid."""

from fractions import Fraction
from numbers import Integral


def _point(value, shape):
    if len(value) != 2 or any(isinstance(v, bool) or not isinstance(v, Integral) for v in value):
        return None
    point = tuple(int(v) for v in value)
    if any(not 0 <= coordinate < limit for coordinate, limit in zip(point, shape)):
        return None
    return point


def _hits_cell(a, b, center):
    # Intersect the two closed positional slabs with the segment parameter [0, 1].
    lo, hi = Fraction(0), Fraction(1)
    for origin, end, middle in zip(a, b, center):
        lower, upper = 2 * (middle - origin) - 1, 2 * (middle - origin) + 1
        displacement = 2 * (end - origin)
        if displacement == 0:
            if not lower <= 0 <= upper:
                return False
            continue
        t0, t1 = sorted((Fraction(lower, displacement), Fraction(upper, displacement)))
        lo, hi = max(lo, t0), min(hi, t1)
        if lo > hi:
            return False
    return True


def _clear_segment(grid, a, b):
    rows = range(min(a[0], b[0]), max(a[0], b[0]) + 1)
    columns = range(min(a[1], b[1]), max(a[1], b[1]) + 1)
    return all(grid[r, c] > 0 or not _hits_cell(a, b, (r, c))
               for r in rows for c in columns)


def check_path(grid, path, start, goal):
    """Accept an endpoint-exact polyline that avoids every closed occupied cell."""
    if not path or len(grid.shape) != 2:
        return False
    points = [_point(value, grid.shape) for value in path]
    if any(point is None for point in points):
        return False
    if points[0] != tuple(start) or points[-1] != tuple(goal):
        return False
    if len(points) == 1:
        return _clear_segment(grid, points[0], points[0])
    return all(_clear_segment(grid, a, b) for a, b in zip(points, points[1:]))
