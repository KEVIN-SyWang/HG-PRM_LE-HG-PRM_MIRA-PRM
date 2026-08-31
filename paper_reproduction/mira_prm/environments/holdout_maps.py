"""Deterministic procedural maps reserved for  unseen-map evaluation.

These maps deliberately do not call, copy, or mutate any of the hand-authored
BESS development maps.  A map is generated only from its declared family,
seed, dimensions, and service-point count.  The resulting :class:`BESSMap` is
read-only and carries an independently reproducible SHA-256 fingerprint.

The generators cover three topology families that are absent from the 
development set:

``maze``
    A connected perfect maze with long, winding corridors.
``rooms``
    A dungeon-like collection of open rooms joined by a sparse corridor tree.
``random_obstacle``
    A mostly open field containing seeded rectangular and elliptical islands.

The module is intentionally self-contained.  In particular, it imports only
the ``BESSMap`` data type from ``bess_maps`` and never imports a development
map factory.
"""

from __future__ import annotations

from collections import deque
import hashlib
import json
import operator
from types import MappingProxyType
from typing import Iterable, Mapping

import numpy as np

from .bess_maps import BESSMap
from ..types import Point


HOLDOUT_GENERATOR_VERSION = "-holdout-1"
HOLDOUT_SPLIT_NAME = "unseen_holdout"
HOLDOUT_FAMILIES = ("maze", "rooms", "random_obstacle")
DEVELOPMENT_MAP_NAMES = frozenset({"regular", "cross_zone", "bottleneck", "dynamic"})

_BORDER = 3
_MIN_HEIGHT = 48
_MIN_WIDTH = 64
_MIN_SERVICE_POINTS = 8
_FAMILY_SALTS = {
    "maze": 0x4D415A45,
    "rooms": 0x524F4F4D,
    "random_obstacle": 0x52414E44,
}


class FrozenHoldoutMap(BESSMap):
    """A ``BESSMap`` whose fields and contained data cannot be modified."""

    def __init__(
        self,
        name: str,
        grid: np.ndarray,
        start: Point,
        service_points: Mapping[str, Point],
        service_zones: Mapping[str, str],
        closures: Mapping[str, tuple[slice, slice]],
    ) -> None:
        object.__setattr__(self, "_holdout_frozen", False)
        super().__init__(
            name,
            grid,
            start,
            service_points,  # type: ignore[arg-type]
            service_zones,  # type: ignore[arg-type]
            closures,  # type: ignore[arg-type]
        )
        object.__setattr__(self, "_holdout_frozen", True)

    def __setattr__(self, name: str, value: object) -> None:
        if getattr(self, "_holdout_frozen", False):
            raise AttributeError("holdout maps are immutable")
        object.__setattr__(self, name, value)


def _rng_for(family: str, map_seed: int, height: int, width: int) -> np.random.RandomState:
    # A canonical digest avoids Python's process-randomized string hashing.
    # RandomState's MT19937 stream is retained for reproducibility across the
    # oldest supported archived environments as well as current NumPy.
    seed = operator.index(map_seed)
    specification = f"{seed}:{_FAMILY_SALTS[family]}:{height}:{width}".encode("ascii")
    seed32 = int.from_bytes(hashlib.sha256(specification).digest()[:4], "little")
    return np.random.RandomState(seed32)


def _seal_boundary(grid: np.ndarray) -> None:
    grid[:_BORDER, :] = 0
    grid[-_BORDER:, :] = 0
    grid[:, :_BORDER] = 0
    grid[:, -_BORDER:] = 0


def _carve_square(grid: np.ndarray, point: Point, radius: int = 1) -> None:
    r, c = point
    grid[max(_BORDER, r - radius):min(grid.shape[0] - _BORDER, r + radius + 1),
         max(_BORDER, c - radius):min(grid.shape[1] - _BORDER, c + radius + 1)] = 1


def _carve_axis_corridor(
    grid: np.ndarray,
    first: Point,
    second: Point,
    radius: int,
    horizontal_first: bool,
) -> None:
    """Carve a deterministic L-shaped corridor between two cells."""
    r1, c1 = first
    r2, c2 = second
    bend = (r1, c2) if horizontal_first else (r2, c1)
    for (ra, ca), (rb, cb) in ((first, bend), (bend, second)):
        r0, r3 = sorted((ra, rb))
        c0, c3 = sorted((ca, cb))
        grid[
            max(_BORDER, r0 - radius):min(grid.shape[0] - _BORDER, r3 + radius + 1),
            max(_BORDER, c0 - radius):min(grid.shape[1] - _BORDER, c3 + radius + 1),
        ] = 1


def _generate_maze(height: int, width: int, rng: np.random.RandomState) -> np.ndarray:
    grid = np.zeros((height, width), dtype=np.uint8)
    # A lower-frequency, seven-cell-wide maze remains topologically unlike the
    # development layouts without making every fixed-budget roadmap fail for
    # the trivial reason that one sample is needed at hundreds of unit turns.
    # This density was calibrated on generator geometry only, before freezing
    # any  holdout result.
    spacing = 14
    rows = list(range(_BORDER + 4, height - _BORDER - 3, spacing))
    cols = list(range(_BORDER + 4, width - _BORDER - 3, spacing))
    if len(rows) < 2 or len(cols) < 2:  # guarded by public dimension checks
        raise ValueError("dimensions are too small for maze generation")

    visited = {(0, 0)}
    stack = [(0, 0)]
    _carve_square(grid, (rows[0], cols[0]), radius=3)
    directions = ((-1, 0), (1, 0), (0, -1), (0, 1))
    while stack:
        cr, cc = stack[-1]
        options = []
        for dr, dc in directions:
            nr, nc = cr + dr, cc + dc
            if 0 <= nr < len(rows) and 0 <= nc < len(cols) and (nr, nc) not in visited:
                options.append((nr, nc))
        if not options:
            stack.pop()
            continue
        nr, nc = options[int(rng.randint(0, len(options)))]
        a = (rows[cr], cols[cc])
        b = (rows[nr], cols[nc])
        grid[min(a[0], b[0]) - 3:max(a[0], b[0]) + 4,
             min(a[1], b[1]) - 3:max(a[1], b[1]) + 4] = 1
        visited.add((nr, nc))
        stack.append((nr, nc))
    _seal_boundary(grid)
    return grid


def _generate_rooms(height: int, width: int, rng: np.random.RandomState) -> np.ndarray:
    grid = np.zeros((height, width), dtype=np.uint8)
    area = height * width
    room_count = max(8, min(18, area // 2400))
    min_rh, max_rh = max(7, height // 14), max(10, height // 6)
    min_rw, max_rw = max(9, width // 16), max(14, width // 6)
    centers: list[Point] = []

    for _ in range(room_count):
        room_h = int(rng.randint(min_rh, max_rh + 1))
        room_w = int(rng.randint(min_rw, max_rw + 1))
        r0 = int(rng.randint(_BORDER + 2, height - _BORDER - room_h - 1))
        c0 = int(rng.randint(_BORDER + 2, width - _BORDER - room_w - 1))
        grid[r0:r0 + room_h, c0:c0 + room_w] = 1
        centers.append((r0 + room_h // 2, c0 + room_w // 2))

    # Randomized Prim tree: every room is connected, but the sparse topology
    # and large chambers differ materially from both the maze and BESS layouts.
    remaining = set(range(1, len(centers)))
    connected = {0}
    while remaining:
        candidates: list[tuple[int, int, int]] = []
        for i in sorted(connected):
            for j in sorted(remaining):
                distance = abs(centers[i][0] - centers[j][0]) + abs(centers[i][1] - centers[j][1])
                candidates.append((distance, i, j))
        shortest = min(item[0] for item in candidates)
        tied = [item for item in candidates if item[0] == shortest]
        _, i, j = tied[int(rng.randint(0, len(tied)))]
        _carve_axis_corridor(
            grid,
            centers[i],
            centers[j],
            radius=2,
            horizontal_first=bool(rng.randint(0, 2)),
        )
        connected.add(j)
        remaining.remove(j)

    # Add a small, seeded number of cycles so this is not simply a tree under
    # every seed while retaining sparse room-to-room connectivity.
    for _ in range(max(1, room_count // 5)):
        i, j = (int(x) for x in rng.choice(room_count, size=2, replace=False))
        _carve_axis_corridor(
            grid,
            centers[i],
            centers[j],
            radius=1,
            horizontal_first=bool(rng.randint(0, 2)),
        )
    _seal_boundary(grid)
    return grid


def _generate_random_obstacle(
    height: int,
    width: int,
    rng: np.random.RandomState,
) -> np.ndarray:
    grid = np.ones((height, width), dtype=np.uint8)
    _seal_boundary(grid)
    obstacle_count = max(14, (height * width) // 950)

    for _ in range(obstacle_count):
        center_r = int(rng.randint(_BORDER + 7, height - _BORDER - 7))
        center_c = int(rng.randint(_BORDER + 7, width - _BORDER - 7))
        half_h = int(rng.randint(3, max(4, height // 18) + 1))
        half_w = int(rng.randint(4, max(5, width // 18) + 1))
        r0, r1 = max(_BORDER, center_r - half_h), min(height - _BORDER, center_r + half_h + 1)
        c0, c1 = max(_BORDER, center_c - half_w), min(width - _BORDER, center_c + half_w + 1)
        if bool(rng.randint(0, 2)):
            grid[r0:r1, c0:c1] = 0
        else:
            rr, cc = np.ogrid[r0:r1, c0:c1]
            mask = ((rr - center_r) / max(half_h, 1)) ** 2 + ((cc - center_c) / max(half_w, 1)) ** 2 <= 1.0
            view = grid[r0:r1, c0:c1]
            view[mask] = 0

    # A seed-controlled open spine guarantees a substantial connected region
    # without prescribing any holdout mission or copying a development map.
    anchor_a = (_BORDER + 5, _BORDER + 5)
    anchor_b = (height - _BORDER - 6, width - _BORDER - 6)
    _carve_axis_corridor(
        grid,
        anchor_a,
        anchor_b,
        radius=2,
        horizontal_first=bool(rng.randint(0, 2)),
    )
    _seal_boundary(grid)
    return grid


def _component_mask(grid: np.ndarray, start: Point) -> np.ndarray:
    mask = np.zeros(grid.shape, dtype=bool)
    if grid[start] <= 0:
        return mask
    queue: deque[Point] = deque([start])
    mask[start] = True
    while queue:
        r, c = queue.popleft()
        for dr, dc in ((-1, 0), (1, 0), (0, -1), (0, 1)):
            nr, nc = r + dr, c + dc
            if (
                0 <= nr < grid.shape[0]
                and 0 <= nc < grid.shape[1]
                and not mask[nr, nc]
                and grid[nr, nc] > 0
            ):
                mask[nr, nc] = True
                queue.append((nr, nc))
    return mask


def _largest_component(grid: np.ndarray) -> tuple[np.ndarray, Point]:
    unseen = grid.astype(bool, copy=True)
    best = np.zeros(grid.shape, dtype=bool)
    best_start = (_BORDER, _BORDER)
    for r, c in np.argwhere(unseen):
        point = (int(r), int(c))
        if not unseen[point]:
            continue
        component = _component_mask(grid, point)
        unseen[component] = False
        if int(component.sum()) > int(best.sum()):
            best = component
            best_start = point
    if not best.any():
        raise RuntimeError("generator produced no traversable component")
    return best, best_start


def _nearest_component_point(component: np.ndarray, target: Point) -> Point:
    points = np.argwhere(component)
    delta = points - np.asarray(target, dtype=np.int64)
    distances = np.sum(delta * delta, axis=1)
    best = points[int(np.argmin(distances))]
    return int(best[0]), int(best[1])


def _farthest_service_points(
    component: np.ndarray,
    start: Point,
    count: int,
    rng: np.random.RandomState,
) -> list[Point]:
    candidates = np.argwhere(component)
    # Subsample only very large open components.  The stable stride keeps the
    # selection inexpensive without introducing machine-dependent ordering.
    if len(candidates) > 20_000:
        stride = int(np.ceil(len(candidates) / 20_000))
        candidates = candidates[::stride]
    candidate_values = candidates.astype(np.int64, copy=False)
    start_value = np.asarray(start, dtype=np.int64)
    min_distance = np.sum((candidate_values - start_value) ** 2, axis=1)
    selected: list[Point] = []
    available = np.ones(len(candidate_values), dtype=bool)

    for _ in range(count):
        eligible = np.flatnonzero(available)
        if not len(eligible):
            break
        scores = min_distance[eligible]
        best_score = int(scores.max())
        tied = eligible[scores == best_score]
        chosen_index = int(tied[int(rng.randint(0, len(tied)))])
        point_array = candidate_values[chosen_index]
        point = int(point_array[0]), int(point_array[1])
        selected.append(point)
        available[chosen_index] = False
        distances = np.sum((candidate_values - point_array) ** 2, axis=1)
        min_distance = np.minimum(min_distance, distances)
    if len(selected) != count:
        raise RuntimeError("generated component cannot supply all service points")
    return selected


def _ensure_reachable(grid: np.ndarray, start: Point, points: Iterable[Point]) -> None:
    """Deterministically open an L corridor if a selected endpoint is cut off."""
    for point in points:
        reachable = _component_mask(grid, start)
        if not reachable[point]:
            # This is a defensive repair path.  Current selectors use only the
            # largest component, so a repair signals a future generator change.
            _carve_axis_corridor(grid, start, point, radius=1, horizontal_first=True)
    _seal_boundary(grid)


def _freeze_map(
    family: str,
    map_seed: int,
    grid: np.ndarray,
    start: Point,
    points: list[Point],
) -> FrozenHoldoutMap:
    service_points = {f"H{i + 1:02d}": point for i, point in enumerate(points)}
    region_names = ("holdout_north", "holdout_middle", "holdout_south")
    service_zones = {
        name: region_names[min(2, (point[0] * 3) // grid.shape[0])]
        for name, point in service_points.items()
    }
    immutable_grid = np.ascontiguousarray(grid, dtype=np.uint8)
    immutable_grid.setflags(write=False)
    name = f"holdout-{family}-s{map_seed}-h{grid.shape[0]}-w{grid.shape[1]}"
    return FrozenHoldoutMap(
        name=name,
        grid=immutable_grid,
        start=(int(start[0]), int(start[1])),
        service_points=MappingProxyType(service_points),
        service_zones=MappingProxyType(service_zones),
        closures=MappingProxyType({}),
    )


def generate_holdout_map(
    family: str,
    map_seed: int,
    height: int = 160,
    width: int = 220,
    service_point_count: int = 12,
) -> FrozenHoldoutMap:
    """Generate one immutable, connected map in the frozen unseen split.

    Parameters are part of the experimental unit and are all encoded in the
    returned map name and fingerprint.  At least eight service points are
    required so that the standard multi-query mission generators remain valid.
    """
    if family not in HOLDOUT_FAMILIES:
        raise KeyError(f"unknown holdout family: {family!r}")
    height = operator.index(height)
    width = operator.index(width)
    service_point_count = operator.index(service_point_count)
    map_seed = operator.index(map_seed)
    if height < _MIN_HEIGHT or width < _MIN_WIDTH:
        raise ValueError(f"holdout maps must be at least {_MIN_HEIGHT}x{_MIN_WIDTH}")
    if service_point_count < _MIN_SERVICE_POINTS:
        raise ValueError(f"at least {_MIN_SERVICE_POINTS} service points are required")

    rng = _rng_for(family, map_seed, height, width)
    generators = {
        "maze": _generate_maze,
        "rooms": _generate_rooms,
        "random_obstacle": _generate_random_obstacle,
    }
    grid = generators[family](height, width, rng)
    component, _ = _largest_component(grid)
    preferred_start = (height - _BORDER - 5, _BORDER + 5)
    start = _nearest_component_point(component, preferred_start)
    points = _farthest_service_points(component, start, service_point_count, rng)
    _ensure_reachable(grid, start, points)

    # The repair helper may have changed connectivity; require every declared
    # endpoint to pass the final four-connected audit before freezing the map.
    reachable = _component_mask(grid, start)
    if not all(reachable[point] for point in points):
        raise RuntimeError("holdout reachability audit failed")
    return _freeze_map(family, map_seed, grid, start, points)


def holdout_map_hash(env: BESSMap) -> str:
    """Return a canonical SHA-256 digest of all experiment-relevant fields."""
    closures = {
        name: [
            [region[0].start, region[0].stop, region[0].step],
            [region[1].start, region[1].stop, region[1].step],
        ]
        for name, region in sorted(env.closures.items())
    }
    metadata = {
        "name": env.name,
        "shape": list(env.grid.shape),
        "dtype": str(env.grid.dtype),
        "start": list(env.start),
        "service_points": {name: list(point) for name, point in sorted(env.service_points.items())},
        "service_zones": dict(sorted(env.service_zones.items())),
        "closures": closures,
    }
    digest = hashlib.sha256()
    digest.update(json.dumps(metadata, sort_keys=True, separators=(",", ":")).encode("utf-8"))
    digest.update(memoryview(np.ascontiguousarray(env.grid)).cast("B"))
    return digest.hexdigest()


def manifest_hash(manifest: Mapping[str, object]) -> str:
    """Hash a manifest, excluding its optional self-hash field."""
    content = dict(manifest)
    content.pop("manifest_sha256", None)
    encoded = json.dumps(content, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(encoded).hexdigest()


def build_holdout_manifest(
    map_seeds: Iterable[int],
    families: Iterable[str] = HOLDOUT_FAMILIES,
    height: int = 160,
    width: int = 220,
    service_point_count: int = 12,
) -> dict[str, object]:
    """Build a canonical manifest that freezes an unseen-map experiment set."""
    requested_families = tuple(dict.fromkeys(families))
    unknown = sorted(set(requested_families) - set(HOLDOUT_FAMILIES))
    if unknown:
        raise KeyError(f"unknown holdout families: {unknown}")
    seeds = tuple(sorted({operator.index(seed) for seed in map_seeds}))
    maps = []
    for family in HOLDOUT_FAMILIES:
        if family not in requested_families:
            continue
        for map_seed in seeds:
            env = generate_holdout_map(
                family,
                map_seed,
                height=height,
                width=width,
                service_point_count=service_point_count,
            )
            maps.append(
                {
                    "family": family,
                    "map_seed": map_seed,
                    "name": env.name,
                    "height": height,
                    "width": width,
                    "service_point_count": service_point_count,
                    "map_sha256": holdout_map_hash(env),
                }
            )
    manifest: dict[str, object] = {
        "generator_version": HOLDOUT_GENERATOR_VERSION,
        "split": HOLDOUT_SPLIT_NAME,
        "development_maps_reused": False,
        "families": list(requested_families),
        "map_seeds": list(seeds),
        "maps": maps,
    }
    manifest["manifest_sha256"] = manifest_hash(manifest)
    return manifest


__all__ = [
    "DEVELOPMENT_MAP_NAMES",
    "FrozenHoldoutMap",
    "HOLDOUT_FAMILIES",
    "HOLDOUT_GENERATOR_VERSION",
    "HOLDOUT_SPLIT_NAME",
    "build_holdout_manifest",
    "generate_holdout_map",
    "holdout_map_hash",
    "manifest_hash",
]
