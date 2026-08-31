from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from ..types import Point


@dataclass
class BESSMap:
    name: str
    grid: np.ndarray
    start: Point
    service_points: dict[str, Point]
    service_zones: dict[str, str]
    closures: dict[str, tuple[slice, slice]]


def _base_grid(h: int = 160, w: int = 220) -> np.ndarray:
    g = np.ones((h, w), dtype=np.uint8)
    g[:3, :] = 0; g[-3:, :] = 0; g[:, :3] = 0; g[:, -3:] = 0
    return g


def _rect(g, r0, r1, c0, c1, val=0):
    g[r0:r1, c0:c1] = val


def _ensure_free(g: np.ndarray, points: dict[str, Point], radius: int = 2):
    for r, c in points.values():
        g[max(0, r-radius):r+radius+1, max(0, c-radius):c+radius+1] = 1


def regular_bess() -> BESSMap:
    g = _base_grid()
    pts, zones = {}, {}
    # Two banks of battery cabinets with a broad central inspection corridor.
    rows = [18, 55, 92, 129]
    for i, r in enumerate(rows):
        _rect(g, r, r+18, 20, 74)
        _rect(g, r, r+18, 146, 200)
        pts[f"B{i+1}L"] = (r+9, 82); zones[f"B{i+1}L"] = "battery"
        pts[f"B{i+1}R"] = (r+9, 138); zones[f"B{i+1}R"] = "battery"
    # central PCS blocks at two ends, preserving cross aisles
    _rect(g, 12, 38, 96, 124)
    _rect(g, 122, 148, 96, 124)
    pts["PCS-N"] = (45, 110); zones["PCS-N"] = "pcs"
    pts["PCS-S"] = (115, 110); zones["PCS-S"] = "pcs"
    pts["CTRL"] = (80, 110); zones["CTRL"] = "control"
    _ensure_free(g, pts)
    return BESSMap("regular", g, (80, 12), pts, zones, {})


def cross_zone_bess() -> BESSMap:
    g = _base_grid()
    pts, zones = {}, {}
    # Battery zone (left)
    for i, r in enumerate([18, 52, 86, 120]):
        _rect(g, r, r+17, 18, 70)
        pts[f"BAT-{i+1}"] = (r+8, 78); zones[f"BAT-{i+1}"] = "battery"
        pts[f"BAT-{i+1}B"] = (r+8, 12); zones[f"BAT-{i+1}B"] = "battery"
    # PCS zone (upper right)
    for i, c in enumerate([126, 165]):
        _rect(g, 18, 58, c, c+25)
        pts[f"PCS-{i+1}"] = (66, c+12); zones[f"PCS-{i+1}"] = "pcs"
    # Auxiliary / power-conversion zone (lower right)
    _rect(g, 92, 136, 126, 151)
    _rect(g, 92, 136, 170, 198)
    pts["AUX-1"] = (84, 138); zones["AUX-1"] = "auxiliary"
    pts["AUX-2"] = (84, 184); zones["AUX-2"] = "auxiliary"
    pts["CTRL-1"] = (145, 160); zones["CTRL-1"] = "control"
    pts["FIRE-1"] = (80, 108); zones["FIRE-1"] = "safety"
    # A partition wall with two gates creates cross-zone structure.
    _rect(g, 4, 156, 103, 109)
    _rect(g, 42, 58, 103, 109, 1)
    _rect(g, 104, 120, 103, 109, 1)
    _ensure_free(g, pts)
    return BESSMap("cross_zone", g, (145, 18), pts, zones, {})


def bottleneck_bess() -> BESSMap:
    g = _base_grid()
    pts, zones = {}, {}
    # Three chambers separated by walls with narrow gates.
    _rect(g, 3, 157, 72, 78)
    _rect(g, 3, 157, 144, 150)
    for r0, r1 in [(30, 42), (112, 124)]:
        _rect(g, r0, r1, 72, 78, 1)
    for r0, r1 in [(70, 82), (132, 144)]:
        _rect(g, r0, r1, 144, 150, 1)
    # equipment islands
    for r, c, label, zone in [
        (18,18,"BAT-A1","battery"),(90,18,"BAT-A2","battery"),
        (18,90,"PCS-B1","pcs"),(100,90,"PCS-B2","pcs"),
        (22,166,"AUX-C1","auxiliary"),(92,166,"AUX-C2","auxiliary")]:
        _rect(g, r, r+28, c, c+34)
        pts[label] = (r+14, c+42 if c < 170 else c-8); zones[label] = zone
    pts["GATE-1"]=(36,82); zones["GATE-1"]="transition"
    pts["GATE-2"]=(76,136); zones["GATE-2"]="transition"
    pts["CTRL"]=(145,190); zones["CTRL"]="control"
    _ensure_free(g, pts)
    return BESSMap("bottleneck", g, (145, 18), pts, zones, {})


def dynamic_bess() -> BESSMap:
    env = cross_zone_bess()
    g = env.grid.copy()
    closures = {
        "gate_upper": (slice(42, 58), slice(98, 114)),
        "gate_lower": (slice(104, 120), slice(98, 114)),
        "pcs_aisle": (slice(70, 78), slice(118, 202)),
    }
    return BESSMap("dynamic", g, env.start, env.service_points.copy(), env.service_zones.copy(), closures)


def get_bess_map(name: str) -> BESSMap:
    table = {
        "regular": regular_bess,
        "cross_zone": cross_zone_bess,
        "bottleneck": bottleneck_bess,
        "dynamic": dynamic_bess,
    }
    if name not in table:
        raise KeyError(f"Unknown BESS map: {name}")
    return table[name]()


def apply_closure(env: BESSMap, closure_name: str) -> tuple[np.ndarray, np.ndarray]:
    if closure_name not in env.closures:
        raise KeyError(closure_name)
    new_grid = env.grid.copy()
    sl = env.closures[closure_name]
    before = new_grid.copy()
    new_grid[sl] = 0
    changed = before != new_grid
    return new_grid, changed
