from __future__ import annotations

import random
import math
from dataclasses import dataclass

from .bess_maps import BESSMap
from ..types import Point


@dataclass
class Mission:
    mission_id: int
    start: Point
    targets: list[Point]
    target_names: list[str]
    pattern: str

    @property
    def route_points(self) -> list[Point]:
        return [self.start] + self.targets


def _sample_names(env: BESSMap, n_targets: int, pattern: str, rng: random.Random) -> list[str]:
    names = list(env.service_points)
    by_zone: dict[str, list[str]] = {}
    for name, zone in env.service_zones.items():
        by_zone.setdefault(zone, []).append(name)

    if pattern == "clustered":
        zones = [z for z, ns in by_zone.items() if len(ns) >= min(n_targets, 2)]
        zone = rng.choice(zones or list(by_zone))
        pool = by_zone[zone]
        if len(pool) >= n_targets:
            return rng.sample(pool, n_targets)
        out = pool.copy()
        remain = [n for n in names if n not in out]
        out += rng.sample(remain, min(len(remain), n_targets-len(out)))
        return out

    if pattern == "cross_zone":
        zones = [z for z in by_zone if z not in {"transition"}]
        rng.shuffle(zones)
        out = []
        cursor = 0
        while len(out) < n_targets:
            z = zones[cursor % len(zones)]
            candidates = [x for x in by_zone[z] if x not in out]
            if candidates:
                out.append(rng.choice(candidates))
            cursor += 1
            if cursor > 100:
                break
        if len(out) < n_targets:
            extra = [n for n in names if n not in out]
            out += rng.sample(extra, min(len(extra), n_targets-len(out)))
        return out

    if pattern == "alternating":
        # Alternate between the battery bank and the union of physically
        # separated right-hand zones.  An earlier implementation alternated with
        # a one-point safety zone and silently fell back to arbitrary targets.
        left = list(by_zone.get("battery", []))
        right = [
            name
            for zone, members in by_zone.items()
            if zone not in {"battery", "transition"}
            for name in members
        ]
        if not left or not right:
            return rng.sample(names, min(n_targets, len(names)))
        rng.shuffle(left)
        rng.shuffle(right)
        out = []
        for i in range(n_targets):
            pool = left if i % 2 == 0 else right
            candidates = [name for name in pool if name not in out]
            if not candidates:
                break
            out.append(rng.choice(candidates))
        return out

    if pattern == "distributed":
        # Farthest-point selection makes spatial dispersion a testable design
        # property instead of an informal label for uniform random selection.
        if not names:
            return []
        first = rng.choice(names)
        out = [first]
        while len(out) < min(n_targets, len(names)):
            candidates = [name for name in names if name not in out]
            scores = {}
            for name in candidates:
                point = env.service_points[name]
                scores[name] = min(
                    math.hypot(
                        point[0] - env.service_points[chosen][0],
                        point[1] - env.service_points[chosen][1],
                    )
                    for chosen in out
                )
            best = max(scores.values())
            tied = [name for name, score in scores.items() if abs(score - best) < 1e-9]
            out.append(rng.choice(tied))
        return out

    return rng.sample(names, min(n_targets, len(names)))


def generate_mission(env: BESSMap, n_targets: int, pattern: str, seed: int, mission_id: int = 0) -> Mission:
    rng = random.Random(seed)
    names = _sample_names(env, n_targets, pattern, rng)
    return Mission(mission_id, env.start, [env.service_points[n] for n in names], names, pattern)


def long_mission(env: BESSMap, n_queries: int, seed: int, mission_id: int = 0) -> Mission:
    rng = random.Random(seed)
    names = list(env.service_points)
    targets, labels = [], []
    last = None
    for _ in range(n_queries):
        choices = [n for n in names if n != last]
        n = rng.choice(choices)
        targets.append(env.service_points[n])
        labels.append(n)
        last = n
    return Mission(mission_id, env.start, targets, labels, "long_repeated")


def nested_missions(
    env: BESSMap,
    target_counts: list[int],
    pattern: str,
    seed: int,
    mission_id: int = 0,
) -> dict[int, Mission]:
    """Generate one maximum mission and return strict target prefixes."""
    maximum = max(target_counts)
    full = generate_mission(env, maximum, pattern, seed, mission_id)
    return {
        count: Mission(
            mission_id,
            full.start,
            full.targets[:count],
            full.target_names[:count],
            pattern,
        )
        for count in target_counts
    }


def repeated_query_mission(
    env: BESSMap,
    n_base_targets: int,
    epochs: int,
    pattern: str,
    seed: int,
    mission_id: int = 0,
) -> Mission:
    """Repeat a balanced closed query bank without difficulty drift."""
    base = generate_mission(env, n_base_targets, pattern, seed, mission_id)
    targets: list[Point] = []
    names: list[str] = []
    for _ in range(epochs):
        targets.extend(base.targets)
        names.extend(base.target_names)
        targets.append(env.start)
        names.append("START")
    return Mission(
        mission_id,
        env.start,
        targets,
        names,
        "balanced_repeated",
    )


def forced_dynamic_mission(
    env: BESSMap,
    closure_name: str = "gate_lower",
    mission_id: int = 0,
    seed: int | None = None,
) -> Mission:
    """Return a route whose fifth query is invalidated by the named closure."""
    routes = {
        "gate_lower": [
            "BAT-1B",
            "PCS-1",
            "BAT-2B",
            "BAT-4B",
            "AUX-2",
            "BAT-3B",
            "AUX-1",
            "CTRL-1",
        ],
        "gate_upper": [
            "BAT-4B",
            "AUX-2",
            "BAT-2B",
            "BAT-1B",
            "PCS-1",
            "BAT-3B",
            "AUX-1",
            "CTRL-1",
        ],
        "pcs_aisle": [
            "BAT-1B",
            "AUX-1",
            "BAT-2B",
            "PCS-1",
            "AUX-2",
            "BAT-3B",
            "FIRE-1",
            "CTRL-1",
        ],
    }
    if closure_name not in routes:
        raise KeyError(closure_name)
    names = routes[closure_name]
    if seed is not None:
        # Preserve the closure-critical fifth query while varying the context
        # that shaped the initial mission prior.  This turns map-repair paper
        # mode into independent missions rather than one scenario repeated
        # under many random roadmap seeds.
        critical = (names[3], names[4])
        remaining = [
            name
            for name in env.service_points
            if name not in critical
            and env.service_zones.get(name) != "transition"
        ]
        rng = random.Random(seed)
        rng.shuffle(remaining)
        prefix = remaining[:3]
        suffix = remaining[3:6]
        names = prefix + list(critical) + suffix
    available = [name for name in names if name in env.service_points]
    return Mission(
        mission_id,
        env.start,
        [env.service_points[name] for name in available],
        available,
        f"forced_{closure_name}",
    )
