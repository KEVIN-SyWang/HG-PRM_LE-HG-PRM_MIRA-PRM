from __future__ import annotations

import math
import time

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..config import PlannerConfig
from ..geometry import apply_common_postprocessing, euclidean
from ..roadmap import Roadmap
from ..types import Point, QueryResult


def sample_from_distribution(grid: np.ndarray, n: int, rng: np.random.Generator, p: np.ndarray | None = None,
                             reserved: list[Point] | None = None) -> list[Point]:
    h, w = grid.shape
    clean_reserved = []
    reserved_seen = set()
    for raw in reserved or []:
        pt = (int(raw[0]), int(raw[1]))
        if not (0 <= pt[0] < h and 0 <= pt[1] < w) or grid[pt] <= 0:
            raise ValueError(f"reserved roadmap point is outside free space: {pt}")
        if pt not in reserved_seen:
            clean_reserved.append(pt)
            reserved_seen.add(pt)

    free = np.argwhere(grid > 0)
    if reserved_seen:
        keep = np.fromiter(
            ((int(r), int(c)) not in reserved_seen for r, c in free),
            dtype=bool,
            count=len(free),
        )
        free = free[keep]
    if len(free) == 0:
        return clean_reserved
    if p is None:
        probs = None
    else:
        probs = p[free[:, 0], free[:, 1]].astype(float)
        s = probs.sum()
        probs = probs / s if s > 0 else None
    k = min(max(0, n - len(clean_reserved)), len(free))
    if k > 0:
        # Draw a complete random ranking, then take a prefix.  Reusing a seed
        # across node budgets therefore produces nested sample sets, removing
        # non-monotone budget noise.  Gumbel top-k implements
        # weighted sampling without replacement.
        uniform_keys = np.clip(rng.random(len(free)), 1e-15, 1.0 - 1e-15)
        if probs is None:
            scores = uniform_keys
        else:
            with np.errstate(divide="ignore"):
                scores = np.log(probs) - np.log(-np.log(uniform_keys))
        idx = np.argsort(scores, kind="stable")[-k:]
        sampled = [(int(free[i, 0]), int(free[i, 1])) for i in np.atleast_1d(idx)]
    else:
        sampled = []
    out, seen = [], set()
    for pt in clean_reserved + sampled:
        if pt not in seen:
            out.append(pt); seen.add(pt)
    return out


class SingleQueryPRM:
    """Uniform PRM rebuilt for every query (an execution-mode control)."""
    name = "PRM-Rebuild"
    def __init__(self, grid: np.ndarray, config: PlannerConfig, rng: np.random.Generator):
        self.grid, self.cfg, self.rng = grid, config, rng

    def query(self, start: Point, goal: Point) -> QueryResult:
        t0 = time.perf_counter()
        points = sample_from_distribution(self.grid, self.cfg.n_points, self.rng, reserved=[start, goal])
        rm = Roadmap(self.grid)
        rm.add_points(points)
        rm.connect_all(self.cfg.k_neighbors)
        q = rm.astar(start, goal)
        apply_common_postprocessing(q, self.grid)
        q.planning_time = time.perf_counter() - t0
        q.metadata.update({"graph_builds": 1, "initial_nodes": len(rm), "final_nodes": len(rm)})
        q.metadata.update({
            "graph_edges": rm.edge_count,
            "collision_checks": rm.collision_checks,
            "collision_cache_hits": rm.collision_cache_hits,
        })
        return q


class ReusablePRM:
    """Classical two-phase, multi-query uniform PRM."""
    name = "PRM"
    def __init__(self, grid: np.ndarray, mission_points: list[Point], config: PlannerConfig, rng: np.random.Generator,
                 star: bool = False):
        self.grid, self.cfg, self.rng, self.star = grid, config, rng, star
        self.rm = Roadmap(grid)
        self.build_time = 0.0
        self.graph_builds = 0
        self._build(mission_points)

    @property
    def label(self) -> str:
        return "PRM*" if self.star else self.name

    def _k(self, n: int) -> int:
        if not self.star:
            return self.cfg.k_neighbors
        return max(self.cfg.k_neighbors, int(math.ceil(self.cfg.prm_star_gamma * math.log(max(n, 3)))))

    def _build(self, mission_points: list[Point]):
        t0 = time.perf_counter()
        pts = sample_from_distribution(self.grid, self.cfg.n_points, self.rng, reserved=mission_points)
        self.rm.add_points(pts)
        self.rm.connect_all(self._k(len(self.rm)))
        self.build_time = time.perf_counter() - t0
        self.graph_builds += 1

    def query(self, start: Point, goal: Point) -> QueryResult:
        t0 = time.perf_counter()
        self.rm.ensure_endpoint(start, self._k(len(self.rm)))
        self.rm.ensure_endpoint(goal, self._k(len(self.rm)))
        q = self.rm.astar(start, goal)
        apply_common_postprocessing(q, self.grid)
        q.planning_time = time.perf_counter() - t0
        q.metadata.update({
            "graph_builds": self.graph_builds,
            "initial_nodes": self.cfg.n_points,
            "final_nodes": len(self.rm),
            "active_nodes": self.rm.active_count,
            "graph_edges": self.rm.edge_count,
            "collision_checks": self.rm.collision_checks,
            "collision_cache_hits": self.rm.collision_cache_hits,
        })
        return q


class HGPRMBaseline:
    """Public-description HG-PRM baseline (clean-room reimplementation).

    The conference paper describes Euclidean-heuristic guided sampling and a
    dynamic weighting strategy during roadmap graph search.  The exact source
    implementation is not part of the supplied project, so this class makes
    the reproducible choices explicit instead of silently presenting guessed
    internals as author code.  It intentionally uses no obstacle-structure
    prior, preserving the conceptual distinction from LE-HG-PRM.
    """

    name = "HG-PRM"

    def __init__(self, grid: np.ndarray, config: PlannerConfig, rng: np.random.Generator):
        self.grid, self.cfg, self.rng = grid, config, rng
        self.free = np.argwhere(grid > 0)

    def _distribution(self, start: Point, goal: Point) -> np.ndarray:
        rows, cols = np.indices(self.grid.shape, dtype=float)
        ds = np.hypot(rows - float(start[0]), cols - float(start[1]))
        dg = np.hypot(rows - float(goal[0]), cols - float(goal[1]))
        direct = max(euclidean(start, goal), 1.0)
        # Elliptic detour ratio: 1 on the straight start-goal locus and lower
        # away from promising regions.  It is purely Euclidean and therefore
        # does not leak the geometry prior used by LE-HG/MIRA.
        corridor = np.clip(direct / np.maximum(ds + dg, direct), 0.0, 1.0)
        corridor = corridor ** max(float(self.cfg.hg_corridor_power), 0.1)
        diag = max(float(np.hypot(*self.grid.shape)), 1.0)
        goal_proximity = np.exp(-dg / (0.35 * diag))
        guided = (
            (1.0 - float(self.cfg.hg_goal_mix)) * corridor
            + float(self.cfg.hg_goal_mix) * goal_proximity
        )
        free_mask = self.grid > 0
        guided[~free_mask] = 0.0
        guided_sum = float(guided.sum())
        if guided_sum <= 0:
            guided = free_mask.astype(float)
            guided_sum = float(guided.sum())
        guided /= max(guided_sum, 1e-12)
        uniform = free_mask.astype(float)
        uniform /= max(float(uniform.sum()), 1e-12)
        eps = float(np.clip(self.cfg.hg_uniform_floor, 0.0, 1.0))
        return (1.0 - eps) * guided + eps * uniform

    def query(self, start: Point, goal: Point) -> QueryResult:
        t0 = time.perf_counter()
        distribution = self._distribution(start, goal)
        points = sample_from_distribution(
            self.grid, self.cfg.n_points, self.rng, p=distribution, reserved=[start, goal]
        )
        roadmap = Roadmap(self.grid)
        roadmap.add_points(points)
        roadmap.connect_all(self.cfg.k_neighbors)
        query = roadmap.astar_dynamic_weight(
            start, goal, extra_weight=self.cfg.hg_search_weight
        )
        apply_common_postprocessing(query, self.grid)
        query.planning_time = time.perf_counter() - t0
        query.metadata.update({
            "graph_builds": 1,
            "initial_nodes": len(roadmap),
            "final_nodes": len(roadmap),
            "graph_edges": roadmap.edge_count,
            "collision_checks": roadmap.collision_checks,
            "collision_cache_hits": roadmap.collision_cache_hits,
            "baseline_fidelity": "public-description-clean-room-reimplementation",
            "hg_search_weight": self.cfg.hg_search_weight,
        })
        return query


class LEHGPRMBaseline:
    """Clean Python rewrite of the supplied LE-HG-PRM logic for fair re-use as a predecessor baseline."""
    name = "LE-HG-PRM"
    def __init__(self, grid: np.ndarray, config: PlannerConfig, rng: np.random.Generator):
        preprocessing_start = time.perf_counter()
        self.grid, self.cfg, self.rng = grid, config, rng
        self.dist = distance_transform_edt(grid > 0)
        self.narrow = (self.dist >= 2) & (self.dist < 6) & (grid > 0)
        self.channel = (self.dist >= 4) & (self.dist < 14) & (grid > 0)
        self.wide = (self.dist >= 18) & (grid > 0)
        self.preprocess_time = time.perf_counter() - preprocessing_start

    def _endpoint_field(self, p: Point, radius=24.0):
        rr, cc = np.ogrid[:self.grid.shape[0], :self.grid.shape[1]]
        d2 = (rr-p[0])**2 + (cc-p[1])**2
        return 0.75 * np.exp(-d2 / (2*(radius/3)**2))

    def _distribution(self, start: Point, goal: Point):
        score = np.zeros_like(self.grid, dtype=float)
        score[self.grid > 0] = 0.20
        score[self.wide] = 0.10
        score[self.channel] = 0.60
        score[self.narrow] = 0.80
        score = np.maximum(score, self._endpoint_field(start))
        score = np.maximum(score, self._endpoint_field(goal))
        score[self.grid <= 0] = 0
        return score / max(score.sum(), 1e-12)

    def _adaptive_k(self, p: Point, base: int):
        r, c = p
        if self.narrow[r, c]: return min(base*2, max(1, self.cfg.n_points-1))
        if self.channel[r, c]: return min(int(base*1.5), max(1, self.cfg.n_points-1))
        return base

    def query(self, start: Point, goal: Point) -> QueryResult:
        t0 = time.perf_counter()
        p = self._distribution(start, goal)
        pts = sample_from_distribution(self.grid, self.cfg.n_points, self.rng, p=p, reserved=[start, goal])
        rm = Roadmap(self.grid); rm.add_points(pts)
        rm.connect_all(self.cfg.k_neighbors, adaptive_k=self._adaptive_k)
        q = rm.astar(start, goal)
        apply_common_postprocessing(q, self.grid)
        q.planning_time = time.perf_counter() - t0
        q.metadata.update({
            "graph_builds": 1,
            "initial_nodes": len(rm),
            "final_nodes": len(rm),
            "graph_edges": rm.edge_count,
            "collision_checks": rm.collision_checks,
            "collision_cache_hits": rm.collision_cache_hits,
        })
        return q
