from __future__ import annotations

"""Clean-room 2-D MMD-RRT adaptation.

Source basis: Yang P. et al., Measurement Science and Technology 36 (2025)
076203, DOI 10.1088/1361-6501/ade557.  The source method combines multi-mode
dynamic sampling, obstacle-density-adaptive step length, and greedy path
pruning.  This implementation adapts the sampling/step mechanisms to the
repository's common 2-D occupancy-grid contract.  Greedy pruning is supplied
by the same collision-checked common post-processing used for every baseline,
so MMD-RRT receives no special post-processing advantage.
"""

import math
import time

import numpy as np

from ..config import PlannerConfig
from ..geometry import apply_common_postprocessing, collision_free, euclidean
from ..types import Point, QueryResult


class MMDRRTPlanner:
    name = "MMD-RRT"

    def __init__(self, grid: np.ndarray, config: PlannerConfig, rng: np.random.Generator):
        self.grid = np.asarray(grid, dtype=np.uint8)
        self.cfg = config
        self.rng = rng
        self.free = np.argwhere(self.grid > 0)
        self.collision_checks = 0

    def _collision_free(self, a: Point, b: Point) -> bool:
        self.collision_checks += 1
        return collision_free(self.grid, a, b)

    def _local_density(self, center: Point, radius: float) -> float:
        r, c = center
        rr = int(max(1, math.ceil(radius)))
        r0, r1 = max(0, r - rr), min(self.grid.shape[0], r + rr + 1)
        c0, c1 = max(0, c - rr), min(self.grid.shape[1], c + rr + 1)
        patch = self.grid[r0:r1, c0:c1]
        yy, xx = np.ogrid[r0:r1, c0:c1]
        mask = (yy - r) ** 2 + (xx - c) ** 2 <= radius ** 2
        denom = int(mask.sum())
        if denom <= 0:
            return 0.0
        return float(np.mean(patch[mask] <= 0))

    def _clip_free(self, sample: np.ndarray) -> Point:
        p = np.asarray([
            np.clip(sample[0], 0, self.grid.shape[0] - 1),
            np.clip(sample[1], 0, self.grid.shape[1] - 1),
        ])
        q = (int(round(float(p[0]))), int(round(float(p[1]))))
        if self.grid[q] > 0:
            return q
        idx = int(np.argmin(np.sum((self.free - p) ** 2, axis=1)))
        return int(self.free[idx, 0]), int(self.free[idx, 1])

    def _sample(self, nodes: list[Point], goal: Point, frontier: int, density: float) -> tuple[Point, str]:
        frontier_point = np.asarray(nodes[frontier], dtype=float)
        goal_arr = np.asarray(goal, dtype=float)
        d = float(np.linalg.norm(frontier_point - goal_arr))
        # Source-inspired two-stage goal bias: retain the base target-bias
        # probability, then increase it near the target according to Eq. (8),
        # P_target = eps/(eps+d).
        p_goal = float(self.cfg.mmd_goal_sample_rate)
        if d <= self.cfg.mmd_target_boost_distance:
            late = self.cfg.mmd_target_epsilon / max(self.cfg.mmd_target_epsilon + d, 1e-9)
            p_goal = min(0.85, max(p_goal, late))
        if density > self.cfg.mmd_density_threshold:
            coords = np.asarray(nodes, dtype=float)
            tree_mean = np.mean(coords, axis=0)
            mu = self.cfg.mmd_frontier_mix * frontier_point + (1.0 - self.cfg.mmd_frontier_mix) * tree_mean
            # The source text states that dense/narrow regions concentrate the
            # Gaussian around the active frontier.  Use the textual behavior
            # rather than the paper's internally inconsistent variance wording.
            density_ratio = min(1.0, density / max(self.cfg.mmd_density_threshold, 1e-6))
            sigma = max(1.0, self.cfg.mmd_gaussian_base_sigma / (1.0 + density_ratio))
            return self._clip_free(self.rng.normal(mu, sigma, size=2)), "gaussian"
        if self.rng.random() < p_goal:
            perturbed = goal_arr + self.rng.normal(0.0, self.cfg.mmd_goal_perturb_sigma, size=2)
            return self._clip_free(perturbed), "goal-perturbed"
        q = self.free[int(self.rng.integers(0, len(self.free)))]
        return (int(q[0]), int(q[1])), "uniform"

    def _steer(self, start: Point, target: Point, density: float, current_step: float) -> tuple[Point, float]:
        """Apply the paper's recursive density-adaptive step update."""
        distance = euclidean(start, target)
        if density < self.cfg.mmd_density_threshold:
            step = current_step * (1.0 + self.cfg.mmd_step_growth * (1.0 - density))
        else:
            step = current_step * self.cfg.mmd_step_shrink
        step = float(np.clip(step, self.cfg.mmd_step_min, self.cfg.mmd_step_max))
        if distance <= step:
            return target, step
        fraction = step / max(distance, 1e-12)
        p = np.asarray(start, dtype=float) + fraction * (np.asarray(target, dtype=float) - np.asarray(start, dtype=float))
        return self._clip_free(p), step

    def query(self, start: Point, goal: Point) -> QueryResult:
        started = time.perf_counter(); self.collision_checks = 0
        start = (int(start[0]), int(start[1])); goal = (int(goal[0]), int(goal[1]))
        if self.grid[start] <= 0 or self.grid[goal] <= 0:
            return QueryResult(None, time.perf_counter() - started, False)
        if self._collision_free(start, goal):
            q = QueryResult([start, goal], 0.0, True, expansions=1)
            apply_common_postprocessing(q, self.grid)
            q.metadata.update({"iterations": 1, "collision_checks": self.collision_checks, "sampling_uniform": 0, "sampling_goal_perturbed": 0, "sampling_gaussian": 0, "baseline_fidelity": "clean-room 2D adaptation of Yang2025-MMD-RRT"})
            q.planning_time = time.perf_counter() - started
            return q

        nodes: list[Point] = [start]
        parents: list[int] = [-1]
        node_steps: list[float] = [float(self.cfg.mmd_initial_step)]
        node_set = {start}
        sampling_counts = {"uniform": 0, "goal-perturbed": 0, "gaussian": 0}
        goal_parent: int | None = None
        iterations = 0
        radius = self.cfg.mmd_density_radius_multiplier * self.cfg.mmd_initial_step

        for iterations in range(1, self.cfg.mmd_iterations + 1):
            coords = np.asarray(nodes, dtype=float)
            goal_d = np.linalg.norm(coords - np.asarray(goal, dtype=float), axis=1)
            frontier = int(np.argmin(goal_d))
            density = self._local_density(nodes[frontier], radius)
            sample, mode = self._sample(nodes, goal, frontier, density)
            sampling_counts[mode] += 1
            nearest = int(np.argmin(np.linalg.norm(coords - np.asarray(sample, dtype=float), axis=1)))
            local_density = self._local_density(nodes[nearest], radius)
            new_point, new_step = self._steer(
                nodes[nearest], sample, local_density, node_steps[nearest]
            )
            if new_point in node_set or self.grid[new_point] <= 0 or not self._collision_free(nodes[nearest], new_point):
                continue
            new_index = len(nodes)
            nodes.append(new_point); parents.append(nearest); node_steps.append(new_step); node_set.add(new_point)
            if euclidean(new_point, goal) <= self.cfg.mmd_goal_tolerance and self._collision_free(new_point, goal):
                goal_parent = new_index
                break

        metadata = {
            "graph_builds": 1,
            "initial_nodes": 1,
            "final_nodes": len(nodes),
            "iterations": iterations,
            "collision_checks": self.collision_checks,
            "sampling_uniform": sampling_counts["uniform"],
            "sampling_goal_perturbed": sampling_counts["goal-perturbed"],
            "sampling_gaussian": sampling_counts["gaussian"],
            "mean_dynamic_step": float(np.mean(node_steps)) if node_steps else float(self.cfg.mmd_initial_step),
            "baseline_fidelity": "clean-room 2D adaptation of Yang2025-MMD-RRT",
        }
        if goal_parent is None:
            return QueryResult(None, time.perf_counter() - started, False, expansions=len(nodes), metadata=metadata)
        path = [goal]
        idx = goal_parent
        while idx >= 0:
            path.append(nodes[idx]); idx = parents[idx]
        path.reverse()
        q = QueryResult(path, 0.0, True, expansions=len(nodes), metadata=metadata)
        # Implements the source paper's greedy pruning through the repository's
        # common fair post-processing rather than a baseline-only smoother.
        apply_common_postprocessing(q, self.grid)
        q.planning_time = time.perf_counter() - started
        return q
