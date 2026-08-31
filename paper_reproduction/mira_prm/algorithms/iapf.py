from __future__ import annotations

"""Clean-room 2-D reproduction of the 2025 improved APF baseline.

Source basis:
Huang F., Zhang Z., Jiang J., Tang F. "A Path Planning Method for Mobile
Robots Based on the Improved Artificial Potential Field Algorithm",
Robot, 47(5), 696-707, 2025, DOI 10.13973/j.cnki.robot.240209.

The original paper combines (i) a sine-distance-modulated repulsive field,
(ii) obstacle-boundary virtual targets for local-minimum escape, and (iii) an
adaptive step strategy.  This implementation preserves those mechanisms while
adapting them to the common occupancy-grid, collision checker, and output
contract used by this repository.  It is not the authors' source code.
"""

import math
import time
from collections import deque

import numpy as np
from scipy.ndimage import binary_dilation, distance_transform_edt, label

from ..config import PlannerConfig
from ..geometry import apply_common_postprocessing, collision_free, euclidean
from ..types import Point, QueryResult


class IAPFPlanner:
    name = "IAPF"

    def __init__(self, grid: np.ndarray, config: PlannerConfig, rng: np.random.Generator):
        self.grid = np.asarray(grid, dtype=np.uint8)
        self.cfg = config
        self.rng = rng
        self.free_mask = self.grid > 0
        self.obstacle_mask = ~self.free_mask
        # For each free cell, return the closest obstacle coordinate.
        self.clearance, self.nearest_obstacle = distance_transform_edt(
            self.free_mask, return_indices=True
        )
        self._components, self._n_components = label(self.obstacle_mask)
        self.collision_checks = 0

    def _collision_free(self, a: Point, b: Point) -> bool:
        self.collision_checks += 1
        return collision_free(self.grid, a, b)

    def _clip_point(self, x: np.ndarray) -> Point:
        r = int(np.clip(round(float(x[0])), 0, self.grid.shape[0] - 1))
        c = int(np.clip(round(float(x[1])), 0, self.grid.shape[1] - 1))
        return r, c

    def _potential_force(self, current: np.ndarray, target: np.ndarray, true_goal: np.ndarray) -> tuple[np.ndarray, float]:
        cell = self._clip_point(current)
        attraction = self.cfg.iapf_attraction_gain * (target - current)
        norm = float(np.linalg.norm(attraction))
        if norm > 1e-12:
            attraction /= max(norm, 1.0)

        rho = float(self.clearance[cell])
        repulsion = np.zeros(2, dtype=float)
        if 0.0 < rho <= self.cfg.iapf_influence_radius:
            obs = np.array(
                [self.nearest_obstacle[0, cell[0], cell[1]], self.nearest_obstacle[1, cell[0], cell[1]]],
                dtype=float,
            )
            away = current - obs
            away_norm = float(np.linalg.norm(away))
            if away_norm > 1e-12:
                away /= away_norm
            rho_goal = float(np.linalg.norm(obs - true_goal))
            rho0g = max(self.cfg.iapf_influence_radius, float(np.linalg.norm(current - true_goal)), 1.0)
            # Paper's sine-distance attenuation for target-near-obstacle cases.
            sine_arg = min(1.0, max(0.0, rho_goal / rho0g))
            d_factor = math.sin(0.5 * math.pi * sine_arg) ** self.cfg.iapf_sine_exponent
            inv = max(rho, 0.25)
            magnitude = self.cfg.iapf_repulsion_gain * max(
                0.0, (1.0 / inv - 1.0 / self.cfg.iapf_influence_radius)
            ) / (inv * inv)
            if rho <= self.cfg.iapf_safety_clearance:
                magnitude *= 2.5
            repulsion = magnitude * max(d_factor, 0.05) * away
        return attraction + repulsion, rho

    def _escape_subgoal(self, current: Point, goal: Point) -> Point | None:
        """Boundary-point-group escape adapted to an occupancy grid.

        The paper constructs virtual obstacle-boundary groups and chooses a
        temporary target using a distance cost. Here we form the one-cell free
        ring around each connected obstacle group and choose the lowest-cost
        collision-reachable boundary candidate.
        """
        current_arr = np.asarray(current, dtype=float)
        goal_arr = np.asarray(goal, dtype=float)
        best: tuple[tuple[int, float], Point] | None = None
        search_radius = 2.5 * self.cfg.iapf_influence_radius
        for component_id in range(1, self._n_components + 1):
            component = self._components == component_id
            if not np.any(component):
                continue
            coords = np.argwhere(component)
            if float(np.min(np.linalg.norm(coords - current_arr, axis=1))) > search_radius:
                continue
            ring = binary_dilation(component, iterations=1) & self.free_mask
            candidates = np.argwhere(ring)
            if len(candidates) == 0:
                continue
            # Keep a deterministic but compact subset of boundary points.
            stride = max(1, len(candidates) // 48)
            for q in candidates[::stride]:
                p = (int(q[0]), int(q[1]))
                if not self._collision_free(current, p):
                    continue
                f = float(np.linalg.norm(q - current_arr))
                g = float(np.linalg.norm(q - goal_arr))
                # h_i = f_i + g_i in the source method. Prefer a boundary
                # virtual target from which the true goal is directly visible;
                # this is the occupancy-grid analogue of choosing a tangent
                # escape point that clears the responsible obstacle group.
                goal_visible = self._collision_free(p, goal)
                clearance_penalty = 0.5 / max(float(self.clearance[p]), 0.5)
                score = (0 if goal_visible else 1, f + g + clearance_penalty)
                if best is None or score < best[0]:
                    best = (score, p)
        return None if best is None else best[1]

    def _candidate_step(self, current: np.ndarray, direction: np.ndarray, step: float) -> Point | None:
        norm = float(np.linalg.norm(direction))
        if norm <= 1e-12:
            return None
        unit = direction / norm
        # Search around the force direction if the exact step collides.
        base = math.atan2(float(unit[0]), float(unit[1]))
        for degrees in (0, 15, -15, 30, -30, 45, -45, 60, -60, 90, -90, 120, -120, 180):
            angle = base + math.radians(degrees)
            vec = np.array([math.sin(angle), math.cos(angle)])
            candidate = self._clip_point(current + step * vec)
            if self.grid[candidate] > 0 and self._collision_free(self._clip_point(current), candidate):
                return candidate
        return None

    def query(self, start: Point, goal: Point) -> QueryResult:
        started = time.perf_counter()
        self.collision_checks = 0
        start = (int(start[0]), int(start[1])); goal = (int(goal[0]), int(goal[1]))
        if self.grid[start] <= 0 or self.grid[goal] <= 0:
            return QueryResult(None, time.perf_counter() - started, False)
        if self._collision_free(start, goal):
            q = QueryResult([start, goal], 0.0, True, expansions=1)
            apply_common_postprocessing(q, self.grid)
            q.metadata.update({"iterations": 1, "collision_checks": self.collision_checks, "local_minima_escapes": 0, "baseline_fidelity": "clean-room grid adaptation of Huang2025-IAPF"})
            q.planning_time = time.perf_counter() - started
            return q

        current = np.asarray(start, dtype=float)
        true_goal = np.asarray(goal, dtype=float)
        active_target = true_goal.copy()
        path: list[Point] = [start]
        recent: deque[Point] = deque(maxlen=max(3, self.cfg.iapf_stall_window))
        local_minima_escapes = 0
        iterations = 0

        for iterations in range(1, self.cfg.iapf_max_iterations + 1):
            current_cell = self._clip_point(current)
            if euclidean(current_cell, goal) <= self.cfg.iapf_goal_tolerance and self._collision_free(current_cell, goal):
                path.append(goal)
                break
            if tuple(self._clip_point(active_target)) != goal and euclidean(current_cell, self._clip_point(active_target)) <= self.cfg.iapf_goal_tolerance:
                active_target = true_goal.copy()

            virtual_target_active = tuple(self._clip_point(active_target)) != goal
            if virtual_target_active:
                # While escaping a local minimum, follow the collision-reachable
                # boundary virtual target directly. Re-applying the same
                # repulsive field that caused the equilibrium can otherwise
                # recreate the local minimum before the tangent point is reached.
                force = active_target - current
                clearance = float(self.clearance[current_cell])
            else:
                force, clearance = self._potential_force(current, active_target, true_goal)
            recent.append(current_cell)
            stalled = False
            if len(recent) == recent.maxlen:
                unique = len(set(recent))
                displacement = euclidean(recent[0], recent[-1])
                stalled = unique <= max(2, recent.maxlen // 3) or displacement < self.cfg.iapf_small_step
            if float(np.linalg.norm(force)) < self.cfg.iapf_force_epsilon or stalled:
                subgoal = self._escape_subgoal(current_cell, goal)
                if subgoal is not None and subgoal != current_cell:
                    active_target = np.asarray(subgoal, dtype=float)
                    local_minima_escapes += 1
                    recent.clear()
                    force = active_target - current

            # Source-inspired adaptive step: large in open space, small under
            # repulsive influence or near the target.
            near_goal = euclidean(current_cell, self._clip_point(active_target)) < 2.0 * self.cfg.iapf_influence_radius
            step = self.cfg.iapf_small_step if (clearance <= self.cfg.iapf_influence_radius or near_goal) else self.cfg.iapf_large_step
            candidate = self._candidate_step(current, force, step)
            if candidate is None:
                subgoal = self._escape_subgoal(current_cell, goal)
                if subgoal is None:
                    continue
                active_target = np.asarray(subgoal, dtype=float)
                local_minima_escapes += 1
                candidate = self._candidate_step(current, active_target - current, self.cfg.iapf_small_step)
                if candidate is None:
                    continue
            if candidate == current_cell:
                continue
            current = np.asarray(candidate, dtype=float)
            path.append(candidate)
        else:
            path = []

        success = bool(path and path[-1] == goal)
        metadata = {
            "graph_builds": 0,
            "initial_nodes": 0,
            "final_nodes": len(path),
            "iterations": iterations,
            "collision_checks": self.collision_checks,
            "local_minima_escapes": local_minima_escapes,
            "baseline_fidelity": "clean-room grid adaptation of Huang2025-IAPF",
        }
        q = QueryResult(path if success else None, 0.0, success, expansions=iterations, metadata=metadata)
        if success:
            apply_common_postprocessing(q, self.grid)
        q.planning_time = time.perf_counter() - started
        return q
