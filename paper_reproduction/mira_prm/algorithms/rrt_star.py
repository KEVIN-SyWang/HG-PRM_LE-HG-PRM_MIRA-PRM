from __future__ import annotations

import math
import time

import numpy as np

from ..config import PlannerConfig
from ..geometry import apply_common_postprocessing, collision_free, euclidean
from ..types import Point, QueryResult


class RRTStarPlanner:
    name = "RRT*"

    def __init__(
        self,
        grid: np.ndarray,
        config: PlannerConfig,
        rng: np.random.Generator,
        star: bool = True,
        termination_policy: str = "iteration_budget",
    ):
        self.grid = grid
        self.cfg = config
        self.rng = rng
        self.star = bool(star)
        if termination_policy not in {"iteration_budget", "first_solution"}:
            raise ValueError("unknown RRT termination policy")
        self.termination_policy = termination_policy
        self.free = np.argwhere(grid > 0)
        self.collision_checks = 0

    def _collision_free(self, a: Point, b: Point) -> bool:
        self.collision_checks += 1
        return collision_free(self.grid, a, b)

    def _steer(self, start: Point, target: Point) -> Point:
        distance = euclidean(start, target)
        if distance <= self.cfg.rrt_step_size:
            return int(target[0]), int(target[1])
        fraction = self.cfg.rrt_step_size / max(distance, 1e-12)
        return (
            int(
                round(
                    start[0] + fraction * (target[0] - start[0])
                )
            ),
            int(
                round(
                    start[1] + fraction * (target[1] - start[1])
                )
            ),
        )

    @staticmethod
    def _propagate_cost_delta(
        root: int,
        delta: float,
        children: list[set[int]],
        costs: list[float],
    ) -> None:
        stack = list(children[root])
        while stack:
            node = stack.pop()
            costs[node] += delta
            stack.extend(children[node])

    @staticmethod
    def _select_best_goal_candidate(
        goal_candidates: dict[int, float], costs: list[float]
    ) -> tuple[int | None, float]:
        if not goal_candidates:
            return None, float("inf")
        parent = min(
            goal_candidates,
            key=lambda index: costs[index] + goal_candidates[index],
        )
        return parent, costs[parent] + goal_candidates[parent]

    @staticmethod
    def _is_ancestor(candidate: int, node: int, parent: list[int]) -> bool:
        current = node
        while current >= 0:
            if current == candidate:
                return True
            current = parent[current]
        return False

    def query(self, start: Point, goal: Point) -> QueryResult:
        start_time = time.perf_counter()
        self.collision_checks = 0
        start = (int(start[0]), int(start[1]))
        goal = (int(goal[0]), int(goal[1]))
        height, width = self.grid.shape
        if not (
            0 <= start[0] < height
            and 0 <= start[1] < width
            and 0 <= goal[0] < height
            and 0 <= goal[1] < width
        ):
            return QueryResult(
                None, time.perf_counter() - start_time, False
            )
        if self.grid[start] <= 0 or self.grid[goal] <= 0:
            return QueryResult(
                None, time.perf_counter() - start_time, False
            )

        nodes = [start]
        node_set = {start}
        parent = [-1]
        children: list[set[int]] = [set()]
        costs = [0.0]
        goal_candidates: dict[int, float] = {}
        first_solution_iteration: int | None = None
        if self._collision_free(start, goal):
            goal_candidates[0] = euclidean(start, goal)
            first_solution_iteration = 0

        iterations_executed = 0

        for iteration in range(1, self.cfg.rrt_iterations + 1):
            if goal_candidates and self.termination_policy == "first_solution":
                break
            iterations_executed = iteration
            if self.rng.random() < self.cfg.rrt_goal_sample_rate:
                sample = goal
            else:
                free_point = self.free[
                    int(self.rng.integers(0, len(self.free)))
                ]
                sample = int(free_point[0]), int(free_point[1])

            coordinates = np.asarray(nodes, dtype=float)
            sample_distances = np.linalg.norm(
                coordinates - np.asarray(sample), axis=1
            )
            nearest = int(np.argmin(sample_distances))
            new_point = self._steer(nodes[nearest], sample)
            if (
                new_point in node_set
                or not (
                    0 <= new_point[0] < height
                    and 0 <= new_point[1] < width
                )
                or self.grid[new_point] <= 0
                or not self._collision_free(nodes[nearest], new_point)
            ):
                continue

            distance_to_new = np.linalg.norm(
                coordinates - np.asarray(new_point), axis=1
            )
            near: list[int] = []
            best_parent = nearest
            best_cost = costs[nearest] + euclidean(nodes[nearest], new_point)
            if self.star:
                radius = max(
                    self.cfg.rrt_step_size * 2.5,
                    24.0
                    * math.sqrt(
                        math.log(len(nodes) + 2) / (len(nodes) + 1)
                    ),
                )
                near = np.where(distance_to_new <= radius)[0].tolist()
                for candidate in near:
                    candidate_cost = costs[candidate] + euclidean(
                        nodes[candidate], new_point
                    )
                    if (
                        candidate_cost < best_cost
                        and self._collision_free(nodes[candidate], new_point)
                    ):
                        best_parent = candidate
                        best_cost = candidate_cost

            # Goal is tracked separately so it can be improved throughout the
            # complete iteration budget instead of terminating at first hit.
            if new_point == goal:
                edge = euclidean(nodes[best_parent], goal)
                previous = goal_candidates.get(best_parent, float("inf"))
                goal_candidates[best_parent] = min(previous, edge)
                if first_solution_iteration is None:
                    first_solution_iteration = iteration
                continue

            new_index = len(nodes)
            nodes.append(new_point)
            node_set.add(new_point)
            parent.append(best_parent)
            children.append(set())
            children[best_parent].add(new_index)
            costs.append(best_cost)

            if self.star:
                for candidate in near:
                    if candidate == best_parent:
                        continue
                    if self._is_ancestor(candidate, best_parent, parent):
                        continue
                    rewired_cost = best_cost + euclidean(
                        new_point, nodes[candidate]
                    )
                    if (
                        rewired_cost < costs[candidate]
                        and self._collision_free(new_point, nodes[candidate])
                    ):
                        old_parent = parent[candidate]
                        if old_parent >= 0:
                            children[old_parent].discard(candidate)
                        delta = rewired_cost - costs[candidate]
                        parent[candidate] = new_index
                        children[new_index].add(candidate)
                        costs[candidate] = rewired_cost
                        self._propagate_cost_delta(
                            candidate, delta, children, costs
                        )

            if (
                euclidean(new_point, goal)
                <= self.cfg.rrt_step_size * 1.6
                and self._collision_free(new_point, goal)
            ):
                candidate_goal_cost = best_cost + euclidean(
                    new_point, goal
                )
                edge = euclidean(new_point, goal)
                previous = goal_candidates.get(new_index, float("inf"))
                goal_candidates[new_index] = min(previous, edge)
                if first_solution_iteration is None:
                    first_solution_iteration = iteration
                if self.termination_policy == "first_solution":
                    break

        goal_parent, goal_cost = self._select_best_goal_candidate(
            goal_candidates, costs
        )

        metadata = {
            "graph_builds": 1,
            "initial_nodes": 1,
            "final_nodes": len(nodes),
            "iterations": iterations_executed,
            "iterations_executed": iterations_executed,
            "iteration_budget": self.cfg.rrt_iterations,
            "first_solution_iteration": first_solution_iteration,
            "termination_policy": self.termination_policy,
            "collision_checks": self.collision_checks,
            "rrt_variant": "RRT*" if self.star else "RRT",
        }
        if goal_parent is None:
            return QueryResult(
                None,
                time.perf_counter() - start_time,
                False,
                expansions=len(nodes),
                metadata=metadata,
            )

        # Recompute after rewiring because the selected goal parent's cost may
        # have improved through an ancestor update.
        metadata["goal_cost"] = goal_cost
        metadata["tree_goal_cost"] = goal_cost
        path = [goal]
        index = goal_parent
        while index >= 0:
            path.append(nodes[index])
            index = parent[index]
        path.reverse()
        query = QueryResult(
            path,
            0.0,
            True,
            expansions=len(nodes),
            metadata=metadata,
        )
        apply_common_postprocessing(query, self.grid)
        query.planning_time = time.perf_counter() - start_time
        return query


class RRTPlanner(RRTStarPlanner):
    """Classical RRT using the same sampling/steering budget as RRT*."""

    name = "RRT"

    def __init__(self, grid: np.ndarray, config: PlannerConfig, rng: np.random.Generator):
        super().__init__(
            grid,
            config,
            rng,
            star=False,
            termination_policy="first_solution",
        )
