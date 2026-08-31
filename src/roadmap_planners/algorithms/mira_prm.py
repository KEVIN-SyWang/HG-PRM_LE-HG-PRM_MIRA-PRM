from __future__ import annotations

import time
import math

import numpy as np
from scipy.ndimage import distance_transform_edt

from ..config import PlannerConfig
from ..geometry import (
    changed_bbox,
    apply_common_postprocessing,
    euclidean,
    path_collision_free,
    path_length,
    supercover_line,
)
from ..priors import (
    coarse_guide_path,
    combined_sampling_distribution,
    geometry_prior,
    inspection_prior,
    mission_flow_prior,
)
from ..roadmap import Roadmap
from ..types import Point, QueryResult
from ..sampling import sample_from_distribution


# Diagnostics are normalized before these weights are applied, so the terms
# are dimensionless and directly comparable.  Topological support carries most
# weight because a sparse guide is the strongest actionable signal for adding
# roadmap samples; search load is weak evidence and has no spatial target.
SUPPORT_EVIDENCE_WEIGHTS = (0.35, 0.40, 0.25)
DIAGNOSTIC_SCORE_WEIGHTS = (0.55, 0.25, 0.15, 0.05)
SEARCH_LOAD_REFERENCE = 0.35
DISCONNECTION_SCORE = 1.25
MAX_DIAGNOSTIC_SCORE = 2.0

# The geometry field is max-normalized and peaks near constrained free-space
# boundaries.  Raising k there compensates for the larger fraction of
# collision-rejected neighbours without densifying the whole roadmap.
HIGH_GEOMETRY_THRESHOLD = 0.80
MID_GEOMETRY_THRESHOLD = 0.55
HIGH_CONNECTIVITY_MULTIPLIER = 1.60
MID_CONNECTIVITY_MULTIPLIER = 1.30


class MIRAPRM:
    """Mission-Informed Reusable Adaptive Probabilistic Roadmap (MIRA-PRM).

    MIRA-PRM builds one persistent roadmap for an ordered inspection mission,
    allocates samples using geometry, mission-flow, and inspection priors, and
    selectively refines weak roadmap support from query evidence. The planner
    can also repair locally affected roadmap regions after occupancy-grid
    changes instead of rebuilding the entire graph.

    A conservative coarse-grid guide is used only as a sampling/refinement
    hint. It is not returned as the final solution path and is not used as an
    optimal-path oracle.
    """

    name = "MIRA-PRM"

    def __init__(
        self,
        grid: np.ndarray,
        mission_points: list[Point],
        config: PlannerConfig | None = None,
        rng: np.random.Generator | None = None,
        use_geometry_prior: bool = True,
        use_mission_prior: bool = True,
        use_inspection_prior: bool = True,
        adaptive_connectivity: bool = True,
        feedback_enabled: bool | None = None,
    ):
        self.grid = np.asarray(grid).copy()
        if self.grid.ndim != 2:
            raise ValueError("grid must be a two-dimensional occupancy array")
        if len(mission_points) < 2:
            raise ValueError("mission_points must contain at least a start and one goal")
        self.cfg = config or PlannerConfig()
        self.rng = rng or np.random.default_rng()
        self.mission_points = list(mission_points)
        self.use_geometry_prior = use_geometry_prior
        self.use_mission_prior = use_mission_prior
        self.use_inspection_prior = use_inspection_prior
        self.adaptive_connectivity = adaptive_connectivity
        self.feedback_enabled = (
            self.cfg.feedback_enabled
            if feedback_enabled is None
            else feedback_enabled
        )
        self.rm = Roadmap(self.grid)
        self.initial_nodes = 0
        self.graph_builds = 0
        self.total_added = 0
        self.feedback_added = 0
        self.repair_added = 0
        self.deterministic_bridge_nodes = 0
        self.stochastic_refinement_nodes = 0
        self.bridge_recovery_attempts = 0
        self.bridge_recovery_successes = 0
        self.segment_state: dict[tuple[Point, Point], dict] = {}
        self.guide_lookup: dict[tuple[Point, Point], list[Point]] = {}
        self.guide_factor_lookup: dict[tuple[Point, Point], int | None] = {}
        self.build_time = 0.0
        self.prior_time = 0.0
        self._build_initial()

    def _priors(self):
        zeros = np.zeros_like(self.grid, dtype=float)
        clearance = distance_transform_edt(self.grid > 0)
        geometry = (
            geometry_prior(self.grid, clearance_field=clearance)
            if self.use_geometry_prior or self.adaptive_connectivity
            else zeros.copy()
        )
        if self.use_mission_prior:
            mission, guides = mission_flow_prior(
                self.grid,
                self.mission_points,
                self.cfg.mission_sigma,
                coarse_factor=self.cfg.guide_downsample_factor,
                bottleneck_gain=self.cfg.mission_bottleneck_gain,
                clearance_field=clearance,
            )
        else:
            mission = zeros.copy()
            guides = [[] for _ in self.mission_points[:-1]]
        inspection = (
            inspection_prior(
                self.grid,
                self.mission_points[1:],
                self.cfg.inspection_sigma,
                clearance_scale=self.cfg.inspection_clearance_scale,
                open_floor=self.cfg.inspection_open_floor,
                mission_field=mission if self.use_mission_prior else None,
                overlap_suppression=self.cfg.inspection_mission_overlap_suppression,
                clearance_field=clearance,
            )
            if self.use_inspection_prior
            else zeros.copy()
        )
        self.guide_lookup = {}
        self.guide_factor_lookup = {}
        for (start, goal), guide in zip(
            zip(self.mission_points[:-1], self.mission_points[1:]), guides
        ):
            self.guide_lookup[(start, goal)] = guide
            self.guide_lookup[(goal, start)] = list(reversed(guide))
            factor = self.cfg.guide_downsample_factor if guide else None
            self.guide_factor_lookup[(start, goal)] = factor
            self.guide_factor_lookup[(goal, start)] = factor
        if not self.use_geometry_prior:
            geometry_for_sampling = zeros
        else:
            geometry_for_sampling = geometry
        probability = combined_sampling_distribution(
            self.grid,
            geometry_for_sampling,
            mission,
            inspection,
            self.cfg.epsilon_uniform,
            self.cfg.geometry_weight,
            self.cfg.mission_weight,
            self.cfg.inspection_weight,
        )
        return geometry, mission, inspection, probability

    def _build_initial(self):
        start_time = time.perf_counter()
        prior_start = time.perf_counter()
        (
            self.geometry,
            self.mission_prior,
            self.inspection_prior,
            self.sampling_p,
        ) = self._priors()
        self.prior_time = time.perf_counter() - prior_start
        points = sample_from_distribution(
            self.grid,
            self.cfg.n_points,
            self.rng,
            self.sampling_p,
            reserved=self.mission_points,
        )
        self.rm.add_points(points)
        self.rm.connect_all(
            self.cfg.k_neighbors,
            adaptive_k=self._adaptive_k if self.adaptive_connectivity else None,
        )
        self.initial_nodes = len(self.rm)
        self.support_scale = self._nominal_support_scale()
        self.graph_builds += 1
        self.build_time = time.perf_counter() - start_time

    def _nominal_support_scale(self) -> float:
        """Return a dimensionful spacing used only to normalize evidence.

        ``sqrt(free_cells / initial_nodes)`` is the characteristic cell size
        of a 2-D partition with the same free area and roadmap population.
        Keeping the scale tied to the *initial* roadmap avoids a moving
        threshold that would become stricter merely because feedback adds
        nodes.  A full rebuild recomputes the scale; a local repair does not.
        """
        free_cells = int(np.count_nonzero(self.grid > 0))
        return float(math.sqrt(max(free_cells, 1) / max(self.initial_nodes, 1)))

    def _feedback_threshold_ratios(self) -> dict[str, float]:
        """Resolve scale-normalized thresholds and optional pixel overrides."""
        scale = max(float(self.support_scale), 1e-9)

        def ratio(default_ratio: float, absolute_pixels: float | None) -> float:
            if absolute_pixels is None:
                return float(default_ratio)
            return max(0.0, float(absolute_pixels)) / scale

        mean_ratio = ratio(
            self.cfg.feedback_mean_gap_ratio_threshold,
            self.cfg.feedback_sparsity_threshold,
        )
        return {
            "mean_gap": mean_ratio,
            "q90_gap": ratio(
                self.cfg.feedback_gap_quantile_ratio_threshold,
                self.cfg.feedback_gap_quantile_threshold,
            ),
            "point_gap": ratio(
                self.cfg.feedback_gap_point_ratio_threshold,
                self.cfg.feedback_sparsity_threshold,
            ),
            "path_deviation": ratio(
                self.cfg.feedback_path_deviation_ratio_threshold,
                self.cfg.feedback_path_deviation_threshold,
            ),
        }

    def _adaptive_k(self, point: Point, base: int) -> int:
        """Increase local connectivity only in geometrically constrained cells."""

        if not self.adaptive_connectivity:
            return base
        value = self.geometry[point]
        if value > HIGH_GEOMETRY_THRESHOLD:
            return int(base * HIGH_CONNECTIVITY_MULTIPLIER)
        if value > MID_GEOMETRY_THRESHOLD:
            return int(base * MID_CONNECTIVITY_MULTIPLIER)
        return base

    def _guide_path(self, start: Point, goal: Point) -> list[Point]:
        """Return a continuous conservative guide, never a filtered chord.

        Conservative block aggregation can erase a narrow but valid passage at
        the configured scale.  In that case we retry progressively finer
        *coarse* grids down to factor 2.  We deliberately do not fall back to
        deleting obstacle cells from a straight line: that creates a
        discontinuous point list and can place a deterministic bridge on the
        wrong side of an obstacle.
        """
        key = (start, goal)
        cached = self.guide_lookup.get(key, [])
        if cached and path_collision_free(self.grid, cached):
            return cached

        self.guide_lookup.pop(key, None)
        self.guide_lookup.pop((goal, start), None)
        self.guide_factor_lookup.pop(key, None)
        self.guide_factor_lookup.pop((goal, start), None)
        configured = max(2, int(self.cfg.guide_downsample_factor))
        factors = list(range(configured, 1, -1))
        guide: list[Point] = []
        used_factor: int | None = None
        for factor in factors:
            guide = coarse_guide_path(
                self.grid,
                start,
                goal,
                factor=factor,
            )
            if guide and path_collision_free(self.grid, guide):
                used_factor = factor
                break
            guide = []
        self.guide_lookup[key] = guide
        self.guide_lookup[(goal, start)] = list(reversed(guide))
        self.guide_factor_lookup[key] = used_factor
        self.guide_factor_lookup[(goal, start)] = used_factor
        return guide

    def _sparsity_along(
        self, guide: list[Point] | None
    ) -> tuple[float, float, float, list[tuple[Point, float]]]:
        """Robust roadmap support diagnostics along a coarse guide.

        A mean alone can hide one catastrophic unsupported bottleneck.  We
        therefore retain the mean for continuity, add a 90th-percentile gap,
        and report the fraction of guide samples farther than the configured
        support threshold.
        """
        if not guide or not self.rm.points:
            return float("inf"), float("inf"), 1.0, []
        stride = max(1, len(guide) // 48)
        samples = guide[::stride]
        distances = np.asarray(self.rm.nearest_distances(samples), dtype=float)
        pairs = list(zip(samples, distances.tolist()))
        finite = distances[np.isfinite(distances)]
        if finite.size == 0:
            return float("inf"), float("inf"), 1.0, pairs
        mean_gap = float(np.mean(finite))
        q90_gap = float(np.quantile(finite, 0.90))
        point_gap_ratio = self._feedback_threshold_ratios()["point_gap"]
        gap_fraction = float(
            np.mean((finite / max(self.support_scale, 1e-9)) > point_gap_ratio)
        )
        return mean_gap, q90_gap, gap_fraction, pairs

    @staticmethod
    def _path_guide_deviation_profile(
        path: list[Point] | None, guide: list[Point] | None
    ) -> tuple[float, list[tuple[Point, float]]]:
        """Return q90 deviation and the guide locations responsible for it.

        The profile lets refinement act on the same evidence that triggered
        it: a path/guide mismatch can now seed the separated corridor region
        rather than falling back to unrelated sparse-guide locations.
        """
        if not path or not guide:
            return float("inf"), []
        p_stride = max(1, len(path) // 32)
        g_stride = max(1, len(guide) // 64)
        path_samples = path[::p_stride]
        guide_samples = guide[::g_stride]
        path_arr = np.asarray(path_samples, dtype=float)
        guide_arr = np.asarray(guide_samples, dtype=float)
        if path_arr.size == 0 or guide_arr.size == 0:
            return float("inf"), []
        matrix = np.sqrt(
            ((path_arr[:, None, :] - guide_arr[None, :, :]) ** 2).sum(axis=2)
        )
        nearest = np.argmin(matrix, axis=1)
        distances = matrix[np.arange(len(path_arr)), nearest]
        pairs = [
            (guide_samples[int(index)], float(distance))
            for index, distance in zip(nearest, distances)
        ]
        return float(np.quantile(distances, 0.90)), pairs

    @staticmethod
    def _segment_key(start: Point, goal: Point) -> tuple[Point, Point]:
        # Refinement capacity belongs to an undirected roadmap segment, so a
        # reverse-direction query must share visits, cooldown and budget state.
        return (start, goal) if start <= goal else (goal, start)

    def _bridge_centers(
        self, start: Point, goal: Point, guide: list[Point]
    ) -> list[Point]:
        """Locate a likely gap between disconnected endpoint components."""
        start_component = self.rm.component_indices(start)
        goal_component = self.rm.component_indices(goal)
        if not start_component or not goal_component:
            return []
        if set(start_component).intersection(goal_component):
            return []
        # Preserve guide order.  A denser deterministic candidate chain is
        # needed at low budgets; selecting only the globally best points can
        # put every anchor on one side of the bottleneck.
        samples = guide[:: max(1, len(guide) // 64)]
        if not samples:
            return []
        d_start = self.rm.nearest_distances(samples, start_component)
        d_goal = self.rm.nearest_distances(samples, goal_component)
        # Locate the ordered support transition, not merely a geometric
        # midpoint.  ``delta`` changes sign where the guide stops being better
        # supported by the start component and becomes better supported by the
        # goal component.  If no clean sign change exists, use the smallest
        # absolute difference as a deterministic fallback.
        delta = d_start - d_goal
        transitions = np.where(
            np.signbit(delta[:-1]) != np.signbit(delta[1:])
        )[0]
        if len(transitions):
            crossover = int(
                min(
                    transitions,
                    key=lambda index: max(
                        d_start[index], d_goal[index + 1]
                    ),
                )
            )
        else:
            crossover = int(np.argmin(np.abs(delta)))
        if len(samples) < 2:
            return list(samples)
        sample_step = float(np.median([
            euclidean(a, b) for a, b in zip(samples[:-1], samples[1:])
        ]))
        half_window = int(np.clip(
            math.ceil(1.25 * self.support_scale / max(sample_step, 1.0)),
            3,
            10,
        ))
        lo = max(0, crossover - half_window)
        hi = min(len(samples), crossover + half_window + 1)
        return list(samples[lo:hi])

    def _diagnose(
        self, query: QueryResult, start: Point, goal: Point
    ) -> dict:
        guide = self._guide_path(start, goal)
        sparsity, gap_q90, gap_fraction, pairs = self._sparsity_along(guide)
        guide_length = path_length(guide) if guide else float("inf")
        query_length = path_length(query.path) if query.success else float("inf")
        path_scale = max(
            euclidean(start, goal),
            guide_length if np.isfinite(guide_length) else 0.0,
            1.0,
        )
        detour_ratio = (
            query_length / path_scale if np.isfinite(query_length) else float("inf")
        )
        if query.success:
            path_deviation, deviation_pairs = self._path_guide_deviation_profile(
                query.path, guide
            )
        else:
            path_deviation, deviation_pairs = float("inf"), []

        support_scale = max(float(self.support_scale), 1e-9)
        mean_gap_ratio = sparsity / support_scale
        gap_q90_ratio = gap_q90 / support_scale
        path_deviation_ratio = path_deviation / support_scale
        thresholds = self._feedback_threshold_ratios()

        def positive_excess(value: float, threshold: float) -> float:
            if not np.isfinite(value):
                return 1.0
            if threshold <= 0:
                return 1.0 if value > 0 else 0.0
            return max(0.0, (value - threshold) / threshold)

        mean_gap_excess = positive_excess(
            mean_gap_ratio, thresholds["mean_gap"]
        )
        q90_gap_excess = positive_excess(
            gap_q90_ratio, thresholds["q90_gap"]
        )
        gap_fraction_excess = positive_excess(
            gap_fraction, self.cfg.feedback_gap_fraction_threshold
        )
        mean_weight, q90_weight, fraction_weight = SUPPORT_EVIDENCE_WEIGHTS
        support_excess = (
            mean_weight * mean_gap_excess
            + q90_weight * q90_gap_excess
            + fraction_weight * gap_fraction_excess
        )
        detour_excess = positive_excess(
            detour_ratio, self.cfg.feedback_detour_threshold
        )
        deviation_excess = positive_excess(
            path_deviation_ratio, thresholds["path_deviation"]
        )
        expansion_ratio = query.expansions / max(self.rm.active_count, 1)
        expansion_excess = max(
            0.0,
            (expansion_ratio - SEARCH_LOAD_REFERENCE) / SEARCH_LOAD_REFERENCE,
        )
        # Disconnection dominates the score so a topological failure remains
        # actionable even when path-derived metrics are non-finite.
        failure_score = DISCONNECTION_SCORE if not query.success else 0.0
        support_weight, detour_weight, deviation_weight, load_weight = (
            DIAGNOSTIC_SCORE_WEIGHTS
        )
        score = min(
            MAX_DIAGNOSTIC_SCORE,
            max(
                failure_score,
                support_weight * support_excess
                + detour_weight * detour_excess
                + deviation_weight * deviation_excess
                + load_weight * expansion_excess,
            ),
        )
        reasons = []
        if not query.success:
            reasons.append("disconnected")
        if support_excess > 0:
            reasons.append("support_gap")
        if detour_excess > 0:
            reasons.append("detour")
        if deviation_excess > 0:
            reasons.append("guide_deviation")
        if expansion_excess > 0:
            reasons.append("search_load")
        return {
            "guide_available": bool(guide),
            "guide_factor": self.guide_factor_lookup.get((start, goal)),
            "guide": guide,
            "guide_length": guide_length,
            "support_scale": support_scale,
            "sparsity": sparsity,
            "mean_gap_ratio": mean_gap_ratio,
            "gap_q90": gap_q90,
            "gap_q90_ratio": gap_q90_ratio,
            "gap_fraction": gap_fraction,
            "path_deviation": path_deviation,
            "path_deviation_ratio": path_deviation_ratio,
            "pairs": pairs,
            "deviation_pairs": deviation_pairs,
            "detour_ratio": detour_ratio,
            "expansion_ratio": expansion_ratio,
            "support_excess": support_excess,
            "detour_excess": detour_excess,
            "deviation_excess": deviation_excess,
            "expansion_excess": expansion_excess,
            "score": score,
            "difficult": (not query.success)
            or score >= self.cfg.feedback_score_threshold,
            "reasons": "+".join(reasons) if reasons else "none",
            "bridge_centers": (
                self._bridge_centers(start, goal, guide)
                if not query.success
                else []
            ),
        }

    @staticmethod
    def _disabled_diagnosis() -> dict:
        """Return the diagnostic schema without computing guide evidence."""
        return {
            "guide_available": False,
            "guide_factor": None,
            "guide": [],
            "guide_length": float("nan"),
            "support_scale": float("nan"),
            "sparsity": float("nan"),
            "mean_gap_ratio": float("nan"),
            "gap_q90": float("nan"),
            "gap_q90_ratio": float("nan"),
            "gap_fraction": float("nan"),
            "path_deviation": float("nan"),
            "path_deviation_ratio": float("nan"),
            "pairs": [],
            "deviation_pairs": [],
            "detour_ratio": float("nan"),
            "expansion_ratio": float("nan"),
            "support_excess": 0.0,
            "detour_excess": 0.0,
            "deviation_excess": 0.0,
            "expansion_excess": 0.0,
            "score": 0.0,
            "difficult": False,
            "reasons": "disabled",
            "bridge_centers": [],
        }

    def _sample_local(
        self,
        centers: list[Point],
        budget: int,
        radius: int,
        weights: list[float] | None = None,
    ) -> tuple[list[Point], int, int]:
        if not centers or budget <= 0:
            return [], 0, 0
        probabilities = None
        if weights is not None:
            if len(weights) != len(centers):
                raise ValueError("center weights must match centers")
            array = np.asarray(weights, dtype=float)
            array = np.where(np.isfinite(array) & (array > 0), array, 0.0)
            if float(array.sum()) > 0:
                probabilities = array / array.sum()
        output: list[Point] = []
        seen = set(self.rm.points)
        tries = 0
        max_tries = budget * 40
        while len(output) < budget and tries < max_tries:
            tries += 1
            center_index = int(
                self.rng.choice(len(centers), p=probabilities)
                if probabilities is not None
                else self.rng.integers(0, len(centers))
            )
            center = centers[center_index]
            row = int(
                round(
                    center[0]
                    + self.rng.normal(0, radius / 2.5)
                )
            )
            col = int(
                round(
                    center[1]
                    + self.rng.normal(0, radius / 2.5)
                )
            )
            if (
                0 <= row < self.grid.shape[0]
                and 0 <= col < self.grid.shape[1]
                and self.grid[row, col] > 0
            ):
                point = (row, col)
                if point not in seen:
                    output.append(point)
                    seen.add(point)
        return output, tries, max(0, tries - len(output))

    def _remaining_feedback_budget(self) -> int:
        caps: list[int] = []
        if self.cfg.max_total_refinement_nodes is not None:
            caps.append(int(self.cfg.max_total_refinement_nodes))
        if self.cfg.max_feedback_growth_ratio is not None:
            caps.append(
                max(0, int(math.ceil(
                    self.initial_nodes * float(self.cfg.max_feedback_growth_ratio)
                )))
            )
        if not caps:
            maximum = self.cfg.refinement_budget
        else:
            maximum = min(caps)
        return max(0, int(maximum) - self.feedback_added)

    def _refinement_centers(
        self, diagnosis: dict
    ) -> tuple[list[Point], list[float], str]:
        """Map each trigger type to spatially aligned refinement centers.

        Diagnosis and action remain causally aligned: disconnection maps to a
        bridge, support gaps to sparse guide locations, path deviation to the
        separated guide region, and detour to distributed guide support.
        """
        weights: dict[Point, float] = {}
        labels: list[str] = []

        def add(point: Point, weight: float) -> None:
            if weight <= 0:
                return
            row, col = int(point[0]), int(point[1])
            if not (
                0 <= row < self.grid.shape[0]
                and 0 <= col < self.grid.shape[1]
                and self.grid[row, col] > 0
            ):
                return
            key = (row, col)
            weights[key] = weights.get(key, 0.0) + float(weight)

        bridge = list(diagnosis.get("bridge_centers", []))
        if bridge:
            labels.append("bridge")
            for point in bridge:
                add(point, 4.0 + float(diagnosis.get("score", 0.0)))

        support_excess = float(diagnosis.get("support_excess", 0.0))
        if support_excess > 0:
            labels.append("support")
            support_scale = max(float(diagnosis.get("support_scale", 1.0)), 1e-9)
            point_threshold = self._feedback_threshold_ratios()["point_gap"]
            ranked = sorted(
                diagnosis.get("pairs", []), key=lambda item: item[1], reverse=True
            )
            keep = max(4, len(ranked) // 3) if ranked else 0
            for point, distance in ranked[:keep]:
                ratio = float(distance) / support_scale
                local_excess = max(0.0, ratio - point_threshold)
                add(point, 1.0 + support_excess + local_excess)

        deviation_excess = float(diagnosis.get("deviation_excess", 0.0))
        if deviation_excess > 0:
            labels.append("deviation")
            support_scale = max(float(diagnosis.get("support_scale", 1.0)), 1e-9)
            ranked = sorted(
                diagnosis.get("deviation_pairs", []),
                key=lambda item: item[1],
                reverse=True,
            )
            keep = max(3, len(ranked) // 4) if ranked else 0
            for point, distance in ranked[:keep]:
                add(
                    point,
                    1.25 + deviation_excess + float(distance) / support_scale,
                )

        detour_excess = float(diagnosis.get("detour_excess", 0.0))
        if detour_excess > 0:
            labels.append("detour")
            guide = diagnosis.get("guide", [])
            stride = max(1, len(guide) // 10)
            for point in guide[::stride]:
                add(point, 0.75 + detour_excess)

        # Search load is intentionally not given an independent spatial target:
        # it only increases the evidence score.  A high expansion count alone
        # does not tell us *where* a new sample should be placed.
        if not weights:
            guide = diagnosis.get("guide", [])
            stride = max(1, len(guide) // 10) if guide else 1
            for point in guide[::stride]:
                add(point, 1.0)
            if guide:
                labels.append("guide_fallback")

        centers = list(weights)
        return centers, [weights[point] for point in centers], "+".join(labels) or "none"

    def _refine(self, diagnosis: dict) -> tuple[int, int, int, str, int, int]:
        guide = diagnosis["guide"]
        if not guide:
            return 0, 0, 0, "none", 0, 0
        score = float(diagnosis["score"])
        requested = max(
            self.cfg.feedback_min_budget,
            int(math.ceil(self.cfg.refinement_budget * min(1.0, score))),
        )
        budget = min(requested, self._remaining_feedback_budget())
        if budget <= 0:
            return 0, 0, 0, "none", 0, 0

        centers, weights, center_mode = self._refinement_centers(diagnosis)
        added = 0
        candidate_attempts = 0
        rejected_candidates = 0
        deterministic_added = 0
        stochastic_added = 0

        # Disconnection is topological, so recovery first places deterministic
        # anchors on the collision-free coarse guide.  Spreading them along the
        # guide prevents a small reserve from landing entirely on one side of a
        # bottleneck.
        bridge = list(dict.fromkeys(diagnosis.get("bridge_centers", [])))
        if bridge and budget > 0:
            anchor_budget = min(
                len(bridge),
                budget,
                max(3, int(math.ceil(budget * 0.65))),
            )
            if len(bridge) <= anchor_budget:
                anchors = bridge
            else:
                indices = np.linspace(0, len(bridge) - 1, anchor_budget)
                anchors = [bridge[int(round(index))] for index in indices]
            anchor_indices = []
            for point in anchors:
                candidate_attempts += 1
                existed = point in self.rm.index and self.rm.active[self.rm.index[point]]
                index = self.rm.add_point(point)
                if existed:
                    rejected_candidates += 1
                    continue
                anchor_indices.append(index)
            if anchor_indices:
                self.rm.connect_new_points(
                    anchor_indices,
                    self.cfg.k_neighbors,
                    adaptive_k=self._adaptive_k if self.adaptive_connectivity else None,
                )
                anchor_added = len(anchor_indices)
                added += anchor_added
                deterministic_added += anchor_added
                self.feedback_added += anchor_added
                self.total_added += anchor_added
                self.deterministic_bridge_nodes += anchor_added

        remaining = min(budget - added, self._remaining_feedback_budget())
        if remaining > 0:
            new_points, attempts, rejected = self._sample_local(
                centers, remaining, self.cfg.refinement_radius, weights=weights
            )
            candidate_attempts += attempts
            rejected_candidates += rejected
            if new_points:
                new_indices = [self.rm.add_point(point) for point in new_points]
                self.rm.connect_new_points(
                    new_indices,
                    self.cfg.k_neighbors,
                    adaptive_k=self._adaptive_k if self.adaptive_connectivity else None,
                )
                random_added = len(new_points)
                added += random_added
                stochastic_added += random_added
                self.feedback_added += random_added
                self.total_added += random_added
                self.stochastic_refinement_nodes += random_added

        return (
            added,
            candidate_attempts,
            rejected_candidates,
            center_mode,
            deterministic_added,
            stochastic_added,
        )

    def query(self, start: Point, goal: Point) -> QueryResult:
        query_start = time.perf_counter()
        self.rm.ensure_endpoint(
            start,
            self.cfg.k_neighbors,
            adaptive_k=self._adaptive_k if self.adaptive_connectivity else None,
        )
        self.rm.ensure_endpoint(
            goal,
            self.cfg.k_neighbors,
            adaptive_k=self._adaptive_k if self.adaptive_connectivity else None,
        )
        segment_key = self._segment_key(start, goal)
        state = self.segment_state.setdefault(
            segment_key,
            {
                "visits": 0,
                "refinement_batches": 0,
                "cooldown": 0,
                "last_improvement": float("nan"),
                "last_sparsity_improvement": float("nan"),
            },
        )
        cooldown_active = state["cooldown"] > 0
        if cooldown_active:
            state["cooldown"] -= 1
        state["visits"] += 1
        total_added = 0
        candidate_attempts = 0
        rejected_candidates = 0
        total_expansions = 0
        last_diagnosis = None
        query = None
        previous_query = None
        previous_diagnosis = None
        last_improvement = float("nan")
        last_sparsity_improvement = float("nan")
        stopped_for_stagnation = False
        last_refinement_center_mode = "none"
        refinement_trigger_reasons: list[str] = []
        deterministic_bridge_nodes = 0
        stochastic_refinement_nodes = 0
        bridge_recovery_attempted = False
        rounds = (
            self.cfg.max_refinement_rounds
            if self.feedback_enabled
            else 0
        )
        for round_index in range(rounds + 1):
            query = self.rm.astar(start, goal)
            total_expansions += query.expansions
            diagnosis = (
                self._diagnose(query, start, goal)
                if self.feedback_enabled
                else self._disabled_diagnosis()
            )
            last_diagnosis = diagnosis
            if previous_query is not None and previous_diagnosis is not None:
                if not previous_query.success and query.success:
                    last_improvement = 1.0
                elif previous_query.success and query.success:
                    before = path_length(previous_query.path)
                    after = path_length(query.path)
                    last_improvement = max(0.0, (before - after) / max(before, 1e-9))
                else:
                    last_improvement = 0.0
                before_sparsity = float(previous_diagnosis["sparsity"])
                after_sparsity = float(diagnosis["sparsity"])
                if np.isfinite(before_sparsity) and before_sparsity > 0 and np.isfinite(after_sparsity):
                    last_sparsity_improvement = max(
                        0.0,
                        (before_sparsity - after_sparsity) / before_sparsity,
                    )
                else:
                    last_sparsity_improvement = 0.0
                if (
                    last_improvement < self.cfg.feedback_min_relative_improvement
                    and last_sparsity_improvement
                    < self.cfg.feedback_min_sparsity_improvement
                ):
                    stopped_for_stagnation = True
                    state["cooldown"] = self.cfg.feedback_cooldown_queries
                    break
            # A successful first visit is deliberately conservative: unless
            # support is severely deficient, repeated evidence is required
            # before persistent roadmap capacity is spent. Disconnections
            # remain immediately actionable.
            first_successful_visit = bool(state["visits"] == 1 and query.success)
            severe_support = bool(
                float(diagnosis.get("support_excess", 0.0))
                >= self.cfg.feedback_severe_support_excess
            )
            effective_threshold = float(self.cfg.feedback_score_threshold)
            if first_successful_visit and not severe_support:
                effective_threshold += float(self.cfg.feedback_first_visit_score_boost)
            reuse_aware_difficult = bool(
                (not query.success)
                or severe_support
                or float(diagnosis.get("score", 0.0)) >= effective_threshold
            )
            diagnosis["effective_feedback_threshold"] = effective_threshold
            diagnosis["reuse_aware_gate"] = reuse_aware_difficult
            diagnosis["first_successful_visit"] = first_successful_visit
            diagnosis["severe_support"] = severe_support
            eligible = (
                self.feedback_enabled
                and reuse_aware_difficult
                and round_index < rounds
                and self._remaining_feedback_budget() > 0
                and state["refinement_batches"]
                < self.cfg.max_refinements_per_segment
                and (not cooldown_active or not query.success)
            )
            if (
                not eligible
            ):
                break
            previous_query = query
            previous_diagnosis = diagnosis
            refinement_trigger_reasons.append(str(diagnosis["reasons"]))
            if diagnosis.get("bridge_centers"):
                bridge_recovery_attempted = True
            (
                added,
                attempts,
                rejected,
                center_mode,
                deterministic_added,
                stochastic_added,
            ) = self._refine(diagnosis)
            last_refinement_center_mode = center_mode
            deterministic_bridge_nodes += deterministic_added
            stochastic_refinement_nodes += stochastic_added
            candidate_attempts += attempts
            rejected_candidates += rejected
            total_added += added
            if added == 0:
                break
            state["refinement_batches"] += 1
        assert query is not None and last_diagnosis is not None
        bridge_recovery_succeeded = bool(
            bridge_recovery_attempted and query.success
        )
        if bridge_recovery_attempted:
            self.bridge_recovery_attempts += 1
            if bridge_recovery_succeeded:
                self.bridge_recovery_successes += 1
        apply_common_postprocessing(query, self.grid)
        query.planning_time = time.perf_counter() - query_start
        query.expansions = total_expansions
        state["last_improvement"] = last_improvement
        state["last_sparsity_improvement"] = last_sparsity_improvement

        # Reference-path evaluation is intentionally outside the planner.
        # This keeps the runtime result independent of any evaluation oracle.
        query.nodes_added = total_added
        trigger_reason = "+".join(
            dict.fromkeys(
                reason
                for group in refinement_trigger_reasons
                for reason in group.split("+")
                if reason and reason != "none"
            )
        ) or "none"
        final_reason = str(last_diagnosis["reasons"])
        query.stretch = float("nan")
        query.metadata.update(
            {
                "algorithm": self.name,
                "support_scale": last_diagnosis["support_scale"],
                "sparsity": last_diagnosis["sparsity"],
                "mean_gap_ratio": last_diagnosis["mean_gap_ratio"],
                "gap_q90": last_diagnosis["gap_q90"],
                "gap_q90_ratio": last_diagnosis["gap_q90_ratio"],
                "gap_fraction": last_diagnosis["gap_fraction"],
                "path_deviation": last_diagnosis["path_deviation"],
                "path_deviation_ratio": last_diagnosis["path_deviation_ratio"],
                "guide_length": last_diagnosis["guide_length"],
                "guide_available": last_diagnosis["guide_available"],
                "guide_factor": last_diagnosis["guide_factor"],
                "detour_ratio": last_diagnosis["detour_ratio"],
                "feedback_score": last_diagnosis["score"],
                "feedback_reason": trigger_reason if total_added > 0 else final_reason,
                "feedback_trigger_reason": trigger_reason,
                "feedback_final_reason": final_reason,
                "refinement_center_mode": last_refinement_center_mode,
                "feedback_stagnated": stopped_for_stagnation,
                "feedback_cooldown_active": cooldown_active,
                "relative_improvement": last_improvement,
                "sparsity_improvement": last_sparsity_improvement,
                "segment_visits": state["visits"],
                "segment_refinement_batches": state["refinement_batches"],
                "difficult": last_diagnosis["difficult"],
                "effective_feedback_threshold": last_diagnosis.get(
                    "effective_feedback_threshold", self.cfg.feedback_score_threshold
                ),
                "reuse_aware_gate": last_diagnosis.get("reuse_aware_gate", False),
                "first_successful_visit": last_diagnosis.get(
                    "first_successful_visit", False
                ),
                "severe_support": last_diagnosis.get("severe_support", False),
                "graph_builds": self.graph_builds,
                "initial_nodes": self.initial_nodes,
                "final_nodes": len(self.rm),
                "active_nodes": self.rm.active_count,
                "graph_edges": self.rm.edge_count,
                "collision_checks": self.rm.collision_checks,
                "collision_cache_hits": self.rm.collision_cache_hits,
                "feedback_added": self.feedback_added,
                "repair_added": self.repair_added,
                "candidate_attempts": candidate_attempts,
                "rejected_candidates": rejected_candidates,
                "deterministic_bridge_nodes": deterministic_bridge_nodes,
                "stochastic_refinement_nodes": stochastic_refinement_nodes,
                "bridge_recovery_attempted": bridge_recovery_attempted,
                "bridge_recovery_succeeded": bridge_recovery_succeeded,
                "accepted_fraction": (
                    total_added / candidate_attempts
                    if candidate_attempts
                    else 0.0
                ),
                "improvement_per_added_node": (
                    last_improvement / total_added
                    if total_added > 0 and np.isfinite(last_improvement)
                    else float("nan")
                ),
            }
        )
        return query

    def local_repair(
        self, new_grid: np.ndarray, changed_mask: np.ndarray
    ) -> dict:
        start_time = time.perf_counter()
        bbox = changed_bbox(changed_mask)
        if bbox is None:
            return {
                "repair_time": 0.0,
                "edges_checked": 0,
                "edges_removed": 0,
                "nodes_added": 0,
                "guides_invalidated": 0,
            }
        components_before = self.rm.component_count
        active_before = self.rm.active_count
        self.grid = new_grid.copy()
        self.rm.copy_grid(self.grid)
        active_after_map_update = self.rm.active_count
        nodes_deactivated = max(0, active_before - active_after_map_update)
        checked, removed = self.rm.invalidate_edges_in_bbox(bbox)
        # Invalidate only coarse guides that touch the changed region. They
        # are recomputed lazily if a later query actually needs them. The
        # initial sampling density is not rebuilt because its samples already
        # exist in the persistent roadmap.
        invalidated_guides = 0
        reset_segment_keys: set[tuple[Point, Point]] = set()
        for start, goal in zip(
            self.mission_points[:-1], self.mission_points[1:]
        ):
            guide = self.guide_lookup.get((start, goal), [])
            if not guide:
                continue
            touched = any(
                changed_mask[row, col]
                for a, b in zip(guide[:-1], guide[1:])
                for row, col in supercover_line(a, b)
                if 0 <= row < changed_mask.shape[0]
                and 0 <= col < changed_mask.shape[1]
            )
            if touched:
                self.guide_lookup.pop((start, goal), None)
                self.guide_lookup.pop((goal, start), None)
                self.guide_factor_lookup.pop((start, goal), None)
                self.guide_factor_lookup.pop((goal, start), None)
                reset_segment_keys.add(self._segment_key(start, goal))
                invalidated_guides += 1
        # A map change invalidates prior query-level convergence/cooldown state
        # for affected mission segments.  Retaining that memory can suppress a
        # refinement exactly when the environment has changed.
        states_reset = 0
        for key in reset_segment_keys:
            if key in self.segment_state:
                self.segment_state.pop(key, None)
                states_reset += 1

        # New local connections must use clearance from the updated map.
        if self.use_geometry_prior or self.adaptive_connectivity:
            self.geometry = geometry_prior(self.grid)
        row0, row1, col0, col1 = bbox
        margin = self.cfg.local_repair_margin
        centers = []
        for row in range(
            max(0, row0 - margin),
            min(self.grid.shape[0], row1 + margin + 1),
            3,
        ):
            for col in range(
                max(0, col0 - margin),
                min(self.grid.shape[1], col1 + margin + 1),
                3,
            ):
                if self.grid[row, col] > 0:
                    centers.append((row, col))
        # Repair size scales with observed damage rather than spending the
        # maximum budget for every map edit.  A minimum bridge budget keeps
        # small but topologically important closures recoverable.
        edge_damage = removed / max(checked, 1)
        guide_damage = invalidated_guides / max(len(self.mission_points) - 1, 1)
        damage_score = float(np.clip(0.70 * edge_damage + 0.30 * guide_damage, 0.0, 1.0))
        repair_budget = min(
            int(self.cfg.local_repair_budget),
            max(
                int(self.cfg.local_repair_min_budget),
                int(math.ceil(self.cfg.local_repair_budget * max(0.25, damage_score))),
            ),
        )
        new_points, candidate_attempts, rejected_candidates = self._sample_local(
            centers, repair_budget, max(4, margin)
        )
        indices = [self.rm.add_point(point) for point in new_points]
        if indices:
            self.rm.connect_new_points(
                indices,
                self.cfg.k_neighbors,
                adaptive_k=(
                    self._adaptive_k if self.adaptive_connectivity else None
                ),
            )
        added = len(new_points)
        self.repair_added += added
        self.total_added += added
        return {
            "repair_time": time.perf_counter() - start_time,
            "edges_checked": checked,
            "edges_removed": removed,
            "nodes_added": added,
            "repair_budget_requested": repair_budget,
            "damage_score": damage_score,
            "guides_invalidated": invalidated_guides,
            "states_reset": states_reset,
            "nodes_deactivated": nodes_deactivated,
            "components_before": components_before,
            "components_after": self.rm.component_count,
            "candidate_attempts": candidate_attempts,
            "rejected_candidates": rejected_candidates,
        }

    def full_rebuild(self, new_grid: np.ndarray) -> dict:
        start_time = time.perf_counter()
        self.grid = new_grid.copy()
        self.rm = Roadmap(self.grid)
        # A full rebuild discards graph-resident feedback nodes.  Their counts
        # must not continue consuming the new graph's refinement budget.
        self.total_added = 0
        self.feedback_added = 0
        self.repair_added = 0
        states_reset = len(self.segment_state)
        self.segment_state = {}
        self._build_initial()
        return {
            "repair_time": time.perf_counter() - start_time,
            "edges_checked": self.rm.collision_checks,
            "edges_removed": 0,
            "nodes_added": self.initial_nodes,
            "guides_invalidated": max(0, len(self.mission_points) - 1),
            "states_reset": states_reset,
            "repair_budget_requested": self.initial_nodes,
            "components_after": self.rm.component_count,
        }
