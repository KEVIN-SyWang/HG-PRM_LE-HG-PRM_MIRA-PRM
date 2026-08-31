from __future__ import annotations

import time
import hashlib
from collections import OrderedDict
from dataclasses import asdict
from typing import Callable

import numpy as np
import pandas as pd
from scipy.ndimage import distance_transform_edt

from .algorithms.astar_grid import astar_grid
from .algorithms.mira_prm import MIRAPRM
from .algorithms.iapf import IAPFPlanner
from .algorithms.mmd_rrt import MMDRRTPlanner
from .algorithms.prm_family import HGPRMBaseline, LEHGPRMBaseline, ReusablePRM, SingleQueryPRM
from .algorithms.rrt_star import RRTPlanner, RRTStarPlanner
from .config import PlannerConfig
from .geometry import (
    apply_common_postprocessing,
    attach_evaluation_metrics,
    path_length,
)
from .timing import timed_call
from .types import MissionResult, QueryResult


_REFERENCE_CACHE: OrderedDict[tuple[str, tuple[int, int], tuple[int, int]], tuple[bool, float]] = OrderedDict()
_CLEARANCE_CACHE: OrderedDict[str, np.ndarray] = OrderedDict()
_MAX_REFERENCE_CACHE = 4096
_MAX_CLEARANCE_CACHE = 16


def grid_sha256(grid: np.ndarray) -> str:
    array = np.ascontiguousarray(grid)
    digest = hashlib.sha256()
    digest.update(str(array.shape).encode("ascii"))
    digest.update(array.dtype.str.encode("ascii"))
    digest.update(array.tobytes())
    return digest.hexdigest()


def _cached_clearance_field(grid: np.ndarray) -> tuple[np.ndarray, bool]:
    key = grid_sha256(grid)
    if key in _CLEARANCE_CACHE:
        field = _CLEARANCE_CACHE.pop(key)
        _CLEARANCE_CACHE[key] = field
        return field, True
    field = distance_transform_edt(grid > 0)
    field.setflags(write=False)
    _CLEARANCE_CACHE[key] = field
    while len(_CLEARANCE_CACHE) > _MAX_CLEARANCE_CACHE:
        _CLEARANCE_CACHE.popitem(last=False)
    return field, False


def clear_evaluation_caches() -> None:
    """Clear evaluation-only caches, primarily for cold-cache benchmarks."""

    _REFERENCE_CACHE.clear()
    _CLEARANCE_CACHE.clear()


def astar_query(grid, start, goal) -> QueryResult:
    """Grid A* with the exact post-processing used by every planner."""
    def plan():
        query = astar_grid(grid, start, goal)
        return apply_common_postprocessing(query, grid)

    query, timing = timed_call(plan)
    query.metadata["legacy_internal_planning_time"] = query.planning_time
    query.planning_time = timing.wall_seconds
    query.planning_cpu_time = timing.cpu_seconds
    query.metadata.update(
        {
            "graph_builds": 0,
            "initial_nodes": 0,
            "final_nodes": 0,
            "graph_edges": 0,
            "collision_checks": 0,
            "reference_length": path_length(query.path),
            "reference_ratio": 1.0 if query.success else float("inf"),
            "evaluation_time": 0.0,
            "evaluation_cpu_time": 0.0,
        }
    )
    query.stretch = query.metadata["reference_ratio"]
    return query


def evaluate_against_grid_reference(
    query: QueryResult,
    grid,
    start,
    goal,
    *,
    clearance_field: np.ndarray | None = None,
    reference_is_self: bool = False,
) -> QueryResult:
    """Attach a common, evaluation-only normalized path ratio.

    The ratio is allowed below one because an any-angle roadmap shortcut can
    beat a shortcut-smoothed 8-neighbour grid path.  It is not a certified
    optimality stretch bound.
    """
    evaluation_started = time.perf_counter_ns()
    evaluation_cpu_started = time.process_time_ns()
    if clearance_field is None:
        clearance_field, clearance_cache_hit = _cached_clearance_field(grid)
    else:
        clearance_cache_hit = True
    attach_evaluation_metrics(query, grid, clearance_field=clearance_field)
    metric_evaluation_time = float(
        query.metadata.get("metric_evaluation_time", 0.0)
    )

    reference_started = time.perf_counter_ns()
    if reference_is_self:
        reference_length = path_length(query.path) if query.success else float("inf")
        reference_cache_hit = True
    else:
        key = (
            grid_sha256(grid),
            (int(start[0]), int(start[1])),
            (int(goal[0]), int(goal[1])),
        )
        reverse_key = (key[0], key[2], key[1])
        cached_key = key if key in _REFERENCE_CACHE else reverse_key
        if cached_key in _REFERENCE_CACHE:
            reference_success, reference_length = _REFERENCE_CACHE.pop(cached_key)
            _REFERENCE_CACHE[cached_key] = (reference_success, reference_length)
            reference_cache_hit = True
        else:
            reference = astar_query(grid, start, goal)
            reference_success = reference.success
            reference_length = (
                path_length(reference.path) if reference.success else float("inf")
            )
            _REFERENCE_CACHE[key] = (reference_success, reference_length)
            while len(_REFERENCE_CACHE) > _MAX_REFERENCE_CACHE:
                _REFERENCE_CACHE.popitem(last=False)
            reference_cache_hit = False
    reference_evaluation_time = (
        time.perf_counter_ns() - reference_started
    ) * 1e-9
    if query.success and np.isfinite(reference_length) and reference_length > 0:
        ratio = path_length(query.path) / reference_length
    else:
        ratio = float("inf")
    query.stretch = ratio
    evaluation_time = (time.perf_counter_ns() - evaluation_started) * 1e-9
    evaluation_cpu_time = (
        time.process_time_ns() - evaluation_cpu_started
    ) * 1e-9
    query.metadata.update(
        {
            "reference_length": reference_length,
            "reference_ratio": ratio,
            "evaluation_time": evaluation_time,
            "evaluation_cpu_time": evaluation_cpu_time,
            "metric_evaluation_time": metric_evaluation_time,
            "reference_evaluation_time": reference_evaluation_time,
            "reference_cache_hit": reference_cache_hit,
            "clearance_cache_hit": clearance_cache_hit,
        }
    )
    return query


def execute_segment(
    segment_fn: Callable,
    grid: np.ndarray,
    start,
    goal,
    *,
    clearance_field: np.ndarray | None = None,
    reference_is_self: bool = False,
) -> QueryResult:
    """Execute one segment under the authoritative  timing boundary.

    The timed region is planner query plus the common path-transforming
    postprocessor.  Collision/clearance/reference calculations run only after
    both planning clocks have stopped.
    """

    def planned_query():
        query = segment_fn(start, goal)
        return apply_common_postprocessing(query, grid)

    query, timing = timed_call(planned_query)
    query.metadata["legacy_internal_planning_time"] = query.planning_time
    query.planning_time = timing.wall_seconds
    query.planning_cpu_time = timing.cpu_seconds
    evaluate_against_grid_reference(
        query,
        grid,
        start,
        goal,
        clearance_field=clearance_field,
        reference_is_self=reference_is_self,
    )
    if query.success and int(query.metadata.get("invalid_segments", 0)) > 0:
        raise AssertionError(
            "planner returned a path that violates the common collision model"
        )
    return query


def _mission_from_segment_planner(
    name: str,
    segment_fn: Callable,
    route_points,
    grid,
    preprocess_time: float = 0.0,
    build_time: float = 0.0,
    setup_time: float | None = None,
    setup_cpu_time: float = 0.0,
    reference_is_self: bool = False,
) -> MissionResult:
    """Execute and aggregate every scheduled leg of one registered mission.

    Later legs still run after an earlier planner failure so failure cannot
    shorten the measured workload. Mission success therefore means that every
    leg succeeded. ``total_planning_time`` is the externally measured setup
    boundary plus all query boundaries; reference A*, collision audit and
    clearance evaluation remain in the separately reported evaluation fields.
    ``preprocess_time`` and ``build_time`` are diagnostic subdivisions of setup
    and must not be added to it again.
    """

    segments: list[QueryResult] = []
    total_query_time = 0.0
    total_length = 0.0
    total_raw_length = 0.0
    expansions = 0
    graph_builds = 0
    initial_nodes = 0
    final_nodes = 0
    graph_edges = 0
    collision_checks = 0
    collision_cache_hits = 0
    candidate_attempts = 0
    rejected_candidates = 0
    deterministic_bridge_nodes = 0
    stochastic_refinement_nodes = 0
    bridge_recovery_attempts = 0
    bridge_recovery_successes = 0
    evaluation_time = 0.0
    evaluation_cpu_time = 0.0
    total_query_cpu_time = 0.0
    total_postprocess_time = 0.0
    total_metric_evaluation_time = 0.0
    total_reference_evaluation_time = 0.0
    ratios = []
    turnings = []
    turn_counts = []
    total_turnings = []
    clearances = []
    clearance_p05 = []
    clearance_means = []
    collision_cells = 0
    invalid_segments = 0
    clearance_cells_checked = 0
    all_success = True
    setup_time = (
        float(preprocess_time + build_time)
        if setup_time is None
        else float(setup_time)
    )
    (clearance_field, _), metric_setup = timed_call(
        _cached_clearance_field, grid
    )
    evaluation_time += metric_setup.wall_seconds
    evaluation_cpu_time += metric_setup.cpu_seconds
    total_metric_evaluation_time += metric_setup.wall_seconds
    sampled_rss = []

    def sample_rss() -> None:
        try:
            import psutil

            sampled_rss.append(psutil.Process().memory_info().rss / (1024.0 ** 2))
        except Exception:
            pass

    sample_rss()

    # Evaluate every scheduled segment even after a failure.  This preserves
    # paired timing and prevents an early failure from looking artificially
    # fast; mission success still requires every segment to succeed.
    for start, goal in zip(route_points[:-1], route_points[1:]):
        query = execute_segment(
            segment_fn,
            grid,
            start,
            goal,
            clearance_field=clearance_field,
            reference_is_self=reference_is_self,
        )
        sample_rss()
        segments.append(query)
        total_query_time += query.planning_time
        total_query_cpu_time += query.planning_cpu_time
        evaluation_time += float(query.metadata.get("evaluation_time", 0.0))
        evaluation_cpu_time += float(
            query.metadata.get("evaluation_cpu_time", 0.0)
        )
        total_postprocess_time += float(
            query.metadata.get("postprocess_time", 0.0)
        )
        total_metric_evaluation_time += float(
            query.metadata.get("metric_evaluation_time", 0.0)
        )
        total_reference_evaluation_time += float(
            query.metadata.get("reference_evaluation_time", 0.0)
        )
        expansions += query.expansions
        graph_builds += int(query.metadata.get("graph_builds", 0))
        initial_nodes = max(
            initial_nodes, int(query.metadata.get("initial_nodes", 0))
        )
        final_nodes = max(
            final_nodes, int(query.metadata.get("final_nodes", 0))
        )
        graph_edges = max(
            graph_edges, int(query.metadata.get("graph_edges", 0))
        )
        collision_checks += int(query.metadata.get("collision_checks", 0))
        collision_cache_hits += int(
            query.metadata.get("collision_cache_hits", 0)
        )
        candidate_attempts += int(query.metadata.get("candidate_attempts", 0))
        rejected_candidates += int(
            query.metadata.get("rejected_candidates", 0)
        )
        deterministic_bridge_nodes += int(
            query.metadata.get("deterministic_bridge_nodes", 0)
        )
        stochastic_refinement_nodes += int(
            query.metadata.get("stochastic_refinement_nodes", 0)
        )
        bridge_recovery_attempts += int(
            query.metadata.get("bridge_recovery_attempted", False)
        )
        bridge_recovery_successes += int(
            query.metadata.get("bridge_recovery_succeeded", False)
        )
        if not query.success:
            all_success = False
            continue
        total_length += path_length(query.path)
        total_raw_length += float(
            query.metadata.get("raw_path_length", path_length(query.path))
        )
        ratio = float(query.metadata.get("reference_ratio", np.nan))
        if np.isfinite(ratio):
            ratios.append(ratio)
        turning = float(query.metadata.get("executed_path_turning", np.nan))
        if np.isfinite(turning):
            turnings.append(turning)
        turn_counts.append(float(query.metadata.get("executed_turn_count", 0)))
        total_turnings.append(float(query.metadata.get("executed_total_turning", 0.0)))
        clearance = float(query.metadata.get("executed_min_clearance", np.nan))
        if np.isfinite(clearance):
            clearances.append(clearance)
        p05 = float(query.metadata.get("executed_clearance_p05", np.nan))
        if np.isfinite(p05):
            clearance_p05.append(p05)
        mean_clearance = float(query.metadata.get("executed_mean_clearance", np.nan))
        if np.isfinite(mean_clearance):
            clearance_means.append(mean_clearance)
        collision_cells += int(query.metadata.get("collision_cells", 0))
        invalid_segments += int(query.metadata.get("invalid_segments", 0))
        clearance_cells_checked += int(
            query.metadata.get("clearance_cells_checked", 0)
        )

    scheduled = max(len(segments), 1)
    total_time = setup_time + total_query_time
    total_cpu_time = setup_cpu_time + total_query_cpu_time
    mean_ratio = (
        float(np.mean(ratios)) if all_success and ratios else float("nan")
    )
    return MissionResult(
        algorithm=name,
        success=all_success,
        total_planning_time=total_time,
        build_time=build_time,
        query_time=total_query_time,
        total_path_length=total_length if all_success else float("inf"),
        mean_query_time=total_query_time / scheduled,
        graph_builds=graph_builds,
        initial_nodes=initial_nodes,
        final_nodes=final_nodes,
        added_nodes=max(0, final_nodes - initial_nodes),
        mean_stretch=mean_ratio,
        expansions=expansions,
        segment_results=segments,
        evaluation_time=evaluation_time,
        preprocess_time=preprocess_time,
        amortized_time=total_time / scheduled,
        completed_queries=sum(query.success for query in segments),
        total_raw_path_length=(
            total_raw_length if all_success else float("inf")
        ),
        mean_reference_ratio=mean_ratio,
        mean_path_turning=(
            float(np.mean(turnings)) if all_success and turnings else float("nan")
        ),
        mean_turn_count=(float(np.mean(turn_counts)) if all_success and turn_counts else float("nan")),
        mean_total_turning=(float(np.mean(total_turnings)) if all_success and total_turnings else float("nan")),
        mean_min_clearance=(float(np.mean(clearances)) if all_success and clearances else float("nan")),
        graph_edges=graph_edges,
        collision_checks=collision_checks,
        candidate_attempts=candidate_attempts,
        rejected_candidates=rejected_candidates,
        deterministic_bridge_nodes=deterministic_bridge_nodes,
        stochastic_refinement_nodes=stochastic_refinement_nodes,
        bridge_recovery_attempts=bridge_recovery_attempts,
        bridge_recovery_successes=bridge_recovery_successes,
        setup_time=setup_time,
        setup_cpu_time=setup_cpu_time,
        query_cpu_time=total_query_cpu_time,
        total_planning_cpu_time=total_cpu_time,
        evaluation_cpu_time=evaluation_cpu_time,
        postprocess_time=total_postprocess_time,
        metric_evaluation_time=total_metric_evaluation_time,
        reference_evaluation_time=total_reference_evaluation_time,
        timing_schema="external_dual_clock",
        timing_complete=bool(
            abs(total_time - (setup_time + total_query_time)) <= 1e-12
            and abs(total_cpu_time - (setup_cpu_time + total_query_cpu_time)) <= 1e-12
        ),
        success_fraction=sum(query.success for query in segments) / scheduled,
        mission_min_clearance=(
            float(np.min(clearances)) if all_success and clearances else float("nan")
        ),
        mean_clearance_p05=(
            float(np.mean(clearance_p05)) if all_success and clearance_p05 else float("nan")
        ),
        mean_clearance=(
            float(np.mean(clearance_means)) if all_success and clearance_means else float("nan")
        ),
        collision_cells=collision_cells,
        invalid_segments=invalid_segments,
        clearance_cells_checked=clearance_cells_checked,
        sampled_peak_rss_mb=(max(sampled_rss) if sampled_rss else float("nan")),
        logical_collision_checks=collision_checks + collision_cache_hits,
        collision_cache_hits=collision_cache_hits,
    )


def run_mission(
    algorithm: str,
    grid,
    route_points,
    cfg: PlannerConfig,
    seed: int,
    mira_options: dict | None = None,
) -> MissionResult:
    rng = np.random.default_rng(seed)
    aliases = {"PRM-SQ": "PRM-Rebuild", "PRM-Reuse": "PRM"}
    algorithm = aliases.get(algorithm, algorithm)

    if algorithm == "A*":
        return _mission_from_segment_planner(
            "A*",
            lambda a, b: astar_query(grid, a, b),
            route_points,
            grid,
            setup_time=0.0,
            setup_cpu_time=0.0,
            reference_is_self=True,
        )
    if algorithm == "PRM-Rebuild":
        planner, setup = timed_call(SingleQueryPRM, grid, cfg, rng)
        return _mission_from_segment_planner(
            "PRM-Rebuild",
            planner.query,
            route_points,
            grid,
            setup_time=setup.wall_seconds,
            setup_cpu_time=setup.cpu_seconds,
        )
    if algorithm == "RRT":
        planner, setup = timed_call(RRTPlanner, grid, cfg, rng)
        return _mission_from_segment_planner(
            "RRT", planner.query, route_points, grid,
            setup_time=setup.wall_seconds, setup_cpu_time=setup.cpu_seconds,
        )
    if algorithm == "RRT*":
        planner, setup = timed_call(RRTStarPlanner, grid, cfg, rng)
        return _mission_from_segment_planner(
            "RRT*", planner.query, route_points, grid,
            setup_time=setup.wall_seconds, setup_cpu_time=setup.cpu_seconds,
        )
    if algorithm == "IAPF":
        planner, setup = timed_call(IAPFPlanner, grid, cfg, rng)
        return _mission_from_segment_planner(
            "IAPF", planner.query, route_points, grid,
            preprocess_time=setup.wall_seconds,
            setup_time=setup.wall_seconds, setup_cpu_time=setup.cpu_seconds,
        )
    if algorithm == "MMD-RRT":
        planner, setup = timed_call(MMDRRTPlanner, grid, cfg, rng)
        return _mission_from_segment_planner(
            "MMD-RRT", planner.query, route_points, grid,
            setup_time=setup.wall_seconds, setup_cpu_time=setup.cpu_seconds,
        )
    if algorithm == "HG-PRM":
        planner, setup = timed_call(HGPRMBaseline, grid, cfg, rng)
        return _mission_from_segment_planner(
            "HG-PRM", planner.query, route_points, grid,
            setup_time=setup.wall_seconds, setup_cpu_time=setup.cpu_seconds,
        )
    if algorithm == "LE-HG-PRM":
        planner, setup = timed_call(LEHGPRMBaseline, grid, cfg, rng)
        return _mission_from_segment_planner(
            "LE-HG-PRM",
            planner.query,
            route_points,
            grid,
            preprocess_time=planner.preprocess_time,
            setup_time=setup.wall_seconds,
            setup_cpu_time=setup.cpu_seconds,
        )
    if algorithm in {"PRM", "PRM*"}:
        planner, setup = timed_call(
            ReusablePRM,
            grid,
            route_points,
            cfg,
            rng,
            star=(algorithm == "PRM*"),
        )
        result = _mission_from_segment_planner(
            algorithm,
            planner.query,
            route_points,
            grid,
            build_time=planner.build_time,
            setup_time=setup.wall_seconds,
            setup_cpu_time=setup.cpu_seconds,
        )
        result.graph_builds = planner.graph_builds
        result.initial_nodes = cfg.n_points
        result.final_nodes = len(planner.rm)
        result.added_nodes = max(0, len(planner.rm) - cfg.n_points)
        result.graph_edges = planner.rm.edge_count
        result.collision_checks = planner.rm.collision_checks
        result.collision_cache_hits = planner.rm.collision_cache_hits
        result.logical_collision_checks = (
            planner.rm.collision_checks + planner.rm.collision_cache_hits
        )
        result.candidate_attempts = sum(
            int(query.metadata.get("candidate_attempts", 0))
            for query in result.segment_results
        )
        result.rejected_candidates = sum(
            int(query.metadata.get("rejected_candidates", 0))
            for query in result.segment_results
        )
        return result
    if algorithm == "MIRA-PRM":
        planner, setup = timed_call(
            MIRAPRM,
            grid,
            route_points,
            cfg,
            rng,
            **(mira_options or {}),
        )
        result = _mission_from_segment_planner(
            "MIRA-PRM",
            planner.query,
            route_points,
            grid,
            build_time=planner.build_time,
            preprocess_time=planner.prior_time,
            setup_time=setup.wall_seconds,
            setup_cpu_time=setup.cpu_seconds,
        )
        result.graph_builds = planner.graph_builds
        result.initial_nodes = planner.initial_nodes
        result.final_nodes = len(planner.rm)
        result.added_nodes = planner.total_added
        result.graph_edges = planner.rm.edge_count
        result.collision_checks = planner.rm.collision_checks
        result.collision_cache_hits = planner.rm.collision_cache_hits
        result.logical_collision_checks = (
            planner.rm.collision_checks + planner.rm.collision_cache_hits
        )
        result.deterministic_bridge_nodes = planner.deterministic_bridge_nodes
        result.stochastic_refinement_nodes = planner.stochastic_refinement_nodes
        result.bridge_recovery_attempts = planner.bridge_recovery_attempts
        result.bridge_recovery_successes = planner.bridge_recovery_successes
        return result
    raise KeyError(algorithm)


def mission_result_row(result: MissionResult, **meta):
    data = {
        key: value
        for key, value in asdict(result).items()
        if key != "segment_results"
    }
    data.update(meta)
    return data


def save_rows(rows, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(path, index=False)
    return frame
