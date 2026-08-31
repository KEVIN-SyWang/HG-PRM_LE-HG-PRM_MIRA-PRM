from __future__ import annotations

import argparse
import random
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from mira_prm.algorithms.astar_grid import astar_grid
from mira_prm.algorithms.mira_prm import MIRAPRM
from mira_prm.config import ExperimentConfig
from mira_prm.environments.bess_maps import apply_closure, get_bess_map
from mira_prm.environments.missions import forced_dynamic_mission
from mira_prm.experiments_common import execute_segment
from mira_prm.geometry import path_collision_free, path_length
from mira_prm.timing import TimingSample, timed_call


def run(mode="quick"):
    cfg = ExperimentConfig(mode=mode)
    env = get_bess_map("dynamic")
    mission_count = 2 if mode == "quick" else 20
    seed_count = 2 if mode == "quick" else 8
    closures = ["gate_lower"] if mode == "quick" else [
        "gate_lower",
        "gate_upper",
        "pcs_aisle",
    ]
    change_after = 4
    rows = []

    for closure_index, closure_name in enumerate(closures):
        new_grid, changed = apply_closure(env, closure_name)
        for mission_index in range(mission_count):
            mission_id = closure_index * mission_count + mission_index
            mission = forced_dynamic_mission(
                env,
                closure_name,
                mission_id,
                seed=cfg.seed_base + 9000 + 1000 * closure_index + mission_index,
            )
            route = mission.route_points
            critical_start, critical_goal = (
                route[change_after],
                route[change_after + 1],
            )
            old_reference = astar_grid(
                env.grid, critical_start, critical_goal
            )
            old_path_invalid = old_reference.success and not path_collision_free(
                new_grid, old_reference.path
            )
            if not old_path_invalid:
                raise AssertionError(
                    f"{closure_name} does not invalidate mission {mission_id}"
                )

            for seed_index in range(seed_count):
                execution_order = ["local_repair", "full_rebuild"]
                random.Random(
                    cfg.seed_base
                    + 9100
                    + 10000 * closure_index
                    + 100 * mission_index
                    + seed_index
                    + 49979687
                ).shuffle(execution_order)
                for execution_rank, update_method in enumerate(
                    execution_order, 1
                ):
                    planner, setup = timed_call(
                        MIRAPRM,
                        env.grid,
                        route,
                        cfg.planner,
                        np.random.default_rng(
                            cfg.seed_base
                            + 9100
                            + 10000 * closure_index
                            + 100 * mission_index
                            + seed_index
                        ),
                    )
                    repair_meta = None
                    repair_timing = TimingSample(0.0, 0.0)
                    for query_index, (start, goal) in enumerate(
                        zip(route[:-1], route[1:]), 1
                    ):
                        if query_index == change_after + 1:
                            repair_meta, repair_timing = timed_call(
                                planner.local_repair
                                if update_method == "local_repair"
                                else planner.full_rebuild,
                                new_grid,
                                *([changed] if update_method == "local_repair" else []),
                            )
                            if update_method == "local_repair":
                                # copy_grid() first deactivates samples swallowed
                                # by the new obstacle and removes their incident
                                # edges.  invalidate_edges_in_bbox() then counts
                                # only invalid *remaining* edges.  Therefore a
                                # repair has graph impact when either operation
                                # reports a change.
                                graph_impact = (
                                    repair_meta["edges_removed"] > 0
                                    or repair_meta.get("nodes_deactivated", 0) > 0
                                )
                                if not graph_impact:
                                    raise AssertionError(
                                        "local repair detected no affected edge "
                                        "or newly blocked node: "
                                        f"closure={closure_name}, mission_id={mission_id}, "
                                        f"seed_index={seed_index}"
                                    )
                                if repair_meta["guides_invalidated"] <= 0:
                                    raise AssertionError(
                                        "local repair did not invalidate an affected guide"
                                    )
                        active_grid = (
                            new_grid
                            if query_index >= change_after + 1
                            else env.grid
                        )
                        query = execute_segment(
                            planner.query, active_grid, start, goal
                        )
                        if query.success and not path_collision_free(
                            active_grid, query.path
                        ):
                            raise AssertionError(
                                f"{update_method} returned an invalid post-change path"
                            )
                        event = (
                            repair_meta
                            if query_index == change_after + 1
                            else {}
                        ) or {}
                        rows.append(
                            {
                                "experiment": "exp5",
                                "mode": mode,
                                "algorithm": update_method,
                                "closure": closure_name,
                                "seed": seed_index,
                                "mission_id": mission_id,
                                "query_index": query_index,
                                "change_query": change_after + 1,
                                "execution_rank": execution_rank,
                                "success": query.success,
                                "planning_time": query.planning_time,
                                "planning_cpu_time": query.planning_cpu_time,
                                "setup_time": setup.wall_seconds,
                                "setup_cpu_time": setup.cpu_seconds,
                                "timing_schema": "external_dual_clock",
                                "path_length": path_length(query.path),
                                "reference_ratio": query.metadata.get(
                                    "reference_ratio", np.nan
                                ),
                                "evaluation_time": query.metadata.get(
                                    "evaluation_time", 0.0
                                ),
                                "nodes_added": query.nodes_added,
                                "repair_nodes_added": event.get(
                                    "nodes_added", 0
                                ),
                                "graph_nodes": len(planner.rm),
                                "graph_edges": planner.rm.edge_count,
                                "repair_time": event.get("repair_time", 0.0),
                                "repair_wall_time": repair_timing.wall_seconds
                                if query_index == change_after + 1 else 0.0,
                                "repair_cpu_time": repair_timing.cpu_seconds
                                if query_index == change_after + 1 else 0.0,
                                "event_total_time": query.planning_time
                                + (repair_timing.wall_seconds if query_index == change_after + 1 else 0.0),
                                "event_total_cpu_time": query.planning_cpu_time
                                + (repair_timing.cpu_seconds if query_index == change_after + 1 else 0.0),
                                "edges_checked": event.get(
                                    "edges_checked", 0
                                ),
                                "edges_removed": event.get(
                                    "edges_removed", 0
                                ),
                                "guides_invalidated": event.get(
                                    "guides_invalidated", 0
                                ),
                                "states_reset": event.get("states_reset", 0),
                                "repair_budget_requested": event.get(
                                    "repair_budget_requested", 0
                                ),
                                "nodes_deactivated": event.get(
                                    "nodes_deactivated", 0
                                ),
                                "damage_score": event.get("damage_score", np.nan),
                                "components_before": event.get(
                                    "components_before", np.nan
                                ),
                                "components_after": event.get(
                                    "components_after", np.nan
                                ),
                                "old_path_invalid": old_path_invalid,
                                "repair_candidate_attempts": event.get(
                                    "candidate_attempts", 0
                                ),
                                "repair_rejected_candidates": event.get(
                                    "rejected_candidates", 0
                                ),
                            }
                        )
    output = Path(cfg.results_root) / "exp5_dynamic_repair" / "raw.csv"
    output.parent.mkdir(parents=True, exist_ok=True)
    frame = pd.DataFrame(rows)
    frame.to_csv(output, index=False)
    return frame


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["quick", "paper"], default="quick"
    )
    arguments = parser.parse_args()
    run(arguments.mode)
