from __future__ import annotations

import argparse
import random
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from mira_prm.algorithms.mira_prm import MIRAPRM
from mira_prm.algorithms.prm_family import ReusablePRM
from mira_prm.config import ExperimentConfig
from mira_prm.environments.bess_maps import get_bess_map
from mira_prm.environments.missions import repeated_query_mission
from mira_prm.experiments_common import execute_segment
from mira_prm.geometry import path_length
from mira_prm.timing import timed_call


def run(mode="quick"):
    cfg = ExperimentConfig(mode=mode)
    env = get_bess_map("bottleneck")
    n_base_targets = 4 if mode == "quick" else 7
    epochs = 4 if mode == "quick" else 6
    mission_count = 2 if mode == "quick" else 12
    seed_count = 2 if mode == "quick" else 12
    planner_cfg = replace(
        cfg.planner,
        n_points=(65 if mode == "quick" else 90),
        # Scale-normalized equivalents of the deliberately sensitive earlier
        # learning-curve regime.  The experiment studies feedback dynamics,
        # so it uses a lower trigger than the general publication profile.
        feedback_mean_gap_ratio_threshold=0.26,
        feedback_gap_point_ratio_threshold=0.26,
        feedback_gap_quantile_ratio_threshold=0.52,
        feedback_path_deviation_ratio_threshold=0.52,
        feedback_score_threshold=0.06,
        refinement_budget=(12 if mode == "quick" else 20),
        feedback_min_budget=(4 if mode == "quick" else 6),
        max_refinement_rounds=2,
        max_total_refinement_nodes=(48 if mode == "quick" else 100),
    )
    rows = []
    queries_per_epoch = n_base_targets + 1

    for mission_id in range(mission_count):
        mission = repeated_query_mission(
            env,
            n_base_targets,
            epochs,
            "cross_zone",
            cfg.seed_base + 700 + mission_id,
            mission_id,
        )
        route = mission.route_points
        # Only one closed cycle defines the prior.  Later cycles are online
        # repetitions, so the prior does not scale with the number of epochs.
        prior_route = route[: queries_per_epoch + 1]
        for seed_index in range(seed_count):
            planner_seed = cfg.seed_base + 100 * mission_id + seed_index
            execution_order = [
                "PRM", "Mission-only", "Feedback-only", "MIRA-PRM"
            ]
            random.Random(planner_seed + 32452843).shuffle(execution_order)
            for execution_rank, name in enumerate(execution_order, 1):
                if name == "PRM":
                    planner, setup = timed_call(
                        ReusablePRM,
                        env.grid,
                        prior_route,
                        planner_cfg,
                        np.random.default_rng(planner_seed),
                    )
                elif name == "Mission-only":
                    planner, setup = timed_call(
                        MIRAPRM,
                        env.grid,
                        prior_route,
                        planner_cfg,
                        np.random.default_rng(planner_seed),
                        feedback_enabled=False,
                    )
                elif name == "Feedback-only":
                    planner, setup = timed_call(
                        MIRAPRM,
                        env.grid,
                        prior_route,
                        planner_cfg,
                        np.random.default_rng(planner_seed),
                        use_mission_prior=False,
                        use_inspection_prior=False,
                        feedback_enabled=True,
                    )
                else:
                    planner, setup = timed_call(
                        MIRAPRM,
                        env.grid,
                        prior_route,
                        planner_cfg,
                        np.random.default_rng(planner_seed),
                    )
                cumulative = setup.wall_seconds
                cumulative_cpu = setup.cpu_seconds
                for query_index, (start, goal) in enumerate(
                    zip(route[:-1], route[1:]), 1
                ):
                    query = execute_segment(
                        planner.query, env.grid, start, goal
                    )
                    cumulative += query.planning_time
                    cumulative_cpu += query.planning_cpu_time
                    rows.append(
                        {
                            "experiment": "exp2",
                            "mode": mode,
                            "algorithm": name,
                            "seed": seed_index,
                            "mission_id": mission_id,
                            "query_index": query_index,
                            "epoch": (query_index - 1) // queries_per_epoch + 1,
                            "query_in_epoch": (query_index - 1)
                            % queries_per_epoch
                            + 1,
                            "success": query.success,
                            "build_time": planner.build_time,
                            "setup_time": setup.wall_seconds,
                            "setup_cpu_time": setup.cpu_seconds,
                            "planning_time": query.planning_time,
                            "planning_cpu_time": query.planning_cpu_time,
                            "cumulative_planning_time": cumulative,
                            "cumulative_planning_cpu_time": cumulative_cpu,
                            "timing_schema": "external_dual_clock",
                            "execution_rank": execution_rank,
                            "path_length": path_length(query.path),
                            "raw_path_length": query.metadata.get(
                                "raw_path_length", np.nan
                            ),
                            "evaluation_time": query.metadata.get(
                                "evaluation_time", 0.0
                            ),
                            "reference_ratio": query.metadata.get(
                                "reference_ratio", np.nan
                            ),
                            "nodes_added": query.nodes_added,
                            "graph_nodes": len(planner.rm),
                            "graph_edges": planner.rm.edge_count,
                            "collision_checks": planner.rm.collision_checks,
                            "expansions": query.expansions,
                            "support_scale": query.metadata.get("support_scale", np.nan),
                            "sparsity": query.metadata.get("sparsity", np.nan),
                            "mean_gap_ratio": query.metadata.get("mean_gap_ratio", np.nan),
                            "gap_q90": query.metadata.get("gap_q90", np.nan),
                            "gap_q90_ratio": query.metadata.get("gap_q90_ratio", np.nan),
                            "gap_fraction": query.metadata.get("gap_fraction", np.nan),
                            "path_deviation": query.metadata.get("path_deviation", np.nan),
                            "path_deviation_ratio": query.metadata.get("path_deviation_ratio", np.nan),
                            "feedback_score": query.metadata.get(
                                "feedback_score", 0.0
                            ),
                            "relative_improvement": query.metadata.get(
                                "relative_improvement", np.nan
                            ),
                            "candidate_attempts": query.metadata.get(
                                "candidate_attempts", 0
                            ),
                            "rejected_candidates": query.metadata.get(
                                "rejected_candidates", 0
                            ),
                            "accepted_fraction": query.metadata.get(
                                "accepted_fraction", 0.0
                            ),
                            "improvement_per_added_node": query.metadata.get(
                                "improvement_per_added_node", np.nan
                            ),
                            "feedback_reason": query.metadata.get(
                                "feedback_reason", "none"
                            ),
                            "feedback_trigger_reason": query.metadata.get(
                                "feedback_trigger_reason", "none"
                            ),
                            "feedback_final_reason": query.metadata.get(
                                "feedback_final_reason", "none"
                            ),
                            "refinement_center_mode": query.metadata.get(
                                "refinement_center_mode", "none"
                            ),
                        }
                    )
    output = Path(cfg.results_root) / "exp2_query_learning" / "raw.csv"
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
