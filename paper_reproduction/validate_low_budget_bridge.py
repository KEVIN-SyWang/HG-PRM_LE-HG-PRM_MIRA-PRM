from __future__ import annotations

"""Stress-test the 70-node matched-resident bottleneck regime."""

import argparse
import math
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from experiments.exp3_matched_budget_impl import (
    MIRA_INITIAL_FRACTION,
    VARIANTS,
)
from mira_prm.config import ExperimentConfig
from mira_prm.environments.bess_maps import get_bess_map
from mira_prm.environments.missions import generate_mission
from mira_prm.experiments_common import mission_result_row, run_mission


def run(missions: int = 20, seeds: int = 3) -> pd.DataFrame:
    cfg = ExperimentConfig("quick")
    env = get_bess_map("bottleneck")
    total_budget = 70
    rows = []
    for mission_id in range(missions):
        mission = generate_mission(
            env,
            8,
            "cross_zone",
            cfg.seed_base + 53000 + mission_id,
            mission_id,
        )
        for seed_index in range(seeds):
            planner_seed = cfg.seed_base + 54000 + 100 * mission_id + seed_index
            for label in ("PRM", "PRM*", "Structure-PRM", "MIRA-PRM"):
                options = VARIANTS[label]
                if label == "MIRA-PRM":
                    initial_budget = max(
                        len(mission.route_points),
                        int(math.ceil(total_budget * MIRA_INITIAL_FRACTION)),
                    )
                    cap = total_budget - initial_budget
                    planner_cfg = replace(
                        cfg.planner,
                        n_points=initial_budget,
                        refinement_budget=max(
                            1, min(cfg.planner.refinement_budget, cap)
                        ),
                        max_total_refinement_nodes=cap,
                        max_feedback_growth_ratio=cap / initial_budget,
                    )
                    algorithm = "MIRA-PRM"
                else:
                    initial_budget = total_budget
                    planner_cfg = replace(
                        cfg.planner,
                        n_points=total_budget,
                        max_total_refinement_nodes=0,
                    )
                    algorithm = label if label in {"PRM", "PRM*"} else "MIRA-PRM"
                result = run_mission(
                    algorithm,
                    env.grid,
                    mission.route_points,
                    planner_cfg,
                    planner_seed,
                    mira_options=options,
                )
                result.algorithm = label
                if result.final_nodes > total_budget:
                    raise AssertionError(
                        f"{label} exceeded 70-node ceiling: {result.final_nodes}"
                    )
                rows.append(
                    mission_result_row(
                        result,
                        experiment="stress_70_node_bridge",
                        mode="stress",
                        map="bottleneck",
                        total_budget=total_budget,
                        initial_budget=initial_budget,
                        mission_id=mission_id,
                        seed=seed_index,
                    )
                )
    frame = pd.DataFrame(rows)
    destination = ROOT / "results" / "stress_70_node_bridge.csv"
    frame.to_csv(destination, index=False)
    return frame


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--missions", type=int, default=20)
    parser.add_argument("--seeds", type=int, default=3)
    parser.add_argument("--minimum-mira-rate", type=float, default=1.0)
    args = parser.parse_args()
    frame = run(args.missions, args.seeds)
    summary = (
        frame.groupby("algorithm", as_index=False)
        .agg(
            trials=("success", "size"),
            success_rate=("success", "mean"),
            median_ratio=("mean_reference_ratio", "median"),
            median_nodes_added=("added_nodes", "median"),
            maximum_final_nodes=("final_nodes", "max"),
        )
    )
    print(summary.to_string(index=False))
    mira_rate = float(
        summary.loc[summary.algorithm == "MIRA-PRM", "success_rate"].iloc[0]
    )
    if mira_rate < args.minimum_mira_rate:
        raise AssertionError(
            f"MIRA 70-node success rate {mira_rate:.3f} is below "
            f"required {args.minimum_mira_rate:.3f}"
        )


if __name__ == "__main__":
    main()
