from __future__ import annotations

import argparse
import math
import random
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mira_prm.baselines import MATCHED_CONTEXT_BASELINES
from mira_prm.config import ExperimentConfig
from mira_prm.environments.bess_maps import get_bess_map
from mira_prm.environments.missions import generate_mission
from mira_prm.experiments_common import (
    mission_result_row,
    run_mission,
    save_rows,
)


MIRA_INITIAL_FRACTION = 0.75


VARIANTS = {
    "PRM": None,
    "PRM*": None,
    "Structure-PRM": {
        "use_geometry_prior": True,
        "use_mission_prior": False,
        "use_inspection_prior": False,
        "adaptive_connectivity": True,
        "feedback_enabled": False,
    },
    "Mission-static": {
        "use_geometry_prior": True,
        "use_mission_prior": True,
        "use_inspection_prior": True,
        "adaptive_connectivity": True,
        "feedback_enabled": False,
    },
    "MIRA-PRM": {},
}


def run(mode="quick"):
    cfg = ExperimentConfig(mode=mode)
    env = get_bess_map("bottleneck")
    total_budgets = (
        [40, 70, 100, 150]
        if mode == "quick"
        else [40, 70, 100, 150, 250, 400]
    )
    rows = []
    for mission_id in range(cfg.n_missions):
        mission = generate_mission(
            env,
            8,
            "cross_zone",
            cfg.seed_base + 3000 + mission_id,
            mission_id,
        )
        for seed_index in range(cfg.n_seeds):
            planner_seed = cfg.seed_base + 3300 + mission_id * 100 + seed_index
            for total_budget in total_budgets:
                # Primary matched-resident comparison.  Every persistent
                # roadmap is bounded by the same final resident-node budget.
                resident_order = list(VARIANTS)
                random.Random(
                    planner_seed + 7919 * total_budget
                ).shuffle(resident_order)
                for execution_rank, label in enumerate(resident_order, 1):
                    options = VARIANTS[label]
                    if label == "MIRA-PRM":
                        initial_budget = max(
                            len(mission.route_points),
                            int(math.ceil(total_budget * MIRA_INITIAL_FRACTION)),
                        )
                        refinement_cap = max(0, total_budget - initial_budget)
                        planner_cfg = replace(
                            cfg.planner,
                            n_points=initial_budget,
                            refinement_budget=max(
                                1,
                                min(cfg.planner.refinement_budget, refinement_cap),
                            ),
                            max_total_refinement_nodes=refinement_cap,
                            max_feedback_growth_ratio=(
                                refinement_cap / max(initial_budget, 1)
                            ),
                        )
                        algorithm = "MIRA-PRM"
                    else:
                        initial_budget = total_budget
                        planner_cfg = replace(
                            cfg.planner,
                            n_points=total_budget,
                            max_total_refinement_nodes=0,
                        )
                        if label in {"PRM", "PRM*"}:
                            algorithm = label
                        else:
                            algorithm = "MIRA-PRM"
                    result = run_mission(
                        algorithm, env.grid, mission.route_points, planner_cfg,
                        planner_seed, mira_options=options,
                    )
                    result.algorithm = label
                    if result.final_nodes > total_budget:
                        raise AssertionError(
                            f"{label} exceeded resident node budget "
                            f"{result.final_nodes}>{total_budget}"
                        )
                    rows.append(
                        mission_result_row(
                            result, experiment="exp3", mode=mode, map="bottleneck",
                            total_budget=total_budget, initial_budget=initial_budget,
                            n_targets=8, pattern="cross_zone", mission_id=mission_id,
                            seed=seed_index, comparison_scope="matched_resident",
                            budget_semantics="maximum resident roadmap nodes",
                            execution_group="matched_resident",
                            execution_rank=execution_rank,
                        )
                    )

                # Direct-predecessor context.  HG-PRM and LE-HG-PRM rebuild a
                # graph for each segment, so pooling them into the resident-map
                # inferential contrast would compare different resources.  They
                # are still run under the same *per-query* node budget and kept
                # in the raw data/secondary panel to avoid hiding them.
                context_cfg = replace(
                    cfg.planner, n_points=total_budget,
                    max_total_refinement_nodes=0,
                )
                context_order = list(MATCHED_CONTEXT_BASELINES)
                random.Random(
                    planner_seed + 104729 * total_budget
                ).shuffle(context_order)
                for execution_rank, label in enumerate(context_order, 1):
                    result = run_mission(
                        label, env.grid, mission.route_points, context_cfg, planner_seed
                    )
                    rows.append(
                        mission_result_row(
                            result, experiment="exp3", mode=mode, map="bottleneck",
                            total_budget=total_budget, initial_budget=total_budget,
                            n_targets=8, pattern="cross_zone", mission_id=mission_id,
                            seed=seed_index, comparison_scope="per_query_context",
                            budget_semantics="nodes rebuilt independently per query",
                            execution_group="per_query_context",
                            execution_rank=execution_rank,
                        )
                    )
    return save_rows(
        rows,
        Path(cfg.results_root) / "exp3_matched_budget" / "raw.csv",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["quick", "paper"], default="quick"
    )
    arguments = parser.parse_args()
    run(arguments.mode)
