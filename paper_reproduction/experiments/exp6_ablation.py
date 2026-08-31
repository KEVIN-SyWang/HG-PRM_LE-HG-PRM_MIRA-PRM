from __future__ import annotations

import argparse
import random
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from mira_prm.config import ExperimentConfig
from mira_prm.environments.bess_maps import get_bess_map
from mira_prm.environments.missions import generate_mission
from mira_prm.experiments_common import (
    mission_result_row,
    run_mission,
    save_rows,
)


VARIANTS = {
    "cumulative": {
        "Uniform-PRM": ("PRM", None),
        "+Structure": ("MIRA-PRM", {"use_geometry_prior": True, "use_mission_prior": False, "use_inspection_prior": False, "adaptive_connectivity": True, "feedback_enabled": False}),
        "+Inspection": ("MIRA-PRM", {"use_geometry_prior": True, "use_mission_prior": False, "use_inspection_prior": True, "adaptive_connectivity": True, "feedback_enabled": False}),
        "+Mission": ("MIRA-PRM", {"use_geometry_prior": True, "use_mission_prior": True, "use_inspection_prior": True, "adaptive_connectivity": True, "feedback_enabled": False}),
        "MIRA-PRM": ("MIRA-PRM", {}),
    },
    # Leave-one-out complements the cumulative chain and prevents a component
    # from appearing useful only because it happened to be introduced earlier.
    "leave_one_out": {
        "MIRA-PRM": ("MIRA-PRM", {}),
        "−Structure": ("MIRA-PRM", {"use_geometry_prior": False, "adaptive_connectivity": False}),
        "−Inspection": ("MIRA-PRM", {"use_inspection_prior": False}),
        "−Mission": ("MIRA-PRM", {"use_mission_prior": False}),
        "−Feedback": ("MIRA-PRM", {"feedback_enabled": False}),
    },
}


def run(mode="quick"):
    cfg = ExperimentConfig(mode=mode)
    env = get_bess_map("bottleneck")
    planner_cfg = replace(
        cfg.planner,
        n_points=(120 if mode == "quick" else 200),
        refinement_budget=(14 if mode == "quick" else 30),
        max_total_refinement_nodes=(56 if mode == "quick" else 150),
    )
    rows = []
    for mission_id in range(cfg.n_missions):
        mission = generate_mission(
            env,
            9,
            "cross_zone",
            cfg.seed_base + 12000 + mission_id,
            mission_id,
        )
        for seed_index in range(cfg.n_seeds):
            seed = cfg.seed_base + 13000 + mission_id * 100 + seed_index
            for ablation_design, variants in VARIANTS.items():
                execution_order = list(variants)
                random.Random(seed + 67867967 + (0 if ablation_design == "cumulative" else 100003)).shuffle(execution_order)
                for execution_rank, label in enumerate(execution_order, 1):
                    algorithm, options = variants[label]
                    result = run_mission(
                        algorithm, env.grid, mission.route_points, planner_cfg, seed,
                        mira_options=options,
                    )
                    result.algorithm = label
                    rows.append(mission_result_row(
                        result, experiment="exp6", mode=mode, map="bottleneck",
                        variant=label, ablation_design=ablation_design,
                        mission_id=mission_id, seed=seed_index, n_targets=9,
                        execution_rank=execution_rank,
                    ))
    return save_rows(
        rows, Path(cfg.results_root) / "exp6_ablation" / "raw.csv"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["quick", "paper"], default="quick"
    )
    arguments = parser.parse_args()
    run(arguments.mode)
