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


def _profiles(mode: str):
    if mode == "quick":
        return {
            "epsilon_uniform": [0.08, 0.15, 0.25],
            "mission_mass": [0.38, 0.54, 0.68],
            "feedback_threshold": [0.06, 0.12, 0.22],
            "refinement_budget": [12, 24, 36],
        }
    return {
        "epsilon_uniform": [0.05, 0.10, 0.15, 0.20, 0.30],
        "mission_mass": [0.30, 0.42, 0.54, 0.64, 0.74],
        "feedback_threshold": [0.04, 0.08, 0.12, 0.18, 0.26],
        "refinement_budget": [8, 16, 24, 36, 52],
    }


def _with_level(base, factor: str, level: float):
    if factor == "epsilon_uniform":
        return replace(base, epsilon_uniform=float(level))
    if factor == "feedback_threshold":
        return replace(base, feedback_score_threshold=float(level))
    if factor == "refinement_budget":
        return replace(base, refinement_budget=int(level))
    if factor == "mission_mass":
        mission = float(level)
        residual = 1.0 - mission
        structure_share = base.geometry_weight / (
            base.geometry_weight + base.inspection_weight
        )
        return replace(
            base,
            mission_weight=mission,
            geometry_weight=residual * structure_share,
            inspection_weight=residual * (1.0 - structure_share),
        )
    raise KeyError(factor)


def run(mode="quick"):
    cfg = ExperimentConfig(mode=mode)
    env = get_bess_map("bottleneck")
    mission_count = 2 if mode == "quick" else 20
    seed_count = 1 if mode == "quick" else 8
    # Sensitivity must be evaluated in the regime where feedback can actually
    # activate.  The default 220/420-node graph was already saturated on this
    # map, making threshold and batch-size curves falsely flat in previous implementation-style
    # quick checks.
    base_planner = replace(
        cfg.planner,
        n_points=(80 if mode == "quick" else 160),
        feedback_mean_gap_ratio_threshold=0.31,
        feedback_gap_point_ratio_threshold=0.31,
        feedback_gap_quantile_ratio_threshold=0.56,
        feedback_path_deviation_ratio_threshold=0.56,
        feedback_score_threshold=0.12,
        refinement_budget=(24 if mode == "quick" else 36),
        max_total_refinement_nodes=(60 if mode == "quick" else 140),
    )
    reference_levels = {
        "epsilon_uniform": float(base_planner.epsilon_uniform),
        "mission_mass": float(base_planner.mission_weight),
        "feedback_threshold": float(base_planner.feedback_score_threshold),
        "refinement_budget": float(base_planner.refinement_budget),
    }
    rows = []
    for mission_id in range(mission_count):
        mission = generate_mission(
            env,
            8,
            "cross_zone",
            cfg.seed_base + 21000 + mission_id,
            mission_id,
        )
        for seed_index in range(seed_count):
            seed = cfg.seed_base + 22000 + mission_id * 100 + seed_index
            profiles = [
                (factor, level)
                for factor, levels in _profiles(mode).items()
                for level in levels
            ]
            random.Random(seed + 86028121).shuffle(profiles)
            for execution_rank, (factor, level) in enumerate(profiles, 1):
                planner_cfg = _with_level(base_planner, factor, level)
                result = run_mission(
                    "MIRA-PRM",
                    env.grid,
                    mission.route_points,
                    planner_cfg,
                    seed,
                )
                rows.append(
                    mission_result_row(
                        result,
                        experiment="exp8",
                        mode=mode,
                        map="bottleneck",
                        factor=factor,
                        level=level,
                        reference_level=reference_levels[factor],
                        mission_id=mission_id,
                        seed=seed_index,
                        n_targets=8,
                        execution_rank=execution_rank,
                    )
                )
    return save_rows(
        rows,
        Path(cfg.results_root) / "exp8_parameter_robustness" / "raw.csv",
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["quick", "paper"], default="quick"
    )
    arguments = parser.parse_args()
    run(arguments.mode)
