from __future__ import annotations

import unittest

import pandas as pd

from analyze_all import (
    derive_exp2_mission_endpoints,
    derive_exp5_event_endpoints,
    sensitivity_tables,
)
from mira_prm.analysis.statistics import (
    mcnemar_by_condition,
    mission_level_table,
    paired_comparisons_by_condition,
    paired_success_rate_by_condition,
    success_summary,
)


class ConditionAwareStatisticsTests(unittest.TestCase):
    def setUp(self):
        rows = []
        for condition in [2, 4]:
            for mission in [0, 1]:
                for seed in [0, 1]:
                    # A* is deliberately duplicated over seed. Mission-level
                    # aggregation must prevent this from becoming four pairs.
                    rows.append(
                        {
                            "n_targets": condition,
                            "algorithm": "A*",
                            "mission_id": mission,
                            "seed": seed,
                            "score": 10.0 + condition + mission,
                            "success": True,
                        }
                    )
                    rows.append(
                        {
                            "n_targets": condition,
                            "algorithm": "MIRA-PRM",
                            "mission_id": mission,
                            "seed": seed,
                            "score": 9.0 + condition + mission + seed * 0.2,
                            "success": seed == 0 or mission == 0,
                        }
                    )
        self.frame = pd.DataFrame(rows)

    def test_pairs_never_cross_conditions_or_pseudoreplicate_seeds(self):
        result = paired_comparisons_by_condition(
            self.frame, "score", condition_cols=["n_targets"]
        )
        self.assertEqual(len(result), 2)
        self.assertEqual(set(result.n_targets), {2, 4})
        self.assertTrue((result.n_pairs == 2).all())

    def test_success_summary_preserves_raw_counts(self):
        result = success_summary(self.frame, ["n_targets"])
        mira = result[result.algorithm == "MIRA-PRM"]
        self.assertTrue((mira.raw_trials == 4).all())
        self.assertTrue((mira.missions == 2).all())
        # Mission 0 succeeds on both seeds; mission 1 does not.
        self.assertTrue((mira.robust_successes == 1).all())
        self.assertTrue((mira.robust_success_rate == 0.5).all())

    def test_nonfinite_seed_is_not_silently_dropped(self):
        frame = self.frame.copy()
        mask = (
            (frame.algorithm == "MIRA-PRM")
            & (frame.n_targets == 2)
            & (frame.mission_id == 1)
            & (frame.seed == 1)
        )
        frame.loc[mask, "score"] = float("inf")
        table = mission_level_table(frame, "score", ["n_targets"])
        row = table[
            (table.algorithm == "MIRA-PRM")
            & (table.n_targets == 2)
            & (table.mission_id == 1)
        ]
        self.assertTrue(row.score.isna().all())

    def test_mcnemar_uses_missions_not_seed_repetitions(self):
        result = mcnemar_by_condition(
            self.frame, condition_cols=["n_targets"]
        )
        self.assertTrue((result.n_paired_missions == 2).all())
        self.assertTrue(
            (result.success_definition == "all configured planner seeds succeed").all()
        )

    def test_continuous_output_reports_effect_size_ci_and_readiness(self):
        result = paired_comparisons_by_condition(
            self.frame, "score", condition_cols=["n_targets"]
        )
        required = {
            "cohen_dz",
            "rank_biserial",
            "mean_difference_ci95_low",
            "mean_difference_ci95_high",
            "evidence_grade",
            "preferred_direction",
            "primary_test",
            "proposed_better_mean",
        }
        self.assertTrue(required.issubset(result.columns))
        self.assertTrue((result.evidence_grade == "engineering_only").all())

    def test_one_mission_is_reported_as_not_testable_not_silently_omitted(self):
        result = paired_comparisons_by_condition(
            self.frame[self.frame.mission_id == 0],
            "score",
            condition_cols=["n_targets"],
        )
        self.assertEqual(len(result), 2)
        self.assertTrue((result.n_pairs == 1).all())
        self.assertTrue((result.evidence_grade == "not_testable").all())
        self.assertTrue(result.wilcoxon_p.isna().all())

    def test_success_rate_test_aggregates_seeds_at_mission_level(self):
        result = paired_success_rate_by_condition(
            self.frame, condition_cols=["n_targets"]
        )
        self.assertEqual(len(result), 2)
        self.assertTrue((result.n_pairs == 2).all())
        self.assertIn("difference_ci95_low", result.columns)

    def test_repeated_queries_are_collapsed_to_mission_endpoints(self):
        rows = []
        for algorithm in ["PRM", "MIRA-PRM"]:
            for query_index in [1, 2, 3, 4]:
                rows.append({
                    "algorithm": algorithm,
                    "mission_id": 0,
                    "seed": 0,
                    "query_index": query_index,
                    "epoch": 1 if query_index <= 2 else 2,
                    "success": True,
                    "cumulative_planning_time": 0.1 * query_index,
                    "reference_ratio": 1.0 + 0.01 * query_index,
                    "nodes_added": int(algorithm == "MIRA-PRM" and query_index == 1),
                    "graph_nodes": 50 + query_index,
                    "collision_checks": 100 + query_index,
                    "execution_rank": 1,
                })
        endpoints = derive_exp2_mission_endpoints(pd.DataFrame(rows))
        self.assertEqual(len(endpoints), 2)
        self.assertTrue((endpoints.total_online_time == 0.4).all())
        self.assertEqual(
            float(endpoints[endpoints.algorithm == "MIRA-PRM"].total_nodes_added.iloc[0]),
            1.0,
        )

    def test_dynamic_endpoints_use_only_event_and_postchange_tail(self):
        rows = []
        for algorithm in ["local_repair", "full_rebuild"]:
            for query_index in [1, 2, 3, 4]:
                rows.append({
                    "algorithm": algorithm,
                    "closure": "gate",
                    "mission_id": 0,
                    "seed": 0,
                    "query_index": query_index,
                    "change_query": 3,
                    "success": True,
                    "event_total_time": 0.2 if query_index == 3 else 0.01,
                    "repair_time": 0.1 if query_index == 3 else 0.0,
                    "repair_wall_time": 0.11 if query_index == 3 else 0.0,
                    "reference_ratio": 1.0 + query_index * 0.01,
                    "repair_nodes_added": 2 if query_index == 3 else 0,
                    "nodes_deactivated": 1 if query_index == 3 else 0,
                    "execution_rank": 1,
                })
        endpoints = derive_exp5_event_endpoints(pd.DataFrame(rows))
        self.assertEqual(len(endpoints), 2)
        self.assertTrue((endpoints.event_total_time == 0.2).all())
        self.assertTrue((endpoints.postchange_mean_reference_ratio > 1.03).all())

    def test_sensitivity_compares_levels_within_factor(self):
        rows = []
        for factor in ["alpha", "beta"]:
            for mission_id in range(5):
                for level in [0.5, 1.0, 1.5]:
                    rows.append({
                        "factor": factor,
                        "level": level,
                        "reference_level": 1.0,
                        "algorithm": "MIRA-PRM",
                        "mission_id": mission_id,
                        "seed": 0,
                        "success": True,
                        "total_planning_time": level + mission_id * 0.01,
                        "mean_reference_ratio": 1.0 + abs(level - 1.0) * 0.1,
                        "added_nodes": level * 2,
                    })
        tables = sensitivity_tables(pd.DataFrame(rows))
        friedman = tables["sensitivity_friedman_total_planning_time"]
        paired = tables["sensitivity_vs_reference_total_planning_time"]
        self.assertEqual(set(friedman.factor), {"alpha", "beta"})
        self.assertTrue((friedman.n_algorithms == 3).all())
        self.assertEqual(len(paired), 4)
        self.assertTrue((paired.n_pairs == 5).all())


if __name__ == "__main__":
    unittest.main()
