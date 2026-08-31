from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from confirmation_contract import (
    AnalysisConfig,
    DataIntegrityError,
    analyze_frame,
    holm_adjust,
    write_analysis,
)


UNSEEN = ("MIRA-PRM", "PRM", "PRM*", "LE-HG-PRM")
RESIDENT = ("MIRA-PRM", "PRM", "PRM*")


def _row(
    *,
    campaign: str,
    algorithm: str,
    map_index: int,
    mission_id: int,
    budget: int,
    wall: float,
    path: float,
    clearance: float = 3.0,
    success: bool = True,
    comparison_scope: str,
    contextual_only: bool = False,
) -> dict:
    setup = wall * 0.4
    query = wall - setup
    unit = f"{campaign}|{map_index}|{mission_id}|17|{budget}|{comparison_scope}|{algorithm}"
    return {
        "row_status": "ok",
        "campaign": campaign,
        "mode": "test",
        "map_family": "frozen_unseen_rooms" if campaign == "unseen_core" else "frozen_resource_rooms",
        "map_seed": 1000 + map_index,
        "map_hash": f"map-{campaign}-{map_index:02d}",
        "mission_id": mission_id,
        "mission_seed": 2000 + mission_id,
        "planner_seed": 17,
        "route_hash": f"route-{campaign}-{map_index:02d}-{mission_id}",
        "algorithm": algorithm,
        "success": success,
        "validated_success": success,
        "timing_schema": "external_dual_clock",
        "timing_complete": True,
        "total_planning_time": wall,
        "setup_time": setup,
        "query_time": query,
        "total_planning_cpu_time": wall * 0.98,
        "total_path_length": path if success else np.nan,
        "mission_min_clearance": clearance if success else np.nan,
        "mean_clearance_p05": clearance + 0.5 if success else np.nan,
        "collision_cells": 0,
        "out_of_bounds_cells": 0,
        "invalid_segments": 0,
        "goal_mismatch_count": 0,
        "clearance_cells_checked": 100 if success else 0,
        "clearance_schema": "full_segment_supercover_edt",
        "final_nodes": budget,
        "graph_edges": budget * 4,
        "collision_checks": budget * 5,
        "logical_collision_checks": budget * 6,
        "budget_value": budget,
        "budget_scope": "maximum resident roadmap nodes",
        "comparison_scope": comparison_scope,
        "budget_compliant": True,
        "contextual_only": contextual_only,
        "timeout_seconds": 60.0,
        "timed_out": False,
        "source_tree_hash": "source-frozen",
        "config_hash": "config-frozen",
        "study_manifest_hash": "manifest-frozen",
        "unit_key": unit,
    }


def _positive_frame() -> pd.DataFrame:
    rows: list[dict] = []
    times = {"MIRA-PRM": 0.70, "PRM": 1.00, "PRM*": 1.10, "LE-HG-PRM": 1.20}
    paths = {"MIRA-PRM": 90.0, "PRM": 100.0, "PRM*": 101.0, "LE-HG-PRM": 102.0}
    for map_index in range(8):
        for mission_id in range(2):
            for algorithm in UNSEEN:
                contextual = algorithm == "LE-HG-PRM"
                rows.append(
                    _row(
                        campaign="unseen_core",
                        algorithm=algorithm,
                        map_index=map_index,
                        mission_id=mission_id,
                        budget=300,
                        wall=times[algorithm] + map_index * 0.001,
                        path=paths[algorithm] + mission_id * 0.1,
                        comparison_scope=(
                            "core_unseen_context"
                            if contextual
                            else "core_unseen_matched_ceiling"
                        ),
                        contextual_only=contextual,
                    )
                )
    for budget in (120, 240):
        for map_index in range(8):
            for algorithm in RESIDENT:
                rows.append(
                    _row(
                        campaign="matched_resident",
                        algorithm=algorithm,
                        map_index=map_index,
                        mission_id=0,
                        budget=budget,
                        wall=times[algorithm],
                        path=paths[algorithm],
                        comparison_scope="matched_resident",
                    )
                )
    return pd.DataFrame(rows)


def _claim(result: dict, name: str, comparison: str | None = None) -> pd.Series:
    claims = result["claim_status"]
    selected = claims[claims["claim"] == name]
    if comparison is not None:
        selected = selected[selected["comparison"] == comparison]
    assert len(selected) == 1
    return selected.iloc[0]


def test_positive_campaign_passes_strict_unseen_gates_without_overclaiming_resources():
    result = analyze_frame(_positive_frame(), AnalysisConfig(n_bootstrap=500, seed=7))

    for baseline in ("PRM", "PRM*", "LE-HG-PRM"):
        comparison = f"MIRA-PRM vs {baseline}"
        assert _claim(result, "speed_e2e_wall", comparison)["status"] == "proven"
        assert _claim(result, "safety_clearance_noninferiority", comparison)["status"] == "proven"
        assert _claim(result, "success_noninferiority", comparison)["status"] == "proven"
        assert _claim(result, "unseen_path_generalization", comparison)["status"] == "proven"

    # Exactly two matched budgets meet the preregistered *support* threshold;
    # the code must not silently upgrade that to proof.
    assert _claim(result, "resident_node_fairness")["status"] == "supported"
    assert _claim(result, "resource_fairness")["status"] == "not_testable"
    assert _claim(result, "overall_confirmation")["status"] == "not_testable"


def test_speed_gate_failure_is_not_called_proof():
    frame = _positive_frame()
    unseen_mira = (frame["campaign"] == "unseen_core") & (frame["algorithm"] == "MIRA-PRM")
    # Miss the 10% speed gate against even the slowest preregistered baseline.
    frame.loc[unseen_mira, "total_planning_time"] = 1.20
    frame.loc[unseen_mira, "setup_time"] = 0.48
    frame.loc[unseen_mira, "query_time"] = 0.72

    result = analyze_frame(frame, AnalysisConfig(n_bootstrap=300, seed=8))
    statuses = result["claim_status"].loc[
        result["claim_status"]["claim"] == "speed_e2e_wall", "status"
    ]
    assert set(statuses) == {"not_proven"}
    assert _claim(result, "overall_confirmation")["status"] == "not_proven"


def test_algorithmic_failures_remain_in_success_and_par2_instead_of_being_dropped():
    frame = _positive_frame()
    failed = (frame["campaign"] == "unseen_core") & (frame["algorithm"] == "MIRA-PRM")
    frame.loc[failed, ["success", "validated_success"]] = False
    frame.loc[
        failed,
        ["total_path_length", "mission_min_clearance", "mean_clearance_p05"],
    ] = np.nan

    result = analyze_frame(frame, AnalysisConfig(n_bootstrap=300, seed=9))
    success_claims = result["claim_status"][
        result["claim_status"]["claim"] == "success_noninferiority"
    ]
    assert set(success_claims["status"]) == {"not_proven"}
    par2 = result["pairwise_results"][
        result["pairwise_results"]["metric"] == "par2_improvement_pct"
    ]
    assert (par2["n_pairs"] == 16).all()
    assert (par2["mean_effect"] < 0).all()


def test_par2_ratio_of_means_does_not_reverse_under_extreme_success_denominator():
    frame = _positive_frame()
    unseen_mira = (frame["campaign"] == "unseen_core") & (frame["algorithm"] == "MIRA-PRM")
    unseen_prm = (frame["campaign"] == "unseen_core") & (frame["algorithm"] == "PRM")
    frame.loc[unseen_mira, "total_planning_time"] = 0.70
    frame.loc[unseen_mira, "setup_time"] = 0.28
    frame.loc[unseen_mira, "query_time"] = 0.42
    frame.loc[unseen_prm, "total_planning_time"] = 0.001
    frame.loc[unseen_prm, "setup_time"] = 0.0004
    frame.loc[unseen_prm, "query_time"] = 0.0006

    mira_rows = frame.index[
        (frame["campaign"] == "unseen_core") & (frame["algorithm"] == "MIRA-PRM")
    ]
    prm_rows = frame.index[unseen_prm]
    frame.loc[mira_rows[0], ["success", "validated_success"]] = False
    frame.loc[
        mira_rows[0],
        ["total_path_length", "mission_min_clearance", "mean_clearance_p05"],
    ] = np.nan
    frame.loc[prm_rows[[2, 4]], ["success", "validated_success"]] = False
    frame.loc[
        prm_rows[[2, 4]],
        ["total_path_length", "mission_min_clearance", "mean_clearance_p05"],
    ] = np.nan

    config = AnalysisConfig(n_bootstrap=400, seed=13)
    result = analyze_frame(frame, config)
    row = result["pairwise_results"].loc[
        (result["pairwise_results"]["baseline"] == "PRM")
        & (result["pairwise_results"]["metric"] == "par2_improvement_pct")
    ].iloc[0]

    expected_mira = (120.0 + 15 * 0.70) / 16
    expected_prm = (2 * 120.0 + 14 * 0.001) / 16
    expected_ratio = (expected_prm - expected_mira) / expected_prm * 100.0
    np.testing.assert_allclose(row["mean_par2_mira_seconds"], expected_mira)
    np.testing.assert_allclose(row["mean_par2_baseline_seconds"], expected_prm)
    np.testing.assert_allclose(row["estimate"], expected_ratio)
    assert row["estimate"] > 0.0
    assert row["mean_effect"] > 0.0

    # Reproduce the frozen map-cluster bootstrap independently: resample maps,
    # aggregate PAR-2 seconds, then take the ratio of aggregate means.
    unseen = frame[frame["campaign"] == "unseen_core"]
    keys = [
        "campaign", "map_family", "map_seed", "map_hash", "mission_id",
        "mission_seed", "planner_seed", "route_hash", "budget_value",
    ]
    columns = keys + ["validated_success", "total_planning_time", "timeout_seconds"]
    pairs = unseen[unseen["algorithm"] == "MIRA-PRM"][columns].merge(
        unseen[unseen["algorithm"] == "PRM"][columns],
        on=keys,
        suffixes=("_mira", "_baseline"),
    )
    par2_mira = np.where(
        pairs["validated_success_mira"],
        pairs["total_planning_time_mira"],
        2 * pairs["timeout_seconds_mira"],
    )
    par2_prm = np.where(
        pairs["validated_success_baseline"],
        pairs["total_planning_time_baseline"],
        2 * pairs["timeout_seconds_baseline"],
    )
    by_map = pd.DataFrame(
        {"map_hash": pairs["map_hash"], "mira": par2_mira, "baseline": par2_prm}
    ).groupby("map_hash")[["mira", "baseline"]].mean()
    rng = np.random.default_rng(
        config.seed + sum(map(ord, "PRM" + "par2_improvement_pct"))
    )
    indices = rng.integers(0, len(by_map), size=(config.n_bootstrap, len(by_map)))
    sampled_mira = by_map["mira"].to_numpy()[indices].mean(axis=1)
    sampled_prm = by_map["baseline"].to_numpy()[indices].mean(axis=1)
    expected_ci = np.quantile(
        (sampled_prm - sampled_mira) / sampled_prm * 100.0,
        [0.025, 0.975],
    )
    np.testing.assert_allclose([row["ci95_low"], row["ci95_high"]], expected_ci)

    # The retired mean-of-unit-percentages estimator reverses direction here
    # because one 120-second failure is divided by a 1-millisecond success.
    retired_unit_percent = (par2_prm - par2_mira) / par2_prm * 100.0
    assert retired_unit_percent.mean() < 0.0


def test_any_collision_or_invalid_segment_fails_safety_claim():
    frame = _positive_frame()
    index = frame.index[
        (frame["campaign"] == "unseen_core") & (frame["algorithm"] == "MIRA-PRM")
    ][0]
    frame.loc[index, "collision_cells"] = 1
    frame.loc[index, "invalid_segments"] = 1

    result = analyze_frame(frame, AnalysisConfig(n_bootstrap=300, seed=10))
    safety = result["claim_status"][
        result["claim_status"]["claim"] == "safety_clearance_noninferiority"
    ]
    assert set(safety["status"]) == {"not_proven"}
    assert safety["reason"].str.contains("safety invariant failed").all()


def test_out_of_bounds_or_goal_mismatch_fails_safety_claim():
    frame = _positive_frame()
    mira = frame.index[
        (frame["campaign"] == "unseen_core")
        & (frame["algorithm"] == "MIRA-PRM")
    ]
    frame.loc[mira[0], "out_of_bounds_cells"] = 1
    frame.loc[mira[1], "goal_mismatch_count"] = 1

    result = analyze_frame(frame, AnalysisConfig(n_bootstrap=300, seed=14))
    safety = result["claim_status"].loc[
        result["claim_status"]["claim"].eq(
            "safety_clearance_noninferiority"
        )
    ]
    assert set(safety["status"]) == {"not_proven"}
    assert safety["reason"].str.contains("out_of_bounds_cells=1").all()
    assert safety["reason"].str.contains("goal_mismatch_count=1").all()


def test_p05_clearance_is_jointly_required_with_minimum_clearance():
    frame = _positive_frame()
    unseen_mira = (
        frame["campaign"].eq("unseen_core")
        & frame["algorithm"].eq("MIRA-PRM")
    )
    # Minimum clearance remains equal across methods; only the p05 endpoint
    # violates the registered -0.25-cell noninferiority margin.
    frame.loc[unseen_mira, "mean_clearance_p05"] = 2.0

    result = analyze_frame(frame, AnalysisConfig(n_bootstrap=300, seed=15))
    safety = result["claim_status"].loc[
        result["claim_status"]["claim"].eq(
            "safety_clearance_noninferiority"
        )
    ]
    assert set(safety["status"]) == {"not_proven"}
    assert safety["reason"].str.contains("minimum or p05 clearance").all()


def test_successful_row_requires_p05_and_clearance_samples():
    frame = _positive_frame()
    index = frame.index[
        frame["campaign"].eq("unseen_core")
        & frame["algorithm"].eq("MIRA-PRM")
    ][0]
    frame.loc[index, "mean_clearance_p05"] = np.nan
    with pytest.raises(DataIntegrityError, match="mean_clearance_p05"):
        analyze_frame(frame, AnalysisConfig(n_bootstrap=200, seed=16))

    frame = _positive_frame()
    frame.loc[index, "clearance_cells_checked"] = 0
    with pytest.raises(DataIntegrityError, match="clearance_cells_checked"):
        analyze_frame(frame, AnalysisConfig(n_bootstrap=200, seed=17))


def test_missing_exact_algorithm_mate_is_a_data_integrity_error():
    frame = _positive_frame()
    missing = frame.index[
        (frame["campaign"] == "unseen_core")
        & (frame["map_seed"] == 1000)
        & (frame["mission_id"] == 0)
        & (frame["algorithm"] == "PRM*")
    ][0]
    frame = frame.drop(index=missing)

    with pytest.raises(DataIntegrityError, match="pairing"):
        analyze_frame(frame, AnalysisConfig(n_bootstrap=200, seed=11))


def test_holm_stepdown_known_values_and_missing_value_preservation():
    adjusted = holm_adjust([0.01, 0.04, 0.03, np.nan])
    np.testing.assert_allclose(adjusted[:3], [0.03, 0.06, 0.06])
    assert np.isnan(adjusted[3])


def test_writer_emits_exact_four_artifacts_with_valid_json(tmp_path: Path):
    raw = tmp_path / "raw.csv"
    output = tmp_path / "analysis"
    _positive_frame().to_csv(raw, index=False)

    paths = write_analysis(raw, output, AnalysisConfig(n_bootstrap=200, seed=12))

    assert set(paths) == {
        "analysis_summary",
        "pairwise_results",
        "claim_status",
        "map_summary",
    }
    assert all(path.exists() and path.stat().st_size > 0 for path in paths.values())
    summary = pd.read_json(paths["analysis_summary"], typ="series")
    assert summary["analysis_schema"] == "confirmation_statistics_strict"
    assert summary["overall_status"] == "not_testable"
