from __future__ import annotations

import math

from experiments.exp9_confirmation import (
    CORE_ALGORITHMS,
    RAW_COLUMNS,
    RESIDENT_ALGORITHMS,
    UNIQUE_KEY_FIELDS,
    _execute_group,
    _expand_expected_keys,
    _resource_invocation,
    build_frozen_design,
    get_mode_spec,
)


REQUIRED_ANALYSIS_COLUMNS = {
    "campaign",
    "map_family",
    "map_seed",
    "map_hash",
    "mission_id",
    "mission_seed",
    "planner_seed",
    "route_hash",
    "algorithm",
    "execution_rank",
    "success",
    "validated_success",
    "total_planning_time",
    "setup_time",
    "query_time",
    "total_planning_cpu_time",
    "total_path_length",
    "mission_min_clearance",
    "mean_clearance_p05",
    "collision_cells",
    "out_of_bounds_cells",
    "invalid_segments",
    "goal_mismatch_count",
    "clearance_cells_checked",
    "clearance_schema",
    "final_nodes",
    "graph_edges",
    "collision_checks",
    "logical_collision_checks",
    "budget_value",
    "comparison_scope",
    "budget_compliant",
    "timing_complete",
    "timeout_seconds",
    "source_tree_hash",
    "config_hash",
    "study_manifest_hash",
    "unit_key",
}


def test_raw_schema_contains_the_frozen_analysis_contract() -> None:
    assert REQUIRED_ANALYSIS_COLUMNS <= set(RAW_COLUMNS)
    assert set(UNIQUE_KEY_FIELDS) <= set(RAW_COLUMNS)
    assert len(RAW_COLUMNS) == len(set(RAW_COLUMNS))


def test_confirmation_design_has_exact_cartesian_counts_and_no_reuse() -> None:
    manifest, groups = build_frozen_design(
        "confirmation", workers=2, include_source_files=False
    )

    assert manifest["results_reused"] is False
    assert manifest["expected_row_counts"] == {
        "unseen_core": 576,
        "matched_resident_including_context": 288,
        "total": 864,
    }
    assert manifest["maps"]["families"] == ["maze", "rooms", "random_obstacle"]
    assert len(manifest["maps"]["maps"]) == 12
    assert len(groups) == 216
    expected = _expand_expected_keys(groups)
    assert expected == sorted(expected)
    assert len(expected) == len(set(expected)) == 864
    assert manifest["expected_exact_keys"] == expected
    assert set(manifest["expected_execution_ranks"]) == set(expected)
    assert sorted(set(manifest["expected_execution_ranks"].values())) == [1, 2, 3, 4]
    assert len(manifest["missions"]) == 48
    core_groups = [group for group in groups if group["campaign"] == "unseen_core"]
    assert {group["budget_value"] for group in core_groups} == {120}
    assert all("budget_value=120" in key for key in expected if "campaign=unseen_core" in key)


def test_algorithm_order_is_deterministic_and_is_recorded_per_unit() -> None:
    _, first = build_frozen_design("smoke", workers=1, include_source_files=False)
    _, second = build_frozen_design("smoke", workers=1, include_source_files=False)

    assert [group["algorithm_order"] for group in first] == [
        group["algorithm_order"] for group in second
    ]
    for group in first:
        assert set(group["algorithm_order"]) == set(CORE_ALGORITHMS)
        assert len(group["algorithm_order"]) == len(CORE_ALGORITHMS)


def test_matched_resident_config_enforces_same_final_node_ceiling() -> None:
    spec = get_mode_spec("confirmation")
    total_budget = 120
    for algorithm in CORE_ALGORITHMS:
        cfg, initial, scope, comparison, contextual = _resource_invocation(
            spec, algorithm, total_budget, route_point_count=7
        )
        if algorithm == "MIRA-PRM":
            assert initial + int(cfg.max_total_refinement_nodes or 0) == total_budget
            assert cfg.n_points == initial < total_budget
        else:
            assert cfg.n_points == initial == total_budget
        if algorithm in RESIDENT_ALGORITHMS:
            assert scope == "max_resident_nodes"
            assert comparison == "matched_resident"
            assert contextual is False
        else:
            assert scope == "per_query_rebuilt_nodes"
            assert comparison == "per_query_context"
            assert contextual is True


def test_one_smoke_algorithm_emits_a_complete_measured_row() -> None:
    manifest, groups = build_frozen_design("smoke", workers=1, include_source_files=False)
    core_group = dict(next(group for group in groups if group["campaign"] == "unseen_core"))
    core_group["algorithm_order"] = ["PRM"]
    rows = _execute_group(core_group, warmup=False)

    assert len(rows) == 1
    assert rows[0]["algorithm"] == "PRM"
    assert rows[0]["execution_rank"] == 1
    for row in rows:
        assert set(row) == set(RAW_COLUMNS)
        assert row["study_manifest_hash"] == manifest["study_manifest_hash"]
        assert row["row_status"] in {"ok", "error"}
        assert row["total_planning_time"] is not None
        assert row["total_planning_time"] >= 0.0
        assert math.isfinite(row["timeout_seconds"])
        if row["row_status"] == "ok":
            assert row["timing_schema"] == "external_dual_clock"
            assert row["timing_complete"] is True
            assert row["collision_cells"] is not None
            assert row["invalid_segments"] is not None
            assert row["clearance_cells_checked"] is not None
