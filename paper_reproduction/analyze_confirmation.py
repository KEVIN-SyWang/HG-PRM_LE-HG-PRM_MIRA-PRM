"""Analyse frozen holdout data after pairing planner seeds within map–mission units.

Confidence intervals resample whole maps within topology families. The observed
3/3 endpoint is secondary; the prespecified 5/5 endpoint remains untestable.
"""

from __future__ import annotations

import argparse
import hashlib
import itertools
import json
import math
from dataclasses import dataclass
from datetime import datetime, timezone
from pathlib import Path
from typing import Callable, Iterable, Sequence

import numpy as np
import pandas as pd

from confirmation_contract import (
    DataIntegrityError,
    holm_adjust,
    preflight,
)


PROPOSED = "MIRA-PRM"
CORE_BASELINES = ("PRM", "PRM*", "LE-HG-PRM")
CORE_ALGORITHMS = (PROPOSED, *CORE_BASELINES)
RESIDENT_ALGORITHMS = (PROPOSED, "PRM", "PRM*")

CORE_SEED_PAIR_KEY = (
    "campaign",
    "map_family",
    "map_seed",
    "map_hash",
    "mission_id",
    "mission_seed",
    "planner_seed",
    "route_hash",
    "budget_value",
)
CORE_MISSION_KEY = tuple(key for key in CORE_SEED_PAIR_KEY if key != "planner_seed")
ALGORITHM_MISSION_KEY = (
    "campaign",
    "map_family",
    "map_seed",
    "map_hash",
    "mission_id",
    "mission_seed",
    "route_hash",
    "algorithm",
    "budget_value",
    "budget_scope",
    "comparison_scope",
    "contextual_only",
)


@dataclass(frozen=True)
class AnalysisConfig:
    n_bootstrap: int = 20_000
    seed: int = 20260827
    alpha: float = 0.05
    expected_core_seeds: int = 3
    expected_resource_seeds: int = 2
    preregistered_robust_seeds: int = 5


def _stable_seed(base: int, *parts: str) -> int:
    payload = "|".join(parts).encode("utf-8")
    offset = int.from_bytes(hashlib.sha256(payload).digest()[:4], "little")
    return int((base + offset) % (2**32 - 1))


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _finite(values: Iterable[float]) -> np.ndarray:
    output = np.asarray(list(values), dtype=float)
    return output[np.isfinite(output)]


def _median(values: Iterable[float]) -> float:
    finite = _finite(values)
    return float(np.median(finite)) if len(finite) else float("nan")


def _mean(values: Iterable[float]) -> float:
    finite = _finite(values)
    return float(np.mean(finite)) if len(finite) else float("nan")


def _join_unique(values: Iterable[object]) -> str:
    return ";".join(sorted({str(value) for value in values}))


def _single(group: pd.DataFrame, column: str) -> object:
    values = group[column].drop_duplicates()
    if len(values) != 1:
        raise DataIntegrityError(
            f"Expected one {column} value within mission group, observed {len(values)}"
        )
    return values.iloc[0]


def _validate_mission_structure(frame: pd.DataFrame, config: AnalysisConfig) -> None:
    core = frame[frame["campaign"].eq("unseen_core")]
    core_counts = core.groupby(list(ALGORITHM_MISSION_KEY), dropna=False).size()
    if set(core_counts.unique()) != {config.expected_core_seeds}:
        raise DataIntegrityError(
            "Every unseen-core map-by-mission-by-algorithm unit must contain "
            f"exactly {config.expected_core_seeds} planner seeds; observed "
            f"counts={sorted(core_counts.unique().tolist())}"
        )
    expected_core_groups = 48 * len(CORE_ALGORITHMS)
    if len(core_counts) != expected_core_groups:
        raise DataIntegrityError(
            f"Expected {expected_core_groups} unseen-core algorithm-mission groups, "
            f"observed {len(core_counts)}"
        )

    resource = frame[frame["campaign"].eq("matched_resident")]
    resource_counts = resource.groupby(list(ALGORITHM_MISSION_KEY), dropna=False).size()
    if set(resource_counts.unique()) != {config.expected_resource_seeds}:
        raise DataIntegrityError(
            "Every matched-resource map-by-mission-by-budget-by-algorithm unit must "
            f"contain exactly {config.expected_resource_seeds} planner seeds; observed "
            f"counts={sorted(resource_counts.unique().tolist())}"
        )
    expected_resource_groups = 12 * 3 * len(CORE_ALGORITHMS)
    if len(resource_counts) != expected_resource_groups:
        raise DataIntegrityError(
            f"Expected {expected_resource_groups} matched-resource algorithm-mission "
            f"groups, observed {len(resource_counts)}"
        )


def build_algorithm_mission_summary(
    frame: pd.DataFrame, config: AnalysisConfig
) -> pd.DataFrame:
    """Return one row per campaign/map/mission/budget/algorithm unit."""

    rows: list[dict[str, object]] = []
    for key, group in frame.groupby(list(ALGORITHM_MISSION_KEY), sort=True, dropna=False):
        metadata = dict(zip(ALGORITHM_MISSION_KEY, key))
        success = group["validated_success"].astype(bool)
        successful = group.loc[success]
        timeout = group["timeout_seconds"].to_numpy(dtype=float)
        wall = group["total_planning_time"].to_numpy(dtype=float)
        par2 = np.where(success.to_numpy(), wall, 2.0 * timeout)
        failures = group.loc[~success, "failure_reason"].fillna("unspecified").astype(str)
        n_seeds = int(group["planner_seed"].nunique())

        preregistered_robust: object
        if n_seeds == config.preregistered_robust_seeds:
            preregistered_robust = bool(success.all())
        else:
            preregistered_robust = np.nan

        row = {
            **metadata,
            "n_planner_seeds": n_seeds,
            "planner_seed_values": _join_unique(group["planner_seed"]),
            "validated_success_count": int(success.sum()),
            "mission_success_rate": float(success.mean()),
            "all_observed_seeds_success": bool(success.all()),
            "robust_success_preregistered": preregistered_robust,
            "preregistered_robust_required_seeds": config.preregistered_robust_seeds,
            "common_failure_count": int((~success).sum()),
            "no_path_count": int((failures == "no_path").sum()),
            "timeout_failure_count": int((failures == "timeout").sum()),
            "other_failure_count": int((~failures.isin(["no_path", "timeout"])).sum()),
            "failure_reasons": _join_unique(failures) if len(failures) else "",
            "median_success_wall_seconds": _median(successful["total_planning_time"]),
            "mean_success_wall_seconds": _mean(successful["total_planning_time"]),
            "median_success_path_length": _median(successful["total_path_length"]),
            "median_success_min_clearance_cells": _median(
                successful["mission_min_clearance"]
            ),
            "median_success_p05_clearance_cells": _median(
                successful["mean_clearance_p05"]
            ),
            "mean_par2_seconds": float(np.mean(par2)),
            "collision_cells_sum": int(group["collision_cells"].sum()),
            "out_of_bounds_cells_sum": int(group["out_of_bounds_cells"].sum()),
            "invalid_segments_sum": int(group["invalid_segments"].sum()),
            "goal_mismatch_count_sum": int(group["goal_mismatch_count"].sum()),
            "budget_compliant_all": bool(group["budget_compliant"].all()),
            "final_nodes_median": _median(group["final_nodes"]),
            "final_nodes_max": float(group["final_nodes"].max()),
            "logical_collision_checks_mean": _mean(group["logical_collision_checks"]),
            "source_tree_hash": _single(group, "source_tree_hash"),
            "config_hash": _single(group, "config_hash"),
            "study_manifest_hash": _single(group, "study_manifest_hash"),
        }
        rows.append(row)

    output = pd.DataFrame(rows).sort_values(list(ALGORITHM_MISSION_KEY)).reset_index(drop=True)
    if len(output) != 336:
        raise DataIntegrityError(
            f"Expected 336 algorithm-mission summary rows, observed {len(output)}"
        )
    if output.duplicated(list(ALGORITHM_MISSION_KEY)).any():
        raise DataIntegrityError("Duplicate rows in algorithm-mission summary")
    return output


def _seed_pairs(core: pd.DataFrame, baseline: str) -> pd.DataFrame:
    columns = list(CORE_SEED_PAIR_KEY) + [
        "validated_success",
        "total_planning_time",
        "total_path_length",
        "mission_min_clearance",
        "mean_clearance_p05",
        "timeout_seconds",
        "collision_cells",
        "out_of_bounds_cells",
        "invalid_segments",
        "goal_mismatch_count",
        "failure_reason",
        "timed_out",
    ]
    proposed = core[core["algorithm"].eq(PROPOSED)][columns]
    comparator = core[core["algorithm"].eq(baseline)][columns]
    pairs = proposed.merge(
        comparator,
        on=list(CORE_SEED_PAIR_KEY),
        how="inner",
        validate="one_to_one",
        suffixes=("_mira", "_baseline"),
    )
    if len(pairs) != 144:
        raise DataIntegrityError(
            f"Expected 144 exact planner-seed pairs for {baseline}, observed {len(pairs)}"
        )
    return pairs


def _relative_effect(baseline: pd.Series, proposed: pd.Series) -> np.ndarray:
    denominator = baseline.to_numpy(dtype=float)
    numerator = denominator - proposed.to_numpy(dtype=float)
    output = np.full(len(denominator), np.nan, dtype=float)
    valid = np.isfinite(denominator) & np.isfinite(numerator) & (denominator > 0.0)
    output[valid] = numerator[valid] / denominator[valid] * 100.0
    return output


def build_pairwise_mission_effects(
    frame: pd.DataFrame, config: AnalysisConfig
) -> pd.DataFrame:
    """Build one exactly paired row per map-by-mission and baseline."""

    core = frame[frame["campaign"].eq("unseen_core")]
    rows: list[dict[str, object]] = []
    for baseline in CORE_BASELINES:
        pairs = _seed_pairs(core, baseline)
        for key, group in pairs.groupby(list(CORE_MISSION_KEY), sort=True):
            if len(group) != config.expected_core_seeds:
                raise DataIntegrityError(
                    f"{baseline} mission pair has {len(group)} planner seeds instead of "
                    f"{config.expected_core_seeds}"
                )
            success_mira = group["validated_success_mira"].astype(bool).to_numpy()
            success_baseline = group["validated_success_baseline"].astype(bool).to_numpy()
            common = success_mira & success_baseline
            common_rows = group.loc[common]

            speed = _relative_effect(
                common_rows["total_planning_time_baseline"],
                common_rows["total_planning_time_mira"],
            )
            path = _relative_effect(
                common_rows["total_path_length_baseline"],
                common_rows["total_path_length_mira"],
            )
            min_clearance = (
                common_rows["mission_min_clearance_mira"].to_numpy(dtype=float)
                - common_rows["mission_min_clearance_baseline"].to_numpy(dtype=float)
            )
            p05_clearance = (
                common_rows["mean_clearance_p05_mira"].to_numpy(dtype=float)
                - common_rows["mean_clearance_p05_baseline"].to_numpy(dtype=float)
            )

            par2_mira = np.where(
                success_mira,
                group["total_planning_time_mira"].to_numpy(dtype=float),
                2.0 * group["timeout_seconds_mira"].to_numpy(dtype=float),
            )
            par2_baseline = np.where(
                success_baseline,
                group["total_planning_time_baseline"].to_numpy(dtype=float),
                2.0 * group["timeout_seconds_baseline"].to_numpy(dtype=float),
            )

            metadata = dict(zip(CORE_MISSION_KEY, key))
            rows.append(
                {
                    **metadata,
                    "comparison": f"{PROPOSED} vs {baseline}",
                    "baseline": baseline,
                    "n_seed_pairs": int(len(group)),
                    "planner_seed_values": _join_unique(group["planner_seed"]),
                    "success_count_mira": int(success_mira.sum()),
                    "success_count_baseline": int(success_baseline.sum()),
                    "mission_success_rate_mira": float(success_mira.mean()),
                    "mission_success_rate_baseline": float(success_baseline.mean()),
                    "success_rate_difference": float(
                        success_mira.mean() - success_baseline.mean()
                    ),
                    "robust_3of3_mira": bool(success_mira.all()),
                    "robust_3of3_baseline": bool(success_baseline.all()),
                    "robust_3of3_difference": int(success_mira.all())
                    - int(success_baseline.all()),
                    "preregistered_robust_5of5_testable": False,
                    "n_common_success_seeds": int(common.sum()),
                    "speed_effect_pct": _median(speed),
                    "speed_effect_pct_mean_seed": _mean(speed),
                    "path_effect_pct": _median(path),
                    "path_effect_pct_mean_seed": _mean(path),
                    "min_clearance_difference_cells": _median(min_clearance),
                    "min_clearance_difference_cells_mean_seed": _mean(min_clearance),
                    "p05_clearance_difference_cells": _median(p05_clearance),
                    "p05_clearance_difference_cells_mean_seed": _mean(p05_clearance),
                    "median_wall_mira_common_seconds": _median(
                        common_rows["total_planning_time_mira"]
                    ),
                    "median_wall_baseline_common_seconds": _median(
                        common_rows["total_planning_time_baseline"]
                    ),
                    "median_path_mira_common": _median(
                        common_rows["total_path_length_mira"]
                    ),
                    "median_path_baseline_common": _median(
                        common_rows["total_path_length_baseline"]
                    ),
                    "mean_par2_mira_seconds": float(np.mean(par2_mira)),
                    "mean_par2_baseline_seconds": float(np.mean(par2_baseline)),
                    "mean_par2_difference_seconds": float(
                        np.mean(par2_baseline) - np.mean(par2_mira)
                    ),
                    "proposed_only_seed_success": int(
                        np.sum(success_mira & ~success_baseline)
                    ),
                    "baseline_only_seed_success": int(
                        np.sum(~success_mira & success_baseline)
                    ),
                    "collision_cells_sum": int(
                        group["collision_cells_mira"].sum()
                        + group["collision_cells_baseline"].sum()
                    ),
                    "out_of_bounds_cells_sum": int(
                        group["out_of_bounds_cells_mira"].sum()
                        + group["out_of_bounds_cells_baseline"].sum()
                    ),
                    "invalid_segments_sum": int(
                        group["invalid_segments_mira"].sum()
                        + group["invalid_segments_baseline"].sum()
                    ),
                    "goal_mismatch_count_sum": int(
                        group["goal_mismatch_count_mira"].sum()
                        + group["goal_mismatch_count_baseline"].sum()
                    ),
                    "no_path_count_mira": int(
                        (group.loc[~success_mira, "failure_reason_mira"] == "no_path").sum()
                    ),
                    "no_path_count_baseline": int(
                        (
                            group.loc[
                                ~success_baseline, "failure_reason_baseline"
                            ]
                            == "no_path"
                        ).sum()
                    ),
                    "timed_out_count_mira": int(group["timed_out_mira"].sum()),
                    "timed_out_count_baseline": int(group["timed_out_baseline"].sum()),
                }
            )

    output = pd.DataFrame(rows)
    output["baseline"] = pd.Categorical(
        output["baseline"], categories=CORE_BASELINES, ordered=True
    )
    output = output.sort_values(["baseline", *CORE_MISSION_KEY]).reset_index(drop=True)
    output["baseline"] = output["baseline"].astype(str)
    if len(output) != 144:
        raise DataIntegrityError(
            f"Expected 144 pairwise mission-effect rows, observed {len(output)}"
        )
    if output.duplicated(["baseline", *CORE_MISSION_KEY]).any():
        raise DataIntegrityError("Duplicate rows in pairwise mission-effect table")
    return output


def _map_matrices(
    table: pd.DataFrame, columns: Sequence[str]
) -> list[tuple[str, list[str], dict[str, np.ndarray]]]:
    """Return balanced map-by-mission matrices, one block per topology family."""

    blocks: list[tuple[str, list[str], dict[str, np.ndarray]]] = []
    for family, family_frame in table.groupby("map_family", sort=True):
        maps = sorted(family_frame["map_hash"].astype(str).unique())
        matrices: dict[str, list[np.ndarray]] = {column: [] for column in columns}
        row_counts: set[int] = set()
        for map_hash in maps:
            map_frame = family_frame[family_frame["map_hash"].astype(str).eq(map_hash)]
            map_frame = map_frame.sort_values(["mission_id", "mission_seed", "route_hash"])
            row_counts.add(len(map_frame))
            for column in columns:
                matrices[column].append(map_frame[column].to_numpy(dtype=float))
        if len(row_counts) != 1:
            raise DataIntegrityError(
                f"Unbalanced mission counts within map family {family}: {sorted(row_counts)}"
            )
        blocks.append(
            (
                str(family),
                maps,
                {column: np.stack(values) for column, values in matrices.items()},
            )
        )
    return blocks


def _statistic(
    arrays: dict[str, np.ndarray], kind: str, columns: Sequence[str]
) -> np.ndarray:
    if kind == "median":
        return np.nanmedian(arrays[columns[0]], axis=1)
    if kind == "mean":
        return np.nanmean(arrays[columns[0]], axis=1)
    if kind == "ratio_of_means":
        proposed = np.nanmean(arrays[columns[0]], axis=1)
        baseline = np.nanmean(arrays[columns[1]], axis=1)
        output = np.full(len(proposed), np.nan, dtype=float)
        valid = np.isfinite(proposed) & np.isfinite(baseline) & (baseline > 0.0)
        output[valid] = (baseline[valid] - proposed[valid]) / baseline[valid] * 100.0
        return output
    raise ValueError(f"Unknown statistic kind: {kind}")


def stratified_map_bootstrap_ci(
    table: pd.DataFrame,
    columns: Sequence[str],
    kind: str,
    n_resamples: int,
    seed: int,
) -> tuple[float, float]:
    """Resample maps within topology family and carry every mission with each map."""

    blocks = _map_matrices(table, columns)
    if sum(len(maps) for _, maps, _ in blocks) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    sampled: dict[str, list[np.ndarray]] = {column: [] for column in columns}
    for _, maps, matrices in blocks:
        indices = rng.integers(0, len(maps), size=(n_resamples, len(maps)))
        for column in columns:
            matrix = matrices[column]
            sampled[column].append(matrix[indices].reshape(n_resamples, -1))
    joined = {column: np.concatenate(parts, axis=1) for column, parts in sampled.items()}
    statistics = _statistic(joined, kind, columns)
    statistics = statistics[np.isfinite(statistics)]
    if not len(statistics):
        return float("nan"), float("nan")
    return (
        float(np.quantile(statistics, 0.025)),
        float(np.quantile(statistics, 0.975)),
    )


def _point_estimate(table: pd.DataFrame, columns: Sequence[str], kind: str) -> float:
    arrays = {
        column: table[column].to_numpy(dtype=float).reshape(1, -1)
        for column in columns
    }
    value = _statistic(arrays, kind, columns)[0]
    return float(value)


def cluster_signflip_p(
    table: pd.DataFrame,
    column: str,
    kind: str,
    seed: int,
    n_random: int = 20_000,
) -> float:
    """Two-sided sign-flip test using one shared sign for every mission on a map."""

    work = table[["map_hash", column]].copy()
    work[column] = pd.to_numeric(work[column], errors="coerce")
    work = work[np.isfinite(work[column])]
    maps = sorted(work["map_hash"].astype(str).unique())
    if len(maps) < 2:
        return float("nan")
    values = work[column].to_numpy(dtype=float)
    map_lookup = {value: index for index, value in enumerate(maps)}
    map_index = np.asarray([map_lookup[str(value)] for value in work["map_hash"]])
    reducer: Callable[[np.ndarray, int], np.ndarray]
    reducer = np.nanmedian if kind == "median" else np.nanmean
    observed = abs(float(reducer(values.reshape(1, -1), axis=1)[0]))
    if np.allclose(values, 0.0):
        return 1.0

    if len(maps) <= 18:
        signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=len(maps))))
        statistics = np.abs(reducer(signs[:, map_index] * values, axis=1))
        return float(np.mean(statistics >= observed - 1e-15))

    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_random, len(maps)))
    statistics = np.abs(reducer(signs[:, map_index] * values, axis=1))
    return float((1 + np.sum(statistics >= observed - 1e-15)) / (n_random + 1))


def _mcnemar(x: np.ndarray, y: np.ndarray) -> tuple[int, int, int, float]:
    proposed_only = int(np.sum(x & ~y))
    baseline_only = int(np.sum(~x & y))
    discordant = proposed_only + baseline_only
    if not discordant:
        return proposed_only, baseline_only, discordant, 1.0
    smaller = min(proposed_only, baseline_only)
    probability = sum(math.comb(discordant, k) for k in range(smaller + 1)) / (2**discordant)
    return proposed_only, baseline_only, discordant, float(min(1.0, 2.0 * probability))


def _result_row(
    table: pd.DataFrame,
    baseline: str,
    metric: str,
    column: str,
    kind: str,
    analysis_population: str,
    config: AnalysisConfig,
    test_family: str | None = None,
) -> dict[str, object]:
    finite = np.isfinite(pd.to_numeric(table[column], errors="coerce"))
    used = table.loc[finite].copy()
    estimate = _point_estimate(table, [column], kind)
    ci_low, ci_high = stratified_map_bootstrap_ci(
        table,
        [column],
        kind,
        config.n_bootstrap,
        _stable_seed(config.seed, baseline, metric, "bootstrap"),
    )
    values = table.loc[finite, column].to_numpy(dtype=float)
    return {
        "campaign": "unseen_core",
        "budget_value": float(table["budget_value"].iloc[0]),
        "comparison": f"{PROPOSED} vs {baseline}",
        "baseline": baseline,
        "metric": metric,
        "analysis_population": analysis_population,
        "n_pairs": int(len(used)),
        "n_missions": int(len(used)),
        "n_seed_pairs": int(table["n_seed_pairs"].sum()),
        "n_common_seed_pairs": int(table["n_common_success_seeds"].sum()),
        "n_maps": int(used["map_hash"].nunique()),
        "estimate": estimate,
        "mean_effect": float(np.mean(values)) if len(values) else np.nan,
        "median_effect": float(np.median(values)) if len(values) else np.nan,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "test": f"two-sided map-cluster sign-flip on mission-level {kind}",
        "test_p": cluster_signflip_p(
            table,
            column,
            kind,
            _stable_seed(config.seed, baseline, metric, "signflip"),
            config.n_bootstrap,
        ),
        "mcnemar_sensitivity_p": np.nan,
        "holm_p": np.nan,
        "test_family": test_family or metric,
    }


def _robust_success_row(
    table: pd.DataFrame, baseline: str, config: AnalysisConfig
) -> dict[str, object]:
    x = table["robust_3of3_mira"].astype(bool).to_numpy()
    y = table["robust_3of3_baseline"].astype(bool).to_numpy()
    proposed_only, baseline_only, discordant, p_value = _mcnemar(x, y)
    row = _result_row(
        table,
        baseline,
        "robust_3of3_success_difference",
        "robust_3of3_difference",
        "mean",
        "secondary paired robust mission success using all three observed seeds; preregistered 5/5 endpoint is unavailable",
        config,
    )
    row.update(
        {
            "mcnemar_sensitivity_p": p_value,
            "proposed_only_success": proposed_only,
            "baseline_only_success": baseline_only,
            "discordant_pairs": discordant,
            "test_family": "robust_3of3_success_difference",
        }
    )
    return row


def _par2_row(
    table: pd.DataFrame, baseline: str, config: AnalysisConfig
) -> dict[str, object]:
    columns = ["mean_par2_mira_seconds", "mean_par2_baseline_seconds"]
    estimate = _point_estimate(table, columns, "ratio_of_means")
    ci_low, ci_high = stratified_map_bootstrap_ci(
        table,
        columns,
        "ratio_of_means",
        config.n_bootstrap,
        _stable_seed(config.seed, baseline, "par2", "bootstrap"),
    )
    difference = table["mean_par2_difference_seconds"].to_numpy(dtype=float)
    row = {
        "campaign": "unseen_core",
        "budget_value": float(table["budget_value"].iloc[0]),
        "comparison": f"{PROPOSED} vs {baseline}",
        "baseline": baseline,
        "metric": "par2_improvement_pct",
        "analysis_population": "all 48 map-by-mission units; seed-level failures receive 2*frozen timeout; effect is ratio of aggregate mission-level means",
        "n_pairs": int(len(table)),
        "n_missions": int(len(table)),
        "n_seed_pairs": int(table["n_seed_pairs"].sum()),
        "n_common_seed_pairs": int(table["n_common_success_seeds"].sum()),
        "n_maps": int(table["map_hash"].nunique()),
        "estimate": estimate,
        "mean_effect": estimate,
        "median_effect": float(np.median(difference)),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "mean_par2_mira_seconds": float(table[columns[0]].mean()),
        "mean_par2_baseline_seconds": float(table[columns[1]].mean()),
        "mean_par2_difference_seconds": float(difference.mean()),
        "test": "two-sided map-cluster sign-flip on mission-level mean PAR-2 second difference",
        "test_p": cluster_signflip_p(
            table,
            "mean_par2_difference_seconds",
            "mean",
            _stable_seed(config.seed, baseline, "par2", "signflip"),
            config.n_bootstrap,
        ),
        "mcnemar_sensitivity_p": np.nan,
        "holm_p": np.nan,
        "test_family": "par2_improvement_pct",
    }
    return row


def analyse_pairwise_results(
    mission_effects: pd.DataFrame, config: AnalysisConfig
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for baseline in CORE_BASELINES:
        table = mission_effects[mission_effects["baseline"].eq(baseline)].copy()
        if len(table) != 48:
            raise DataIntegrityError(
                f"Expected 48 mission-level rows for {baseline}, observed {len(table)}"
            )
        rows.append(
            _result_row(
                table,
                baseline,
                "success_rate_difference",
                "success_rate_difference",
                "mean",
                "all 48 map-by-mission units; planner-seed success proportions aggregated within mission",
                config,
            )
        )
        rows.append(_robust_success_row(table, baseline, config))
        rows.append(
            _result_row(
                table,
                baseline,
                "e2e_wall_improvement_pct",
                "speed_effect_pct",
                "median",
                "map-by-mission median of exactly seed-paired common-success total wall-time effects; evaluation excluded",
                config,
            )
        )
        rows.append(_par2_row(table, baseline, config))
        rows.append(
            _result_row(
                table,
                baseline,
                "path_length_improvement_pct",
                "path_effect_pct",
                "median",
                "map-by-mission median of exactly seed-paired common-success path-length effects",
                config,
            )
        )
        clearance = _result_row(
            table,
            baseline,
            "clearance_difference_cells",
            "min_clearance_difference_cells",
            "median",
            "map-by-mission median of exactly seed-paired common-success full-supercover minimum-clearance differences",
            config,
            test_family="clearance_joint",
        )
        p05 = _result_row(
            table,
            baseline,
            "clearance_p05_difference_cells",
            "p05_clearance_difference_cells",
            "median",
            "map-by-mission median of exactly seed-paired common-success query-p05 clearance differences",
            config,
            test_family="clearance_joint",
        )
        for row in (clearance, p05):
            row.update(
                {
                    "collision_cells": int(table["collision_cells_sum"].sum()),
                    "out_of_bounds_cells": int(
                        table["out_of_bounds_cells_sum"].sum()
                    ),
                    "invalid_segments": int(table["invalid_segments_sum"].sum()),
                    "goal_mismatch_count": int(
                        table["goal_mismatch_count_sum"].sum()
                    ),
                }
            )
        rows.extend([clearance, p05])

    output = pd.DataFrame(rows)
    for _, indices in output.groupby("test_family", sort=True).groups.items():
        output.loc[indices, "holm_p"] = holm_adjust(output.loc[indices, "test_p"])
    baseline_rank = {value: index for index, value in enumerate(CORE_BASELINES)}
    metric_order = {
        value: index
        for index, value in enumerate(
            [
                "success_rate_difference",
                "robust_3of3_success_difference",
                "e2e_wall_improvement_pct",
                "par2_improvement_pct",
                "path_length_improvement_pct",
                "clearance_difference_cells",
                "clearance_p05_difference_cells",
            ]
        )
    }
    output["_baseline_order"] = output["baseline"].map(baseline_rank)
    output["_metric_order"] = output["metric"].map(metric_order)
    output = output.sort_values(["_baseline_order", "_metric_order"]).drop(
        columns=["_baseline_order", "_metric_order"]
    )
    return output.reset_index(drop=True)


def analyse_strict_3of3_sensitivity(
    mission_effects: pd.DataFrame, config: AnalysisConfig
) -> pd.DataFrame:
    """Continuous sensitivity restricted to missions where both methods are 3/3.

    Non-eligible mission rows are retained with missing effects during the
    bootstrap so the balanced topology/map/mission sampling frame is preserved.
    These rows are descriptive sensitivity results and do not feed claim gates.
    """

    specifications = (
        ("e2e_wall_improvement_pct", "speed_effect_pct", "median"),
        ("path_length_improvement_pct", "path_effect_pct", "median"),
        (
            "clearance_difference_cells",
            "min_clearance_difference_cells",
            "median",
        ),
        (
            "clearance_p05_difference_cells",
            "p05_clearance_difference_cells",
            "median",
        ),
    )
    rows: list[dict[str, object]] = []
    for baseline in CORE_BASELINES:
        table = mission_effects[mission_effects["baseline"].eq(baseline)].copy()
        eligible = table["robust_3of3_mira"].astype(bool) & table[
            "robust_3of3_baseline"
        ].astype(bool)
        for metric, column, kind in specifications:
            sensitivity = table.copy()
            sensitivity.loc[~eligible, column] = np.nan
            row = _result_row(
                sensitivity,
                baseline,
                metric,
                column,
                kind,
                "strict sensitivity: both algorithms validated-success on all three observed seeds; not used for confirmatory gates",
                config,
                test_family=f"strict_3of3_{metric}",
            )
            row["sensitivity_analysis"] = "both_algorithms_robust_3of3"
            row["feeds_claim_gate"] = False
            rows.append(row)
    output = pd.DataFrame(rows)
    for _, indices in output.groupby("test_family", sort=True).groups.items():
        output.loc[indices, "holm_p"] = holm_adjust(output.loc[indices, "test_p"])
    return output.reset_index(drop=True)


def build_resource_budget_summary(algorithm_summary: pd.DataFrame) -> pd.DataFrame:
    resource = algorithm_summary[algorithm_summary["campaign"].eq("matched_resident")]
    rows: list[dict[str, object]] = []
    for key, group in resource.groupby(
        ["budget_value", "algorithm", "comparison_scope", "budget_scope"],
        sort=True,
    ):
        budget, algorithm, comparison_scope, budget_scope = key
        rows.append(
            {
                "campaign": "matched_resident",
                "budget_value": float(budget),
                "algorithm": algorithm,
                "comparison_scope": comparison_scope,
                "budget_scope": budget_scope,
                "n_maps": int(group["map_hash"].nunique()),
                "n_missions": int(len(group)),
                "n_seed_rows": int(group["n_planner_seeds"].sum()),
                "mean_mission_success_rate": float(group["mission_success_rate"].mean()),
                "all_observed_seeds_success_rate": float(
                    group["all_observed_seeds_success"].mean()
                ),
                "median_success_wall_seconds": _median(
                    group["median_success_wall_seconds"]
                ),
                "median_success_path_length": _median(
                    group["median_success_path_length"]
                ),
                "mean_logical_collision_checks": _mean(
                    group["logical_collision_checks_mean"]
                ),
                "median_final_nodes": _median(group["final_nodes_median"]),
                "max_final_nodes": float(group["final_nodes_max"].max()),
                "budget_compliant_all": bool(group["budget_compliant_all"].all()),
                "collision_cells_sum": int(group["collision_cells_sum"].sum()),
                "out_of_bounds_cells_sum": int(
                    group["out_of_bounds_cells_sum"].sum()
                ),
                "invalid_segments_sum": int(group["invalid_segments_sum"].sum()),
                "goal_mismatch_count_sum": int(
                    group["goal_mismatch_count_sum"].sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(["budget_value", "algorithm"]).reset_index(
        drop=True
    )


def build_map_summary(algorithm_summary: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    group_columns = [
        "campaign",
        "map_family",
        "map_seed",
        "map_hash",
        "algorithm",
        "budget_value",
        "comparison_scope",
        "budget_scope",
    ]
    for key, group in algorithm_summary.groupby(group_columns, sort=True, dropna=False):
        metadata = dict(zip(group_columns, key))
        rows.append(
            {
                **metadata,
                "n_missions": int(len(group)),
                "n_seed_rows": int(group["n_planner_seeds"].sum()),
                "mean_mission_success_rate": float(group["mission_success_rate"].mean()),
                "all_observed_seeds_success_count": int(
                    group["all_observed_seeds_success"].sum()
                ),
                "all_observed_seeds_success_rate": float(
                    group["all_observed_seeds_success"].mean()
                ),
                "median_success_wall_seconds": _median(
                    group["median_success_wall_seconds"]
                ),
                "median_success_path_length": _median(
                    group["median_success_path_length"]
                ),
                "median_success_min_clearance_cells": _median(
                    group["median_success_min_clearance_cells"]
                ),
                "mean_par2_seconds": float(group["mean_par2_seconds"].mean()),
                "collision_cells_sum": int(group["collision_cells_sum"].sum()),
                "out_of_bounds_cells_sum": int(
                    group["out_of_bounds_cells_sum"].sum()
                ),
                "invalid_segments_sum": int(group["invalid_segments_sum"].sum()),
                "goal_mismatch_count_sum": int(
                    group["goal_mismatch_count_sum"].sum()
                ),
            }
        )
    return pd.DataFrame(rows).sort_values(group_columns).reset_index(drop=True)


def _pairwise_row(pairwise: pd.DataFrame, baseline: str, metric: str) -> pd.Series:
    selected = pairwise[
        pairwise["baseline"].eq(baseline) & pairwise["metric"].eq(metric)
    ]
    if len(selected) != 1:
        raise DataIntegrityError(
            f"Expected one pairwise row for {baseline}/{metric}, observed {len(selected)}"
        )
    return selected.iloc[0]


def build_claim_status(
    pairwise: pd.DataFrame,
    resource: pd.DataFrame,
    config: AnalysisConfig,
) -> pd.DataFrame:
    rows: list[dict[str, object]] = []
    for baseline in CORE_BASELINES:
        comparison = f"{PROPOSED} vs {baseline}"
        robust = _pairwise_row(pairwise, baseline, "robust_3of3_success_difference")
        rows.append(
            {
                "claim": "preregistered_success_noninferiority_5of5",
                "comparison": comparison,
                "campaign": "unseen_core",
                "status": "not_testable",
                "gate_result": "not_testable",
                "reason": (
                    f"frozen protocol requires {config.preregistered_robust_seeds}/"
                    f"{config.preregistered_robust_seeds} robust mission success, but "
                    f"the executed campaign contains {config.expected_core_seeds} planner seeds"
                ),
                "n_maps": int(robust["n_maps"]),
                "n_missions": int(robust["n_missions"]),
                "n_seed_pairs": int(robust["n_seed_pairs"]),
            }
        )
        secondary_pass = float(robust["ci95_low"]) > -0.02
        rows.append(
            {
                "claim": "secondary_robust_3of3_success",
                "comparison": comparison,
                "campaign": "unseen_core",
                "status": "supported" if secondary_pass else "not_proven",
                "gate_result": "pass" if secondary_pass else "fail",
                "reason": (
                    "secondary 3/3 map-by-mission clustered CI clears the -2 pp margin; "
                    "this does not replace the preregistered 5/5 endpoint"
                    if secondary_pass
                    else "secondary 3/3 map-by-mission clustered CI misses the -2 pp margin"
                ),
                "n_maps": int(robust["n_maps"]),
                "n_missions": int(robust["n_missions"]),
                "n_seed_pairs": int(robust["n_seed_pairs"]),
            }
        )

        speed = _pairwise_row(pairwise, baseline, "e2e_wall_improvement_pct")
        par2 = _pairwise_row(pairwise, baseline, "par2_improvement_pct")
        par2_noninferior = float(par2["ci95_low"]) >= -5.0
        speed_pass = (
            float(speed["estimate"]) >= 10.0
            and float(speed["ci95_low"]) > 5.0
            and float(speed["holm_p"]) < config.alpha
            and par2_noninferior
        )
        if speed_pass:
            status = "supported" if baseline == "LE-HG-PRM" else "proven"
            reason = (
                "map-by-mission median gain >=10%, stratified map-cluster lower CI >5%, "
                "Holm p<0.05, and PAR-2 clears the -5% noninferiority bound"
            )
            if baseline == "LE-HG-PRM":
                reason += "; LE-HG-PRM is a contextual per-query rebuilding comparator"
        elif float(speed["estimate"]) >= 10.0:
            status = "supported"
            reason = "speed point threshold is met, but at least one clustered/Holm/PAR-2 gate is not"
        else:
            status = "not_proven"
            reason = "map-by-mission speed point threshold or PAR-2 noninferiority is not met"
        rows.append(
            {
                "claim": "speed_e2e_wall",
                "comparison": comparison,
                "campaign": "unseen_core",
                "status": status,
                "gate_result": "pass" if speed_pass else "fail",
                "reason": reason,
                "n_maps": int(speed["n_maps"]),
                "n_missions": int(speed["n_missions"]),
                "n_seed_pairs": int(speed["n_common_seed_pairs"]),
            }
        )

        path = _pairwise_row(pairwise, baseline, "path_length_improvement_pct")
        path_pass = (
            float(path["estimate"]) >= 0.5
            and float(path["ci95_low"]) > 0.0
            and float(path["holm_p"]) < config.alpha
        )
        rows.append(
            {
                "claim": "unseen_path_generalization",
                "comparison": comparison,
                "campaign": "unseen_core",
                "status": "proven" if path_pass else "not_proven",
                "gate_result": "pass" if path_pass else "fail",
                "reason": (
                    "map-by-mission median path gain clears the 0.5% point, positive lower-CI, and Holm gates"
                    if path_pass
                    else "map-by-mission path effect misses at least one registered gate"
                ),
                "n_maps": int(path["n_maps"]),
                "n_missions": int(path["n_missions"]),
                "n_seed_pairs": int(path["n_common_seed_pairs"]),
            }
        )

        clearance = _pairwise_row(pairwise, baseline, "clearance_difference_cells")
        p05 = _pairwise_row(pairwise, baseline, "clearance_p05_difference_cells")
        safety_zero = all(
            int(clearance.get(column, 0)) == 0
            for column in (
                "collision_cells",
                "out_of_bounds_cells",
                "invalid_segments",
                "goal_mismatch_count",
            )
        )
        clearance_pass = (
            safety_zero
            and float(clearance["ci95_low"]) > -0.25
            and float(p05["ci95_low"]) > -0.25
        )
        rows.append(
            {
                "claim": "safety_clearance_noninferiority",
                "comparison": comparison,
                "campaign": "unseen_core",
                "status": "proven" if clearance_pass else "not_proven",
                "gate_result": "pass" if clearance_pass else "fail",
                "reason": (
                    "zero safety-counter violations and both mission-level clustered clearance CIs clear -0.25 cell"
                    if clearance_pass
                    else "a safety counter or one of the joint clearance lower bounds fails"
                ),
                "n_maps": int(clearance["n_maps"]),
                "n_missions": int(clearance["n_missions"]),
                "n_seed_pairs": int(clearance["n_common_seed_pairs"]),
            }
        )

    resident = resource[
        resource["algorithm"].isin(RESIDENT_ALGORITHMS)
        & resource["comparison_scope"].eq("matched_resident")
    ]
    budget_passes: list[bool] = []
    for budget, group in resident.groupby("budget_value", sort=True):
        complete = set(group["algorithm"]) == set(RESIDENT_ALGORITHMS)
        safe = all(
            int(group[column].sum()) == 0
            for column in (
                "collision_cells_sum",
                "out_of_bounds_cells_sum",
                "invalid_segments_sum",
                "goal_mismatch_count_sum",
            )
        )
        compliant = bool(group["budget_compliant_all"].all()) and bool(
            (group["max_final_nodes"] <= float(budget)).all()
        )
        passed = bool(complete and safe and compliant)
        budget_passes.append(passed)
        rows.append(
            {
                "claim": "resident_node_fairness_budget",
                "comparison": "MIRA-PRM / PRM / PRM*",
                "campaign": "matched_resident",
                "budget_value": float(budget),
                "status": "proven" if passed else "not_proven",
                "gate_result": "pass" if passed else "fail",
                "reason": "mission-aggregated audit of matched resident-node ceiling, safety counters, and raw compliance flags",
                "n_maps": int(group["n_maps"].max()),
                "n_missions": int(group["n_missions"].max()),
                "n_seed_pairs": int(group["n_seed_rows"].max()),
            }
        )
    resident_pass = len(budget_passes) == 3 and all(budget_passes)
    rows.append(
        {
            "claim": "resident_node_fairness",
            "comparison": "MIRA-PRM / PRM / PRM*",
            "campaign": "matched_resident",
            "status": "proven" if resident_pass else "not_proven",
            "gate_result": "pass" if resident_pass else "fail",
            "reason": f"{sum(budget_passes)}/3 registered resident-node budgets pass the narrow R1 audit",
            "n_maps": int(resident["n_maps"].max()),
            "n_missions": int(resident["n_missions"].max()),
            "n_seed_pairs": int(resident["n_seed_rows"].max()),
        }
    )
    rows.append(
        {
            "claim": "resource_fairness",
            "comparison": "MIRA-PRM / PRM / PRM*",
            "campaign": "matched_resident",
            "status": "not_testable",
            "gate_result": "not_testable",
            "reason": "only R1 resident-node matching was executed; matched collision-check and end-to-end-time regimes remain unrun",
            "n_maps": int(resident["n_maps"].max()),
            "n_missions": int(resident["n_missions"].max()),
            "n_seed_pairs": int(resident["n_seed_rows"].max()),
        }
    )
    rows.append(
        {
            "claim": "overall_confirmation",
            "comparison": "MIRA-PRM vs all registered baselines",
            "campaign": "unseen_core + matched_resident",
            "status": "not_proven",
            "gate_result": "fail",
            "reason": "preregistered 5/5 success is not testable, full resource fairness is unrun, and the registered path gate is not cleared",
            "n_maps": 12,
            "n_missions": 48,
            "n_seed_pairs": 144,
        }
    )
    return pd.DataFrame(rows)


def build_manuscript_table(
    pairwise: pd.DataFrame, claims: pd.DataFrame
) -> pd.DataFrame:
    claim_for_metric = {
        "success_rate_difference": "secondary_robust_3of3_success",
        "robust_3of3_success_difference": "secondary_robust_3of3_success",
        "e2e_wall_improvement_pct": "speed_e2e_wall",
        "par2_improvement_pct": "speed_e2e_wall",
        "path_length_improvement_pct": "unseen_path_generalization",
        "clearance_difference_cells": "safety_clearance_noninferiority",
        "clearance_p05_difference_cells": "safety_clearance_noninferiority",
    }
    status_lookup = {
        (row["comparison"], row["claim"]): row["status"]
        for _, row in claims.iterrows()
    }
    columns = [
        "comparison",
        "baseline",
        "metric",
        "estimate",
        "ci95_low",
        "ci95_high",
        "holm_p",
        "n_missions",
        "n_maps",
        "n_common_seed_pairs",
        "analysis_population",
    ]
    output = pairwise[columns].copy()
    output["claim_status"] = [
        status_lookup.get(
            (row["comparison"], claim_for_metric[row["metric"]]), "not_testable"
        )
        for _, row in output.iterrows()
    ]
    output["positive_direction"] = "positive favors MIRA-PRM"
    return output


def analyze_frame(
    raw: pd.DataFrame, config: AnalysisConfig | None = None
) -> dict[str, object]:
    config = config or AnalysisConfig()
    if config.n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100")
    frame, preflight_summary = preflight(raw)
    _validate_mission_structure(frame, config)
    algorithm_summary = build_algorithm_mission_summary(frame, config)
    mission_effects = build_pairwise_mission_effects(frame, config)
    pairwise = analyse_pairwise_results(mission_effects, config)
    sensitivity = analyse_strict_3of3_sensitivity(mission_effects, config)
    resource = build_resource_budget_summary(algorithm_summary)
    map_summary = build_map_summary(algorithm_summary)
    claims = build_claim_status(pairwise, resource, config)
    manuscript_table = build_manuscript_table(pairwise, claims)
    return {
        "validated_frame": frame,
        "preflight": preflight_summary,
        "algorithm_mission_summary": algorithm_summary,
        "pairwise_mission_effects": mission_effects,
        "pairwise_results": pairwise,
        "sensitivity_strict_3of3_results": sensitivity,
        "claim_status": claims,
        "map_summary": map_summary,
        "resource_budget_summary": resource,
        "Table4_map_mission_results": manuscript_table,
    }


def _json_safe(value: object) -> object:
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating,)):
        return None if not np.isfinite(value) else float(value)
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def _readme_text(raw_sha256: str) -> str:
    return f"""# Frozen Holdout: Map-by-Mission Analysis

This directory contains the mission-level analysis of the separate frozen
holdout. It does not modify `../raw.csv` or `../raw.jsonl`.

## Analysis unit and pairing

1. Pair identical planner seeds within each map-by-mission and baseline.
2. Aggregate continuous paired effects by the within-mission median.
3. Compute paper-facing point estimates from the mission-level table.
4. Resample complete maps within topology family, carrying all missions from
   each sampled map.
5. Apply one randomization sign per map and Holm adjustment within each
   registered metric family.

The core comparison table contains 144 rows: 48 paired map-by-mission units
for each of PRM, PRM*, and LE-HG-PRM versus MIRA-PRM.

`sensitivity_strict_3of3_results.csv` restricts continuous comparisons to
missions for which both algorithms succeeded on all three observed seeds. It
is a secondary sensitivity analysis and does not replace the registered claim
gates.

## Seed-count limitation

The executed unseen-core campaign contains 3 planner seeds per map-by-mission,
whereas the frozen protocol defines robust mission success as 5/5. Therefore
the preregistered robust-success endpoint is `not_testable`; the explicit 3/3
result is secondary.

## Raw source

- raw SHA-256: `{raw_sha256}`;
- raw rows: 864;
- unseen core: 48 map-by-mission units, 3 seeds, 4 algorithms;
- resource campaign: 12 map-by-mission units, 2 seeds, 3 budgets, 4 algorithms.

See `analysis_summary.json` for the complete inferential specification and
claim status.
"""


def _manuscript_notes(pairwise: pd.DataFrame, claims: pd.DataFrame) -> str:
    lines = [
        "# Manuscript Interpretation Notes for the Map-by-Mission Analysis",
        "",
        "These estimates use map-by-mission aggregation and map-cluster inference.",
        "The raw 864-row dataset is unchanged.",
        "",
        "## Table 4 values",
        "",
        "| Baseline | Metric | Estimate | 95% CI | Holm p | Missions | Maps |",
        "|---|---|---:|---:|---:|---:|---:|",
    ]
    metrics = [
        "success_rate_difference",
        "robust_3of3_success_difference",
        "e2e_wall_improvement_pct",
        "par2_improvement_pct",
        "path_length_improvement_pct",
        "clearance_difference_cells",
        "clearance_p05_difference_cells",
    ]
    for baseline in CORE_BASELINES:
        for metric in metrics:
            row = _pairwise_row(pairwise, baseline, metric)
            lines.append(
                f"| {baseline} | {metric} | {float(row['estimate']):+.4f} | "
                f"[{float(row['ci95_low']):+.4f}, {float(row['ci95_high']):+.4f}] | "
                f"{float(row['holm_p']):.6g} | {int(row['n_missions'])} | {int(row['n_maps'])} |"
            )
    overall = claims[claims["claim"].eq("overall_confirmation")].iloc[0]
    lines.extend(
        [
            "",
            "## Reporting requirements",
            "",
            "- Replace seed-pair `n` with map-by-mission `n`; retain common seed-pair counts as a separate audit column.",
            "- Describe 3/3 robust success as a secondary protocol-deviation analysis; the preregistered 5/5 endpoint is not testable.",
            "- State that bootstrap resamples complete maps within topology family and carries all missions.",
            "- Describe LE-HG-PRM as a contextual per-query rebuilding comparator.",
            "- Keep the overall confirmation conclusion as `not proven`.",
            "",
            f"Overall status: **{overall['status']}** — {overall['reason']}",
            "",
        ]
    )
    return "\n".join(lines)


def write_analysis(
    result: dict[str, object],
    raw_csv: Path,
    output_dir: Path,
    config: AnalysisConfig,
) -> dict[str, Path]:
    output_dir.mkdir(parents=True, exist_ok=True)
    table_names = (
        "algorithm_mission_summary",
        "pairwise_mission_effects",
        "pairwise_results",
        "sensitivity_strict_3of3_results",
        "claim_status",
        "map_summary",
        "resource_budget_summary",
        "Table4_map_mission_results",
    )
    paths: dict[str, Path] = {}
    for name in table_names:
        path = output_dir / f"{name}.csv"
        table = result[name]
        assert isinstance(table, pd.DataFrame)
        table.to_csv(path, index=False, float_format="%.12g", lineterminator="\n")
        paths[name] = path

    raw_hash = _sha256(raw_csv)
    readme_path = output_dir / "README.md"
    readme_path.write_text(_readme_text(raw_hash), encoding="utf-8", newline="\n")
    paths["README"] = readme_path
    notes_path = output_dir / "MANUSCRIPT_UPDATES_REQUIRED.md"
    notes_path.write_text(
        _manuscript_notes(result["pairwise_results"], result["claim_status"]),
        encoding="utf-8",
        newline="\n",
    )
    paths["MANUSCRIPT_UPDATES_REQUIRED"] = notes_path

    claims = result["claim_status"]
    assert isinstance(claims, pd.DataFrame)
    summary = {
        "analysis_schema": "confirmation_statistics_map_mission_map_mission",
        "analysis_revision": "map-mission-inference-alignment",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "raw_csv": "results/exp9_confirmation/confirmation/raw.csv",
        "raw_sha256": raw_hash,
        "raw_rows": int(len(result["validated_frame"])),
        "preflight": result["preflight"],
        "paired_unit": "campaign/map/mission/mission_seed/route/budget/baseline after within-mission planner-seed aggregation",
        "independent_cluster": "map_hash",
        "bootstrap": {
            "unit": "complete map cluster",
            "stratification": "map_family",
            "resamples": config.n_bootstrap,
            "seed": config.seed,
            "confidence": 0.95,
            "statistic_recomputed_each_resample": True,
        },
        "continuous_estimand": "median of map-by-mission medians of exactly seed-paired common-success effects",
        "success_estimands": {
            "mission_success_rate": "mean difference of within-mission planner-seed success proportions",
            "secondary_robust": f"all {config.expected_core_seeds}/{config.expected_core_seeds} observed seeds succeed",
            "preregistered_robust": f"all {config.preregistered_robust_seeds}/{config.preregistered_robust_seeds} seeds succeed; not testable in the executed data",
        },
        "par2_estimand": "ratio of aggregate mission-level mean penalised seconds; each failed seed receives 2*frozen timeout",
        "continuous_test": "two-sided paired sign-flip with one sign per map and the paper-facing statistic recomputed",
        "robust_success_test": "two-sided paired sign-flip with one sign per map; exact paired McNemar retained only as an unclustered sensitivity analysis",
        "multiplicity": "Holm within metric family; minimum and p05 clearance share one joint family",
        "gates": {
            "speed": "mission-level median >=10%, stratified map-cluster CI lower >5%, Holm p<.05, PAR-2 improvement CI lower >=-5%",
            "path": "mission-level median >=0.5%, stratified map-cluster CI lower >0, Holm p<.05",
            "clearance": "zero safety counters and both mission-level clearance CI lower bounds >-0.25 cell",
            "success": "preregistered 5/5 endpoint not testable; 3/3 retained as secondary",
        },
        "protocol_deviations": [
            {
                "item": "robust mission success seed count",
                "frozen_protocol": config.preregistered_robust_seeds,
                "executed": config.expected_core_seeds,
                "consequence": "preregistered success noninferiority is not testable; 3/3 is secondary",
            },
            {
                "item": "resource regimes",
                "frozen_protocol": "R1/R2/R3",
                "executed": "R1 resident-node matching only",
                "consequence": "full resource-fairness claim is not testable",
            },
        ],
        "overall_claim_status": claims.loc[
            claims["claim"].eq("overall_confirmation"), "status"
        ].iloc[0],
        "outputs": {
            path.name: {"sha256": _sha256(path), "bytes": path.stat().st_size}
            for path in paths.values()
        },
    }
    summary_path = output_dir / "analysis_summary.json"
    summary_path.write_text(
        json.dumps(_json_safe(summary), indent=2, sort_keys=True) + "\n",
        encoding="utf-8",
        newline="\n",
    )
    paths["analysis_summary"] = summary_path

    sums_path = output_dir / "SHA256SUMS.txt"
    sums_path.write_text(
        "".join(
            f"{_sha256(path)}  {path.name}\n"
            for path in sorted(paths.values(), key=lambda item: item.name)
        ),
        encoding="utf-8",
        newline="\n",
    )
    paths["SHA256SUMS"] = sums_path
    return paths


def _build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=Path(
            "results/exp9_confirmation/confirmation/raw.csv"
        ),
    )
    parser.add_argument(
        "--output",
        type=Path,
        default=Path(
            "results/exp9_confirmation/confirmation/analysis_map_mission"
        ),
    )
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260827)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="use 500 bootstrap replicates for pipeline tests; never use for paper outputs",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    config = AnalysisConfig(
        n_bootstrap=500 if args.smoke else args.bootstrap,
        seed=args.seed,
    )
    raw = pd.read_csv(args.raw)
    result = analyze_frame(raw, config)
    paths = write_analysis(result, args.raw, args.output, config)
    print(
        json.dumps(
            {
                "analysis_schema": "confirmation_statistics_map_mission_map_mission",
                "raw_rows": len(raw),
                "algorithm_mission_rows": len(result["algorithm_mission_summary"]),
                "pairwise_mission_rows": len(result["pairwise_mission_effects"]),
                "overall_status": result["claim_status"].loc[
                    result["claim_status"]["claim"].eq("overall_confirmation"),
                    "status",
                ].iloc[0],
                "outputs": {name: str(path) for name, path in paths.items()},
            },
            indent=2,
        )
    )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
