"""Strict, preregistered analysis for the  confirmation campaign.

The module deliberately fails closed.  A broken schema, duplicate unit, missing
algorithm mate, incomplete timing record, or provenance mismatch raises
``DataIntegrityError`` before any paper-facing table is written.  Algorithmic
failures are different: they remain valid rows (``row_status == 'ok'`` and
``validated_success == False``) and enter success and PAR-2 analyses.

Default inference uses a 20,000-resample map-cluster bootstrap.  Continuous
paired tests are two-sided sign-flip permutation tests on map-level paired
effects; success additionally uses exact paired McNemar.  Holm adjustment is
performed within each metric family.  No gate failure is relabelled as proof.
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


PROPOSED = "MIRA-PRM"
UNSEEN_BASELINES = ("PRM", "PRM*", "LE-HG-PRM")
UNSEEN_ALGORITHMS = frozenset((PROPOSED, *UNSEEN_BASELINES))
RESIDENT_ALGORITHMS = frozenset((PROPOSED, "PRM", "PRM*"))
PAIR_KEY = (
    "campaign",
    "map_family",
    "map_seed",
    "map_hash",
    "mission_id",
    "mission_seed",
    "planner_seed",
    "route_hash",
    "budget_value",
    "budget_scope",
    "comparison_scope",
)
# Unseen algorithms run the identical frozen map/mission/seed/budget unit, but
# LE-HG-PRM truthfully declares a different resource scope because it rebuilds
# per-query context.  It remains a performance comparator, while only the
# matched-ceiling scope may support the resource-fairness claim.
UNSEEN_PAIR_KEY = (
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
TASK_KEY = (*PAIR_KEY, "algorithm")
MIN_BOOTSTRAP_MAPS = 5

REQUIRED_COLUMNS = frozenset(
    {
        "row_status",
        "campaign",
        "mode",
        "map_family",
        "map_seed",
        "map_hash",
        "mission_id",
        "mission_seed",
        "planner_seed",
        "route_hash",
        "algorithm",
        "success",
        "validated_success",
        "timing_schema",
        "timing_complete",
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
        "budget_scope",
        "comparison_scope",
        "budget_compliant",
        "contextual_only",
        "timeout_seconds",
        "timed_out",
        "source_tree_hash",
        "config_hash",
        "study_manifest_hash",
        "unit_key",
    }
)


class DataIntegrityError(ValueError):
    """Raised when raw data cannot support an auditable paired analysis."""


@dataclass(frozen=True)
class AnalysisConfig:
    n_bootstrap: int = 20_000
    seed: int = 20260827
    alpha: float = 0.05


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    """Holm step-down family-wise correction, preserving missing values."""

    p = np.asarray(p_values, dtype=float)
    adjusted = np.full(p.shape, np.nan, dtype=float)
    valid_locations = np.flatnonzero(np.isfinite(p))
    if not len(valid_locations):
        return adjusted
    order_within_valid = np.argsort(p[valid_locations], kind="mergesort")
    locations = valid_locations[order_within_valid]
    ranked = p[locations]
    multipliers = np.arange(len(ranked), 0, -1, dtype=float)
    corrected = np.minimum(1.0, np.maximum.accumulate(ranked * multipliers))
    adjusted[locations] = corrected
    return adjusted


def _parse_bool(series: pd.Series, name: str) -> pd.Series:
    mapping = {
        True: True,
        False: False,
        1: True,
        0: False,
        "1": True,
        "0": False,
        "true": True,
        "false": False,
        "True": True,
        "False": False,
        "TRUE": True,
        "FALSE": False,
    }
    values = series.map(mapping)
    if values.isna().any():
        examples = series[values.isna()].astype(str).unique()[:5].tolist()
        raise DataIntegrityError(f"{name} has non-boolean values: {examples}")
    return values.astype(bool)


def _numeric(frame: pd.DataFrame, columns: Iterable[str]) -> None:
    for column in columns:
        converted = pd.to_numeric(frame[column], errors="coerce")
        if converted.isna().any():
            raise DataIntegrityError(f"{column} contains missing/non-numeric values")
        frame[column] = converted


def _normalise_budget(frame: pd.DataFrame) -> pd.DataFrame:
    result = frame.copy()
    # The runner freezes a numeric budget for both campaigns.  Keeping this
    # helper separate also makes groupby behaviour explicit if a future
    # protocol intentionally uses a null sentinel.
    result["budget_value"] = pd.to_numeric(result["budget_value"], errors="coerce")
    if result["budget_value"].isna().any():
        raise DataIntegrityError("budget_value must be numeric on every evidence row")
    return result


def _validate_pair_sets(frame: pd.DataFrame) -> dict[str, int]:
    evidence = frame[
        (frame["campaign"] == "unseen_core") | ~frame["contextual_only"]
    ].copy()
    unknown = evidence[~evidence["campaign"].isin(["unseen_core", "matched_resident"])]
    if len(unknown):
        values = sorted(unknown["campaign"].astype(str).unique().tolist())
        raise DataIntegrityError(f"unknown non-contextual campaign(s): {values}")

    counts: dict[str, int] = {}
    for campaign, expected, pair_key in (
        ("unseen_core", UNSEEN_ALGORITHMS, UNSEEN_PAIR_KEY),
        ("matched_resident", RESIDENT_ALGORITHMS, PAIR_KEY),
    ):
        subset = evidence[evidence["campaign"] == campaign]
        if campaign == "unseen_core":
            resident = subset[subset["algorithm"].isin(RESIDENT_ALGORITHMS)]
            le_hg = subset[subset["algorithm"] == "LE-HG-PRM"]
            resident_valid = (
                ~resident["contextual_only"]
                & (resident["comparison_scope"] == "core_unseen_matched_ceiling")
            )
            le_hg_valid = (
                le_hg["contextual_only"]
                & (le_hg["comparison_scope"] == "core_unseen_context")
            )
            if not resident_valid.all() or not le_hg_valid.all():
                raise DataIntegrityError(
                    "unseen_core scope mismatch: MIRA/PRM/PRM* must be matched-ceiling; "
                    "LE-HG-PRM must be contextual-only"
                )
        if campaign == "matched_resident":
            bad_scope = subset[subset["comparison_scope"] != "matched_resident"]
            if len(bad_scope):
                raise DataIntegrityError(
                    "non-contextual matched_resident rows must use comparison_scope=matched_resident"
                )
        counts[campaign] = int(len(subset))
        if not len(subset):
            continue
        for key, group in subset.groupby(list(pair_key), dropna=False, sort=False):
            algorithms = frozenset(group["algorithm"].astype(str))
            if algorithms != expected or len(group) != len(expected):
                key_text = dict(zip(pair_key, key if isinstance(key, tuple) else (key,)))
                raise DataIntegrityError(
                    f"incomplete/extra algorithm pairing for {key_text}: "
                    f"expected={sorted(expected)}, observed={sorted(algorithms)}"
                )

    contextual = frame[frame["contextual_only"]]
    if len(contextual):
        valid_unseen = (
            (contextual["campaign"] == "unseen_core")
            & (contextual["algorithm"] == "LE-HG-PRM")
            & (contextual["comparison_scope"] == "core_unseen_context")
        )
        valid_resource = (
            (contextual["campaign"] == "matched_resident")
            & (contextual["algorithm"] == "LE-HG-PRM")
            & (contextual["comparison_scope"] == "per_query_context")
        )
        if not (valid_unseen | valid_resource).all():
            raise DataIntegrityError(
                "contextual-only rows must be an explicitly scoped LE-HG-PRM comparator"
            )
    return counts


def preflight(raw: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Validate schema, provenance, timing, and exact algorithm pairing."""

    missing = sorted(REQUIRED_COLUMNS.difference(raw.columns))
    if missing:
        raise DataIntegrityError(f"missing required columns: {missing}")
    if raw.empty:
        raise DataIntegrityError("raw data is empty")

    frame = _normalise_budget(raw)
    aliases = json.loads((Path(__file__).resolve().parent / "provenance" / "schema_aliases.json").read_text())
    for column, mapping in aliases.items():
        frame[column] = frame[column].replace(mapping)
    for column in (
        "success",
        "validated_success",
        "timing_complete",
        "budget_compliant",
        "contextual_only",
        "timed_out",
    ):
        frame[column] = _parse_bool(frame[column], column)

    if not (frame["row_status"].astype(str) == "ok").all():
        bad = frame.loc[frame["row_status"].astype(str) != "ok", "row_status"].value_counts()
        raise DataIntegrityError(f"runner/system error rows present: {bad.to_dict()}")

    numeric = (
        "map_seed",
        "mission_id",
        "mission_seed",
        "planner_seed",
        "total_planning_time",
        "setup_time",
        "query_time",
        "total_planning_cpu_time",
        "collision_cells",
        "out_of_bounds_cells",
        "invalid_segments",
        "goal_mismatch_count",
        "clearance_cells_checked",
        "final_nodes",
        "graph_edges",
        "collision_checks",
        "logical_collision_checks",
        "timeout_seconds",
    )
    _numeric(frame, numeric)
    if (frame["total_planning_time"] <= 0).any():
        raise DataIntegrityError("total_planning_time must be finite and > 0 for every outcome")
    if (frame["timeout_seconds"] <= 0).any():
        raise DataIntegrityError("timeout_seconds must be finite and > 0")
    nonnegative = (
        "setup_time",
        "query_time",
        "total_planning_cpu_time",
        "collision_cells",
        "out_of_bounds_cells",
        "invalid_segments",
        "goal_mismatch_count",
        "clearance_cells_checked",
        "final_nodes",
        "graph_edges",
        "collision_checks",
        "logical_collision_checks",
    )
    if any((frame[column] < 0).any() for column in nonnegative):
        raise DataIntegrityError("time/resource/safety counters cannot be negative")
    if (frame["logical_collision_checks"] < frame["collision_checks"]).any():
        raise DataIntegrityError("logical_collision_checks cannot be below physical collision_checks")

    if not (frame["timing_schema"].astype(str) == "external_dual_clock").all():
        raise DataIntegrityError("all rows must use timing_schema=external_dual_clock")
    if not frame["timing_complete"].all():
        raise DataIntegrityError("timing_complete is false on one or more rows")
    timing_sum = frame["setup_time"] + frame["query_time"]
    tolerance = np.maximum(1e-9, 1e-6 * frame["total_planning_time"].abs())
    if (np.abs(frame["total_planning_time"] - timing_sum) > tolerance).any():
        raise DataIntegrityError("total_planning_time != setup_time + query_time")

    if not (frame["success"] == frame["validated_success"]).all():
        raise DataIntegrityError("success and validated_success disagree")
    if (frame["success"] & frame["timed_out"]).any():
        raise DataIntegrityError("a timed-out row cannot be a validated success")
    expected_timeout = frame["total_planning_time"] > frame["timeout_seconds"]
    if not (frame["timed_out"] == expected_timeout).all():
        raise DataIntegrityError("timed_out must equal total_planning_time > frozen timeout_seconds")

    successful = frame["validated_success"]
    for column in (
        "total_path_length",
        "mission_min_clearance",
        "mean_clearance_p05",
    ):
        values = pd.to_numeric(frame.loc[successful, column], errors="coerce")
        if values.isna().any() or not np.isfinite(values).all():
            raise DataIntegrityError(f"successful rows require finite {column}")
        frame.loc[successful, column] = values
    if (pd.to_numeric(frame.loc[successful, "total_path_length"]) <= 0).any():
        raise DataIntegrityError("successful paths require total_path_length > 0")
    if (pd.to_numeric(frame.loc[successful, "mission_min_clearance"]) < 0).any():
        raise DataIntegrityError("mission_min_clearance cannot be negative")
    if (pd.to_numeric(frame.loc[successful, "mean_clearance_p05"]) < 0).any():
        raise DataIntegrityError("mean_clearance_p05 cannot be negative")
    if (frame.loc[successful, "clearance_cells_checked"] <= 0).any():
        raise DataIntegrityError("successful rows require clearance_cells_checked > 0")
    if not frame.loc[successful, "clearance_schema"].astype(str).eq(
        "full_segment_supercover_edt"
    ).all():
        raise DataIntegrityError(
            "successful rows require the full-segment supercover clearance schema"
        )

    if frame[list(TASK_KEY)].duplicated().any():
        duplicate = frame.loc[frame[list(TASK_KEY)].duplicated(False), list(TASK_KEY)].head(2)
        raise DataIntegrityError(f"duplicate task keys: {duplicate.to_dict('records')}")
    if frame["unit_key"].astype(str).duplicated().any():
        raise DataIntegrityError("unit_key is not unique")
    for provenance in ("source_tree_hash", "config_hash", "study_manifest_hash"):
        values = frame[provenance].dropna().astype(str)
        if values.nunique() != 1 or not len(values.iloc[0]):
            raise DataIntegrityError(f"{provenance} must be one non-empty frozen value")

    # A timeout is a protocol constant within a comparison scope/budget.
    timeout_groups = frame.groupby(
        ["campaign", "budget_value", "budget_scope", "comparison_scope"], dropna=False
    )["timeout_seconds"].nunique()
    if (timeout_groups != 1).any():
        raise DataIntegrityError("timeout_seconds varies within a frozen comparison stratum")

    campaign_rows = _validate_pair_sets(frame)
    evidence = frame[
        (frame["campaign"] == "unseen_core") | ~frame["contextual_only"]
    ]
    diagnostics = {
        "raw_rows": int(len(frame)),
        "evidence_rows": int(len(evidence)),
        "contextual_rows": int(frame["contextual_only"].sum()),
        "contextual_rows_excluded_from_resource_fairness": int(
            frame["contextual_only"].sum()
        ),
        "maps": int(evidence["map_hash"].nunique()),
        "missions": int(evidence[["map_hash", "mission_id", "mission_seed"]].drop_duplicates().shape[0]),
        "planner_seed_units": int(evidence[list(PAIR_KEY)].drop_duplicates().shape[0]),
        "campaign_rows": campaign_rows,
        "exact_pairing": True,
        "timing_complete": True,
        "provenance_frozen": True,
    }
    return frame, diagnostics


def _paired(
    frame: pd.DataFrame,
    baseline: str,
    pair_key: Sequence[str] = PAIR_KEY,
) -> pd.DataFrame:
    columns = list(pair_key) + [
        "validated_success",
        "total_planning_time",
        "total_path_length",
        "mission_min_clearance",
        "mean_clearance_p05",
        "collision_cells",
        "out_of_bounds_cells",
        "invalid_segments",
        "goal_mismatch_count",
        "clearance_cells_checked",
        "timeout_seconds",
        "budget_compliant",
        "final_nodes",
    ]
    left = frame[frame["algorithm"] == PROPOSED][columns].copy()
    right = frame[frame["algorithm"] == baseline][columns].copy()
    pairs = left.merge(right, on=list(pair_key), how="inner", suffixes=("_mira", "_baseline"))
    return pairs


def _map_effects(pairs: pd.DataFrame, effects: np.ndarray, reducer: str = "mean") -> np.ndarray:
    work = pd.DataFrame({"map_hash": pairs["map_hash"].astype(str), "effect": effects})
    work = work[np.isfinite(work["effect"])]
    if reducer == "median":
        values = work.groupby("map_hash", sort=True)["effect"].median()
    else:
        values = work.groupby("map_hash", sort=True)["effect"].mean()
    return values.to_numpy(dtype=float)


def cluster_bootstrap_ci(
    map_effects: Sequence[float],
    n_resamples: int,
    seed: int,
    reducer: str = "mean",
) -> tuple[float, float]:
    values = np.asarray(map_effects, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    sampled = values[rng.integers(0, len(values), size=(n_resamples, len(values)))]
    statistics = np.median(sampled, axis=1) if reducer == "median" else np.mean(sampled, axis=1)
    return float(np.quantile(statistics, 0.025)), float(np.quantile(statistics, 0.975))


def paired_signflip_p(map_effects: Sequence[float], seed: int, n_random: int = 20_000) -> float:
    """Two-sided paired randomisation test with maps as independent clusters."""

    values = np.asarray(map_effects, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return float("nan")
    observed = abs(float(values.mean()))
    if np.allclose(values, 0.0):
        return 1.0
    if len(values) <= 18:
        signs = np.asarray(list(itertools.product((-1.0, 1.0), repeat=len(values))))
        statistics = np.abs((signs * values).mean(axis=1))
        return float(np.mean(statistics >= observed - 1e-15))
    rng = np.random.default_rng(seed)
    signs = rng.choice((-1.0, 1.0), size=(n_random, len(values)))
    statistics = np.abs((signs * values).mean(axis=1))
    return float((1 + np.sum(statistics >= observed - 1e-15)) / (n_random + 1))


def _mcnemar(x: np.ndarray, y: np.ndarray) -> tuple[int, int, int, float]:
    proposed_only = int(np.sum(x & ~y))
    baseline_only = int(np.sum(~x & y))
    discordant = proposed_only + baseline_only
    if discordant:
        smaller = min(proposed_only, baseline_only)
        # Log-sum-exp keeps the exact-binomial tail numerically stable even
        # when a paper campaign contains thousands of discordant units.
        log_terms = np.asarray(
            [
                math.lgamma(discordant + 1)
                - math.lgamma(k + 1)
                - math.lgamma(discordant - k + 1)
                - discordant * math.log(2.0)
                for k in range(smaller + 1)
            ],
            dtype=float,
        )
        maximum = float(log_terms.max())
        lower_tail = math.exp(maximum) * float(np.exp(log_terms - maximum).sum())
        p = float(min(1.0, 2.0 * lower_tail))
    else:
        p = 1.0
    return proposed_only, baseline_only, discordant, p


def _continuous_row(
    pairs: pd.DataFrame,
    baseline: str,
    metric: str,
    effects: np.ndarray,
    config: AnalysisConfig,
    analysis_population: str,
    cluster_reducer: str = "mean",
) -> dict:
    finite = np.isfinite(effects)
    used = pairs.loc[finite].copy()
    effects = np.asarray(effects, dtype=float)[finite]
    map_values = _map_effects(used, effects, reducer=cluster_reducer)
    ci_low, ci_high = cluster_bootstrap_ci(
        map_values,
        config.n_bootstrap,
        config.seed + sum(map(ord, baseline + metric)),
        reducer=cluster_reducer,
    )
    estimate: Callable[[np.ndarray], float] = np.median if cluster_reducer == "median" else np.mean
    return {
        "campaign": "unseen_core",
        "budget_value": float(used["budget_value"].iloc[0]) if len(used) else np.nan,
        "comparison": f"{PROPOSED} vs {baseline}",
        "baseline": baseline,
        "metric": metric,
        "analysis_population": analysis_population,
        "n_pairs": int(len(used)),
        "n_maps": int(len(map_values)),
        "estimate": float(estimate(effects)) if len(effects) else np.nan,
        "mean_effect": float(np.mean(effects)) if len(effects) else np.nan,
        "median_effect": float(np.median(effects)) if len(effects) else np.nan,
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "test": "two-sided map-cluster sign-flip permutation",
        "test_p": paired_signflip_p(
            map_values, config.seed + sum(map(ord, metric + baseline)), config.n_bootstrap
        ),
        "holm_p": np.nan,
        "test_family": metric,
    }


def _par2_ratio_row(
    pairs: pd.DataFrame,
    baseline: str,
    par2_mira: np.ndarray,
    par2_baseline: np.ndarray,
    config: AnalysisConfig,
) -> dict:
    """Compare PAR-2 using a ratio of aggregate mean penalised seconds.

    PAR-2 is a mean penalised runtime, not a mean of unit-wise percentages.
    The latter is denominator-unstable when a successful baseline takes only
    milliseconds while the proposed planner receives a failure penalty.  For
    inference, maps are resampled as intact clusters and the ratio of the two
    aggregate means is recomputed in every bootstrap replicate.
    """

    par2_mira = np.asarray(par2_mira, dtype=float)
    par2_baseline = np.asarray(par2_baseline, dtype=float)
    finite = np.isfinite(par2_mira) & np.isfinite(par2_baseline)
    used = pairs.loc[finite].copy()
    par2_mira = par2_mira[finite]
    par2_baseline = par2_baseline[finite]

    map_table = pd.DataFrame(
        {
            "map_hash": used["map_hash"].astype(str).to_numpy(),
            "par2_mira": par2_mira,
            "par2_baseline": par2_baseline,
        }
    ).groupby("map_hash", sort=True)[["par2_mira", "par2_baseline"]].mean()

    mean_mira = float(np.mean(par2_mira)) if len(par2_mira) else float("nan")
    mean_baseline = (
        float(np.mean(par2_baseline)) if len(par2_baseline) else float("nan")
    )
    improvement = (
        float((mean_baseline - mean_mira) / mean_baseline * 100.0)
        if np.isfinite(mean_baseline) and mean_baseline > 0.0
        else float("nan")
    )

    if len(map_table) >= 2:
        map_mira = map_table["par2_mira"].to_numpy(dtype=float)
        map_baseline = map_table["par2_baseline"].to_numpy(dtype=float)
        rng = np.random.default_rng(
            config.seed + sum(map(ord, baseline + "par2_improvement_pct"))
        )
        indices = rng.integers(
            0, len(map_table), size=(config.n_bootstrap, len(map_table))
        )
        sampled_mira = map_mira[indices].mean(axis=1)
        sampled_baseline = map_baseline[indices].mean(axis=1)
        bootstrap_ratios = (
            (sampled_baseline - sampled_mira) / sampled_baseline * 100.0
        )
        ci_low, ci_high = (
            float(np.quantile(bootstrap_ratios, 0.025)),
            float(np.quantile(bootstrap_ratios, 0.975)),
        )
        map_ratio = (map_baseline - map_mira) / map_baseline * 100.0
        map_absolute_difference = map_baseline - map_mira
    else:
        ci_low = ci_high = float("nan")
        map_ratio = np.asarray([], dtype=float)
        map_absolute_difference = np.asarray([], dtype=float)

    return {
        "campaign": "unseen_core",
        "budget_value": float(used["budget_value"].iloc[0]) if len(used) else np.nan,
        "comparison": f"{PROPOSED} vs {baseline}",
        "baseline": baseline,
        "metric": "par2_improvement_pct",
        "analysis_population": (
            "all exactly paired outcomes; PAR-2 seconds use failure penalty=2*frozen timeout; "
            "effect is ratio of aggregate means"
        ),
        "n_pairs": int(len(used)),
        "n_maps": int(len(map_table)),
        "estimate": improvement,
        "mean_effect": improvement,
        "median_effect": (
            float(np.median(map_ratio)) if len(map_ratio) else float("nan")
        ),
        "ci95_low": ci_low,
        "ci95_high": ci_high,
        "mean_par2_mira_seconds": mean_mira,
        "mean_par2_baseline_seconds": mean_baseline,
        "mean_par2_difference_seconds": (
            mean_baseline - mean_mira
            if np.isfinite(mean_mira) and np.isfinite(mean_baseline)
            else float("nan")
        ),
        "test": "two-sided map-cluster sign-flip on mean PAR-2 seconds",
        "test_p": paired_signflip_p(
            map_absolute_difference,
            config.seed + sum(map(ord, "par2_improvement_pct" + baseline)),
            config.n_bootstrap,
        ),
        "holm_p": np.nan,
        "test_family": "par2_improvement_pct",
    }


def _analyse_unseen(frame: pd.DataFrame, config: AnalysisConfig) -> pd.DataFrame:
    unseen = frame[frame["campaign"] == "unseen_core"]
    rows: list[dict] = []
    for baseline in UNSEEN_BASELINES:
        pairs = _paired(unseen, baseline, UNSEEN_PAIR_KEY)
        x_success = pairs["validated_success_mira"].to_numpy(dtype=bool)
        y_success = pairs["validated_success_baseline"].to_numpy(dtype=bool)

        success_effect = x_success.astype(float) - y_success.astype(float)
        map_success = _map_effects(pairs, success_effect)
        success_ci = cluster_bootstrap_ci(
            map_success, config.n_bootstrap, config.seed + sum(map(ord, baseline + "success"))
        )
        po, bo, discordant, mcnemar_p = _mcnemar(x_success, y_success)
        rows.append(
            {
                "campaign": "unseen_core",
                "budget_value": float(pairs["budget_value"].iloc[0]),
                "comparison": f"{PROPOSED} vs {baseline}",
                "baseline": baseline,
                "metric": "success_rate_difference",
                "analysis_population": "all exactly paired mission/seed outcomes",
                "n_pairs": int(len(pairs)),
                "n_maps": int(len(map_success)),
                "estimate": float(np.mean(success_effect)),
                "mean_effect": float(np.mean(success_effect)),
                "median_effect": float(np.median(success_effect)),
                "ci95_low": success_ci[0],
                "ci95_high": success_ci[1],
                "test": "exact paired McNemar",
                "test_p": mcnemar_p,
                "holm_p": np.nan,
                "test_family": "success_rate_difference",
                "proposed_only_success": po,
                "baseline_only_success": bo,
                "discordant_pairs": discordant,
            }
        )

        common = pairs[x_success & y_success].copy()
        speed_effect = (
            (common["total_planning_time_baseline"].to_numpy(float)
             - common["total_planning_time_mira"].to_numpy(float))
            / common["total_planning_time_baseline"].to_numpy(float)
            * 100.0
        )
        rows.append(
            _continuous_row(
                common,
                baseline,
                "e2e_wall_improvement_pct",
                speed_effect,
                config,
                "common-success; setup through final executable path; evaluation excluded",
                cluster_reducer="median",
            )
        )

        par2_mira = np.where(
            x_success,
            pairs["total_planning_time_mira"].to_numpy(float),
            2.0 * pairs["timeout_seconds_mira"].to_numpy(float),
        )
        par2_baseline = np.where(
            y_success,
            pairs["total_planning_time_baseline"].to_numpy(float),
            2.0 * pairs["timeout_seconds_baseline"].to_numpy(float),
        )
        rows.append(
            _par2_ratio_row(
                pairs,
                baseline,
                par2_mira,
                par2_baseline,
                config,
            )
        )

        path_effect = (
            (common["total_path_length_baseline"].to_numpy(float)
             - common["total_path_length_mira"].to_numpy(float))
            / common["total_path_length_baseline"].to_numpy(float)
            * 100.0
        )
        rows.append(
            _continuous_row(
                common,
                baseline,
                "path_length_improvement_pct",
                path_effect,
                config,
                "common-success on frozen unseen maps",
            )
        )

        clearance_effect = (
            common["mission_min_clearance_mira"].to_numpy(float)
            - common["mission_min_clearance_baseline"].to_numpy(float)
        )
        clearance_row = _continuous_row(
            common,
            baseline,
            "clearance_difference_cells",
            clearance_effect,
            config,
            "common-success full-segment supercover clearance",
        )
        clearance_row["collision_cells"] = int(
            pairs["collision_cells_mira"].sum() + pairs["collision_cells_baseline"].sum()
        )
        clearance_row["out_of_bounds_cells"] = int(
            pairs["out_of_bounds_cells_mira"].sum()
            + pairs["out_of_bounds_cells_baseline"].sum()
        )
        clearance_row["invalid_segments"] = int(
            pairs["invalid_segments_mira"].sum() + pairs["invalid_segments_baseline"].sum()
        )
        clearance_row["goal_mismatch_count"] = int(
            pairs["goal_mismatch_count_mira"].sum()
            + pairs["goal_mismatch_count_baseline"].sum()
        )
        rows.append(clearance_row)

        # The mission-level p05 estimator is the arithmetic mean of the
        # scheduled query paths' full-supercover p05 values.  It is kept
        # separate from minimum clearance so the registered joint gate can
        # require both lower confidence bounds to clear the margin.
        p05_effect = (
            common["mean_clearance_p05_mira"].to_numpy(float)
            - common["mean_clearance_p05_baseline"].to_numpy(float)
        )
        p05_row = _continuous_row(
            common,
            baseline,
            "clearance_p05_difference_cells",
            p05_effect,
            config,
            "common-success mean of query-level full-supercover p05 clearance",
        )
        for counter in (
            "collision_cells",
            "out_of_bounds_cells",
            "invalid_segments",
            "goal_mismatch_count",
        ):
            p05_row[counter] = clearance_row[counter]
        rows.append(p05_row)

    output = pd.DataFrame(rows)
    if len(output):
        for family, index in output.groupby("test_family", sort=True).groups.items():
            output.loc[index, "holm_p"] = holm_adjust(output.loc[index, "test_p"])
    return output


def _status_for_pairwise(
    row: pd.Series,
    par2_row: pd.Series | None = None,
    clearance_p05_row: pd.Series | None = None,
) -> tuple[str, str]:
    metric = row["metric"]
    n_maps = int(row["n_maps"])
    n_pairs = int(row["n_pairs"])
    if n_maps < 2 or n_pairs < 2:
        return "not_testable", "fewer than two independent maps or paired outcomes"

    enough_maps = n_maps >= MIN_BOOTSTRAP_MAPS
    estimate = float(row["estimate"])
    ci_low = float(row["ci95_low"])
    holm_p = float(row["holm_p"]) if np.isfinite(row["holm_p"]) else np.nan

    if metric == "success_rate_difference":
        point_ok = estimate >= -0.02
        strict = enough_maps and ci_low >= -0.02
        if strict:
            return "proven", "map-cluster 95% CI satisfies the preregistered -2 pp noninferiority margin"
        if point_ok:
            return "supported", "point estimate meets -2 pp margin, but the clustered CI/sample gate does not"
        return "not_proven", "success difference misses the -2 pp noninferiority margin"

    if metric == "clearance_difference_cells":
        collisions = int(row.get("collision_cells", 0))
        out_of_bounds = int(row.get("out_of_bounds_cells", 0))
        invalid = int(row.get("invalid_segments", 0))
        goal_mismatch = int(row.get("goal_mismatch_count", 0))
        if collisions or out_of_bounds or invalid or goal_mismatch:
            return (
                "not_proven",
                "safety invariant failed: "
                f"collision_cells={collisions}, "
                f"out_of_bounds_cells={out_of_bounds}, "
                f"invalid_segments={invalid}, "
                f"goal_mismatch_count={goal_mismatch}",
            )
        if clearance_p05_row is None:
            return "not_testable", "p05-clearance companion analysis is unavailable"
        p05_maps = int(clearance_p05_row["n_maps"])
        p05_pairs = int(clearance_p05_row["n_pairs"])
        if p05_maps < 2 or p05_pairs < 2:
            return "not_testable", "p05 clearance has fewer than two maps or paired outcomes"
        p05_estimate = float(clearance_p05_row["estimate"])
        p05_ci_low = float(clearance_p05_row["ci95_low"])
        point_ok = estimate >= -0.25 and p05_estimate >= -0.25
        strict = (
            enough_maps
            and p05_maps >= MIN_BOOTSTRAP_MAPS
            and ci_low > -0.25
            and p05_ci_low > -0.25
        )
        if strict:
            return (
                "proven",
                "zero collision/OOB/invalid/goal violations and both minimum- "
                "and p05-clearance clustered CIs clear the -0.25-cell margin",
            )
        if point_ok:
            return (
                "supported",
                "both clearance point estimates meet the margin, but one or "
                "both clustered CI/sample gates do not",
            )
        return "not_proven", "minimum or p05 clearance misses the -0.25-cell margin"

    if metric == "path_length_improvement_pct":
        point_ok = float(row["median_effect"]) >= 0.5 and float(row["mean_effect"]) > 0.0
        strict = enough_maps and point_ok and ci_low > 0.0 and holm_p < 0.05
        if strict:
            return "proven", "median gain >=0.5%, clustered CI lower >0, and Holm-adjusted p<0.05"
        if point_ok:
            return "supported", "path point threshold is met, but clustered CI/Holm/sample gate is not"
        return "not_proven", "unseen-map path gain misses the preregistered 0.5% point threshold"

    if metric == "e2e_wall_improvement_pct":
        if par2_row is None or int(par2_row["n_maps"]) < 2:
            return "not_testable", "PAR-2 companion analysis is unavailable"
        par2_noninferior = float(par2_row["ci95_low"]) >= 0.0
        point_ok = float(row["median_effect"]) >= 10.0 and float(row["mean_effect"]) > 5.0
        strict = (
            enough_maps
            and point_ok
            and ci_low > 5.0
            and holm_p < 0.05
            and par2_noninferior
        )
        if strict:
            return "proven", "median gain >=10%, clustered lower bound >5%, Holm p<0.05, and PAR-2 is noninferior"
        if point_ok and float(par2_row["mean_effect"]) >= 0.0:
            return "supported", "speed point threshold is met, but clustered/Holm/PAR-2 CI gate is not"
        return "not_proven", "speed point threshold or PAR-2 noninferiority is not met"

    return "not_testable", "metric has no preregistered claim gate"


def _resource_claims(frame: pd.DataFrame) -> list[dict]:
    matched = frame[
        (frame["campaign"] == "matched_resident")
        & (frame["comparison_scope"] == "matched_resident")
        & ~frame["contextual_only"]
    ]
    rows: list[dict] = []
    passed = 0
    tested = 0
    for budget, group in matched.groupby("budget_value", sort=True):
        maps = int(group["map_hash"].nunique())
        pair_count = int(group[list(PAIR_KEY)].drop_duplicates().shape[0])
        complete_algorithms = frozenset(group["algorithm"].unique()) == RESIDENT_ALGORITHMS
        compliant_flags = bool(group["budget_compliant"].all())
        within_ceiling = bool((group["final_nodes"] <= float(budget)).all())
        safety = bool(
            (group["collision_cells"] == 0).all()
            and (group["out_of_bounds_cells"] == 0).all()
            and (group["invalid_segments"] == 0).all()
            and (group["goal_mismatch_count"] == 0).all()
        )
        budget_pass = complete_algorithms and compliant_flags and within_ceiling and safety
        if maps >= 2:
            tested += 1
            passed += int(budget_pass)
            status = "proven" if budget_pass and maps >= MIN_BOOTSTRAP_MAPS else (
                "supported" if budget_pass else "not_proven"
            )
        else:
            status = "not_testable"
        reason = (
            f"matched resident ceiling checked on {maps} maps; all flags={compliant_flags}, "
            f"nodes<=budget={within_ceiling}, zero collision/OOB/invalid/goal violations={safety}"
        )
        rows.append(
            {
                "claim": "resident_node_fairness_budget",
                "comparison": "MIRA-PRM / PRM / PRM*",
                "campaign": "matched_resident",
                "budget_value": float(budget),
                "status": status,
                "reason": reason,
                "n_maps": maps,
                "n_pairs": pair_count,
                "budget_pass": bool(budget_pass),
            }
        )

    if tested < 2:
        aggregate_status = "not_testable"
        reason = f"only {tested} resident budgets have at least two independent maps; two are required"
    elif passed >= 3:
        aggregate_status = "proven"
        reason = f"{passed}/{tested} resident budgets pass; at least three pass the proof gate"
    elif passed >= 2:
        aggregate_status = "supported"
        reason = f"{passed}/{tested} resident budgets pass; this meets the preregistered support gate"
    else:
        aggregate_status = "not_proven"
        reason = f"only {passed}/{tested} resident budgets pass; at least two are required"
    rows.append(
        {
            "claim": "resident_node_fairness",
            "comparison": "MIRA-PRM / PRM / PRM*",
            "campaign": "matched_resident",
            "budget_value": np.nan,
            "status": aggregate_status,
            "reason": reason,
            "n_maps": int(matched["map_hash"].nunique()) if len(matched) else 0,
            "n_pairs": int(matched[list(PAIR_KEY)].drop_duplicates().shape[0]) if len(matched) else 0,
            "budget_pass": passed >= 2,
        }
    )
    rows.append(
        {
            "claim": "resource_fairness",
            "comparison": "MIRA-PRM / PRM / PRM*",
            "campaign": "matched_resident",
            "budget_value": np.nan,
            "status": "not_testable",
            "reason": (
                " confirmation executed the matched resident-node regime only; "
                "matched collision-check and matched end-to-end-time regimes remain unrun"
            ),
            "n_maps": int(matched["map_hash"].nunique()) if len(matched) else 0,
            "n_pairs": int(matched[list(PAIR_KEY)].drop_duplicates().shape[0]) if len(matched) else 0,
            "budget_pass": False,
        }
    )
    return rows


def _claims(pairwise: pd.DataFrame, frame: pd.DataFrame) -> pd.DataFrame:
    rows: list[dict] = []
    metric_to_claim = {
        "success_rate_difference": "success_noninferiority",
        "clearance_difference_cells": "safety_clearance_noninferiority",
        "path_length_improvement_pct": "unseen_path_generalization",
        "e2e_wall_improvement_pct": "speed_e2e_wall",
    }
    for _, metric_row in pairwise[pairwise["metric"].isin(metric_to_claim)].iterrows():
        par2 = None
        if metric_row["metric"] == "e2e_wall_improvement_pct":
            companion = pairwise[
                (pairwise["comparison"] == metric_row["comparison"])
                & (pairwise["metric"] == "par2_improvement_pct")
            ]
            par2 = companion.iloc[0] if len(companion) else None
        clearance_p05 = None
        if metric_row["metric"] == "clearance_difference_cells":
            companion = pairwise[
                (pairwise["comparison"] == metric_row["comparison"])
                & (pairwise["metric"] == "clearance_p05_difference_cells")
            ]
            clearance_p05 = companion.iloc[0] if len(companion) == 1 else None
        status, reason = _status_for_pairwise(
            metric_row,
            par2,
            clearance_p05,
        )
        rows.append(
            {
                "claim": metric_to_claim[metric_row["metric"]],
                "comparison": metric_row["comparison"],
                "campaign": "unseen_core",
                "budget_value": metric_row["budget_value"],
                "status": status,
                "reason": reason,
                "n_maps": int(metric_row["n_maps"]),
                "n_pairs": int(metric_row["n_pairs"]),
                "budget_pass": np.nan,
            }
        )
    rows.extend(_resource_claims(frame))

    required_claims = {
        "success_noninferiority",
        "safety_clearance_noninferiority",
        "unseen_path_generalization",
        "speed_e2e_wall",
    }
    core = [row for row in rows if row["claim"] in required_claims]
    resource = next((row for row in rows if row["claim"] == "resource_fairness"), None)
    expected_core = len(required_claims) * len(UNSEEN_BASELINES)
    if len(core) != expected_core or resource is None:
        overall = "not_testable"
        reason = "one or more preregistered comparisons/campaigns are unavailable"
    elif any(row["status"] == "not_proven" for row in core) or resource["status"] == "not_proven":
        overall = "not_proven"
        reason = "at least one mandatory speed/safety/success/path/resource gate failed"
    elif any(row["status"] == "not_testable" for row in core) or resource["status"] == "not_testable":
        overall = "not_testable"
        reason = "at least one mandatory gate lacks testable data"
    elif all(row["status"] == "proven" for row in core) and resource["status"] == "proven":
        overall = "proven"
        reason = "all unseen speed/safety/success/path gates and the resource-fairness proof gate pass"
    else:
        overall = "supported"
        reason = "all mandatory point-direction gates are supported, but one or more proof gates remain inconclusive"
    rows.append(
        {
            "claim": "overall_confirmation",
            "comparison": "MIRA-PRM vs all preregistered baselines",
            "campaign": "unseen_core + matched_resident",
            "budget_value": np.nan,
            "status": overall,
            "reason": reason,
            "n_maps": int(frame.loc[~frame["contextual_only"], "map_hash"].nunique()),
            "n_pairs": int(frame.loc[~frame["contextual_only"], list(PAIR_KEY)].drop_duplicates().shape[0]),
            "budget_pass": np.nan,
        }
    )
    return pd.DataFrame(rows)


def _map_summary(frame: pd.DataFrame) -> pd.DataFrame:
    evidence = frame[
        (frame["campaign"] == "unseen_core") | ~frame["contextual_only"]
    ].copy()
    evidence["par2_time"] = np.where(
        evidence["validated_success"],
        evidence["total_planning_time"],
        2.0 * evidence["timeout_seconds"],
    )
    group_columns = [
        "campaign",
        "map_family",
        "map_seed",
        "map_hash",
        "budget_value",
        "budget_scope",
        "comparison_scope",
        "algorithm",
    ]
    rows: list[dict] = []
    for key, group in evidence.groupby(group_columns, dropna=False, sort=True):
        success = group["validated_success"]
        rows.append(
            {
                **dict(zip(group_columns, key)),
                "rows": int(len(group)),
                "missions": int(group[["mission_id", "mission_seed"]].drop_duplicates().shape[0]),
                "planner_seeds": int(group["planner_seed"].nunique()),
                "success_rate": float(success.mean()),
                "median_e2e_wall_seconds": float(group["total_planning_time"].median()),
                "mean_par2_seconds": float(group["par2_time"].mean()),
                "mean_path_length_common_success_candidate": (
                    float(pd.to_numeric(group.loc[success, "total_path_length"]).mean()) if success.any() else np.nan
                ),
                "mean_mission_min_clearance": (
                    float(pd.to_numeric(group.loc[success, "mission_min_clearance"]).mean()) if success.any() else np.nan
                ),
                "mean_of_query_p05_clearance": (
                    float(pd.to_numeric(group.loc[success, "mean_clearance_p05"]).mean()) if success.any() else np.nan
                ),
                "collision_cells": int(group["collision_cells"].sum()),
                "out_of_bounds_cells": int(group["out_of_bounds_cells"].sum()),
                "invalid_segments": int(group["invalid_segments"].sum()),
                "goal_mismatch_count": int(group["goal_mismatch_count"].sum()),
                "max_final_nodes": int(group["final_nodes"].max()),
                "max_graph_edges": int(group["graph_edges"].max()),
                "mean_logical_collision_checks": float(group["logical_collision_checks"].mean()),
                "all_budget_compliant": bool(group["budget_compliant"].all()),
                "timeout_seconds": float(group["timeout_seconds"].iloc[0]),
            }
        )
    return pd.DataFrame(rows)


def analyze_frame(raw: pd.DataFrame, config: AnalysisConfig | None = None) -> dict[str, object]:
    config = config or AnalysisConfig()
    if config.n_bootstrap < 100:
        raise ValueError("n_bootstrap must be at least 100")
    frame, diagnostics = preflight(raw)
    pairwise = _analyse_unseen(frame, config)
    claims = _claims(pairwise, frame)
    maps = _map_summary(frame)
    overall = claims.loc[claims["claim"] == "overall_confirmation", "status"].iloc[0]
    return {
        "validated_frame": frame,
        "pairwise_results": pairwise,
        "claim_status": claims,
        "map_summary": maps,
        "diagnostics": diagnostics,
        "overall_status": overall,
    }


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for block in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def _json_safe(value):
    if isinstance(value, dict):
        return {str(key): _json_safe(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [_json_safe(item) for item in value]
    if isinstance(value, (np.integer,)):
        return int(value)
    if isinstance(value, (np.floating, float)):
        return float(value) if math.isfinite(float(value)) else None
    if isinstance(value, np.bool_):
        return bool(value)
    return value


def write_analysis(
    raw_csv: Path,
    output_dir: Path,
    config: AnalysisConfig | None = None,
) -> dict[str, Path]:
    config = config or AnalysisConfig()
    result = analyze_frame(pd.read_csv(raw_csv), config)
    output_dir.mkdir(parents=True, exist_ok=True)
    paths = {
        "analysis_summary": output_dir / "analysis_summary.json",
        "pairwise_results": output_dir / "pairwise_results.csv",
        "claim_status": output_dir / "claim_status.csv",
        "map_summary": output_dir / "map_summary.csv",
    }
    result["pairwise_results"].to_csv(paths["pairwise_results"], index=False)
    result["claim_status"].to_csv(paths["claim_status"], index=False)
    result["map_summary"].to_csv(paths["map_summary"], index=False)
    claims = result["claim_status"]
    summary = {
        "analysis_schema": "confirmation_statistics_strict",
        "analysis_revision": "joint-clearance-safety-gate",
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "raw_csv": str(raw_csv.resolve()),
        "raw_sha256": _sha256(raw_csv),
        "bootstrap": {
            "unit": "map_hash cluster",
            "resamples": config.n_bootstrap,
            "seed": config.seed,
            "confidence": 0.95,
        },
        "paired_unit": "campaign/map/mission/mission_seed/planner_seed/budget/scope",
        "continuous_test": "two-sided paired sign-flip permutation on map-level effects",
        "par2_estimand": (
            "ratio of aggregate mean PAR-2 seconds; map-cluster bootstrap recomputes "
            "the aggregate mean ratio; sign-flip test uses map mean absolute-second differences"
        ),
        "success_test": "exact paired McNemar plus map-cluster bootstrap difference",
        "multiplicity": "Holm within metric family",
        "gates": {
            "speed": "common-success median improvement >=10%, map-cluster CI lower >5%, Holm p<.05, PAR-2 CI lower >=0",
            "safety_clearance": (
                "collision_cells=out_of_bounds_cells=invalid_segments="
                "goal_mismatch_count=0 and both minimum- and mean-query-p05 "
                "clearance CI lower bounds > -0.25 cell"
            ),
            "success": "success-rate difference CI lower >=-0.02",
            "unseen_path": "median improvement >=0.5%, CI lower >0, Holm p<.05",
            "resident_node_fairness": "only matched_resident rows; at least two resident-node budgets pass for support",
            "resource_fairness": "requires resident-node, collision-check, and end-to-end-time matched regimes; unrun regimes remain not_testable",
        },
        "diagnostics": result["diagnostics"],
        "overall_status": result["overall_status"],
        "claims": claims.to_dict("records"),
        "outputs": {key: str(path.resolve()) for key, path in paths.items() if key != "analysis_summary"},
    }
    paths["analysis_summary"].write_text(
        json.dumps(_json_safe(summary), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )
    return paths


def _build_parser() -> argparse.ArgumentParser:
    root = Path(__file__).resolve().parent
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--raw",
        type=Path,
        default=(
            root
            / "results"
            / "exp9_confirmation"
            / "confirmation"
            / "raw.csv"
        ),
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=(
            root
            / "results"
            / "exp9_confirmation"
            / "confirmation"
            / "analysis_strict"
        ),
    )
    parser.add_argument("--bootstrap", type=int, default=20_000)
    parser.add_argument("--seed", type=int, default=20260827)
    parser.add_argument(
        "--smoke",
        action="store_true",
        help="use 500 bootstrap resamples for pipeline smoke tests; never a paper run",
    )
    return parser


def main() -> int:
    args = _build_parser().parse_args()
    n_bootstrap = 500 if args.smoke else args.bootstrap
    try:
        paths = write_analysis(
            args.raw,
            args.output_dir,
            AnalysisConfig(n_bootstrap=n_bootstrap, seed=args.seed),
        )
    except DataIntegrityError as exc:
        print(f"DATA_INTEGRITY_ERROR: {exc}")
        return 2
    print(json.dumps({key: str(value) for key, value in paths.items()}, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
