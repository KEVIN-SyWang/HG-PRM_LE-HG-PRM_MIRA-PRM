from __future__ import annotations

from collections.abc import Sequence

import numpy as np
import pandas as pd
from scipy.stats import binomtest, friedmanchisquare, rankdata, ttest_rel, wilcoxon


CONDITION_CANDIDATES = (
    "map",
    "n_targets",
    "pattern",
    "n_points",
    "total_budget",
    "query_index",
    "closure",
    "factor",
    "level",
    "comparison_scope",
    "campaign",
    "ablation_design",
)


def holm_adjust(p_values: Sequence[float]) -> np.ndarray:
    p = np.asarray(p_values, dtype=float)
    out = np.full_like(p, np.nan)
    valid = np.isfinite(p)
    vals = p[valid]
    if len(vals) == 0:
        return out
    order = np.argsort(vals)
    ranked = vals[order]
    adjusted = np.maximum.accumulate(ranked * np.arange(len(ranked), 0, -1))
    adjusted = np.minimum(adjusted, 1.0)
    locations = np.where(valid)[0]
    out[locations[order]] = adjusted
    return out


def _evidence_grade(n_pairs: int) -> str:
    """Label inferential maturity without pretending tiny quick runs are evidence."""
    if n_pairs < 2:
        return "not_testable"
    if n_pairs < 5:
        return "engineering_only"
    if n_pairs < 10:
        return "exploratory"
    return "inferential"


def _paired_bootstrap_ci(
    differences: np.ndarray,
    confidence: float = 0.95,
    n_resamples: int = 10000,
    seed: int = 20260824,
) -> tuple[float, float]:
    """Deterministic percentile CI for the mission-level mean difference."""
    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values)]
    if len(values) < 2:
        return float("nan"), float("nan")
    rng = np.random.default_rng(seed)
    indices = rng.integers(0, len(values), size=(n_resamples, len(values)))
    means = values[indices].mean(axis=1)
    tail = (1.0 - confidence) / 2.0
    return (
        float(np.quantile(means, tail)),
        float(np.quantile(means, 1.0 - tail)),
    )


def _cohen_dz(differences: np.ndarray) -> float:
    values = np.asarray(differences, dtype=float)
    if len(values) < 2:
        return float("nan")
    standard_deviation = float(np.std(values, ddof=1))
    if np.isclose(standard_deviation, 0.0):
        return 0.0 if np.isclose(values.mean(), 0.0) else float("nan")
    return float(values.mean() / standard_deviation)


def _matched_rank_biserial(differences: np.ndarray) -> float:
    """Matched-pairs rank-biserial effect; positive means proposed is larger."""
    values = np.asarray(differences, dtype=float)
    values = values[np.isfinite(values) & ~np.isclose(values, 0.0)]
    if len(values) == 0:
        return 0.0
    ranks = rankdata(np.abs(values), method="average")
    denominator = float(ranks.sum())
    return float(
        (ranks[values > 0].sum() - ranks[values < 0].sum())
        / denominator
    )


def metric_direction(metric: str) -> str:
    """Declare the desirable direction used for paper-facing interpretation."""
    higher_is_better = {
        "success",
        "success_rate",
        "accepted_fraction",
        "improvement_per_added_node",
        "mean_min_clearance",
    }
    return "higher" if metric in higher_is_better else "lower"


def infer_condition_cols(df: pd.DataFrame) -> list[str]:
    """Return experimental-condition columns that must be part of a pair key."""
    return [column for column in CONDITION_CANDIDATES if column in df.columns]


def mission_level_table(
    df: pd.DataFrame,
    metric: str,
    condition_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    """Aggregate stochastic seeds before inference.

    The independent analysis unit is a mission within an experimental
    condition. Deterministic algorithms such as A* are therefore not
    pseudoreplicated merely because the experiment loops over planner seeds.
    """
    condition_cols = list(condition_cols if condition_cols is not None else infer_condition_cols(df))
    required = {"algorithm", "mission_id", metric}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"missing analysis columns: {sorted(missing)}")
    keys = condition_cols + ["algorithm", "mission_id"]
    data = df[keys + [metric]].copy()

    def strict_finite_mean(series: pd.Series) -> float:
        values = pd.to_numeric(series, errors="coerce").to_numpy(dtype=float)
        # A path-quality mission is not silently reduced to its successful
        # seeds.  Any failed/non-finite replicate makes the mission-level
        # metric unavailable; success itself is analysed separately.
        if len(values) == 0 or not np.all(np.isfinite(values)):
            return float("nan")
        return float(np.mean(values))

    return (
        data.groupby(keys, dropna=False)[metric]
        .apply(strict_finite_mean)
        .reset_index()
    )


def _condition_groups(
    table: pd.DataFrame, condition_cols: Sequence[str]
):
    if not condition_cols:
        yield {}, table
        return
    grouper = condition_cols[0] if len(condition_cols) == 1 else list(condition_cols)
    for condition, group in table.groupby(grouper, dropna=False, sort=True):
        values = (condition,) if len(condition_cols) == 1 else tuple(condition)
        yield dict(zip(condition_cols, values)), group


def paired_comparisons_by_condition(
    df: pd.DataFrame,
    metric: str,
    proposed: str = "MIRA-PRM",
    condition_cols: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    condition_cols = list(condition_cols if condition_cols is not None else infer_condition_cols(df))
    table = mission_level_table(df, metric, condition_cols)
    rows: list[dict] = []
    for condition, group in _condition_groups(table, condition_cols):
        algorithms = [name for name in sorted(group.algorithm.dropna().unique()) if name != proposed]
        proposed_rows = (
            group[group.algorithm == proposed][["mission_id", metric]]
            .rename(columns={metric: "x"})
        )
        for baseline in algorithms:
            baseline_rows = (
                group[group.algorithm == baseline][["mission_id", metric]]
                .rename(columns={metric: "y"})
            )
            pairs = (
                proposed_rows.merge(baseline_rows, on="mission_id", how="inner")
                .replace([np.inf, -np.inf], np.nan)
                .dropna()
            )
            # Zero common missions means the algorithms belong to different
            # resource scopes or were not co-run.  Reporting a comparison row
            # would falsely imply comparability; one real pair is retained and
            # explicitly labelled not_testable instead.
            if pairs.empty:
                continue
            x = pairs.x.astype(float).to_numpy()
            y = pairs.y.astype(float).to_numpy()
            difference = x - y
            if len(pairs) < 2:
                t_stat = t_p = w_stat = w_p = float("nan")
            elif np.allclose(difference, 0.0):
                t_stat, t_p = 0.0, 1.0
                w_stat, w_p = 0.0, 1.0
            else:
                if np.allclose(np.std(difference), 0.0):
                    # A paired t statistic is undefined when every non-zero
                    # paired difference is identical. Keep it explicitly
                    # missing and rely on the exact signed-rank result.
                    t_stat, t_p = np.nan, np.nan
                else:
                    t_result = ttest_rel(x, y)
                    t_stat, t_p = (
                        float(t_result.statistic),
                        float(t_result.pvalue),
                    )
                try:
                    w_result = wilcoxon(x, y, zero_method="wilcox", alternative="two-sided")
                    w_stat, w_p = float(w_result.statistic), float(w_result.pvalue)
                except ValueError:
                    w_stat, w_p = 0.0, 1.0
            ci_low, ci_high = _paired_bootstrap_ci(difference)
            direction = metric_direction(metric)
            mean_difference = (
                float(difference.mean()) if len(difference) else np.nan
            )
            rows.append(
                {
                    **condition,
                    "metric": metric,
                    "analysis_unit": "mission mean over planner seeds",
                    "comparison": f"{proposed} vs {baseline}",
                    "n_pairs": len(pairs),
                    "n_candidate_missions": int(
                        group.mission_id.nunique()
                    ),
                    "pairing_rule": (
                        "both algorithms finite; path-quality metrics require all configured seeds to be finite"
                        if "path" in metric or "ratio" in metric
                        else "both algorithms finite on the same mission and condition"
                    ),
                    "primary_test": "two-sided Wilcoxon signed-rank",
                    "preferred_direction": direction,
                    "evidence_grade": _evidence_grade(len(pairs)),
                    "mean_proposed": float(x.mean()) if len(x) else np.nan,
                    "mean_baseline": float(y.mean()) if len(y) else np.nan,
                    "mean_difference": mean_difference,
                    "proposed_better_mean": bool(
                        mean_difference > 0
                        if direction == "higher"
                        else mean_difference < 0
                    ),
                    "mean_difference_ci95_low": ci_low,
                    "mean_difference_ci95_high": ci_high,
                    "median_difference": float(np.median(difference)) if len(difference) else np.nan,
                    "cohen_dz": _cohen_dz(difference),
                    "rank_biserial": _matched_rank_biserial(difference),
                    "t_stat": t_stat,
                    "t_p": t_p,
                    "wilcoxon_stat": w_stat,
                    "wilcoxon_p": w_p,
                }
            )
    output = pd.DataFrame(rows)
    if len(output):
        output["holm_t_p"] = holm_adjust(output.t_p.to_numpy())
        output["holm_wilcoxon_p"] = holm_adjust(output.wilcoxon_p.to_numpy())
        output["significant"] = output.holm_wilcoxon_p < alpha
    return output


def paired_success_rate_by_condition(
    df: pd.DataFrame,
    proposed: str = "MIRA-PRM",
    condition_cols: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Compare seed-aggregated mission success rates without pseudoreplication."""
    condition_cols = list(
        condition_cols if condition_cols is not None else infer_condition_cols(df)
    )
    keys = condition_cols + ["algorithm", "mission_id"]
    table = (
        df.assign(success=pd.to_numeric(df["success"], errors="coerce"))
        .groupby(keys, dropna=False, as_index=False)
        .agg(success_rate=("success", "mean"), planner_seeds=("success", "size"))
    )
    rows: list[dict] = []
    for condition, group in _condition_groups(table, condition_cols):
        proposed_rows = group[group.algorithm == proposed][
            ["mission_id", "success_rate"]
        ].rename(columns={"success_rate": "x"})
        for baseline in sorted(
            name for name in group.algorithm.dropna().unique() if name != proposed
        ):
            baseline_rows = group[group.algorithm == baseline][
                ["mission_id", "success_rate"]
            ].rename(columns={"success_rate": "y"})
            pairs = proposed_rows.merge(baseline_rows, on="mission_id").dropna()
            if pairs.empty:
                continue
            differences = pairs.x.to_numpy(float) - pairs.y.to_numpy(float)
            if len(differences) < 2:
                statistic = p_value = float("nan")
            elif np.allclose(differences, 0.0):
                statistic, p_value = 0.0, 1.0
            else:
                test = wilcoxon(differences, zero_method="wilcox", alternative="two-sided")
                statistic, p_value = float(test.statistic), float(test.pvalue)
            ci_low, ci_high = _paired_bootstrap_ci(differences)
            rows.append({
                **condition,
                "comparison": f"{proposed} vs {baseline}",
                "analysis_unit": "mission seed-aggregated success rate",
                "n_pairs": len(pairs),
                "evidence_grade": _evidence_grade(len(pairs)),
                "mean_success_rate_difference": (
                    float(differences.mean()) if len(differences) else np.nan
                ),
                "difference_ci95_low": ci_low,
                "difference_ci95_high": ci_high,
                "rank_biserial": _matched_rank_biserial(differences),
                "wilcoxon_stat": statistic,
                "wilcoxon_p": p_value,
            })
    output = pd.DataFrame(rows)
    if len(output):
        output["holm_wilcoxon_p"] = holm_adjust(output.wilcoxon_p.to_numpy())
        output["significant"] = output.holm_wilcoxon_p < alpha
    return output


def mcnemar_by_condition(
    df: pd.DataFrame,
    proposed: str = "MIRA-PRM",
    condition_cols: Sequence[str] | None = None,
    alpha: float = 0.05,
) -> pd.DataFrame:
    """Exact paired comparison of mission-level robust success.

    A mission is robustly successful only when every configured stochastic
    seed succeeds.  This prevents repeated deterministic A* rows, or multiple
    seeds of one physical mission, from being treated as independent trials.
    Raw per-seed success remains available in :func:`success_summary`.
    """
    condition_cols = list(
        condition_cols
        if condition_cols is not None
        else infer_condition_cols(df)
    )
    required = {"algorithm", "mission_id", "success"}
    missing = required.difference(df.columns)
    if missing:
        raise KeyError(f"missing McNemar columns: {sorted(missing)}")
    rows = []
    grouped = df.groupby(condition_cols, dropna=False, sort=True) if condition_cols else [((), df)]
    for condition_value, group in grouped:
        values = condition_value if isinstance(condition_value, tuple) else (condition_value,)
        condition = dict(zip(condition_cols, values))
        mission_success = (
            group.groupby(["algorithm", "mission_id"], as_index=False)
            .agg(success=("success", "min"))
        )
        proposed_rows = mission_success[
            mission_success.algorithm == proposed
        ][["mission_id", "success"]].rename(columns={"success": "x"})
        for baseline in sorted(
            name for name in group.algorithm.unique() if name != proposed
        ):
            baseline_rows = mission_success[
                mission_success.algorithm == baseline
            ][["mission_id", "success"]].rename(columns={"success": "y"})
            pairs = proposed_rows.merge(
                baseline_rows, on="mission_id", how="inner"
            )
            if pairs.empty:
                continue
            x = pairs.x.astype(bool).to_numpy()
            y = pairs.y.astype(bool).to_numpy()
            proposed_only = int(np.sum(x & ~y))
            baseline_only = int(np.sum(~x & y))
            discordant = proposed_only + baseline_only
            p_value = (
                float(
                    binomtest(
                        min(proposed_only, baseline_only),
                        discordant,
                        0.5,
                        alternative="two-sided",
                    ).pvalue
                )
                if discordant
                else 1.0
            )
            rows.append(
                {
                    **condition,
                    "comparison": f"{proposed} vs {baseline}",
                    "n_paired_missions": len(pairs),
                    "success_definition": "all configured planner seeds succeed",
                    "proposed_only_success": proposed_only,
                    "baseline_only_success": baseline_only,
                    "discordant_pairs": discordant,
                    "mcnemar_exact_p": p_value,
                }
            )
    output = pd.DataFrame(rows)
    if len(output):
        output["holm_mcnemar_p"] = holm_adjust(
            output.mcnemar_exact_p.to_numpy()
        )
        output["significant"] = output.holm_mcnemar_p < alpha
    return output


def friedman_by_condition(
    df: pd.DataFrame,
    metric: str,
    condition_cols: Sequence[str] | None = None,
) -> pd.DataFrame:
    condition_cols = list(condition_cols if condition_cols is not None else infer_condition_cols(df))
    table = mission_level_table(df, metric, condition_cols)
    rows: list[dict] = []
    for condition, group in _condition_groups(table, condition_cols):
        pivot = (
            group.pivot_table(index="mission_id", columns="algorithm", values=metric, aggfunc="mean")
            .replace([np.inf, -np.inf], np.nan)
            .dropna()
        )
        row = {
            **condition,
            "metric": metric,
            "analysis_unit": "mission mean over planner seeds",
            "n_pairs": len(pivot),
            "n_algorithms": pivot.shape[1],
            "statistic": np.nan,
            "p_value": np.nan,
            "kendall_w": np.nan,
            "evidence_grade": _evidence_grade(len(pivot)),
        }
        if pivot.shape[0] >= 2 and pivot.shape[1] >= 3:
            matrix = pivot.to_numpy(dtype=float)
            if np.all(np.ptp(matrix, axis=1) == 0):
                row["statistic"] = 0.0
                row["p_value"] = 1.0
            else:
                result = friedmanchisquare(
                    *[
                        pivot[column].to_numpy()
                        for column in pivot.columns
                    ]
                )
                row["statistic"] = float(result.statistic)
                row["p_value"] = float(result.pvalue)
                row["kendall_w"] = float(
                    result.statistic / (pivot.shape[0] * (pivot.shape[1] - 1))
                )
        rows.append(row)
    return pd.DataFrame(rows)


def success_summary(
    df: pd.DataFrame, condition_cols: Sequence[str] | None = None
) -> pd.DataFrame:
    condition_cols = list(condition_cols if condition_cols is not None else infer_condition_cols(df))
    keys = condition_cols + ["algorithm"]
    output = (
        df.groupby(keys, dropna=False, as_index=False)
        .agg(
            raw_trials=("success", "size"),
            raw_successes=("success", "sum"),
            raw_success_rate=("success", "mean"),
            missions=("mission_id", "nunique"),
        )
    )
    robust = (
        df.groupby(condition_cols + ["algorithm", "mission_id"], dropna=False)
        .agg(mission_robust_success=("success", "min"))
        .reset_index()
        .groupby(keys, dropna=False, as_index=False)
        .agg(
            robust_successes=("mission_robust_success", "sum"),
            robust_success_rate=("mission_robust_success", "mean"),
        )
    )
    output = output.merge(robust, on=keys, how="left")
    n = output.missions.astype(float)
    p = output.robust_success_rate.astype(float)
    z = 1.959963984540054
    denominator = 1.0 + z * z / n
    center = (p + z * z / (2.0 * n)) / denominator
    radius = (
        z
        * np.sqrt(p * (1.0 - p) / n + z * z / (4.0 * n * n))
        / denominator
    )
    output["robust_wilson_low"] = np.maximum(0.0, center - radius)
    output["robust_wilson_high"] = np.minimum(1.0, center + radius)
    return output


# Compatibility wrappers for callers outside this package.
def paired_comparisons(
    df: pd.DataFrame,
    metric: str,
    proposed: str = "MIRA-PRM",
    pair_cols=("mission_id", "seed"),
    alpha: float = 0.05,
) -> pd.DataFrame:
    del pair_cols
    return paired_comparisons_by_condition(df, metric, proposed=proposed, alpha=alpha)


def friedman_by_pair(
    df: pd.DataFrame, metric: str, pair_cols=("mission_id", "seed")
) -> dict:
    del pair_cols
    output = friedman_by_condition(df, metric, condition_cols=[])
    return output.iloc[0].to_dict() if len(output) else {}


def export_statistics(
    raw_csv,
    out_xlsx,
    metrics=("total_planning_time", "total_path_length", "success"),
    proposed="MIRA-PRM",
):
    df = pd.read_csv(raw_csv)
    conditions = infer_condition_cols(df)
    with pd.ExcelWriter(out_xlsx, engine="openpyxl") as writer:
        for metric in metrics:
            if metric not in df:
                continue
            paired_comparisons_by_condition(
                df, metric, proposed=proposed, condition_cols=conditions
            ).to_excel(writer, sheet_name=f"paired_{metric[:20]}", index=False)
            friedman_by_condition(df, metric, condition_cols=conditions).to_excel(
                writer, sheet_name=f"friedman_{metric[:18]}", index=False
            )
        if "success" in df:
            success_summary(df, conditions).to_excel(
                writer, sheet_name="success_summary", index=False
            )
            mcnemar_by_condition(
                df, proposed=proposed, condition_cols=conditions
            ).to_excel(writer, sheet_name="mcnemar_success", index=False)
            paired_success_rate_by_condition(
                df, proposed=proposed, condition_cols=conditions
            ).to_excel(writer, sheet_name="paired_success_rate", index=False)
