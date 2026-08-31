from __future__ import annotations

import sys
import shutil
from pathlib import Path

ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd
import numpy as np

from mira_prm.analysis.statistics import (
    friedman_by_condition,
    holm_adjust,
    infer_condition_cols,
    metric_direction,
    paired_comparisons_by_condition,
    paired_success_rate_by_condition,
    mcnemar_by_condition,
    success_summary,
)


PRIMARY_ENDPOINTS = {
    "exp1_mission_scale": [
        "total_planning_time", "mean_reference_ratio"
    ],
    "exp2_query_learning": [
        "total_online_time",
        "mean_reference_ratio",
        "late_reference_ratio",
        "total_nodes_added",
        "intervention_fraction",
    ],
    "exp3_matched_budget": [
        "total_planning_time", "mean_reference_ratio", "added_nodes"
    ],
    "exp4_target_distribution": [
        "total_planning_time", "mean_reference_ratio"
    ],
    "exp5_dynamic_repair": [
        "event_total_time",
        "repair_wall_time",
        "event_reference_ratio",
        "postchange_mean_reference_ratio",
        "repair_nodes_added",
    ],
    "exp6_ablation": [
        "total_planning_time",
        "mean_reference_ratio",
        "added_nodes",
        "collision_checks",
    ],
    "exp7_extended_benchmark": [
        "total_planning_time", "mean_reference_ratio", "mean_turn_count", "mean_min_clearance"
    ],
    "exp8_parameter_robustness": [
        "total_planning_time", "mean_reference_ratio", "added_nodes"
    ],
}


NUMERIC_METRICS = [
    "success",
    "total_planning_time",
    "build_time",
    "query_time",
    "mean_query_time",
    "total_path_length",
    "added_nodes",
    "mean_stretch",
    "mean_reference_ratio",
    "amortized_time",
    "preprocess_time",
    "total_raw_path_length",
    "mean_path_turning",
    "mean_turn_count",
    "mean_total_turning",
    "mean_min_clearance",
    "graph_edges",
    "collision_checks",
    "candidate_attempts",
    "rejected_candidates",
    "accepted_fraction",
    "improvement_per_added_node",
    "expansions",
    "planning_time",
    "path_length",
    "nodes_added",
    "graph_nodes",
    "repair_time",
    "repair_wall_time",
    "evaluation_time",
    "guides_invalidated",
    "reference_ratio",
    "feedback_score",
    "relative_improvement",
    "event_total_time",
    "repair_nodes_added",
    "support_scale",
    "sparsity",
    "mean_gap_ratio",
    "gap_q90",
    "gap_q90_ratio",
    "gap_fraction",
    "path_deviation",
    "path_deviation_ratio",
    "repair_budget_requested",
    "nodes_deactivated",
    "states_reset",
    "damage_score",
    "total_online_time",
    "late_reference_ratio",
    "total_nodes_added",
    "intervention_fraction",
    "event_reference_ratio",
    "postchange_mean_reference_ratio",
]


def _strict_mean(values: pd.Series) -> float:
    numeric = pd.to_numeric(values, errors="coerce").to_numpy(float)
    if len(numeric) == 0 or not np.all(np.isfinite(numeric)):
        return float("nan")
    return float(np.mean(numeric))


def derive_exp2_mission_endpoints(df: pd.DataFrame) -> pd.DataFrame:
    """Collapse repeated queries to one stochastic replicate per mission."""
    rows = []
    keys = ["algorithm", "mission_id", "seed"]
    for key, group in df.sort_values("query_index").groupby(keys, sort=True):
        algorithm, mission_id, seed = key
        final = group.iloc[-1]
        last_epoch = group[group.epoch == group.epoch.max()]
        rows.append(
            {
                "algorithm": algorithm,
                "mission_id": mission_id,
                "seed": seed,
                "success": int(group.success.astype(bool).all()),
                "total_online_time": float(final.cumulative_planning_time),
                "mean_reference_ratio": _strict_mean(group.reference_ratio),
                "late_reference_ratio": _strict_mean(
                    last_epoch.reference_ratio
                ),
                "total_nodes_added": float(group.nodes_added.sum()),
                "intervention_fraction": float((group.nodes_added > 0).mean()),
                "final_graph_nodes": float(final.graph_nodes),
                "collision_checks": float(final.collision_checks),
                "execution_rank": int(final.execution_rank)
                if "execution_rank" in final
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def derive_exp5_event_endpoints(df: pd.DataFrame) -> pd.DataFrame:
    """Use the change event and complete post-change tail as the estimand."""
    rows = []
    keys = ["algorithm", "closure", "mission_id", "seed"]
    for key, group in df.sort_values("query_index").groupby(keys, sort=True):
        algorithm, closure, mission_id, seed = key
        change_query = int(group.change_query.iloc[0])
        event_rows = group[group.query_index == change_query]
        if len(event_rows) != 1:
            raise AssertionError(
                f"expected one change event for {key}, found {len(event_rows)}"
            )
        event = event_rows.iloc[0]
        postchange = group[group.query_index >= change_query]
        rows.append(
            {
                "algorithm": algorithm,
                "closure": closure,
                "mission_id": mission_id,
                "seed": seed,
                "success": int(postchange.success.astype(bool).all()),
                "event_total_time": float(event.event_total_time),
                "repair_wall_time": float(
                    event.repair_wall_time
                    if "repair_wall_time" in event.index
                    else event.repair_time
                ),
                "event_reference_ratio": float(event.reference_ratio),
                "postchange_mean_reference_ratio": _strict_mean(
                    postchange.reference_ratio
                ),
                "repair_nodes_added": float(event.repair_nodes_added),
                "nodes_deactivated": float(event.nodes_deactivated),
                "execution_rank": int(event.execution_rank)
                if "execution_rank" in event
                else np.nan,
            }
        )
    return pd.DataFrame(rows)


def _level_label(value: float) -> str:
    return f"{float(value):.12g}"


def sensitivity_tables(df: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Repeated-measures sensitivity tests across levels of each factor."""
    collected: dict[str, list[pd.DataFrame]] = {}
    metrics = [
        metric
        for metric in PRIMARY_ENDPOINTS["exp8_parameter_robustness"]
        if metric in df.columns
    ]
    for factor, factor_frame in df.groupby("factor", sort=True):
        transformed = factor_frame.copy()
        transformed["algorithm"] = transformed.level.map(_level_label)
        reference = float(transformed.reference_level.iloc[0])
        proposed = _level_label(reference)
        if proposed not in set(transformed.algorithm):
            raise AssertionError(
                f"reference level {reference} missing for factor {factor}"
            )
        for metric in metrics:
            friedman = friedman_by_condition(
                transformed, metric, condition_cols=[]
            )
            friedman.insert(0, "factor", factor)
            friedman.insert(1, "reference_level", reference)
            collected.setdefault(f"sensitivity_friedman_{metric}", []).append(
                friedman
            )
            paired = paired_comparisons_by_condition(
                transformed,
                metric,
                proposed=proposed,
                condition_cols=[],
            )
            paired.insert(0, "factor", factor)
            paired.insert(1, "reference_level", reference)
            collected.setdefault(f"sensitivity_vs_reference_{metric}", []).append(
                paired
            )
        success = paired_success_rate_by_condition(
            transformed, proposed=proposed, condition_cols=[]
        )
        success.insert(0, "factor", factor)
        success.insert(1, "reference_level", reference)
        collected.setdefault("sensitivity_success_vs_reference", []).append(
            success
        )

    output: dict[str, pd.DataFrame] = {}
    for name, frames in collected.items():
        table = pd.concat(frames, ignore_index=True, sort=False)
        if "wilcoxon_p" in table:
            table["holm_wilcoxon_p"] = holm_adjust(
                table.wilcoxon_p.to_numpy(float)
            )
            table["significant"] = table.holm_wilcoxon_p < 0.05
        if "p_value" in table:
            table["holm_p_value"] = holm_adjust(
                table.p_value.to_numpy(float)
            )
        output[name] = table
    return output


def primary_endpoint_registry() -> pd.DataFrame:
    rows = []
    for experiment, metrics in PRIMARY_ENDPOINTS.items():
        for metric in metrics:
            rows.append(
                {
                    "experiment": experiment,
                    "metric": metric,
                    "preferred_direction": metric_direction(metric),
                    "analysis_unit": "mission after planner-seed aggregation",
                    "status": "registered endpoint; current quick result is not evidence",
                }
            )
    return pd.DataFrame(rows)


def _proposed_label(path: Path) -> str:
    if path.parent.name == "exp5_dynamic_repair":
        return "local_repair"
    return "MIRA-PRM"


def _flatten_columns(frame: pd.DataFrame) -> pd.DataFrame:
    """Return an Excel-friendly copy with deterministic flat column names."""
    out = frame.copy()
    if isinstance(out.columns, pd.MultiIndex):
        out.columns = [
            "_".join(str(part) for part in col if str(part) not in {"", "None"}).strip("_")
            for col in out.columns.to_flat_index()
        ]
    return out


def _style_workbook(path: Path) -> None:
    """Apply restrained audit-friendly formatting to generated Excel tables."""
    from openpyxl import load_workbook
    from openpyxl.styles import Font, PatternFill, Alignment

    wb = load_workbook(path)
    for ws in wb.worksheets:
        ws.freeze_panes = "A2"
        if ws.max_row >= 1 and ws.max_column >= 1:
            ws.auto_filter.ref = ws.dimensions
        for cell in ws[1]:
            cell.font = Font(bold=True, color="30343B")
            cell.fill = PatternFill("solid", fgColor="EEF1F4")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for col_cells in ws.columns:
            values = [str(c.value) if c.value is not None else "" for c in list(col_cells)[:200]]
            width = min(34, max(9, max((len(v) for v in values), default=0) + 2))
            ws.column_dimensions[col_cells[0].column_letter].width = width
    wb.save(path)


def _write_processed_data_workbook(
    experiment: str,
    raw: pd.DataFrame,
    summary: pd.DataFrame,
    endpoint: pd.DataFrame | None = None,
) -> Path:
    """Write a traceable Excel mirror of processed data for manual audit."""
    processed_dir = ROOT / "results" / "processed" / experiment
    processed_dir.mkdir(parents=True, exist_ok=True)
    destination = processed_dir / "processed_data.xlsx"
    with pd.ExcelWriter(destination, engine="openpyxl") as writer:
        metadata = pd.DataFrame([{
            "experiment": experiment,
            "canonical_raw_source": f"results/{experiment}/raw.csv",
            "raw_rows": int(len(raw)),
            "summary_rule": "grouped descriptive statistics: mean/std/median/count/q25/q75",
            "endpoint_rule": "mission-level endpoint table when the experiment requires repeated-query/event collapsing",
            "note": "This workbook is a convenience mirror. Canonical numerical provenance remains the raw CSV plus the data-lineage SHA-256 manifest.",
        }])
        metadata.to_excel(writer, sheet_name="README", index=False)
        raw.to_excel(writer, sheet_name="raw_mirror", index=False)
        _flatten_columns(summary.reset_index()).to_excel(writer, sheet_name="summary", index=False)
        if endpoint is not None and not endpoint.empty:
            endpoint.to_excel(writer, sheet_name="mission_endpoints", index=False)
    _style_workbook(destination)
    return destination


def descriptive_group_columns(df: pd.DataFrame) -> list[str]:
    """Keep experimental designs separate in descriptive summaries."""

    return [
        column
        for column in [
            "algorithm",
            "map",
            "n_targets",
            "pattern",
            "n_points",
            "total_budget",
            "initial_budget",
            "query_index",
            "variant",
            "ablation_design",
            "factor",
            "level",
        ]
        if column in df.columns
    ]


def summarize_csv(path: Path):
    df = pd.read_csv(path)
    outdir = path.parent
    experiment = path.parent.name
    numeric = [column for column in NUMERIC_METRICS if column in df.columns]
    group_cols = descriptive_group_columns(df)
    if not group_cols or not numeric:
        return {}
    summary_data = df.replace([np.inf, -np.inf], np.nan)
    summary_data[numeric] = summary_data[numeric].apply(
        pd.to_numeric, errors="coerce"
    ).astype(float)
    summary = summary_data.groupby(group_cols, dropna=False)[numeric].agg(
        ["mean", "std", "median", "count", lambda x: x.quantile(0.25), lambda x: x.quantile(0.75)]
    )
    summary = summary.rename(columns={"<lambda_0>": "q25", "<lambda_1>": "q75"}, level=1)
    summary.to_csv(outdir / "summary.csv")
    processed_dir = ROOT / "results" / "processed" / experiment
    processed_dir.mkdir(parents=True, exist_ok=True)
    summary.to_csv(processed_dir / "summary.csv")

    if "algorithm" not in df.columns or not {"mission_id", "success"}.issubset(df.columns):
        return {}

    if experiment == "exp8_parameter_robustness":
        exported = sensitivity_tables(df)
        with pd.ExcelWriter(outdir / "statistics.xlsx", engine="openpyxl") as writer:
            metadata = pd.DataFrame([{
                "source": str(path),
                "analysis_unit": "mission mean over planner seeds",
                "design": "one-factor-at-a-time repeated measures",
                "reference_rule": "each non-reference level is paired to the configured reference level",
                "multiplicity": "Holm correction across all factor-level contrasts per endpoint",
            }])
            metadata.to_excel(writer, sheet_name="analysis_metadata", index=False)
            for name, table in exported.items():
                table.to_excel(writer, sheet_name=name[:31], index=False)
        _style_workbook(outdir / "statistics.xlsx")
        _write_processed_data_workbook(experiment, df, summary)
        return exported

    analysis_df = df
    conditions = infer_condition_cols(df)
    if experiment == "exp2_query_learning":
        analysis_df = derive_exp2_mission_endpoints(df)
        analysis_df.to_csv(outdir / "mission_endpoints.csv", index=False)
        analysis_df.to_csv(processed_dir / "mission_endpoints.csv", index=False)
        conditions = []
    elif experiment == "exp5_dynamic_repair":
        analysis_df = derive_exp5_event_endpoints(df)
        analysis_df.to_csv(outdir / "event_endpoints.csv", index=False)
        analysis_df.to_csv(processed_dir / "event_endpoints.csv", index=False)
        conditions = ["closure"]
    proposed = _proposed_label(path)
    inferential_metrics = [
        metric
        for metric in PRIMARY_ENDPOINTS.get(experiment, [])
        if metric in analysis_df.columns
    ]
    exported: dict[str, pd.DataFrame] = {}
    with pd.ExcelWriter(outdir / "statistics.xlsx", engine="openpyxl") as writer:
        metadata = pd.DataFrame(
            [
                {
                    "source": str(path),
                    "proposed_algorithm": proposed,
                    "analysis_unit": "mission after planner-seed aggregation",
                    "condition_columns": ", ".join(conditions) or "(none)",
                    "primary_endpoints": ", ".join(inferential_metrics),
                    "note": (
                        "Only registered primary endpoints are tested. Repeated-query "
                        "learning is collapsed to mission endpoints; dynamic repair uses "
                        "the change event plus the complete post-change tail. A non-finite "
                        "replicate makes that mission unavailable for path-quality inference."
                    ),
                }
            ]
        )
        metadata.to_excel(writer, sheet_name="analysis_metadata", index=False)
        exported["analysis_metadata"] = metadata
        for metric in inferential_metrics:
            paired = paired_comparisons_by_condition(
                analysis_df,
                metric,
                proposed=proposed,
                condition_cols=conditions,
            )
            paired.to_excel(writer, sheet_name=f"paired_{metric[:20]}", index=False)
            exported[f"paired_{metric}"] = paired

            # Exp.7 is a cross-map engineering benchmark.  Its pooled forest
            # must not average already-computed map-specific effects.  Instead
            # pool the original mission observations while preserving the map
            # in the pair identifier, aggregate planner seeds first, and then
            # compute one paired effect per baseline across the complete
            # benchmark profile.  This follows the same independent-unit rule
            # as the map-wise tests and prevents pseudoreplication.
            if experiment == "exp7_extended_benchmark":
                pooled_df = analysis_df.copy()
                if "map" not in pooled_df.columns:
                    raise AssertionError("Exp.7 pooled analysis requires a map column")
                pooled_df["mission_id"] = (
                    pooled_df["map"].astype(str)
                    + "::"
                    + pooled_df["mission_id"].astype(str)
                )
                pooled_conditions = (
                    ["comparison_scope"]
                    if "comparison_scope" in pooled_df.columns
                    else []
                )
                pooled = paired_comparisons_by_condition(
                    pooled_df,
                    metric,
                    proposed=proposed,
                    condition_cols=pooled_conditions,
                )
                pooled.to_excel(
                    writer,
                    sheet_name=f"pooled_{metric[:19]}",
                    index=False,
                )
                exported[f"pooled_{metric}"] = pooled

            friedman = friedman_by_condition(
                analysis_df, metric, condition_cols=conditions
            )
            friedman.to_excel(writer, sheet_name=f"friedman_{metric[:18]}", index=False)
            exported[f"friedman_{metric}"] = friedman
        success = success_summary(analysis_df, conditions)
        success.to_excel(writer, sheet_name="success_summary", index=False)
        exported["success_summary"] = success
        success_rate = paired_success_rate_by_condition(
            analysis_df, proposed=proposed, condition_cols=conditions
        )
        success_rate.to_excel(writer, sheet_name="paired_success_rate", index=False)
        exported["paired_success_rate"] = success_rate
        mcnemar = mcnemar_by_condition(
            analysis_df,
            proposed=proposed,
            condition_cols=conditions,
        )
        mcnemar.to_excel(writer, sheet_name="mcnemar_success", index=False)
        exported["mcnemar_success"] = mcnemar
    _style_workbook(outdir / "statistics.xlsx")
    endpoint_table = analysis_df if experiment in {"exp2_query_learning", "exp5_dynamic_repair"} else None
    _write_processed_data_workbook(experiment, df, summary, endpoint_table)
    return exported


def main():
    consolidated: dict[str, list[pd.DataFrame]] = {}
    for path in sorted((ROOT / "results").glob("exp*/raw.csv")):
        print("Analyzing", path)
        tables = summarize_csv(path)
        workbook = path.parent / "statistics.xlsx"
        if workbook.exists():
            workbook_dir = ROOT / "results" / "processed" / "workbooks"
            workbook_dir.mkdir(parents=True, exist_ok=True)
            shutil.copy2(workbook, workbook_dir / f"{path.parent.name}_statistics.xlsx")
        for name, table in tables.items():
            if table is None or table.empty or name == "analysis_metadata":
                continue
            enriched = table.copy()
            enriched.insert(0, "experiment", path.parent.name)
            consolidated.setdefault(name, []).append(enriched)

    report_dir = ROOT / "results" / "statistical_report"
    report_dir.mkdir(parents=True, exist_ok=True)
    with pd.ExcelWriter(report_dir / "all_experiments_statistics.xlsx", engine="openpyxl") as writer:
        protocol = pd.DataFrame([{
            "analysis_profile": "paper-profile statistical analysis",
            "independent_unit": "mission within exact experimental condition",
            "seed_handling": "planner seeds aggregated before inference",
            "continuous_tests": "primary: Wilcoxon signed-rank; secondary: paired t; paired bootstrap CI and effect sizes",
            "success_tests": "mission seed-rate Wilcoxon/bootstrap plus conservative exact McNemar robust-success check",
            "sensitivity_tests": "Friedman/Kendall W across levels plus reference-level paired contrasts",
            "multiplicity": "Holm correction within each registered endpoint family",
            "quick_mode_warning": "engineering validation only; not publication evidence",
        }])
        protocol.to_excel(writer, sheet_name="protocol", index=False)
        registry = primary_endpoint_registry()
        registry.to_excel(writer, sheet_name="primary_endpoints", index=False)
        registry.to_csv(report_dir / "primary_endpoints.csv", index=False)
        for name, frames in sorted(consolidated.items()):
            combined = pd.concat(frames, ignore_index=True, sort=False)
            combined.to_csv(report_dir / f"{name}.csv", index=False)
            combined.to_excel(writer, sheet_name=name[:31], index=False)
    _style_workbook(report_dir / "all_experiments_statistics.xlsx")


if __name__ == "__main__":
    main()
