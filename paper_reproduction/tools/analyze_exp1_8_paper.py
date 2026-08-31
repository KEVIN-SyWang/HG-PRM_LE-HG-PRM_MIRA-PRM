from __future__ import annotations

"""Create an auditable paper-facing analysis bundle for Exp.1--8.

Placement
---------
Copy this file to ``tools/analyze_exp1_8_paper.py`` in the project root, then run

    python tools/analyze_exp1_8_paper.py

The script reads only ``results/exp1_*`` through ``results/exp8_*`` ``raw.csv``
files and writes all outputs to ``results/analysis_exp1_8_paper``.  It does not
modify raw data.
"""

import hashlib
import json
import sys
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd


ROOT = Path(__file__).resolve().parents[1]
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

from analyze_all import (  # noqa: E402
    PRIMARY_ENDPOINTS,
    derive_exp2_mission_endpoints,
    derive_exp5_event_endpoints,
    sensitivity_tables,
)
from mira_prm.analysis.statistics import (  # noqa: E402
    infer_condition_cols,
    mcnemar_by_condition,
    paired_comparisons_by_condition,
    paired_success_rate_by_condition,
)


RESULTS = ROOT / "results"
OUTPUT = RESULTS / "analysis_exp1_8_paper"
EXPERIMENTS = [
    "exp1_mission_scale",
    "exp2_query_learning",
    "exp3_matched_budget",
    "exp4_target_distribution",
    "exp5_dynamic_repair",
    "exp6_ablation",
    "exp7_extended_benchmark",
    "exp8_parameter_robustness",
]


def _sha256(path: Path) -> str:
    digest = hashlib.sha256()
    with path.open("rb") as handle:
        for chunk in iter(lambda: handle.read(1024 * 1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def _strict_mean(values: Iterable[object]) -> float:
    numeric = pd.to_numeric(pd.Series(list(values)), errors="coerce").to_numpy(float)
    if len(numeric) == 0 or not np.all(np.isfinite(numeric)):
        return float("nan")
    return float(np.mean(numeric))


def _groupby(frame: pd.DataFrame, keys: list[str]):
    """Use dropna=False when supported, with a safe fallback for old pandas."""
    try:
        return frame.groupby(keys, sort=True, dropna=False)
    except TypeError:
        # Experimental condition keys are required and non-null in the locked
        # Exp.1--8 schema, so old-pandas default NA dropping is immaterial here.
        return frame.groupby(keys, sort=True)


def _analysis_frame(
    experiment: str, raw: pd.DataFrame
) -> tuple[pd.DataFrame, list[str], str]:
    if experiment == "exp2_query_learning":
        return (
            derive_exp2_mission_endpoints(raw),
            [],
            "48 query rows collapsed to one endpoint per algorithm-mission-seed",
        )
    if experiment == "exp5_dynamic_repair":
        return (
            derive_exp5_event_endpoints(raw),
            ["closure"],
            "change event plus complete post-change tail collapsed per algorithm-closure-mission-seed",
        )
    return raw.copy(), infer_condition_cols(raw), "raw planner-run record"


def _mission_level(
    experiment: str,
    frame: pd.DataFrame,
    conditions: list[str],
) -> pd.DataFrame:
    metrics = [m for m in PRIMARY_ENDPOINTS[experiment] if m in frame.columns]
    keys = conditions + ["algorithm", "mission_id"]
    rows: list[dict[str, object]] = []
    for key, group in _groupby(frame, keys):
        values = key if isinstance(key, tuple) else (key,)
        row: dict[str, object] = dict(zip(keys, values))
        success = pd.to_numeric(group["success"], errors="coerce")
        row["planner_seeds"] = int(len(group))
        row["seed_success_rate"] = float(success.mean())
        row["robust_success"] = int(bool((success == 1).all()))
        for metric in metrics:
            row[metric] = _strict_mean(group[metric])
        rows.append(row)
    return pd.DataFrame(rows)


def _descriptive(
    experiment: str,
    mission: pd.DataFrame,
    conditions: list[str],
) -> pd.DataFrame:
    metrics = [m for m in PRIMARY_ENDPOINTS[experiment] if m in mission.columns]
    keys = conditions + ["algorithm"]
    rows: list[dict[str, object]] = []
    for key, group in _groupby(mission, keys):
        values = key if isinstance(key, tuple) else (key,)
        row: dict[str, object] = dict(zip(keys, values))
        row["n_missions"] = int(len(group))
        row["seed_success_rate"] = float(group["seed_success_rate"].mean())
        row["robust_success_missions"] = int(group["robust_success"].sum())
        row["robust_success_rate"] = float(group["robust_success"].mean())
        for metric in metrics:
            values_finite = pd.to_numeric(group[metric], errors="coerce")
            values_finite = values_finite[np.isfinite(values_finite)]
            row[f"{metric}_mean"] = (
                float(values_finite.mean()) if len(values_finite) else np.nan
            )
            row[f"{metric}_median"] = (
                float(values_finite.median()) if len(values_finite) else np.nan
            )
            row[f"{metric}_n"] = int(len(values_finite))
        rows.append(row)
    return pd.DataFrame(rows)


def _paper_claim_rows(
    experiment: str,
    raw_path: Path,
    mission: pd.DataFrame,
    conditions: list[str],
    endpoint_rule: str,
) -> list[dict[str, object]]:
    """Export every paper-facing descriptive cell in long, traceable form."""
    metrics = [
        "seed_success_rate",
        "robust_success",
        *[m for m in PRIMARY_ENDPOINTS[experiment] if m in mission.columns],
    ]

    # The paper reports several pooled development summaries.  Conditions that
    # define a displayed subgroup are retained; map and pattern are pooled only
    # where the manuscript explicitly describes a multi-map campaign average.
    display_conditions = {
        "exp1_mission_scale": ["n_targets"],
        "exp2_query_learning": [],
        "exp3_matched_budget": ["total_budget", "comparison_scope"],
        "exp4_target_distribution": ["pattern"],
        "exp5_dynamic_repair": ["closure"],
        "exp6_ablation": ["ablation_design"],
        "exp7_extended_benchmark": ["comparison_scope"],
        "exp8_parameter_robustness": ["factor", "level"],
    }[experiment]
    group_keys = display_conditions + ["algorithm"]
    rows: list[dict[str, object]] = []
    for key, group in _groupby(mission, group_keys):
        values = key if isinstance(key, tuple) else (key,)
        labels = dict(zip(group_keys, values))
        for metric in metrics:
            finite = pd.to_numeric(group[metric], errors="coerce")
            finite = finite[np.isfinite(finite)]
            if not len(finite):
                continue
            aggregation = "mean across independent mission units after seed aggregation"
            value = float(finite.mean())
            if metric == "robust_success":
                aggregation = "proportion of mission units with success under every configured seed"
            rows.append(
                {
                    "experiment": experiment,
                    **labels,
                    "metric": metric,
                    "value": value,
                    "n_mission_units": int(len(group)),
                    "n_finite_values": int(len(finite)),
                    "canonical_source": raw_path.relative_to(ROOT).as_posix(),
                    "source_columns": (
                        "success"
                        if metric in {"seed_success_rate", "robust_success"}
                        else metric
                    ),
                    "seed_level_transformation": endpoint_rule,
                    "mission_level_aggregation": aggregation,
                }
            )
    return rows


def _write_workbook(
    source_index: pd.DataFrame,
    claim_values: pd.DataFrame,
    descriptive_tables: dict[str, pd.DataFrame],
) -> None:
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    destination = OUTPUT / "exp1_8_paper_analysis.xlsx"
    with pd.ExcelWriter(destination, engine="openpyxl") as writer:
        source_index.to_excel(writer, sheet_name="SOURCE_INDEX", index=False)
        claim_values.to_excel(writer, sheet_name="CLAIM_VALUES", index=False)
        for experiment, table in descriptive_tables.items():
            table.to_excel(writer, sheet_name=experiment.replace("exp", "E")[:31], index=False)

    workbook = load_workbook(destination)
    for sheet in workbook.worksheets:
        sheet.freeze_panes = "A2"
        if sheet.max_row and sheet.max_column:
            sheet.auto_filter.ref = sheet.dimensions
        for cell in sheet[1]:
            cell.font = Font(bold=True, color="30343B")
            cell.fill = PatternFill("solid", fgColor="E8EEF5")
            cell.alignment = Alignment(horizontal="center", vertical="center", wrap_text=True)
        for column in sheet.columns:
            cells = list(column)
            width = min(
                42,
                max(10, max((len(str(c.value)) if c.value is not None else 0 for c in cells[:250]), default=0) + 2),
            )
            sheet.column_dimensions[cells[0].column_letter].width = width
    workbook.save(destination)


def main() -> int:
    OUTPUT.mkdir(parents=True, exist_ok=True)
    source_rows: list[dict[str, object]] = []
    claim_rows: list[dict[str, object]] = []
    descriptive_tables: dict[str, pd.DataFrame] = {}

    for experiment in EXPERIMENTS:
        raw_path = RESULTS / experiment / "raw.csv"
        if not raw_path.exists():
            raise FileNotFoundError(f"required paper dataset is missing: {raw_path}")
        raw = pd.read_csv(raw_path, low_memory=False)
        modes = sorted(set(raw["mode"].astype(str))) if "mode" in raw else []
        if modes != ["paper"]:
            raise AssertionError(
                f"{experiment} must contain paper-mode records only; found mode={modes}"
            )
        if raw.duplicated().any():
            raise AssertionError(f"{experiment} contains exact duplicate rows")

        frame, conditions, endpoint_rule = _analysis_frame(experiment, raw)
        mission = _mission_level(experiment, frame, conditions)
        descriptive = _descriptive(experiment, mission, conditions)
        mission.to_csv(OUTPUT / f"{experiment}_mission_level.csv", index=False)
        descriptive.to_csv(OUTPUT / f"{experiment}_descriptive.csv", index=False)
        descriptive_tables[experiment] = descriptive

        source_rows.append(
            {
                "experiment": experiment,
                "relative_path": raw_path.relative_to(ROOT).as_posix(),
                "sha256": _sha256(raw_path),
                "rows": int(len(raw)),
                "columns": int(len(raw.columns)),
                "mode": "paper",
                "mission_ids": int(raw["mission_id"].nunique()),
                "planner_seeds": int(raw["seed"].nunique()),
                "endpoint_rule": endpoint_rule,
            }
        )
        claim_rows.extend(
            _paper_claim_rows(
                experiment, raw_path, mission, conditions, endpoint_rule
            )
        )

        if experiment == "exp8_parameter_robustness":
            for name, table in sensitivity_tables(raw).items():
                table.to_csv(OUTPUT / f"{experiment}_{name}.csv", index=False)
            continue

        proposed = "local_repair" if experiment == "exp5_dynamic_repair" else "MIRA-PRM"
        for metric in PRIMARY_ENDPOINTS[experiment]:
            if metric not in frame.columns:
                continue
            paired = paired_comparisons_by_condition(
                frame,
                metric,
                proposed=proposed,
                condition_cols=conditions,
            )
            paired.to_csv(OUTPUT / f"{experiment}_paired_{metric}.csv", index=False)

            if experiment == "exp7_extended_benchmark":
                pooled = frame.copy()
                pooled["mission_id"] = (
                    pooled["map"].astype(str)
                    + "::"
                    + pooled["mission_id"].astype(str)
                )
                pooled_conditions = (
                    ["comparison_scope"] if "comparison_scope" in pooled else []
                )
                paired_comparisons_by_condition(
                    pooled,
                    metric,
                    proposed=proposed,
                    condition_cols=pooled_conditions,
                ).to_csv(OUTPUT / f"{experiment}_pooled_{metric}.csv", index=False)

        paired_success_rate_by_condition(
            frame,
            proposed=proposed,
            condition_cols=conditions,
        ).to_csv(OUTPUT / f"{experiment}_paired_success_rate.csv", index=False)
        mcnemar_by_condition(
            frame,
            proposed=proposed,
            condition_cols=conditions,
        ).to_csv(OUTPUT / f"{experiment}_mcnemar_success.csv", index=False)

    source_index = pd.DataFrame(source_rows)
    claim_values = pd.DataFrame(claim_rows)
    source_index.to_csv(OUTPUT / "source_index.csv", index=False)
    claim_values.to_csv(OUTPUT / "claim_values_long.csv", index=False)

    try:
        output_label = OUTPUT.relative_to(ROOT).as_posix()
    except ValueError:
        output_label = str(OUTPUT)
    metadata = {
        "scope": "Exp.1--8 full-scale development campaigns only",
        "canonical_inputs": [row["relative_path"] for row in source_rows],
        "independent_unit": "mission within exact experimental condition",
        "seed_handling": "aggregate planner seeds before mission-level summaries and inference",
        "output_directory": output_label,
        "script_sha256": _sha256(Path(__file__)),
    }
    (OUTPUT / "analysis_metadata.json").write_text(
        json.dumps(metadata, indent=2, ensure_ascii=False), encoding="utf-8"
    )
    _write_workbook(source_index, claim_values, descriptive_tables)
    print(f"Wrote auditable Exp.1--8 paper analysis to {OUTPUT}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
