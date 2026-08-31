from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import pandas as pd

from figures.fig4 import (
    add_reference_ratio,
    descriptive_evidence_footer,
    export_plot_data,
    finish_axis,
    grouped_points,
    line_summary,
    load_raw,
    save_group_and_panels,
)
from mira_prm.visualization.style import PALETTE, apply_style


def main() -> None:
    apply_style()
    budget = load_raw(
        "exp3_matched_budget/raw.csv",
        "exp3_sparse_initialization/raw.csv",
    )
    distribution = load_raw("exp4_target_distribution/raw.csv")
    if not budget.empty:
        budget["success"] = pd.to_numeric(budget["success"], errors="coerce")
        budget = add_reference_ratio(budget)
    if not distribution.empty:
        distribution["success"] = pd.to_numeric(
            distribution["success"], errors="coerce"
        )
        distribution = add_reference_ratio(distribution)
        distribution["pattern_plot"] = distribution["pattern"].replace(
            {
                "clustered": "Clustered",
                "distributed": "Distributed",
                "cross_zone": "Cross-zone",
                "alternating": "Alternating",
            }
        )
    export_plot_data(budget, "Fig6_matched_budget_source")
    export_plot_data(distribution, "Fig6_target_distribution_source")

    # Only persistent-roadmap methods support a matched resident-node claim.
    # Per-query HG variants remain in the source table as contextual methods,
    # but they are not pooled into the equal-budget panels.
    budget_order = [
        "PRM",
        "PRM*",
        "Structure-PRM",
        "Mission-static",
        "MIRA-PRM",
    ]
    distribution_order = [
        "A*",
        "PRM",
        "PRM*",
        "HG-PRM",
        "LE-HG-PRM",
        "MIRA-PRM",
    ]
    patterns = ["Clustered", "Distributed", "Cross-zone", "Alternating"]
    budget_rows = (
        budget.loc[budget["algorithm"].isin(budget_order)]
        if not budget.empty
        else budget
    )

    def budget_success(axis) -> None:
        line_summary(
            axis,
            budget_rows,
            "total_budget",
            "success",
            order=budget_order,
            unit_columns=("map", "mission_id"),
        )
        axis.set_title("Matched resident-budget reliability")
        finish_axis(axis, "Resident node budget", "Mission success", percent=True)

    def budget_quality(axis) -> None:
        line_summary(
            axis,
            budget_rows,
            "total_budget",
            "plot_ratio",
            order=budget_order,
            unit_columns=("map", "mission_id"),
        )
        axis.axhline(1.0, color=PALETTE["ink"], linewidth=0.72, linestyle=":")
        axis.set_title("Matched resident-budget path quality")
        finish_axis(axis, "Resident node budget", "Normalized path length")

    def distribution_quality(axis) -> None:
        grouped_points(
            axis,
            distribution,
            "pattern_plot",
            "plot_ratio",
            category_order=patterns,
            hue_order=distribution_order,
            unit_columns=("map", "mission_id"),
        )
        axis.axhline(1.0, color=PALETTE["ink"], linewidth=0.72, linestyle=":")
        axis.set_title("Target-distribution path quality")
        axis.tick_params(axis="x", rotation=10)
        finish_axis(axis, "Target distribution", "Normalized path length")

    def distribution_time(axis) -> None:
        grouped_points(
            axis,
            distribution,
            "pattern_plot",
            "total_planning_time",
            category_order=patterns,
            hue_order=distribution_order,
            unit_columns=("map", "mission_id"),
        )
        axis.set_title("Target-distribution planning time")
        axis.tick_params(axis="x", rotation=10)
        finish_axis(axis, "Target distribution", "Mission planning time (s)")

    save_group_and_panels(
        [
            budget_success,
            budget_quality,
            distribution_quality,
            distribution_time,
        ],
        "Fig6_budget_and_distribution",
        [
            "Fig6_matched_budget_reliability",
            "Fig6_matched_budget_quality",
            "Fig6_distribution_quality",
            "Fig6_distribution_time",
        ],
        legend_order=[
            "A*",
            *budget_order[:-1],
            "HG-PRM",
            "LE-HG-PRM",
            "MIRA-PRM",
        ],
        legend_columns=4,
        figsize=(5.91, 5.0),
        hspace=0.62,
        left_margin=0.105,
        footer_text=descriptive_evidence_footer(
            pd.concat([budget, distribution], ignore_index=True, sort=False),
            study="budget and target-distribution profiles",
        ),
    )


if __name__ == "__main__":
    main()
