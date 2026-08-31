from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import numpy as np
import pandas as pd

from figures.fig4 import (
    add_reference_ratio,
    color_for,
    descriptive_evidence_footer,
    export_plot_data,
    finish_axis,
    load_raw,
    mean_ci,
    mission_values,
    no_data,
    save_group_and_panels,
)
from mira_prm.visualization.style import PALETTE, apply_style


ALGORITHM_ORDER = [
    "A*",
    "PRM-Rebuild",
    "PRM",
    "PRM*",
    "HG-PRM",
    "LE-HG-PRM",
    "RRT",
    "RRT*",
    "IAPF",
    "MMD-RRT",
    "MIRA-PRM",
]


def plot_algorithm_intervals(axis, frame: pd.DataFrame, metric: str) -> None:
    """Plot one mission-level mean and 95% CI per algorithm."""

    if frame.empty or metric not in frame:
        no_data(axis)
        return
    values = mission_values(
        frame,
        ["algorithm"],
        metric,
        unit_columns=("map", "mission_id"),
    )
    labels = [
        label
        for label in ALGORITHM_ORDER
        if label in set(values["algorithm"].dropna())
    ]
    success_units = mission_values(
        frame,
        ["algorithm"],
        "success",
        unit_columns=("map", "mission_id"),
    )
    positions = np.arange(len(labels), dtype=float)
    plotted = False
    for position, label in zip(positions, labels):
        estimate, low, high, _ = mean_ci(
            values.loc[values["algorithm"].eq(label), metric]
        )
        if not np.isfinite(estimate):
            continue
        axis.errorbar(
            estimate,
            position,
            xerr=np.asarray(
                [[max(0.0, estimate - low)], [max(0.0, high - estimate)]]
            ),
            fmt="o",
            markersize=5.5 if label == "MIRA-PRM" else 4.2,
            color=color_for(label),
            markeredgecolor=PALETTE["free"],
            markeredgewidth=0.45,
            elinewidth=0.9,
            capsize=2.2,
            zorder=4,
        )
        plotted = True
    if not plotted:
        no_data(axis)
        return
    axis.set_yticks(positions)
    tick_labels = []
    for label in labels:
        outcomes = success_units.loc[success_units["algorithm"].eq(label), "success"]
        succeeded = int(pd.to_numeric(outcomes, errors="coerce").fillna(0).sum())
        total = int(len(outcomes))
        tick_labels.append(
            label if succeeded == total else f"{label} ({succeeded}/{total})"
        )
    axis.set_yticklabels(tick_labels)
    axis.invert_yaxis()


def main() -> None:
    apply_style()
    data = load_raw("exp7_extended_benchmark/raw.csv")
    if not data.empty:
        data["success"] = pd.to_numeric(data["success"], errors="coerce")
        data = add_reference_ratio(data)
    export_plot_data(data, "Fig9_cross_family_benchmark_source")

    def planning_time(axis) -> None:
        plot_algorithm_intervals(axis, data, "total_planning_time")
        axis.set_xscale("log")
        axis.set_title("Cross-family planning efficiency")
        finish_axis(axis, "Mission planning time (s; log scale)", "Algorithm")

    def path_quality(axis) -> None:
        plot_algorithm_intervals(axis, data, "plot_ratio")
        axis.axvline(1.0, color=PALETTE["ink"], linewidth=0.72, linestyle=":")
        axis.set_title("Cross-family path quality")
        finish_axis(axis, "Normalized path length", "Algorithm")

    def directional_complexity(axis) -> None:
        plot_algorithm_intervals(axis, data, "mean_turn_count")
        axis.set_title("Directional complexity (successful)")
        finish_axis(axis, "Mean turn count per segment", "Algorithm")

    def obstacle_clearance(axis) -> None:
        plot_algorithm_intervals(axis, data, "mean_min_clearance")
        axis.set_title("Obstacle clearance (successful)")
        finish_axis(axis, "Mean minimum clearance (cells)", "Algorithm")

    save_group_and_panels(
        [planning_time, path_quality, directional_complexity, obstacle_clearance],
        "Fig9_cross_family_benchmark",
        [
            "Fig9_planning_efficiency",
            "Fig9_path_quality",
            "Fig9_turn_count",
            "Fig9_minimum_clearance",
        ],
        legend_order=None,
        panel_legends=False,
        figsize=(5.91, 5.0),
        hspace=0.48,
        left_margin=0.19,
        wspace=0.38,
        footer_text=descriptive_evidence_footer(
            data,
            study="cross-family profile",
            extra=(
                "PRM-Rebuild is an execution-mode control. Parentheses show "
                "successful/total mission units."
            ),
        ),
    )


if __name__ == "__main__":
    main()
