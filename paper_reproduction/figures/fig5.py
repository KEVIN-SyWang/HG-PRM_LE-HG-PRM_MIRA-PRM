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
    descriptive_evidence_footer,
    finish_axis,
    line_summary,
    load_raw,
    export_plot_data,
    save_group_and_panels,
)
from mira_prm.visualization.style import PALETTE, apply_style


def _ensure_cumulative_time(frame: pd.DataFrame) -> pd.DataFrame:
    if frame.empty or "cumulative_planning_time" in frame:
        return frame
    data = frame.sort_values(
        [column for column in ["algorithm", "mission_id", "seed", "query_index"] if column in frame]
    ).copy()
    keys = [column for column in ["algorithm", "mission_id", "seed"] if column in data]
    data["_query_cumulative"] = data.groupby(keys, dropna=False)["planning_time"].cumsum()
    if "build_time" in data:
        initial = data.groupby(keys, dropna=False)["build_time"].transform("first")
    else:
        initial = 0.0
    data["cumulative_planning_time"] = data["_query_cumulative"] + initial
    return data.drop(columns=["_query_cumulative"])


def _epoch_guides(ax, frame: pd.DataFrame) -> None:
    if frame.empty or not {"query_index", "epoch"}.issubset(frame.columns):
        return
    epochs = (
        frame[["query_index", "epoch"]]
        .drop_duplicates()
        .sort_values("query_index")
    )
    starts = epochs.groupby("epoch", as_index=False).query_index.min()
    for _, row in starts.iloc[1:].iterrows():
        ax.axvline(
            float(row.query_index) - 0.5,
            color=PALETTE.get("ink", "#263238"),
            linewidth=0.65,
            linestyle=":",
            zorder=1,
        )


def main() -> None:
    apply_style()
    data = load_raw("exp2_query_learning/raw.csv")
    data = _ensure_cumulative_time(data)
    if not data.empty:
        data = add_reference_ratio(data, source_metric="path_length")
    export_plot_data(data, "Fig5_online_refinement_source")

    order = ["PRM", "Mission-only", "Feedback-only", "MIRA-PRM"]

    def quality_panel(ax):
        line_summary(ax, data, "query_index", "plot_ratio", order=order, unit_columns=("mission_id",))
        _epoch_guides(ax, data)
        ax.axhline(1.0, color=PALETTE["ink"], lw=0.72, ls=":")
        ax.set_title("Repeated-query path quality")
        finish_axis(ax, "Query index", "Normalized path length")

    def additions_panel(ax):
        line_summary(ax, data, "query_index", "nodes_added", order=order, unit_columns=("mission_id",))
        _epoch_guides(ax, data)
        ax.set_title("Feedback intervention")
        finish_axis(ax, "Query index", "Feedback nodes added")

    def graph_panel(ax):
        line_summary(ax, data, "query_index", "graph_nodes", order=order, unit_columns=("mission_id",))
        _epoch_guides(ax, data)
        ax.set_title("Roadmap maturation")
        finish_axis(ax, "Query index", "Roadmap nodes")

    save_group_and_panels(
        [quality_panel, additions_panel, graph_panel],
        "Fig5_online_refinement",
        ["Fig5_path_quality", "Fig5_feedback_intervention", "Fig5_roadmap_maturation"],
        shape=(1, 3), figsize=(5.91, 3.20), legend_order=order,
        legend_columns=4, bottom_margin=0.34, hspace=0.20,
        footer_text=descriptive_evidence_footer(data, study="online-refinement profile"),
    )


if __name__ == "__main__":
    main()
