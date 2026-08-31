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
    line_summary,
    load_raw,
    mean_ci,
    mission_values,
    no_data,
    save_group_and_panels,
)
from mira_prm.visualization.style import PALETTE, algorithm_style, apply_style


METHOD_ORDER = ["Local repair", "Full MIRA rebuild"]


def _intervention_query(data: pd.DataFrame) -> int | None:
    """Return the common map-change index or reject an ambiguous campaign."""

    if data.empty or "change_query" not in data:
        return None
    values = pd.to_numeric(data["change_query"], errors="coerce").dropna().unique()
    if len(values) != 1:
        raise RuntimeError(
            "Dynamic-repair conditions must share one change_query; a single "
            "event marker would otherwise misrepresent part of the dataset."
        )
    return int(values[0])


def _method_interval(axis, frame: pd.DataFrame, metric: str) -> None:
    """Draw method-level mean and 95% CI for the intervention query."""

    values = mission_values(
        frame,
        ["algorithm"],
        metric,
        unit_columns=("closure", "mission_id"),
    )
    labels = [label for label in METHOD_ORDER if label in set(values.get("algorithm", []))]
    if not labels:
        no_data(axis)
        return

    positions = np.arange(len(labels), dtype=float)
    for position, label in zip(positions, labels):
        estimate, low, high, _ = mean_ci(
            values.loc[values["algorithm"].eq(label), metric]
        )
        if not np.isfinite(estimate):
            continue
        visual = algorithm_style(label)
        axis.errorbar(
            estimate,
            position,
            xerr=np.asarray(
                [[max(0.0, estimate - low)], [max(0.0, high - estimate)]]
            ),
            fmt=visual["marker"],
            markersize=5.0,
            color=color_for(label),
            markeredgecolor=PALETTE["free"],
            markeredgewidth=0.5,
            elinewidth=0.9,
            capsize=2.2,
            zorder=4,
        )
    axis.set_yticks(positions)
    axis.set_yticklabels(labels)
    axis.invert_yaxis()


def main() -> None:
    apply_style()
    data = load_raw("exp5_dynamic_repair/raw.csv")
    if not data.empty:
        data["algorithm"] = data["algorithm"].replace(
            {
                "local_repair": "Local repair",
                "full_rebuild": "Full MIRA rebuild",
            }
        )
        data = add_reference_ratio(data, source_metric="path_length")

    change_query = _intervention_query(data)
    event = (
        data.loc[data["query_index"].eq(change_query)].copy()
        if change_query is not None
        else data.copy()
    )
    export_plot_data(data, "Fig7_dynamic_repair_source")

    def mark_intervention(axis) -> None:
        if change_query is None:
            return
        axis.axvline(
            change_query,
            color=PALETTE["repair"],
            linewidth=0.9,
            linestyle="--",
        )
        axis.text(
            change_query + 0.12,
            0.97,
            "map update",
            transform=axis.get_xaxis_transform(),
            va="top",
            fontsize=8.0,
            color=PALETTE["ink"],
        )

    def update_latency(axis) -> None:
        # Use the externally measured wall-clock boundary shared by both
        # repair modes; planner-internal timers are diagnostic only.
        _method_interval(axis, event, "repair_wall_time")
        axis.set_title("Update latency at intervention")
        finish_axis(axis, "Roadmap update time (s)", "Method")

    def event_response_panel(axis) -> None:
        _method_interval(axis, event, "event_total_time")
        axis.set_title("Update plus first-query response")
        finish_axis(axis, "End-to-end event time (s)", "Method")

    def event_response(axis) -> None:
        event_response_panel(axis)
        # The grouped right column shares labels with its left neighbour.
        axis.set_ylabel("")
        axis.set_yticklabels([])

    def response_over_time(axis) -> None:
        line_summary(
            axis,
            data,
            "query_index",
            "event_total_time",
            order=METHOD_ORDER,
            unit_columns=("closure", "mission_id"),
        )
        mark_intervention(axis)
        axis.set_title("Response around the map update")
        finish_axis(axis, "Query index", "Response time (s)")

    def quality_over_time(axis) -> None:
        line_summary(
            axis,
            data,
            "query_index",
            "plot_ratio",
            order=METHOD_ORDER,
            unit_columns=("closure", "mission_id"),
        )
        mark_intervention(axis)
        axis.axhline(1.0, color=PALETTE["ink"], linewidth=0.72, linestyle=":")
        axis.set_title("Path quality after the update")
        finish_axis(axis, "Query index", "Normalized path length")

    save_group_and_panels(
        [update_latency, event_response, response_over_time, quality_over_time],
        "Fig7_dynamic_repair",
        [
            "Fig7_update_latency",
            "Fig7_event_response",
            "Fig7_online_response",
            "Fig7_post_change_quality",
        ],
        panel_plotters=[
            update_latency,
            event_response_panel,
            response_over_time,
            quality_over_time,
        ],
        legend_order=METHOD_ORDER,
        legend_columns=2,
        figsize=(5.91, 4.75),
        hspace=0.52,
        left_margin=0.20,
        wspace=0.30,
        footer_text=descriptive_evidence_footer(
            data,
            study="dynamic-repair profile",
            extra=(
                "Full MIRA rebuild reruns the same planner after the map change; "
                "it is unrelated to PRM-Rebuild."
            ),
        ),
    )


if __name__ == "__main__":
    main()
