from __future__ import annotations

import inspect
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
CONFIGURED_SCOPE = "configured_profile_cross_family"


def horizontal_boxes(axis, frame: pd.DataFrame, metric: str) -> None:
    """Draw mission-level horizontal boxplots in a stable algorithm order."""

    values = (
        mission_values(
            frame,
            ["algorithm"],
            metric,
            unit_columns=("map", "mission_id"),
        )
        if not frame.empty
        else pd.DataFrame()
    )
    labels = [
        label
        for label in ALGORITHM_ORDER
        if not values.empty and label in set(values["algorithm"].dropna())
    ]
    if not labels:
        no_data(axis)
        return
    distributions = [
        pd.to_numeric(
            values.loc[values["algorithm"].eq(label), metric], errors="coerce"
        )
        .dropna()
        .to_numpy()
        for label in labels
    ]
    success_units = mission_values(
        frame,
        ["algorithm"],
        "success",
        unit_columns=("map", "mission_id"),
    )
    tick_labels = []
    for label in labels:
        outcomes = success_units.loc[
            success_units["algorithm"].eq(label), "success"
        ]
        succeeded = int(pd.to_numeric(outcomes, errors="coerce").fillna(0).sum())
        total = int(len(outcomes))
        tick_labels.append(
            label if succeeded == total else f"{label} ({succeeded}/{total})"
        )
    # Matplotlib 3.10 introduced ``orientation`` while older supported
    # versions use ``vert``.  Likewise, ``labels`` was renamed to
    # ``tick_labels`` in 3.9.  Select the available keyword at runtime so the
    # repository's declared Matplotlib >=3.7 requirement remains truthful.
    boxplot_parameters = inspect.signature(axis.boxplot).parameters
    boxplot_kwargs = {
        "patch_artist": True,
        "showfliers": True,
        "widths": 0.55,
        "medianprops": {"color": PALETTE["ink"], "linewidth": 1.0},
        "whiskerprops": {"color": PALETTE["muted_ink"], "linewidth": 0.75},
        "capprops": {"color": PALETTE["muted_ink"], "linewidth": 0.75},
        "flierprops": {
            "marker": "o",
            "markersize": 2.1,
            "markerfacecolor": PALETTE["muted_ink"],
            "markeredgecolor": "none",
        },
    }
    if "orientation" in boxplot_parameters:
        boxplot_kwargs["orientation"] = "horizontal"
    else:
        boxplot_kwargs["vert"] = False
    if "tick_labels" in boxplot_parameters:
        boxplot_kwargs["tick_labels"] = tick_labels
    else:
        boxplot_kwargs["labels"] = tick_labels
    boxes = axis.boxplot(distributions, **boxplot_kwargs)
    for patch, label in zip(boxes["boxes"], labels):
        patch.set_facecolor(color_for(label))
        patch.set_edgecolor(PALETTE["free"])
        patch.set_linewidth(0.5)
    axis.invert_yaxis()


def load_effect_statistics(path: Path) -> pd.DataFrame:
    """Load the single registered Exp.7 comparison scope used by Fig. 11."""

    if not path.exists():
        return pd.DataFrame()
    statistics = pd.read_csv(path)
    if "experiment" in statistics:
        statistics = statistics.loc[
            statistics["experiment"].eq("exp7_extended_benchmark")
        ].copy()
    if "comparison_scope" in statistics:
        statistics = statistics.loc[
            statistics["comparison_scope"].eq(CONFIGURED_SCOPE)
        ].copy()
    return statistics.reset_index(drop=True)


def effect_forest(axis, statistics: pd.DataFrame, title: str) -> None:
    """Draw the published Exp.7 pooled effect row for each baseline.

    The statistical report may contain several experiments or comparison
    scopes.  Selecting an arbitrary first row would make the figure depend on
    CSV order, so each algorithm must resolve to exactly one configured-scope
    record.
    """

    if statistics.empty:
        no_data(axis, "Run analyze_all.py to populate pooled Exp.7 statistics")
        return
    if "comparison" not in statistics:
        no_data(axis)
        return

    statistics["baseline"] = statistics["comparison"].str.replace(
        "MIRA-PRM vs ", "", regex=False
    )
    baselines = [
        label
        for label in ALGORITHM_ORDER
        if label != "MIRA-PRM" and label in set(statistics["baseline"])
    ]
    rows: list[tuple[str, float, float, float, int, int]] = []
    for baseline in baselines:
        candidates = statistics.loc[statistics["baseline"].eq(baseline)]
        if len(candidates) != 1:
            raise RuntimeError(
                f"Expected one {CONFIGURED_SCOPE!r} pooled row for {baseline}; "
                f"observed {len(candidates)}."
            )
        row = candidates.iloc[0]
        estimate = float(pd.to_numeric(row.get("mean_difference"), errors="coerce"))
        low = float(
            pd.to_numeric(row.get("mean_difference_ci95_low"), errors="coerce")
        )
        high = float(
            pd.to_numeric(row.get("mean_difference_ci95_high"), errors="coerce")
        )
        if np.isfinite(estimate):
            rows.append(
                (
                    baseline,
                    estimate,
                    low,
                    high,
                    int(row.get("n_pairs", 0)),
                    int(row.get("n_candidate_missions", 0)),
                )
            )

    if not rows:
        no_data(axis)
        return
    positions = np.arange(len(rows), dtype=float)
    tick_labels = []
    for position, (baseline, estimate, low, high, n_pairs, candidates) in zip(
        positions, rows
    ):
        color = color_for(baseline)
        if np.isfinite([low, high]).all():
            axis.errorbar(
                estimate,
                position,
                xerr=np.asarray(
                    [[max(0.0, estimate - low)], [max(0.0, high - estimate)]]
                ),
                fmt="o",
                color=color,
                markeredgecolor=PALETTE["free"],
                markeredgewidth=0.4,
                elinewidth=0.85,
                capsize=2.0,
            )
            tick_labels.append(baseline)
        else:
            # Keep a small-n estimate visible while making the missing
            # interval and not-testable status impossible to overlook.
            axis.scatter(
                estimate,
                position,
                marker="o",
                s=28,
                facecolors="none",
                edgecolors=color,
                linewidths=1.0,
                zorder=4,
            )
            tick_labels.append(
                f"{baseline} ({n_pairs}/{candidates})"
            )
    axis.axvline(0.0, color=PALETTE["ink"], linewidth=0.7, linestyle=":")
    axis.set_yticks(positions)
    axis.set_yticklabels(tick_labels)
    axis.invert_yaxis()
    axis.set_title(title)


def main() -> None:
    apply_style()
    raw = load_raw("exp7_extended_benchmark/raw.csv")
    if not raw.empty:
        raw = add_reference_ratio(raw)
    export_plot_data(raw, "Fig11_distribution_source")
    statistics_dir = ROOT / "results" / "statistical_report"
    path_effects = load_effect_statistics(
        statistics_dir / "pooled_mean_reference_ratio.csv"
    )
    time_effects = load_effect_statistics(
        statistics_dir / "pooled_total_planning_time.csv"
    )
    effect_sources = []
    for panel_name, source_name, statistics in (
        ("path_quality", "pooled_mean_reference_ratio.csv", path_effects),
        ("planning_time", "pooled_total_planning_time.csv", time_effects),
    ):
        if statistics.empty:
            continue
        annotated = statistics.copy()
        annotated.insert(0, "effect_panel", panel_name)
        annotated.insert(1, "source_csv", source_name)
        effect_sources.append(annotated)
    export_plot_data(
        pd.concat(effect_sources, ignore_index=True)
        if effect_sources
        else pd.DataFrame(),
        "Fig11_effects_source",
    )

    def time_distribution(axis) -> None:
        horizontal_boxes(axis, raw, "total_planning_time")
        axis.set_xscale("log")
        axis.set_title("Mission-time distributions")
        finish_axis(axis, "Mission planning time (s; log scale)", "Algorithm")

    def path_distribution_panel(axis) -> None:
        horizontal_boxes(axis, raw, "plot_ratio")
        axis.axvline(1.0, color=PALETTE["ink"], linewidth=0.7, linestyle=":")
        axis.set_title("Path quality (successful missions)")
        finish_axis(axis, "Normalized path length", "Algorithm")

    def path_distribution(axis) -> None:
        path_distribution_panel(axis)
        # Suppress repeated labels only in the grouped right column.
        axis.set_ylabel("")
        axis.set_yticklabels([])

    def path_effect(axis) -> None:
        effect_forest(
            axis,
            path_effects,
            "Pooled paired path-quality effect",
        )
        finish_axis(axis, "MIRA minus baseline mean difference", "Baseline")

    def time_effect_panel(axis) -> None:
        effect_forest(
            axis,
            time_effects,
            "Pooled paired planning-time effect",
        )
        axis.set_xscale("symlog", linthresh=0.01)
        finish_axis(axis, "Mean difference: MIRA - baseline (s)", "Baseline")

    def time_effect(axis) -> None:
        time_effect_panel(axis)
        # Suppress repeated labels only in the grouped right column.
        axis.set_ylabel("")
        axis.set_yticklabels([])

    save_group_and_panels(
        [time_distribution, path_distribution, path_effect, time_effect],
        "Fig11_distribution_and_statistics",
        [
            "Fig11_time_boxplot",
            "Fig11_path_boxplot",
            "Fig11_path_effect",
            "Fig11_time_effect",
        ],
        panel_plotters=[
            time_distribution,
            path_distribution_panel,
            path_effect,
            time_effect_panel,
        ],
        panel_legends=False,
        figsize=(5.91, 5.0),
        hspace=0.48,
        left_margin=0.20,
        wspace=0.32,
        footer_text=descriptive_evidence_footer(
            raw,
            study="Exp.7 distribution profile",
            extra=(
                "PRM-Rebuild is an execution-mode control. Pooled effects are "
                "engineering summaries; hollow points have no testable CI. "
                "Negative values favor MIRA-PRM. Parentheses show "
                "successful/total mission units."
            ),
        ),
    )


if __name__ == "__main__":
    main()
