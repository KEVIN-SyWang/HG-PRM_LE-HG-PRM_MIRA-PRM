from __future__ import annotations

import hashlib
import json
import os
import sys
import textwrap
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from figures.fig4 import (
    FIGURE_DIR,
    PANEL_DIR,
    add_reference_ratio,
    export_plot_data,
    load_raw,
    mission_values,
    no_data,
)
from mira_prm.visualization.style import (
    PALETTE,
    add_panel_label,
    apply_style,
    save_figure_bundle,
)


CUMULATIVE = ["Uniform-PRM", "+Structure", "+Inspection", "+Mission", "MIRA-PRM"]
LEAVE_ONE_OUT = ["−Structure", "−Inspection", "−Mission", "−Feedback"]
CUMULATIVE_DISPLAY = {
    "Uniform-PRM": "Uniform\nPRM",
    "+Structure": "+ geometry",
    "+Inspection": "+ inspection",
    "+Mission": "+ mission",
    "MIRA-PRM": "+ feedback\n(full)",
}
LOO_DISPLAY = {
    "−Structure": "− Structure",
    "−Inspection": "− Inspection",
    "−Mission": "− Mission",
    "−Feedback": "− Feedback",
}
RAW_RELATIVE_PATH = Path("results") / "exp6_ablation" / "raw.csv"


def _analysis_units(frame: pd.DataFrame, metric: str) -> pd.DataFrame:
    """Return one value per map/mission after averaging planner seeds."""

    return mission_values(
        frame,
        ["algorithm"],
        metric,
        unit_columns=("map", "mission_id"),
    )


def ablation_summary(data: pd.DataFrame) -> pd.DataFrame:
    """Create the compact, auditable table that is actually plotted.

    Exp.6 is paired by map/mission. Planner seeds are first averaged within a
    mission; the figure then shows the descriptive mean across missions. The
    checked-in paper profile contains repeated missions and seeds. The figure
    remains descriptive; inferential results are reported in the paired Exp.6
    tables.
    """

    columns = [
        "ablation_design",
        "variant",
        "n_raw_rows",
        "n_missions",
        "n_seeds",
        "n_analysis_units",
        "success_rate",
        "normalized_path_length",
        "total_planning_time_s",
        "added_nodes",
        "delta_path_pct",
        "delta_reference",
        "direction",
    ]
    required = {"ablation_design", "algorithm", "plot_ratio"}
    if data.empty or not required.issubset(data.columns):
        return pd.DataFrame(columns=columns)

    rows: list[dict[str, object]] = []
    designs = (
        ("cumulative", CUMULATIVE),
        ("leave_one_out", ["MIRA-PRM", *LEAVE_ONE_OUT]),
    )
    for design, order in designs:
        design_data = data[data["ablation_design"] == design]
        for variant in order:
            subset = design_data[design_data["algorithm"] == variant]
            if subset.empty:
                continue
            metric_values: dict[str, float] = {}
            for metric, output in (
                ("success", "success_rate"),
                ("plot_ratio", "normalized_path_length"),
                ("total_planning_time", "total_planning_time_s"),
                ("added_nodes", "added_nodes"),
            ):
                units = _analysis_units(subset, metric)
                values = pd.to_numeric(units.get(metric), errors="coerce").dropna()
                metric_values[output] = (
                    float(values.mean()) if len(values) else float("nan")
                )
            path_units = _analysis_units(subset, "plot_ratio")
            rows.append(
                {
                    "ablation_design": design,
                    "variant": variant,
                    "n_raw_rows": int(len(subset)),
                    "n_missions": (
                        int(subset["mission_id"].nunique())
                        if "mission_id" in subset
                        else int(len(path_units))
                    ),
                    "n_seeds": (
                        int(subset["seed"].nunique()) if "seed" in subset else 1
                    ),
                    "n_analysis_units": int(
                        pd.to_numeric(
                            path_units.get("plot_ratio"), errors="coerce"
                        ).notna().sum()
                    ),
                    **metric_values,
                    "delta_path_pct": float("nan"),
                    "delta_reference": "",
                    "direction": "",
                }
            )

    result = pd.DataFrame(rows, columns=columns)
    comparisons = (
        ("cumulative", CUMULATIVE, "previous step"),
        ("leave_one_out", ["MIRA-PRM", *LEAVE_ONE_OUT], "Full MIRA"),
    )
    for design, order, reference_type in comparisons:
        design_rows = result[result["ablation_design"] == design]
        values = dict(
            zip(
                design_rows["variant"],
                design_rows["normalized_path_length"],
            )
        )
        full = values.get("MIRA-PRM", float("nan"))
        previous = float("nan")
        for variant in order:
            if variant not in values:
                continue
            current = float(values[variant])
            reference = previous if design == "cumulative" else full
            if np.isfinite(reference) and reference != 0:
                delta = 100.0 * (current / reference - 1.0)
                mask = (
                    (result["ablation_design"] == design)
                    & (result["variant"] == variant)
                )
                result.loc[mask, "delta_path_pct"] = delta
                result.loc[mask, "delta_reference"] = reference_type
                result.loc[mask, "direction"] = (
                    "better"
                    if delta < -1e-9
                    else "worse"
                    if delta > 1e-9
                    else "unchanged"
                )
            previous = current
    return result


def _delta_label(delta: float) -> str:
    if abs(delta) < 0.005:
        return "0.0%"
    # The axis already states that lower is better; the signed percentage is
    # shorter, unambiguous in monochrome, and does not obscure adjacent data.
    return f"{delta:+.1f}%"


def plot_cumulative(ax, summary: pd.DataFrame) -> None:
    frame = summary[
        summary["ablation_design"] == "cumulative"
    ].set_index("variant")
    labels = [label for label in CUMULATIVE if label in frame.index]
    if not labels:
        no_data(ax)
        return

    x = np.arange(len(labels), dtype=float)
    y = frame.loc[labels, "normalized_path_length"].to_numpy(dtype=float)
    ax.plot(
        x,
        y,
        color=PALETTE["muted_ink"],
        linewidth=1.25,
        zorder=2,
    )
    colors = [
        PALETTE["PRM"],
        PALETTE["structure_variant"],
        PALETTE["inspection_variant"],
        PALETTE["mission_variant"],
        PALETTE["MIRA-PRM"],
    ][: len(labels)]
    ax.scatter(
        x,
        y,
        s=38,
        c=colors,
        edgecolors="white",
        linewidths=0.65,
        zorder=4,
    )

    spread = max(float(np.nanmax(y) - np.nanmin(y)), 0.05)
    for index, value in enumerate(y):
        ax.annotate(
            f"{value:.3f}",
            (x[index], value),
            xytext=(0, 8 if index != 2 else 10),
            textcoords="offset points",
            ha="center",
            va="bottom",
            fontsize=7.2,
            color=PALETTE["ink"],
        )
        if index == 0:
            continue
        delta = float(frame.loc[labels[index], "delta_path_pct"])
        color = (
            PALETTE["MIRA-PRM"]
            if delta > 1e-9
            else PALETTE["PRM"]
            if delta < -1e-9
            else PALETTE["muted_ink"]
        )
        midpoint = (y[index - 1] + value) / 2.0
        improving = delta < -1e-9
        worsening = delta > 1e-9
        # Put the incremental effect below the segment, with enough separation
        # from the point-value labels to remain legible at final print size.
        label_y = midpoint - (0.18 if improving or worsening else 0.12) * spread
        ax.text(
            x[index] - 0.5,
            label_y,
            _delta_label(delta),
            ha="center",
            va="top",
            fontsize=8.0,
            color=color,
            bbox={
                "boxstyle": "square,pad=0.05",
                "facecolor": "white",
                "edgecolor": "none",
                "alpha": 0.90,
            },
        )

    ax.set_xticks(x)
    ax.set_xticklabels([CUMULATIVE_DISPLAY[label] for label in labels])
    ax.tick_params(axis="x", labelrotation=18)
    for tick_label in ax.get_xticklabels():
        tick_label.set_horizontalalignment("right")
    ax.set_title("Path quality as modules are added")
    ax.set_xlabel("Modules added in order")
    ax.set_ylabel("Normalized path length (lower is better)")
    ax.grid(axis="y", linewidth=0.5, zorder=0)
    margin = max(0.035, 0.18 * spread)
    ax.set_ylim(
        float(np.nanmin(y) - margin),
        float(np.nanmax(y) + margin),
    )


def plot_leave_one_out(ax, summary: pd.DataFrame) -> None:
    frame = summary[
        summary["ablation_design"] == "leave_one_out"
    ].set_index("variant")
    if "MIRA-PRM" not in frame.index:
        no_data(ax)
        return
    labels = [label for label in LEAVE_ONE_OUT if label in frame.index]
    if not labels:
        no_data(ax)
        return

    full = float(frame.loc["MIRA-PRM", "normalized_path_length"])
    values = frame.loc[labels, "normalized_path_length"].to_numpy(dtype=float)
    positions = np.arange(len(labels), dtype=float)
    for y_position, removed in zip(positions, values):
        ax.plot(
            [full, removed],
            [y_position, y_position],
            color=PALETTE["border"],
            linewidth=2.2,
            zorder=1,
        )
        ax.scatter(
            full,
            y_position,
            s=54,
            color=PALETTE["MIRA-PRM"],
            marker="o",
            edgecolor="white",
            linewidth=0.6,
            zorder=3,
            label="Full MIRA" if y_position == 0 else "_nolegend_",
        )
        ax.scatter(
            removed,
            y_position,
            s=30,
            color=PALETTE["PRM"],
            marker="D",
            edgecolor="white",
            linewidth=0.6,
            zorder=4,
            label=(
                "Without component"
                if y_position == 0
                else "_nolegend_"
            ),
        )

    all_values = np.r_[values, full]
    data_span = max(
        float(np.nanmax(all_values) - np.nanmin(all_values)),
        0.02,
    )
    label_x = float(np.nanmax(all_values) + 0.10 * data_span)
    for y_position, label in zip(positions, labels):
        delta = float(frame.loc[label, "delta_path_pct"])
        color = (
            PALETTE["MIRA-PRM"]
            if delta > 1e-9
            else PALETTE["PRM"]
            if delta < -1e-9
            else PALETTE["muted_ink"]
        )
        ax.text(
            label_x,
            y_position,
            _delta_label(delta),
            ha="left",
            va="center",
            fontsize=8.0,
            color=color,
            clip_on=False,
        )

    ax.set_yticks(positions)
    ax.set_yticklabels([LOO_DISPLAY[label] for label in labels])
    ax.invert_yaxis()
    ax.set_title("Path quality with one module removed")
    ax.set_xlabel("Normalized path length (lower is better)")
    ax.set_ylabel("")
    ax.grid(axis="x", linewidth=0.5, zorder=0)
    ax.set_xlim(
        float(np.nanmin(all_values) - 0.14 * data_span),
        float(np.nanmax(all_values) + 0.90 * data_span),
    )
    ax.legend(
        loc="lower center",
        bbox_to_anchor=(0.5, -0.30),
        ncol=2,
        frameon=False,
    )


def _evidence_banner(data: pd.DataFrame) -> tuple[str, str, bool]:
    modes = sorted(
        str(value)
        for value in data.get(
            "mode", pd.Series(dtype=str)
        ).dropna().unique()
    )
    missions = (
        int(data["mission_id"].nunique())
        if "mission_id" in data
        else 0
    )
    seeds = int(data["seed"].nunique()) if "seed" in data else 0
    maps = (
        ", ".join(
            sorted(
                str(value)
                for value in data.get(
                    "map", pd.Series(dtype=str)
                ).dropna().unique()
            )
        )
        or "unspecified map"
    )
    quick = modes == ["quick"] or (missions == 1 and seeds == 1)
    if quick:
        headline = (
            f"Exploratory quick profile: {missions} mission × {seeds} seed"
        )
        detail = (
            f"Development only ({maps}); descriptive values with no CI/SD or "
            "significance claim; not paper evidence."
        )
    else:
        headline = (
            f"Ablation profile: {missions} missions × {seeds} seeds"
        )
        detail = (
            f"Mission-level descriptive means ({maps}); inferential claims "
            "require the paired Exp.6 tables."
        )
    return headline, detail, quick


def write_ablation_artifact(
    data: pd.DataFrame,
    summary: pd.DataFrame,
) -> Path:
    """Persist the evidence boundary and every plotted number as JSON."""

    source = ROOT / RAW_RELATIVE_PATH
    _, _, quick = _evidence_banner(data)
    modes = sorted(
        str(value)
        for value in data.get(
            "mode", pd.Series(dtype=str)
        ).dropna().unique()
    )
    records = (
        summary.astype(object)
        .where(summary.notna(), None)
        .to_dict(orient="records")
    )
    payload = {
        "figure": "Fig8_ablation",
        "source_raw_path": RAW_RELATIVE_PATH.as_posix(),
        "source_raw_sha256": (
            hashlib.sha256(source.read_bytes()).hexdigest()
            if source.exists()
            else None
        ),
        "profile": modes[0] if len(modes) == 1 else modes,
        "maps": sorted(
            str(value)
            for value in data.get(
                "map", pd.Series(dtype=str)
            ).dropna().unique()
        ),
        "mission_count": (
            int(data["mission_id"].nunique())
            if "mission_id" in data
            else 0
        ),
        "seed_count": (
            int(data["seed"].nunique())
            if "seed" in data
            else 0
        ),
        "raw_row_count": int(len(data)),
        "analysis_unit": "map_mission_after_seed_average",
        "evidence_status": (
            "development_only_not_paper_evidence"
            if quick
            else "descriptive_ablation_summary"
        ),
        "plotted_metrics": [
            "normalized_path_length",
            "delta_path_pct",
        ],
        "uncertainty_displayed": False,
        "numeric_summary_records": records,
    }
    artifact = FIGURE_DIR / "artifacts" / "Fig8_ablation.json"
    artifact.parent.mkdir(parents=True, exist_ok=True)
    artifact.write_text(
        json.dumps(
            payload,
            ensure_ascii=False,
            indent=2,
            allow_nan=False,
        )
        + "\n",
        encoding="utf-8",
    )
    return artifact


def _decorate_evidence(
    fig,
    data: pd.DataFrame,
    *,
    panel: bool = False,
) -> None:
    headline, detail, quick = _evidence_banner(data)
    accent = PALETTE["MIRA-PRM"] if quick else PALETTE["ink"]
    fig.text(
        0.5,
        0.965,
        headline,
        ha="center",
        va="top",
        fontsize=8.2 if not panel else 8.0,
        fontweight="bold",
        color=accent,
        bbox={
            "boxstyle": "round,pad=0.25",
            "facecolor": "white",
            "edgecolor": accent if quick else PALETTE["border"],
            "linewidth": 0.8,
        },
    )
    fig.text(
        0.5,
        0.025,
        textwrap.fill(detail, width=58 if panel else 110),
        ha="center",
        va="bottom",
        fontsize=8.0,
        color=PALETTE["muted_ink"],
    )


def _save_panel(
    plotter,
    summary: pd.DataFrame,
    data: pd.DataFrame,
    stem: str,
) -> None:
    fig, ax = plt.subplots(
        figsize=(4.15, 4.0),
        constrained_layout=False,
    )
    plotter(ax, summary)
    _decorate_evidence(fig, data, panel=True)

    # The leave-one-out plot creates an axes-level legend for the grouped
    # figure. Move it into the standalone figure margin so it cannot collide
    # with the x label.
    handles, labels = ax.get_legend_handles_labels()
    legend = ax.get_legend()
    if legend is not None:
        legend.remove()
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(0.5, 0.115),
            ncol=2,
            frameon=False,
            fontsize=7.3,
        )
    leave_one_out = stem == "Fig8_leave_one_out_quality"
    fig.subplots_adjust(
        left=0.34 if leave_one_out else 0.22,
        right=0.965,
        top=0.78,
        bottom=0.30 if leave_one_out else 0.32,
    )
    save_figure_bundle(fig, PANEL_DIR / stem)
    plt.close(fig)


def main() -> None:
    apply_style()
    data = load_raw("exp6_ablation/raw.csv")
    if not data.empty:
        data["success"] = pd.to_numeric(
            data["success"],
            errors="coerce",
        )
        data = add_reference_ratio(data)
        if "ablation_design" not in data:
            raise RuntimeError(
                "Exp.6 raw data must identify cumulative and "
                "leave-one-out designs."
            )

    summary = ablation_summary(data)
    export_plot_data(data, "Fig8_ablation_source")
    export_plot_data(summary, "Fig8_ablation_summary")
    write_ablation_artifact(data, summary)

    fig, axes = plt.subplots(
        1,
        2,
        figsize=(5.91, 4.25),
        constrained_layout=False,
    )
    plot_cumulative(axes[0], summary)
    plot_leave_one_out(axes[1], summary)
    add_panel_label(axes[0], "a")
    add_panel_label(axes[1], "b")
    _decorate_evidence(fig, data)
    fig.subplots_adjust(
        left=0.085,
        right=0.98,
        top=0.82,
        bottom=0.24,
        wspace=0.34,
    )
    save_figure_bundle(fig, FIGURE_DIR / "Fig8_ablation")
    plt.close(fig)

    _save_panel(
        plot_cumulative,
        summary,
        data,
        "Fig8_cumulative_quality",
    )
    _save_panel(
        plot_leave_one_out,
        summary,
        data,
        "Fig8_leave_one_out_quality",
    )


if __name__ == "__main__":
    main()
