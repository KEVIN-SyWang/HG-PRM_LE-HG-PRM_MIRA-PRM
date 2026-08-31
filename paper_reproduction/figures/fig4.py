from __future__ import annotations

import os
import sys
import textwrap
from pathlib import Path
from typing import Callable, Iterable, Sequence

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd

from mira_prm.visualization.style import (
    PALETTE,
    add_panel_label,
    algorithm_style,
    apply_style,
    save_figure_bundle,
)


RESULTS = ROOT / "results"
FIGURE_DIR = RESULTS / "figures"
PANEL_DIR = FIGURE_DIR / "panels"
PLOT_DATA_DIR = RESULTS / "plot_data"

ALGORITHM_RENAMES = {"PRM-Reuse": "PRM", "PRM-SQ": "PRM-Rebuild"}

COLOR_KEYS = {
    "A*": "A*",
    "PRM-Rebuild": "PRM-Rebuild",
    "PRM": "PRM",
    "PRM*": "PRM*",
    "HG-PRM": "HG-PRM",
    "RRT": "RRT",
    "RRT*": "RRT*",
    "IAPF": "IAPF",
    "MMD-RRT": "MMD-RRT",
    "LE-HG-PRM": "LE-HG-PRM",
    "MIRA-PRM": "MIRA-PRM",
    "Uniform-PRM": "PRM",
    "Structure-PRM": "structure_variant",
    "Mission-static": "mission_variant",
    "+Structure": "structure_variant",
    "+Inspection": "inspection_variant",
    "+Mission": "mission_variant",
    "Mission-only": "mission_variant",
    "Feedback-only": "feedback_variant",
    "Local repair": "MIRA-PRM",
    "Full MIRA rebuild": "repair",
    # This is the neutral recomputation control, not a MIRA repair variant.
    "Full rebuild": "A*",
    "local_repair": "MIRA-PRM",
    "full_rebuild": "repair",
    "epsilon_uniform": "geometry",
    "mission_mass": "mission",
    "feedback_threshold": "combined",
    "refinement_budget": "repair",
    "Uniform floor": "geometry",
    "Mission mass": "mission",
    "Feedback threshold": "combined",
    "Refinement budget": "repair",
}

MARKERS = ["o", "s", "^", "D", "v", "P", "X", "h"]
LINESTYLES = ["-", "--", "-.", ":"]


def load_raw(*relative_paths: str) -> pd.DataFrame:
    """Load the first available raw table without triggering an experiment.

    When ``MIRA_RESULT_MODE`` is present, plotting is deliberately fail-closed:
    the requested raw table must expose a ``mode`` column and contain at least
    one row for that mode.  This prevents a paper figure from silently falling
    back to stale quick-mode results.
    """
    requested_mode: str | None = None
    if "MIRA_RESULT_MODE" in os.environ:
        requested_mode = os.environ["MIRA_RESULT_MODE"].strip()
        if not requested_mode:
            raise RuntimeError(
                "MIRA_RESULT_MODE is set but empty; use an explicit result mode "
                "such as 'quick' or 'paper'."
            )

    for relative in relative_paths:
        path = RESULTS / relative
        if path.exists():
            frame = pd.read_csv(path)
            if requested_mode is not None:
                if "mode" not in frame.columns:
                    raise RuntimeError(
                        f"{path} has no 'mode' column, so MIRA_RESULT_MODE="
                        f"{requested_mode!r} cannot be enforced."
                    )
                normalized_mode = frame["mode"].astype("string").str.strip().str.casefold()
                selected = frame.loc[
                    normalized_mode.eq(requested_mode.casefold())
                ].copy()
                if selected.empty:
                    available = sorted(
                        str(value).strip()
                        for value in frame["mode"].dropna().unique()
                        if str(value).strip()
                    )
                    raise RuntimeError(
                        f"{path} contains no rows for MIRA_RESULT_MODE="
                        f"{requested_mode!r}; available modes: {available or ['<none>']}."
                    )
                frame = selected
            if "algorithm" in frame:
                frame["algorithm"] = frame["algorithm"].replace(ALGORITHM_RENAMES)
            return frame
    return pd.DataFrame()


def color_for(label: str) -> str:
    key = COLOR_KEYS.get(label, label)
    if key in PALETTE:
        return PALETTE[key]
    fallback = [
        PALETTE.get("MIRA-PRM", PALETTE["ink"]),
        PALETTE.get("PRM", PALETTE["ink"]),
        PALETTE.get("LE-HG-PRM", PALETTE["ink"]),
        PALETTE.get("mission", PALETTE["ink"]),
        PALETTE.get("geometry", PALETTE["ink"]),
        PALETTE.get("repair", PALETTE["ink"]),
    ]
    labels = sorted(COLOR_KEYS)
    return fallback[labels.index(label) % len(fallback)] if label in labels else PALETTE["ink"]


def finite_numeric(values: pd.Series) -> pd.Series:
    return pd.to_numeric(values, errors="coerce").replace([np.inf, -np.inf], np.nan)


def add_reference_ratio(
    frame: pd.DataFrame,
    source_metric: str = "total_path_length",
    output: str = "plot_ratio",
) -> pd.DataFrame:
    """Attach one common normalized-length column for legacy and current schemas."""
    data = frame.copy()
    data[output] = np.nan
    for candidate in (
        "mean_reference_ratio",
        "reference_ratio",
        "mean_stretch",
        "stretch",
    ):
        if candidate in data and finite_numeric(data[candidate]).notna().any():
            data[output] = finite_numeric(data[candidate])
            break

    if source_metric not in data or "algorithm" not in data:
        return data

    condition_candidates = [
        "map",
        "n_targets",
        "pattern",
        "total_budget",
        "mission_id",
        "seed",
    ]
    keys = [column for column in condition_candidates if column in data]
    reference = data[data.algorithm == "A*"][keys + [source_metric]].rename(
        columns={source_metric: "_reference_length"}
    )
    if reference.empty:
        return data
    data = data.merge(reference, on=keys, how="left")
    numerator = finite_numeric(data[source_metric])
    denominator = finite_numeric(data["_reference_length"])
    derived = numerator / denominator.where(denominator > 0)
    data[output] = finite_numeric(data[output]).fillna(derived)
    return data.drop(columns=["_reference_length"])


def mission_values(
    frame: pd.DataFrame,
    group_columns: Sequence[str],
    metric: str,
    unit_columns: Sequence[str] = ("map", "mission_id"),
) -> pd.DataFrame:
    """Collapse seed replicates to one map-mission analysis unit.

    Continuous metrics use the mean over configured seeds.  Success is one
    only when every configured seed succeeds, matching the inferential layer's
    robust mission-success definition.
    """
    if frame.empty or metric not in frame:
        return pd.DataFrame(columns=[*group_columns, metric])
    data = frame.copy()
    data[metric] = pd.to_numeric(data[metric], errors="coerce")
    keys = list(group_columns)
    for column in unit_columns:
        if column in data and column not in keys:
            keys.append(column)
    if not keys:
        data = data.reset_index(names="_unit")
        keys = ["_unit"]
    def strict_unit_value(series: pd.Series) -> float:
        values = series.to_numpy(dtype=float)
        if not len(values) or not np.all(np.isfinite(values)):
            return float("nan")
        if metric == "success":
            # Match the inferential layer: a mission succeeds robustly only if
            # every configured planner seed succeeds.
            return float(np.min(values))
        return float(np.mean(values))

    return (
        data[keys + [metric]]
        .groupby(keys, dropna=False)[metric]
        .apply(strict_unit_value)
        .reset_index()
    )


def mean_ci(
    values: Iterable[float], *, binary: bool = False
) -> tuple[float, float, float, int]:
    array = np.asarray(list(values), dtype=float)
    array = array[np.isfinite(array)]
    if not len(array):
        return np.nan, np.nan, np.nan, 0
    mean = float(np.mean(array))
    if binary:
        # Wilson interval is defined at the mission level, exactly matching
        # success_summary() in the statistics layer.
        n = float(len(array))
        z = 1.959963984540054
        denominator = 1.0 + z * z / n
        center = (mean + z * z / (2.0 * n)) / denominator
        radius = (
            z
            * np.sqrt(mean * (1.0 - mean) / n + z * z / (4.0 * n * n))
            / denominator
        )
        return mean, max(0.0, center - radius), min(1.0, center + radius), len(array)
    if len(array) < 2:
        return mean, mean, mean, len(array)
    half = 1.96 * float(np.std(array, ddof=1)) / np.sqrt(len(array))
    return mean, mean - half, mean + half, len(array)


def line_summary(
    ax,
    frame: pd.DataFrame,
    x: str,
    metric: str,
    hue: str = "algorithm",
    order: Sequence[str] | None = None,
    unit_columns: Sequence[str] = ("map", "mission_id"),
) -> None:
    """Mission-level trend with a single uncertainty encoding.

    Continuous metrics use mean ± normal-approximation 95% CI.  Binary mission
    success uses the Wilson interval.  Main-paper figures intentionally expose
    no raw-point/ribbon switch, preventing translucent ghost layers from being
    reintroduced by individual figure scripts.
    """
    if frame.empty or not {x, metric, hue}.issubset(frame.columns):
        no_data(ax)
        return
    values = mission_values(frame, [x, hue], metric, unit_columns)
    labels = list(order or sorted(values[hue].dropna().unique()))
    plotted = False
    for label in labels:
        subset = values[values[hue] == label]
        if subset.empty:
            continue
        rows = []
        for x_value, group in subset.groupby(x, dropna=False, sort=True):
            mean, low, high, count = mean_ci(group[metric], binary=(metric == "success"))
            rows.append((x_value, mean, low, high, count))
        stats = pd.DataFrame(rows, columns=[x, "mean", "low", "high", "n"])
        stats = stats[np.isfinite(stats["mean"])]
        if stats.empty:
            continue
        try:
            stats = stats.sort_values(x)
        except TypeError:
            pass
        xx = stats[x].to_numpy()
        yy = stats["mean"].to_numpy(dtype=float)
        low = stats["low"].to_numpy(dtype=float)
        high = stats["high"].to_numpy(dtype=float)
        color = color_for(str(label))
        visual = algorithm_style(str(label))
        yerr = np.vstack([np.maximum(0.0, yy - low), np.maximum(0.0, high - yy)])
        ax.errorbar(
            xx, yy, yerr=yerr, color=color, marker=visual["marker"],
            linestyle=visual["linestyle"], linewidth=visual["linewidth"],
            markersize=3.8 if str(label) != "MIRA-PRM" else 4.3,
            capsize=2.0, elinewidth=0.72, capthick=0.72,
            label=str(label), zorder=visual["zorder"],
        )
        plotted = True
    if not plotted:
        no_data(ax)

def grouped_points(
    ax,
    frame: pd.DataFrame,
    category: str,
    metric: str,
    hue: str = "algorithm",
    category_order: Sequence[str] | None = None,
    hue_order: Sequence[str] | None = None,
    unit_columns: Sequence[str] = ("map", "mission_id"),
) -> None:
    """Dodged mean ±95% CI points for dense categorical comparisons.

    This carries the same information as grouped bars with substantially less
    ink and avoids visually implying that bar area is a meaningful quantity.
    """
    if frame.empty or not {category, metric, hue}.issubset(frame.columns):
        no_data(ax)
        return
    values = mission_values(frame, [category, hue], metric, unit_columns)
    categories = list(category_order or sorted(values[category].dropna().unique()))
    labels = list(hue_order or sorted(values[hue].dropna().unique()))
    if not categories or not labels:
        no_data(ax)
        return
    centers = np.arange(len(categories), dtype=float)
    dodge = min(0.62 / max(len(labels), 1), 0.12)
    plotted = False
    for index, label in enumerate(labels):
        visual = algorithm_style(str(label))
        color = color_for(str(label))
        offset = (index - (len(labels) - 1) / 2) * dodge
        for category_index, category_value in enumerate(categories):
            group = values[
                (values[hue] == label) & (values[category] == category_value)
            ][metric]
            mean, low, high, _ = mean_ci(
                group, binary=(metric == "success")
            )
            if not np.isfinite(mean):
                continue
            position = centers[category_index] + offset
            ax.errorbar(
                position,
                mean,
                yerr=np.asarray(
                    [[max(0.0, mean - low)], [max(0.0, high - mean)]]
                ),
                fmt=visual["marker"],
                markersize=4.2 if str(label) != "MIRA-PRM" else 4.8,
                color=color,
                markeredgecolor="white",
                markeredgewidth=0.45,
                elinewidth=0.75,
                capsize=2.0,
                capthick=0.75,
                label=str(label) if category_index == 0 else "_nolegend_",
                zorder=visual["zorder"],
            )
            plotted = True
    ax.set_xticks(centers)
    ax.set_xticklabels(categories)
    if not plotted:
        no_data(ax)

def no_data(ax, message: str = "No compatible raw data") -> None:
    ax.text(
        0.5, 0.5, message, transform=ax.transAxes, ha="center", va="center",
        color=PALETTE.get("ink", "#263238"), fontsize=8.5,
    )
    ax.set_xticks([])
    ax.set_yticks([])


def finish_axis(ax, xlabel: str, ylabel: str, percent: bool = False) -> None:
    ax.set_xlabel(xlabel)
    ax.set_ylabel(ylabel)
    ax.grid(axis="both", linewidth=0.5, zorder=0)
    if percent:
        ax.set_ylim(-0.03, 1.05)
        ax.yaxis.set_major_formatter(plt.FuncFormatter(lambda value, _: f"{100 * value:.0f}%"))


def export_plot_data(frame: pd.DataFrame, stem: str) -> Path:
    """Persist exactly the dataframe consumed by a figure."""
    PLOT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    path = PLOT_DATA_DIR / f"{stem}.csv"
    frame.to_csv(path, index=False)
    return path


def descriptive_evidence_footer(
    frame: pd.DataFrame,
    *,
    study: str,
    extra: str | None = None,
) -> str:
    """Describe a plotting dataset without promoting it to formal evidence."""

    modes = sorted(
        str(value).strip().casefold()
        for value in frame.get("mode", pd.Series(dtype="string")).dropna().unique()
        if str(value).strip()
    )
    profile = (
        "Quick/development"
        if modes == ["quick"]
        else "Paper-profile"
        if modes == ["paper"]
        else "Mixed-profile"
    )
    unit_columns = [
        column for column in ("map", "mission_id") if column in frame.columns
    ]
    mission_count = (
        int(frame[unit_columns].drop_duplicates().shape[0])
        if unit_columns
        else 0
    )
    seed_column = next(
        (column for column in ("seed", "planner_seed") if column in frame.columns),
        None,
    )
    seed_count = int(frame[seed_column].nunique()) if seed_column else 0
    counts = []
    if mission_count:
        counts.append(f"{mission_count} mission units")
    if seed_count:
        counts.append(f"{seed_count} planner seeds")
    population = f" ({', '.join(counts)})" if counts else ""
    boundary = (
        "descriptive only—not paper evidence"
        if profile == "Quick/development"
        else "descriptive only; formal claims require the registered confirmation analysis"
    )
    suffix = f" {extra.strip()}" if extra else ""
    return f"{profile} {study}{population}; {boundary}.{suffix}".strip()


def deduplicated_legend(axes, order: Sequence[str] | None = None):
    table = {}
    for ax in np.atleast_1d(axes).flat:
        handles, labels = ax.get_legend_handles_labels()
        for handle, label in zip(handles, labels):
            if label and not label.startswith("_"):
                table.setdefault(label, handle)
    labels = [label for label in (order or table.keys()) if label in table]
    labels += [label for label in table if label not in labels]
    return [table[label] for label in labels], labels


Plotter = Callable[[object], None]


def save_group_and_panels(
    plotters: Sequence[Plotter],
    group_stem: str,
    panel_stems: Sequence[str],
    shape: tuple[int, int] = (2, 2),
    figsize: tuple[float, float] = (5.91, 4.35),
    legend_order: Sequence[str] | None = None,
    legend_columns: int = 5,
    panel_legends: bool = True,
    bottom_margin: float | None = None,
    hspace: float = 0.35,
    left_margin: float = 0.09,
    wspace: float = 0.25,
    top_margin: float = 0.90,
    footer_text: str | None = None,
    panel_plotters: Sequence[Plotter] | None = None,
) -> None:
    fig, axes = plt.subplots(*shape, figsize=figsize, constrained_layout=False)
    flat = list(np.atleast_1d(axes).flat)
    for index, (ax, plotter) in enumerate(zip(flat, plotters)):
        plotter(ax)
        add_panel_label(ax, chr(ord("a") + index))
    for ax in flat[len(plotters):]:
        ax.set_visible(False)
    handles, labels = deduplicated_legend(axes, legend_order)
    rows = int(np.ceil(len(labels) / max(legend_columns, 1))) if labels else 0
    wrapped_footer = textwrap.fill(footer_text, width=100) if footer_text else None
    footer_lines = len(wrapped_footer.splitlines()) if wrapped_footer else 0
    bottom = 0.105 + 0.045 * rows
    if wrapped_footer:
        bottom += 0.035 * footer_lines
    if bottom_margin is not None:
        bottom = max(bottom, float(bottom_margin))
    fig.subplots_adjust(
        left=left_margin,
        right=0.985,
        top=top_margin,
        bottom=bottom,
        hspace=hspace,
        wspace=wspace,
    )
    if handles:
        fig.legend(
            handles,
            labels,
            loc="lower center",
            bbox_to_anchor=(
                0.5,
                0.012 + 0.033 * footer_lines if wrapped_footer else 0.012,
            ),
            ncol=min(legend_columns, len(labels)), frameon=False,
            handlelength=2.1, columnspacing=1.2,
        )
    if wrapped_footer:
        fig.text(
            0.5,
            0.012,
            wrapped_footer,
            ha="center",
            va="bottom",
            fontsize=8.0,
            color=PALETTE["muted_ink"],
        )
    save_figure_bundle(fig, FIGURE_DIR / group_stem)
    plt.close(fig)

    standalone_plotters = panel_plotters if panel_plotters is not None else plotters
    if len(standalone_plotters) != len(panel_stems):
        raise ValueError("panel_plotters and panel_stems must have the same length")
    for index, (plotter, panel_stem) in enumerate(
        zip(standalone_plotters, panel_stems)
    ):
        # Standalone panels need more vertical room than one cell in the group:
        # they carry their own title, axis labels, evidence note, and sometimes
        # a multi-row legend.
        panel, axis = plt.subplots(figsize=(3.35, 3.25), constrained_layout=False)
        plotter(axis)
        title = axis.get_title()
        if title:
            axis.set_title(textwrap.fill(title, width=32))
        handles, labels = deduplicated_legend([axis], legend_order)
        with_legend = panel_legends and handles and len(labels) <= 8
        panel_footer = textwrap.fill(footer_text, width=54) if footer_text else ""
        footer_lines = len(panel_footer.splitlines()) if panel_footer else 0
        footer_height = 0.043 * footer_lines
        legend_rows = int(np.ceil(len(labels) / 3)) if with_legend else 0
        legend_height = 0.055 * legend_rows

        tick_chars = max(
            (len(label.get_text()) for label in axis.get_yticklabels()),
            default=0,
        )
        ylabel_space = 0.105 if axis.get_ylabel() else 0.035
        tick_space = min(0.24, 0.014 * tick_chars)
        panel_left = min(0.40, max(0.19, 0.04 + ylabel_space + tick_space))
        panel_bottom = 0.19 + footer_height
        if with_legend:
            panel_bottom += legend_height + 0.025
        panel.subplots_adjust(
            left=panel_left,
            right=0.965,
            top=0.88,
            bottom=min(panel_bottom, 0.58),
        )
        if with_legend:
            panel.legend(
                handles,
                labels,
                loc="lower center",
                bbox_to_anchor=(0.5, 0.012 + footer_height),
                ncol=min(3, len(labels)), frameon=False, fontsize=7.3,
                handlelength=1.7, columnspacing=0.8,
            )
        if panel_footer:
            panel.text(
                0.5,
                0.012,
                panel_footer,
                ha="center",
                va="bottom",
                fontsize=8.0,
                color=PALETTE["muted_ink"],
            )
        save_figure_bundle(panel, PANEL_DIR / panel_stem)
        plt.close(panel)


def main() -> None:
    apply_style()
    data = load_raw("exp1_mission_scale/raw.csv")
    if not data.empty:
        data["success"] = pd.to_numeric(data["success"], errors="coerce")
        data = add_reference_ratio(data)
    export_plot_data(data, "Fig4_mission_scale_source")

    order = ["A*", "PRM-Rebuild", "PRM", "PRM*", "HG-PRM", "LE-HG-PRM", "MIRA-PRM"]

    def time_panel(ax):
        line_summary(ax, data, "n_targets", "total_planning_time", order=order)
        ax.set_title("Mission-time scaling")
        finish_axis(ax, "Inspection targets", "Mission planning time (s)")

    def ratio_panel(ax):
        line_summary(ax, data, "n_targets", "plot_ratio", order=order)
        ax.axhline(1.0, color=PALETTE["ink"], lw=0.72, ls=":")
        ax.set_title("Path-quality scaling")
        finish_axis(ax, "Inspection targets", "Normalized path length")

    save_group_and_panels(
        [time_panel, ratio_panel],
        "Fig4_mission_scalability",
        ["Fig4_mission_time_scaling", "Fig4_path_quality_scaling"],
        shape=(1, 2), figsize=(5.91, 3.20), legend_order=order,
        legend_columns=4, bottom_margin=0.34, hspace=0.20,
        footer_text=descriptive_evidence_footer(data, study="mission-scale profile"),
    )


if __name__ == "__main__":
    main()
