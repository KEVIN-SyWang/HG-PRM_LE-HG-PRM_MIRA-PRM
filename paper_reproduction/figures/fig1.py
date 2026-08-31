from __future__ import annotations

import os
import shutil
import sys
from dataclasses import replace
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import pandas as pd
from matplotlib.lines import Line2D
from matplotlib.patches import Patch

from mira_prm.environments.bess_maps import apply_closure, get_bess_map
from mira_prm.environments.missions import generate_mission
from mira_prm.visualization.maps import draw_environment
from mira_prm.visualization.style import (
    PALETTE,
    add_panel_label,
    apply_style,
    save_figure_bundle,
)


FIGURE_DIR = ROOT / "results" / "figures"
PAPER_DIR = ROOT / "results" / "paper_figures"
PANEL_DIR = FIGURE_DIR / "panels"
PLOT_DATA_DIR = ROOT / "results" / "plot_data"


def _legend_handles(include_closure: bool = True):
    handles = [
        Line2D(
            [],
            [],
            marker="o",
            linestyle="none",
            markersize=5.5,
            markerfacecolor=PALETTE["start"],
            markeredgecolor=PALETTE["free"],
            label="Start",
        ),
        Line2D(
            [],
            [],
            marker="D",
            linestyle="none",
            markersize=5.0,
            markerfacecolor=PALETTE["target"],
            markeredgecolor=PALETTE["free"],
            label="Inspection pose",
        ),
        Line2D(
            [],
            [],
            color=PALETTE["mission"],
            linestyle=(0, (3.5, 2.2)),
            linewidth=1.0,
            label="Visit order (not a path)",
        ),
    ]
    if include_closure:
        handles.append(
            Patch(
                facecolor=PALETTE["obstacle"],
                edgecolor=PALETTE["border"],
                linewidth=1.0,
                label="Maintenance closure",
            )
        )
    return handles


def _cases():
    names = ["regular", "cross_zone", "bottleneck", "dynamic"]
    titles = [
        "Regular BESS",
        "Cross-zone BESS",
        "Bottleneck BESS",
        "Maintenance-change BESS (gate closed)",
    ]
    cases = []
    for index, (name, title) in enumerate(zip(names, titles)):
        base_env = get_bess_map(name)
        mission = generate_mission(
            base_env,
            min(6, len(base_env.service_points)),
            "cross_zone",
            20260821 + index,
            index,
        )
        closure_mask = None
        closure_label = None
        display_env = base_env
        if name == "dynamic":
            closed_grid, closure_mask = apply_closure(base_env, "gate_lower")
            display_env = replace(base_env, grid=closed_grid)
            closure_label = "Gate closure"
        cases.append(
            (name, title, display_env, mission, closure_mask, closure_label)
        )
    return cases


def main() -> None:
    apply_style()
    cases = _cases()
    PLOT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    rows = []
    for name, title, env, mission, closure_mask, closure_label in cases:
        rows.append({
            "environment": name, "title": title, "height": env.grid.shape[0],
            "width": env.grid.shape[1], "start_row": env.start[0],
            "start_col": env.start[1], "n_targets": len(mission.targets),
            "closure": closure_label or "none",
        })
    pd.DataFrame(rows).to_csv(PLOT_DATA_DIR / "Fig1_environment_metadata.csv", index=False)

    # Draw at the usual 15 cm IOP double-column width so configured font sizes
    # are also the final typeset sizes.
    figure, axes = plt.subplots(2, 2, figsize=(5.91, 4.05))
    figure.subplots_adjust(
        left=0.022,
        right=0.995,
        # Leave a real top gutter; exact-canvas export otherwise trims the
        # first row of pixels from the panel titles at journal width.
        top=0.94,
        bottom=0.115,
        wspace=0.045,
        hspace=0.12,
    )
    for index, (case, axis) in enumerate(zip(cases, axes.flat)):
        _, title, env, mission, closure_mask, closure_label = case
        draw_environment(
            axis,
            env,
            mission,
            title,
            closure_mask=closure_mask,
            closure_label=closure_label,
        )
        add_panel_label(axis, chr(ord("a") + index))
    figure.legend(
        handles=_legend_handles(),
        loc="lower center",
        bbox_to_anchor=(0.5, 0.018),
        ncol=4,
        columnspacing=1.35,
        handletextpad=0.55,
    )
    outputs = save_figure_bundle(figure, FIGURE_DIR / "Fig1_BESS_environments")
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    for output in outputs:
        shutil.copy2(output, PAPER_DIR / output.name)
    plt.close(figure)

    for index, case in enumerate(cases):
        name, title, env, mission, closure_mask, closure_label = case
        panel, axis = plt.subplots(figsize=(4.15, 3.25))
        panel.subplots_adjust(left=0.04, right=0.99, top=0.90, bottom=0.17)
        draw_environment(
            axis,
            env,
            mission,
            title,
            closure_mask=closure_mask,
            closure_label=closure_label,
        )
        panel.legend(
            handles=_legend_handles(include_closure=name == "dynamic"),
            loc="lower center",
            bbox_to_anchor=(0.5, 0.015),
            ncol=2 if name == "dynamic" else 3,
            columnspacing=1.0,
            handletextpad=0.45,
            fontsize=7.3,
        )
        save_figure_bundle(
            panel,
            PANEL_DIR / f"Fig1_{name}",
        )
        plt.close(panel)


if __name__ == "__main__":
    main()
