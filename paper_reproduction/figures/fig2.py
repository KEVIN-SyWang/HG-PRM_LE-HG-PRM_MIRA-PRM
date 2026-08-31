from __future__ import annotations

import os
import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from matplotlib.colors import LinearSegmentedColormap
from matplotlib.lines import Line2D

from mira_prm.config import PlannerConfig
from mira_prm.environments.bess_maps import get_bess_map
from mira_prm.environments.missions import generate_mission
from mira_prm.priors import combined_sampling_distribution, geometry_prior, inspection_prior, mission_flow_prior
from mira_prm.visualization.maps import draw_scalar_field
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

# Separate monotonic light-to-dark ramps distinguish the three priors without
# relying on hue alone.  The combined field uses a cool-to-warm ramp to expose
# overlap between structural and mission-related sampling mass.
CMAP_GEOMETRY = LinearSegmentedColormap.from_list("prior_blue", ["#FCFDFE", "#E7F0F8", "#BDD5EA", "#82ACD0"])
CMAP_MISSION = LinearSegmentedColormap.from_list("prior_orange", ["#FFFCF8", "#FBE9D4", "#F3C995", "#E6A45F"])
CMAP_INSPECTION = LinearSegmentedColormap.from_list("prior_blush", ["#FFFCFB", "#F8E2DE", "#EDB7AB", "#DA857A"])
CMAP_COMBINED = LinearSegmentedColormap.from_list("prior_combined", ["#EAF3FA", "#FAF5EC", "#F1C5B7", "#D67C73"])


def _actual_prior_fields(env, mission, config: PlannerConfig):
    geometry = geometry_prior(env.grid)
    mission_flow, _ = mission_flow_prior(
        env.grid, mission.route_points, config.mission_sigma,
        coarse_factor=config.guide_downsample_factor,
        bottleneck_gain=config.mission_bottleneck_gain,
    )
    inspection = inspection_prior(
        env.grid, mission.targets, config.inspection_sigma,
        clearance_scale=config.inspection_clearance_scale,
        open_floor=config.inspection_open_floor,
        mission_field=mission_flow,
        overlap_suppression=config.inspection_mission_overlap_suppression,
    )
    combined = combined_sampling_distribution(
        env.grid, geometry, mission_flow, inspection,
        config.epsilon_uniform, config.geometry_weight,
        config.mission_weight, config.inspection_weight,
    )
    return [geometry, mission_flow, inspection, combined]


def _marker_handles():
    return [
        Line2D([], [], marker="o", linestyle="none", markersize=5.0,
               markerfacecolor=PALETTE["start"], markeredgecolor=PALETTE["ink"], label="Start"),
        Line2D([], [], marker="D", linestyle="none", markersize=4.6,
               markerfacecolor=PALETTE["target"], markeredgecolor="white", label="Inspection pose"),
    ]


def main() -> None:
    apply_style()
    environment = get_bess_map("cross_zone")
    mission = generate_mission(environment, 8, "cross_zone", 20260821)
    config = PlannerConfig()
    fields = _actual_prior_fields(environment, mission, config)
    titles = ["Geometry prior", "Mission-flow prior", "Inspection-support prior", "Combined sampling density"]
    cmaps = [CMAP_GEOMETRY, CMAP_MISSION, CMAP_INSPECTION, CMAP_COMBINED]

    # Exact arrays used for plotting are exported as a traceable long-form CSV.
    PLOT_DATA_DIR.mkdir(parents=True, exist_ok=True)
    rr, cc = np.indices(environment.grid.shape)
    pd.DataFrame({
        "row": rr.ravel(), "col": cc.ravel(), "free": environment.grid.ravel().astype(int),
        "geometry": fields[0].ravel(), "mission_flow": fields[1].ravel(),
        "inspection_support": fields[2].ravel(), "combined_density": fields[3].ravel(),
    }).to_csv(PLOT_DATA_DIR / "Fig2_sampling_prior_fields.csv", index=False)

    figure, axes = plt.subplots(2, 2, figsize=(5.91, 4.05))
    # Keep a top gutter for exact-canvas export at the 15 cm manuscript width.
    figure.subplots_adjust(left=0.025, right=0.995, top=0.94, bottom=0.095, wspace=0.05, hspace=0.12)
    for index, (axis, field, title, cmap) in enumerate(
        zip(axes.flat, fields, titles, cmaps)
    ):
        draw_scalar_field(
            axis,
            environment,
            field,
            cmap,
            title=title,
            marker_points=mission.targets,
            start_point=mission.start,
        )
        add_panel_label(axis, chr(ord("a") + index))
    figure.legend(handles=_marker_handles(), loc="lower center", bbox_to_anchor=(0.5, 0.016), ncol=2)
    outputs = save_figure_bundle(figure, FIGURE_DIR / "Fig2_MIRA_sampling_priors")
    PAPER_DIR.mkdir(parents=True, exist_ok=True)
    for output in outputs:
        shutil.copy2(output, PAPER_DIR / output.name)
    plt.close(figure)

    stems = ["geometry_prior", "mission_flow_prior", "inspection_support_prior", "combined_sampling_density"]
    for field, title, cmap, stem in zip(fields, titles, cmaps, stems):
        panel, axis = plt.subplots(figsize=(4.35, 3.25))
        panel.subplots_adjust(left=0.025, right=0.995, top=0.92, bottom=0.08)
        draw_scalar_field(
            axis,
            environment,
            field,
            cmap,
            title=title,
            marker_points=mission.targets,
            start_point=mission.start,
        )
        save_figure_bundle(panel, PANEL_DIR / f"Fig2_{stem}")
        plt.close(panel)


if __name__ == "__main__":
    main()
