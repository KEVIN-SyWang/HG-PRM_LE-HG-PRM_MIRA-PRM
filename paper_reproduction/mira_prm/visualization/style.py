from __future__ import annotations

from pathlib import Path
from typing import Iterable

import matplotlib.pyplot as plt


# One source of truth for every paper figure. The three colors requested by
# the manuscript team are retained exactly; the remaining colors are muted,
# similar-luminance companions chosen to remain distinguishable in print.
PALETTE = {
    "ink": "#30343B",
    "muted_ink": "#707782",
    "free": "#FFFFFF",
    "obstacle": "#26282C",
    "border": "#C8CCD2",
    "grid": "#EEF1F4",
    "battery": "#D7DEE8",
    "pcs": "#D7E7E3",
    "auxiliary": "#E5DDEC",
    "control": "#F1E2CF",
    "safety": "#F1D8D4",
    "start": "#7EA6D8",
    "target": "#D97873",
    "mission": "#A9AFB7",
    "geometry": "#AFCBE8",
    "inspection": "#F2B5A7",
    "combined": "#DB817B",
    "repair": "#E2A064",
    "structure_variant": "#9DBDD7",
    "inspection_variant": "#EAB0A3",
    "mission_variant": "#C8A9D4",
    "feedback_variant": "#D87C73",
    "A*": "#7A8088",
    "PRM-Rebuild": "#D7DFEA",
    "PRM": "#668FC8",
    "PRM*": "#91ADD4",
    "HG-PRM": "#B5A7C7",
    "RRT": "#ACCFBF",
    "RRT*": "#73A38E",
    "LE-HG-PRM": "#806E98",
    "IAPF": "#E9AE67",
    "MMD-RRT": "#D99582",
    "MIRA-PRM": "#C95F5A",
}


# Algorithm identity is fixed across the entire manuscript.  A method may be
# absent from a mechanism-specific figure, but when present it must never
# change marker/linestyle simply because list ordering changed.
ALGORITHM_STYLE = {
    "A*": {"marker": "o", "linestyle": "-", "linewidth": 1.25, "zorder": 3},
    "PRM-Rebuild": {"marker": "s", "linestyle": ":", "linewidth": 1.20, "zorder": 2},
    "PRM": {"marker": "s", "linestyle": "-", "linewidth": 1.35, "zorder": 4},
    "PRM*": {"marker": "^", "linestyle": "--", "linewidth": 1.30, "zorder": 4},
    "HG-PRM": {"marker": "D", "linestyle": "--", "linewidth": 1.30, "zorder": 4},
    "LE-HG-PRM": {"marker": "v", "linestyle": "-.", "linewidth": 1.35, "zorder": 5},
    "RRT": {"marker": "P", "linestyle": ":", "linewidth": 1.25, "zorder": 3},
    "RRT*": {"marker": "X", "linestyle": "--", "linewidth": 1.30, "zorder": 4},
    "IAPF": {"marker": "h", "linestyle": "-.", "linewidth": 1.25, "zorder": 4},
    "MMD-RRT": {"marker": ">", "linestyle": "--", "linewidth": 1.30, "zorder": 5},
    "MIRA-PRM": {"marker": "o", "linestyle": "-", "linewidth": 1.85, "zorder": 8},
    # Internal variants use a second visual grammar; these are never confused
    # with external baselines.
    "Uniform-PRM": {"marker": "s", "linestyle": "-", "linewidth": 1.25, "zorder": 3},
    "Structure-PRM": {"marker": "^", "linestyle": "--", "linewidth": 1.25, "zorder": 3},
    "Mission-static": {"marker": "D", "linestyle": "-.", "linewidth": 1.25, "zorder": 3},
    "+Structure": {"marker": "^", "linestyle": "--", "linewidth": 1.25, "zorder": 3},
    "+Inspection": {"marker": "v", "linestyle": ":", "linewidth": 1.25, "zorder": 3},
    "+Mission": {"marker": "D", "linestyle": "-.", "linewidth": 1.25, "zorder": 3},
    "Mission-only": {"marker": "D", "linestyle": "-.", "linewidth": 1.25, "zorder": 3},
    "Feedback-only": {"marker": "P", "linestyle": "--", "linewidth": 1.25, "zorder": 3},
    "Local repair": {"marker": "o", "linestyle": "-", "linewidth": 1.65, "zorder": 6},
    "Full MIRA rebuild": {"marker": "s", "linestyle": "--", "linewidth": 1.30, "zorder": 4},
    "Full rebuild": {"marker": "s", "linestyle": "--", "linewidth": 1.30, "zorder": 4},
}


def algorithm_style(label: str) -> dict:
    return dict(ALGORITHM_STYLE.get(label, {
        "marker": "o", "linestyle": "-", "linewidth": 1.30, "zorder": 3
    }))

FIGURE_FORMATS = ("png", "pdf", "svg")
PUBLICATION_DPI = 600


def apply_style() -> None:
    """Apply the shared Helvetica-compatible publication style.

    The font sizes are specified for figures drawn at their final manuscript
    dimensions.  Keeping tick and legend text at 8 pt or above follows the IOP
    artwork guidance and avoids illegible labels after typesetting.
    """

    plt.rcParams.update(
        {
            "font.family": "sans-serif",
            "font.sans-serif": ["Arial", "Helvetica", "DejaVu Sans"],
            "mathtext.fontset": "dejavusans",
            "font.size": 8.6,
            "axes.titlesize": 9.4,
            "axes.titleweight": "bold",
            "axes.labelsize": 8.6,
            "axes.labelcolor": PALETTE["ink"],
            "axes.edgecolor": PALETTE["border"],
            "axes.linewidth": 0.55,
            "axes.facecolor": PALETTE["free"],
            "axes.spines.top": False,
            "axes.spines.right": False,
            "xtick.labelsize": 8.0,
            "ytick.labelsize": 8.0,
            "xtick.color": PALETTE["muted_ink"],
            "ytick.color": PALETTE["muted_ink"],
            "legend.fontsize": 8.0,
            "legend.frameon": False,
            "grid.color": PALETTE["grid"],
            "grid.linewidth": 0.55,
            "lines.solid_capstyle": "round",
            "lines.solid_joinstyle": "round",
            "figure.facecolor": PALETTE["free"],
            "savefig.facecolor": PALETTE["free"],
            "savefig.edgecolor": PALETTE["free"],
            "savefig.dpi": PUBLICATION_DPI,
            "pdf.fonttype": 42,
            "ps.fonttype": 42,
            "svg.fonttype": "none",
        }
    )


def style_data_axis(ax, *, grid: bool = True) -> None:
    """Style a conventional quantitative axis without touching its data."""

    ax.set_axisbelow(True)
    ax.grid(grid, axis="both")
    ax.spines["left"].set_color(PALETTE["border"])
    ax.spines["bottom"].set_color(PALETTE["border"])


def add_panel_label(ax, label: str):
    """Place a lower-case parenthesized label inside a multipart figure.

    IOP asks authors to identify every part of a multipart figure.  The label
    is placed just inside the upper-left corner so it remains attached to the
    panel if the figure is resized or the surrounding layout changes.
    """

    normalized = str(label).strip()
    if not normalized.startswith("("):
        normalized = f"({normalized})"
    return ax.text(
        0.015,
        0.985,
        normalized,
        transform=ax.transAxes,
        ha="left",
        va="top",
        fontsize=8.6,
        fontweight="semibold",
        color=PALETTE["ink"],
        zorder=100,
        bbox={
            "boxstyle": "square,pad=0.08",
            "facecolor": PALETTE["free"],
            "edgecolor": "none",
            "alpha": 0.86,
        },
    )


def save_figure(fig, path: Path | str, dpi: int = PUBLICATION_DPI) -> Path:
    """Save one explicit figure file and return its path object."""

    output = Path(path)
    output.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(
        output,
        dpi=dpi,
        # Figure constructors reserve their own journal-width margins.  Saving
        # the exact canvas keeps the vector file at its declared physical size
        # and prevents long labels from silently widening a nominal 15 cm plot.
        bbox_inches=None,
        pad_inches=0.0,
        facecolor=PALETTE["free"],
    )
    return output


def save_figure_bundle(
    fig,
    stem: Path | str,
    *,
    formats: Iterable[str] = FIGURE_FORMATS,
    dpi: int = PUBLICATION_DPI,
) -> list[Path]:
    """Save a publication figure as PNG, PDF and SVG from one source figure."""

    base = Path(stem)
    if base.suffix:
        base = base.with_suffix("")
    outputs: list[Path] = []
    for extension in formats:
        suffix = str(extension).lower().lstrip(".")
        if suffix not in {"png", "pdf", "svg"}:
            raise ValueError(f"Unsupported publication figure format: {extension}")
        outputs.append(save_figure(fig, base.with_suffix(f".{suffix}"), dpi=dpi))
    return outputs
