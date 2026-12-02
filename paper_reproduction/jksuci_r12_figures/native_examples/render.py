"""Plot the two validated Native requests at the manuscript's column width.

The extracted grid and per-batch integer timings are the only plotting
inputs. Regenerate them independently with select_requests.py and ESM_1.zip.
"""

import argparse
import csv
import hashlib
import json
from pathlib import Path
import subprocess

import matplotlib
matplotlib.use("Agg")

import matplotlib.pyplot as plt
from matplotlib.lines import Line2D
from matplotlib.patches import Patch, PathPatch
from matplotlib.path import Path as VectorPath
from matplotlib.ticker import MultipleLocator
import numpy as np

from select_requests import METHODS, PHASES, validate_selected


SOURCE = Path(__file__).resolve().parent
WIDTH_MM = 130.74
HEIGHT_MM = 111.0
STEM = "native_request_examples"
METHOD_LABELS = ("MIRA-G\n(failed)", "MIRA+Guide", "GuideGrid")
PHASE_LABELS = ("Query", "Hybrid fallback", "Postprocess", "Validation")
PHASE_COLORS = ("#009E73", "#E69F00", "#CC79A7", "#D55E00")
PHASE_HATCHES = ("", "///", "\\\\", "+")
PATH_COLOR = "#61416F"
OBSTACLE_COLOR = "#A4ACB0"
INK = "#1C2630"


def blocks(grid):
    """Merge horizontally adjacent obstacles into vector rectangles."""
    rectangles = []
    for row_index, row in enumerate(grid):
        blocked = row == 0
        boundaries = np.flatnonzero(np.diff(np.r_[False, blocked, False]))
        bottom, top = row_index - .5, row_index + .5
        for start, stop in boundaries.reshape(-1, 2):
            left, right = start - .5, stop - .5
            rectangles.append(((left, bottom), (right, bottom), (right, top), (left, top)))
    return rectangles


def make_map(ax, case, size, bottom):
    grid = np.asarray(case["grid"], dtype=np.uint8)
    obstacles = VectorPath.make_compound_path_from_polys(np.asarray(blocks(grid)))
    ax.add_patch(PathPatch(obstacles, facecolor=OBSTACLE_COLOR, edgecolor="none", linewidth=0))
    path = np.asarray(case["arms"]["Revised"]["path"])
    ax.plot(path[:, 1], path[:, 0], color=PATH_COLOR, linewidth=1.45, zorder=2)
    for point, marker in ((case["start"], "o"), (case["goal"], "s")):
        ax.plot(point[1], point[0], marker=marker, color=INK, markerfacecolor="white",
                markersize=4.2, markeredgewidth=0.85, zorder=3)
    nrows, ncols = size
    ax.set_xlim(-.5, ncols - .5)
    ax.set_ylim(nrows - .5, -.5)
    ax.set_aspect("equal", adjustable="box")
    ax.xaxis.set_major_locator(MultipleLocator(40))
    ax.yaxis.set_major_locator(MultipleLocator(40))
    ax.set_ylabel("Row (grid units)")
    if bottom:
        ax.set_xlabel("Column (grid units)")


def make_cost(ax, case, xmax, bottom):
    y = np.arange(len(METHODS))
    accum = np.zeros(len(METHODS))
    for position, (color, hatch) in enumerate(zip(PHASE_COLORS, PHASE_HATCHES)):
        means = np.array([case["arms"][name]["phase_mean_ms"][position] for name in METHODS])
        visible = means > 0
        # Omit zero-width artists while retaining every method and its total charge.
        ax.barh(y[visible], means[visible], left=accum[visible], height=.58,
                color=color, edgecolor="#343B42", linewidth=.3, hatch=hatch, zorder=3)
        accum += means
    for value, row in zip(accum, y):
        ax.text(value + .19, row, f"{value:.2f}", va="center", ha="left")
    ax.set_yticks(y, METHOD_LABELS)
    ax.tick_params(axis="y", length=0, pad=3.2)
    ax.set_ylim(2.50, -.53)
    ax.set_xlim(0, xmax)
    ax.set_xticks([0, 3, 6, 9])
    ax.grid(axis="x", color="#D6DEE3", linewidth=.58, zorder=0)
    for name in ("top", "right"):
        ax.spines[name].set_visible(False)
    if bottom:
        ax.set_xlabel("Mean charged online time (ms)")


def handle(phase):
    color, hatch = phase
    return Patch(facecolor=color, edgecolor="#343B42", linewidth=.3, hatch=hatch)


def make_figure(cases):
    matplotlib.rcParams.update({
        "font.family": "Arial",
        "font.size": 8.4,
        "axes.labelsize": 8.4,
        "axes.labelpad": 2.1,
        "axes.linewidth": .62,
        "axes.edgecolor": "#57636A",
        "axes.labelcolor": INK,
        "text.color": INK,
        "xtick.labelsize": 8.4,
        "ytick.labelsize": 8.4,
        "xtick.color": INK,
        "ytick.color": INK,
        "xtick.major.size": 2.6,
        "ytick.major.size": 2.6,
        "xtick.major.pad": 2.4,
        "ytick.major.pad": 2.4,
        "hatch.linewidth": .42,
        "pdf.fonttype": 42,
        "ps.fonttype": 42,
        "svg.fonttype": "none",
        "svg.hashsalt": STEM,
        "path.simplify": False,
    })
    fig = plt.figure(figsize=(WIDTH_MM / 25.4, HEIGHT_MM / 25.4), facecolor="white")
    grid_size = np.max([np.shape(case["grid"]) for case in cases], axis=0)
    # Common limits for the two grids and the two exclusive-stage charts.
    max_value = max(arm["total_mean_ms"] for case in cases for arm in case["arms"].values())
    xmax = 12.0 if max_value <= 10 else float(np.ceil(max_value) + 2)
    bands = ((.543, .883), (.100, .440))
    for i, (case, (bottom, top)) in enumerate(zip(cases, bands)):
        map_ax = fig.add_axes([.077, bottom, .384, top - bottom])
        cost_ax = fig.add_axes([.631, bottom, .358, top - bottom])
        make_map(map_ax, case, grid_size, bottom=bool(i))
        make_cost(cost_ax, case, xmax, bottom=bool(i))
        name = f"{case['family'].capitalize()} · mission {case['mission_id']}, request {case['q']}"
        fig.text(.075, top + .026, f"({chr(ord('a') + i * 2)})  {name}", va="center", weight="bold", size=8.8)
        fig.text(.631, top + .026, f"({chr(ord('b') + i * 2)})  Charged stages", va="center", weight="bold", size=8.8)

    marker_kws = {"linestyle": "none", "markerfacecolor": "white", "markeredgecolor": INK, "markersize": 4.2}
    line = Line2D([], [], color=PATH_COLOR, linewidth=1.45)
    marks = [Line2D([], [], marker=marker, **marker_kws) for marker in ("o", "s")]
    common = dict(loc="upper left", frameon=False, borderaxespad=0, handletextpad=.55, fontsize=8.4)
    fig.legend([line], ["Coincident guide paths"], bbox_to_anchor=(.074, .996), handlelength=1.6, **common)
    fig.legend(marks, ["Start", "Goal"], ncols=2, bbox_to_anchor=(.074, .963),
               handlelength=.85, columnspacing=1.0, **common)
    # The legend uses the same row-major order as the stack.
    order = (0, 2, 1, 3)
    fig.legend([handle((PHASE_COLORS[i], PHASE_HATCHES[i])) for i in order], [PHASE_LABELS[i] for i in order],
               ncols=2, bbox_to_anchor=(.545, .996), handlelength=1.3, columnspacing=.82, labelspacing=.36, **common)
    return fig


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def summarize(cases, path):
    fields = ("family", "map_id", "mission_id", "seed", "q", "algorithm", "source", "length_grid_units",
              *[field.replace("_ns", "_ms") for field in PHASES], "total_mean_ms")
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=fields)
        writer.writeheader()
        for case in cases:
            for name, arm in case["arms"].items():
                writer.writerow({
                    **{name: case[name] for name in fields[:5]},
                    "algorithm": name, "source": arm["source"], "length_grid_units": arm["length_grid_units"],
                    **{key.replace("_ns", "_ms"): value for key, value in zip(PHASES, arm["phase_mean_ms"])},
                    "total_mean_ms": arm["total_mean_ms"],
                })


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data", type=Path, default=SOURCE / "data")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    cases_path = args.data / "case_inputs.json"
    rows_path = args.data / "case_rows.csv"
    cases = json.loads(cases_path.read_text(encoding="utf-8"))
    with rows_path.open("r", encoding="utf-8", newline="") as stream:
        raw = list(csv.DictReader(stream))
    sources = validate_selected(cases, raw)
    args.out.mkdir(parents=True, exist_ok=True)
    figure = make_figure(sources)
    pdf_path = args.out / f"{STEM}.pdf"
    paths = {ext: args.out / f"{STEM}.{ext}" for ext in ("pdf", "png", "svg", "eps")}
    figure.savefig(pdf_path, metadata={"CreationDate": None, "ModDate": None})
    figure.savefig(paths["png"], dpi=1200)
    figure.savefig(paths["svg"], metadata={"Date": None})
    plt.close(figure)
    subprocess.run(("pdftops", "-eps", str(pdf_path), str(paths["eps"])), check=True)
    mean_path = args.out / "case_phase_means.csv"
    summarize(sources, mean_path)
    report = {
        "column_width_mm": WIDTH_MM, "page_height_mm": HEIGHT_MM, "raster_dpi": 1200,
        "matplotlib": matplotlib.__version__,
        "source_hashes": {path.name: sha(path) for path in (cases_path, rows_path)},
        "output_hashes": {path.name: sha(path) for path in (*paths.values(), mean_path)},
    }
    (args.out / "render_manifest.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
