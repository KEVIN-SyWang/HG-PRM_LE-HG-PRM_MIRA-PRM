"""Render request cost by recorded source and R3.1 technical timing variability."""
from __future__ import annotations

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
import platform
import subprocess
import zipfile

import matplotlib as mpl
mpl.use("Agg")
import matplotlib.pyplot as plt
from matplotlib.ticker import FixedLocator, NullLocator
import numpy as np
import pandas as pd
from PIL import Image

HERE = Path(__file__).resolve().parent
WIDTH_MM = 166
ALGORITHMS = {
    "Original": ("MIRA-G", "#76828A"),
    "Revised": ("MIRA+Guide", "#4986AB"),
    "NoInspection": ("NoInspection", "#8E9294"),
    "PRM": ("PRM", "#A58948"),
    "PRMstar": ("PRM*", "#9079A4"),
    "Grid": ("Grid", "#C78058"),
    "CachedGrid": ("CachedGrid", "#6AA9C0"),
    "GuideGrid": ("GuideGrid", "#559A82"),
}
SOURCES = {
    "graph": ("Graph", "#7598AB"),
    "guide": ("Guide", "#76A38F"),
    "grid": ("Grid", "#CE8F6D"),
    "hit_grid": ("Grid cache", "#6AA9C0"),
    "hit_guide": ("Guide cache", "#A08CA9"),
    "failure": ("Failure", "#A7A8A9"),
}
CASE = ["suite", "map_id", "family", "mission_id", "seed"]
STREAM = CASE + ["algorithm"]
REQUEST = STREAM + ["q"]
LOCK_FIELDS = ["schema", "execution_id", "source_hash", "config_hash", "input_hash"]
PHASES = ["query_ns", "fallback_ns", "postprocess_ns", "validation_ns"]
CONSTRUCTION = ["setup_ns", "prior_ns", "build_ns"]
STRUCTURE = ["map_hash", "route_hash", "start", "goal", "source", "valid", "declared",
             "graph_success", "added", "nodes", "length", "path", "cache_phase",
             "diagnostic_reason", "fallback_attempts"]
REQUIRED_HASHES = {
    "raw/runs.csv": "cbc0794bca96fd7bdc1e1c37225f236758612e2ad6e51415a38e2a0f7233ba78",
    "raw/segments.csv": "df1f2b5391c65294a4f61dd93359317d1dcdc983cae61465af50a9b5cb97c927",
    "raw/execution_lock.json": "d8c6a8a0614da89aa5c8b8bad81f7d6ace8c37a7c904d2f0caf975a792c7aa62",
    "raw/inputs.json": "038b6f931231ef2a689a69cdeaa9f2d90fe046f4d68cc9239486bdddf3ba62cd",
}
DATA_NAMES = ("request_online_costs.csv", "stream_batch_ranges.csv", "source_summary.csv",
              "range_summary.csv")
FIGURE_NAMES = ("online_cost_by_source", "technical_batch_variability")
STYLE = {
    "font.family": "sans-serif",
    "font.sans-serif": ["Arial", "Liberation Sans", "DejaVu Sans"],
    "font.size": 8.8, "axes.labelsize": 9.1, "axes.titlesize": 9.3,
    "xtick.labelsize": 8.5, "ytick.labelsize": 8.5,
    "pdf.fonttype": 42, "axes.linewidth": .65,
    "text.color": "#212B34", "axes.labelcolor": "#212B34",
    "axes.spines.left": False, "axes.spines.right": False, "axes.spines.top": False,
    "savefig.facecolor": "white",
}
INK, GRID = "#26343D", "#D8DEE3"


def digest(payload):
    return sha256(payload).hexdigest()


def read_csv(payload):
    return pd.read_csv(BytesIO(payload), keep_default_na=False, float_precision="round_trip")


def verify_inputs(esm):
    with zipfile.ZipFile(esm) as archive:
        files = {name: archive.read(name) for name in REQUIRED_HASHES}
    actual = {name: digest(payload) for name, payload in files.items()}
    assert actual == REQUIRED_HASHES
    lock = json.loads(files["raw/execution_lock.json"])
    assert actual["raw/inputs.json"] == lock["input_hash"]
    segments = read_csv(files["raw/segments.csv"])
    runs = read_csv(files["raw/runs.csv"])
    cases = json.loads(files["raw/inputs.json"])
    assert len(segments) == 25728 and len(runs) == 3264
    assert segments["row_id"].is_unique and runs["run_id"].is_unique
    assert not runs["timeout"].any()
    assert all(frame[field].eq(lock[field]).all() for frame in (segments, runs) for field in LOCK_FIELDS)
    assert set(segments["run_id"]) == set(runs["run_id"])
    keys = STREAM + ["map_hash", "route_hash", "run_id", "batch"]
    segment_keys = segments[keys].drop_duplicates().sort_values("run_id").reset_index(drop=True)
    pd.testing.assert_frame_equal(segment_keys, runs[keys].sort_values("run_id").reset_index(drop=True))

    ordered = []
    for case in cases:
        route = case["route"]
        route_hash = digest(json.dumps(route, ensure_ascii=True, separators=(",", ":")).encode())
        expected_size = {"primary": 11, "native": 7}[case["suite"]]
        assert len(route) == expected_size
        for seed in case["seeds"]:
            for q, (start, goal) in enumerate(zip(route, route[1:]), 1):
                ordered.append({**{field: case[field] for field in CASE[:-1]},
                                "seed": seed, "q": q, "map_hash": case["map_hash"],
                                "route_hash": route_hash, "start": json.dumps(start),
                                "goal": json.dumps(goal)})
    route_keys = CASE + ["q", "map_hash", "route_hash", "start", "goal"]
    routes = pd.DataFrame(ordered).drop_duplicates()
    assert len(routes) == 1504
    known = segments.merge(routes, on=route_keys, how="left", validate="many_to_one", indicator=True)
    assert known["_merge"].eq("both").all()

    segments = segments.sort_values(["run_id", "q"]).copy()
    by_run = segments.groupby("run_id")
    counts = by_run.size()
    expected = runs.set_index("run_id").reindex(counts.index)
    assert counts.eq(expected["required_queries"]).all() and counts.eq(expected["total_queries"]).all()
    assert segments["q"].eq(by_run.cumcount() + 1).all()
    assert segments[PHASES].ge(0).all().all() and expected[CONSTRUCTION + PHASES].ge(0).all().all()
    assert by_run[PHASES].sum().eq(expected[PHASES]).all().all()
    assert expected[CONSTRUCTION + PHASES].sum(axis=1).eq(expected["total_wall_ns"]).all()
    prior_cost = segments["run_id"].map(expected[CONSTRUCTION].sum(axis=1))
    running = segments[PHASES].sum(axis=1).groupby(segments["run_id"]).cumsum()
    assert segments["cumulative_wall_ns"].eq(running + prior_cost).all()
    assert segments["source"].isin(SOURCES).all()
    assert segments["valid"].eq(segments["source"].ne("failure")).all()
    return segments, runs


def require_batches(group):
    assert set(group["batch"].agg(lambda values: tuple(sorted(values)))) == {(0, 1, 2)}


def descriptive_values(series):
    low, q1, med, q3, high = series.quantile([0, .25, .5, .75, 1])
    return pd.Series(dict(n=len(series), minimum=low, q1=q1, median=med, q3=q3, maximum=high))


def make_inputs(esm, directory):
    segments, runs = verify_inputs(esm)
    request_group = segments.groupby(REQUEST)
    require_batches(request_group)
    assert request_group[STRUCTURE].nunique(dropna=False).eq(1).all().all()
    means = request_group[PHASES].mean().reset_index()
    physical = segments.loc[segments["batch"].eq(0), REQUEST + [
        "start", "goal", "map_hash", "route_hash", "source", "valid", "graph_success",
    ]].merge(means, on=REQUEST, validate="one_to_one").sort_values(REQUEST)
    assert len(physical) == 8576
    physical["online_ms"] = physical[PHASES].sum(axis=1) / 1e6
    assert physical["online_ms"].gt(0).all()
    assert physical.groupby("suite").size().to_dict() == {"primary": 5120, "native": 3456}
    source_groups = physical.groupby(["suite", "algorithm", "source"])["online_ms"]
    sources = source_groups.apply(descriptive_values).unstack().reset_index()
    assert len(sources) == 21

    run_group = runs.groupby(STREAM)
    require_batches(run_group)
    run_structure = ["map_hash", "route_hash", "success", "graph_stream_success", "valid_legs",
                     "graph_legs", "guide_legs", "fallback_attempts", "failure_reason",
                     "complete_length", "final_nodes"]
    assert run_group[run_structure].nunique(dropna=False).eq(1).all().all()
    range_units = runs.pivot(index=STREAM, columns="batch", values="total_wall_ns")
    assert not range_units.isna().any().any() and list(range_units.columns) == [0, 1, 2]
    range_units.columns = ["batch0_ns", "batch1_ns", "batch2_ns"]
    range_units["range_ms"] = (range_units.max(axis=1) - range_units.min(axis=1)) / 1e6
    assert range_units["range_ms"].gt(0).all()
    range_units = range_units.reset_index().merge(
        run_group[["map_hash", "route_hash", "success"]].first().reset_index(),
        on=STREAM, validate="one_to_one",
    )
    assert range_units.groupby("suite").size().to_dict() == {"primary": 512, "native": 576}
    range_summary = range_units.groupby(["suite", "algorithm"])["range_ms"].apply(
        descriptive_values).unstack().reset_index()
    directory.mkdir(parents=True, exist_ok=True)
    for name, frame in zip(DATA_NAMES, (physical, range_units, sources, range_summary)):
        frame.to_csv(directory / name, index=False, lineterminator="\n", float_format="%.17g")
    evidence = {
        "esm_1_sha256": digest(esm.read_bytes()), "archive_member_sha256": REQUIRED_HASHES,
        "plot_input_sha256": {name: digest((directory / name).read_bytes()) for name in DATA_NAMES},
        "archive_request_rows": len(segments), "physical_request_rows": len(physical),
        "archived_timing_runs": len(runs), "physical_method_streams": len(range_units),
        "failure_requests": int(physical["valid"].eq(0).sum()),
        "physical_source_counts": physical["source"].value_counts().to_dict(),
        "source_method_cohort_groups": len(sources),
        "stream_range_min_ms": float(range_units["range_ms"].min()),
        "stream_range_max_ms": float(range_units["range_ms"].max()),
        "unemitted_sources": "Absent suite × method × source groups have no plotted row.",
        "technical_uncertainty": "Ranges summarize three timings in the same stream; no statistical tests.",
    }
    (directory / "evidence.json").write_text(json.dumps(evidence, indent=2) + "\n", encoding="utf-8")


def axis_for_cost(ax, limit):
    ax.set_xscale("log")
    ax.set_xlim(limit)
    ax.xaxis.set_major_locator(FixedLocator([.02, .1, 1, 10, 100]))
    ax.set_xticklabels(["0.02", "0.1", "1", "10", "100"])
    ax.xaxis.set_minor_locator(NullLocator())
    ax.set_yticks([])
    ax.xaxis.grid(color=GRID, linewidth=.5)
    ax.set_axisbelow(True)
    ax.tick_params(axis="x", which="both", length=3, width=.6, pad=3)


def mark_distribution(ax, row, values, summary, color, compact=False):
    # Only the categorical coordinate is staggered; the milliseconds stay exact.
    offsets = ((np.arange(len(values)) * 5) % 13 - 6) * .032
    ax.scatter(values, row-.15+offsets, s=4.4 if compact else 5.2,
               facecolor=color, linewidth=0, marker="o", zorder=3)
    ax.hlines(row+.23, summary["q1"], summary["q3"], color=INK, lw=1.18, zorder=4)
    ax.vlines(summary["median"], row+.11, row+.35, color=INK, lw=1.2, zorder=5)


def online_figure(data, summary):
    fig = plt.figure(figsize=(WIDTH_MM/25.4, 133/25.4))
    grid = fig.add_gridspec(2, 1, height_ratios=[15, 6], left=.413, right=.982,
                           bottom=.085, top=.895, hspace=.265)
    for index, (suite, letter, title) in enumerate((
        ("primary", "a", "Study (32 maps)"), ("native", "b", "Native (12 maps)"),
    )):
        ax = fig.add_subplot(grid[index])
        groups = summary[summary["suite"].eq(suite)].set_index(["algorithm", "source"])
        requests = data[data["suite"].eq(suite)].groupby(["algorithm", "source"])["online_ms"]
        row = 0
        for name, (method, _) in ALGORITHMS.items():
            sources = [source for source in SOURCES if (name, source) in groups.index]
            if not sources:
                continue
            middle = row + (len(sources)-1)/2
            ax.text(-.686, middle, method, transform=ax.get_yaxis_transform(), va="center")
            for source in sources:
                label, color = SOURCES[source]
                record = groups.loc[name, source]
                values = requests.get_group((name, source))
                assert int(record["n"]) == len(values)
                ax.text(-.352, row, label, transform=ax.get_yaxis_transform(), va="center")
                ax.text(-.060, row, f"{int(record['n']):,}", transform=ax.get_yaxis_transform(),
                        ha="right", va="center")
                mark_distribution(ax, row, values, record, color, compact=True)
                row += 1
            ax.axhline(row-.5, color=GRID, lw=.45)
        ax.set_ylim(row-.5, -.54)
        axis_for_cost(ax, (.016, 150))
        for x, heading, alignment in ((-.686, "Method", "left"), (-.352, "Source", "left"),
                                      (-.060, "n", "right")):
            ax.text(x, 1.024, heading, transform=ax.transAxes, ha=alignment, va="bottom",
                    fontsize=8.6, fontweight="bold")
        ax.set_title(f"({letter}) {title}", loc="left", pad=5, fontweight="bold")
        if index == 0:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Online cost per request (ms, log scale)")
    return fig


def range_figure(data, summary):
    fig = plt.figure(figsize=(WIDTH_MM/25.4, 88/25.4))
    grid = fig.add_gridspec(2, 1, height_ratios=[8, 4], left=.205, right=.982,
                           bottom=.137, top=.889, hspace=.375)
    for index, (suite, title) in enumerate((
        ("primary", "(a) Study (64 streams per method)"),
        ("native", "(b) Native (144 streams per method)"),
    )):
        ax = fig.add_subplot(grid[index])
        rows = summary[summary["suite"].eq(suite)].set_index("algorithm")
        values = data[data["suite"].eq(suite)].groupby("algorithm")["range_ms"]
        names = [name for name in ALGORITHMS if name in rows.index]
        for row, name in enumerate(names):
            label, color = ALGORITHMS[name]
            record = rows.loc[name]
            assert int(record["n"]) == len(values.get_group(name))
            ax.text(-.025, row, label, ha="right", va="center", transform=ax.get_yaxis_transform())
            mark_distribution(ax, row, values.get_group(name), record, color)
            ax.axhline(row+.5, color=GRID, linewidth=.45)
        ax.set_ylim(len(names)-.5, -.54)
        axis_for_cost(ax, (.016, 150))
        ax.set_title(title, loc="left", pad=5, fontweight="bold")
        if index == 0:
            ax.tick_params(axis="x", labelbottom=False)
        else:
            ax.set_xlabel("Within-stream range across three batches (ms, log scale)")
    return fig


def export(fig, out, name):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    width, height = fig.canvas.get_width_height()
    labels = [item for item in fig.findobj(mpl.text.Text) if item.get_visible() and item.get_text().strip()]
    smallest = min(label.get_fontsize() for label in labels)
    assert smallest >= 8.2
    for label in labels:
        box = label.get_window_extent(renderer)
        assert box.x0 >= -.6 and box.y0 >= -.6 and box.x1 <= width+.6 and box.y1 <= height+.6, label.get_text()
    for suffix in ("pdf", "png"):
        fig.savefig(out / f"{name}.{suffix}", dpi=600)
    plt.close(fig)
    subprocess.run(["pdftops", "-eps", "-level3", str(out / f"{name}.pdf"),
                    str(out / f"{name}.eps")], check=True)
    with Image.open(out / f"{name}.png") as png:
        assert min(png.info["dpi"]) >= 599.9
        return {"pixels": png.size, "minimum_font_pt": smallest}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, help="Frozen ESM_1.zip to rebuild the portable tables")
    parser.add_argument("--data", type=Path, default=HERE / "data")
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    if args.archive:
        make_inputs(args.archive, args.data)
    evidence = json.loads((args.data / "evidence.json").read_text(encoding="utf-8"))
    tables = []
    for name in DATA_NAMES:
        payload = (args.data / name).read_bytes()
        assert digest(payload) == evidence["plot_input_sha256"][name], name
        tables.append(read_csv(payload))
    args.out.mkdir(parents=True, exist_ok=True)
    with mpl.rc_context(STYLE):
        font = mpl.font_manager.findfont(mpl.font_manager.FontProperties())
        figures = [
            export(online_figure(tables[0], tables[2]), args.out, FIGURE_NAMES[0]),
            export(range_figure(tables[1], tables[3]), args.out, FIGURE_NAMES[1]),
        ]
    manifest = {
        "python": platform.python_version(), "matplotlib": mpl.__version__, "numpy": np.__version__,
        "pandas": pd.__version__, "font": Path(font).name, "width_mm": WIDTH_MM,
        "figures": dict(zip(FIGURE_NAMES, figures)),
        "files_sha256": {f"{stem}.{kind}": digest((args.out / f"{stem}.{kind}").read_bytes())
                         for stem in FIGURE_NAMES for kind in ("pdf", "eps", "png")},
        "source_sha256": digest(Path(__file__).read_bytes()),
        "evidence": evidence,
    }
    (args.out / "render_manifest.json").write_text(json.dumps(manifest, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
