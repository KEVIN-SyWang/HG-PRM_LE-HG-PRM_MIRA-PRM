"""Render the native rescue burden and stream-level paired effects from ESM_1.

Run: python render.py --archive /path/to/ESM_1.zip --out outputs
The script reads frozen records and performs descriptive reconciliation only.
"""

import argparse
import hashlib
import io
import json
import os
from pathlib import Path
from zipfile import ZipFile

import matplotlib
matplotlib.use("Agg")
from matplotlib.font_manager import findfont
from matplotlib.lines import Line2D
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from PIL import Image


HERE = Path(__file__).resolve().parent
PAIR_MEMBER = "expected/native_paired_rows.csv"
RUN_MEMBER = "raw/runs.csv"
SEG_MEMBER = "raw/segments.csv"
MAP_MEMBER = "expected/native_map_effects.csv"
CONTRAST_MEMBER = "expected/native_guide_falsification.csv"
INPUTS = (PAIR_MEMBER, RUN_MEMBER, SEG_MEMBER, MAP_MEMBER, CONTRAST_MEMBER)
KEY = ["map_id", "mission_id", "seed"]
METHODS = ["Original", "Revised", "GuideGrid"]
EXCLUSIVE = ["setup_ns", "prior_ns", "build_ns", "query_ns", "fallback_ns", "postprocess_ns", "validation_ns"]
FREQUENCIES = [96, 3, 7, 7, 4, 17, 10]
STYLES = {
    "0": ("0 guide legs", "o", "white", "#59636B"),
    "1–5": ("1–5 guide legs", "^", "#009E73", "#006646"),
    "6": ("6 guide legs", "D", "white", "#005943"),
}
FAMILIES = {"maze": "Maze", "random_obstacle": "Random\nobstacles", "rooms": "Rooms"}
RC = {"font.family": "Arial", "font.size": 8.6, "axes.labelsize": 8.6, "axes.linewidth": .65,
      "axes.spines.top": False, "axes.spines.right": False, "legend.fontsize": 8.35,
      "xtick.labelsize": 8.25, "ytick.labelsize": 8.25, "pdf.fonttype": 42, "ps.fonttype": 42,
      "savefig.bbox": None}


def read_archive(path):
    tables = {}
    verified = {}
    with ZipFile(path) as archive:
        manifest = archive.read("SHA256SUMS.txt")
        checksums = {}
        for line in manifest.decode("utf-8-sig").splitlines():
            if line.strip():
                checksum, member = line.split(maxsplit=1)
                checksums[member.lstrip("*").removeprefix("./")] = checksum
        for member in INPUTS:
            payload = archive.read(member)
            checksum = hashlib.sha256(payload).hexdigest()
            if checksum != checksums.get(member):
                raise ValueError(f"Frozen member hash mismatch: {member}")
            verified[member] = checksum
            tables[member] = pd.read_csv(io.BytesIO(payload), float_precision="round_trip")
    verified["SHA256SUMS.txt"] = hashlib.sha256(manifest).hexdigest()
    return tables, verified


def guidegrid_pairs(table):
    pairs = table.loc[table.baseline.eq("GuideGrid")].copy()
    pairs["source_csv_line"] = pairs.index + 2
    pairs["mission_id"] = pairs.task_id
    assert len(pairs) == 144 and not pairs.duplicated(KEY).any()
    assert pairs.dataset.eq("native").all() and pairs.algorithm_mira.eq("Revised").all()
    assert pairs.algorithm_base.eq("GuideGrid").all() and pairs.common_success.eq(1).all()
    for name in ["map_hash", "route_hash", "source_hash", "config_hash", "input_hash", "family", "mission_id"]:
        assert pairs[f"{name}_mira"].eq(pairs[f"{name}_base"]).all(), name
    for suffix in ("mira", "base"):
        assert pairs[f"mission_id_{suffix}"].eq(pairs.task_id).all()
        assert pairs[f"success_{suffix}"].eq(1).all() and pairs[f"repeats_{suffix}"].eq(3).all()
        assert pairs[f"required_queries_{suffix}"].eq(6).all() and pairs[f"valid_legs_{suffix}"].eq(6).all()
    assert pairs.groupby("map_id").size().eq(12).all() and pairs.map_id.nunique() == 12
    assert pairs.groupby("map_id").mission_id.nunique().eq(4).all()
    assert pairs.groupby(["map_id", "mission_id"]).seed.nunique().eq(3).all()
    assert pairs.guide_legs_mira.mod(1).eq(0).all() and pairs.guide_legs_mira.between(0, 6).all()
    assert pairs.guide_legs_mira.add(pairs.graph_legs_mira).eq(6).all()
    pairs["guide_legs"] = pairs.guide_legs_mira.astype(int)
    counts = pairs.guide_legs.value_counts().reindex(range(7), fill_value=0).rename("streams")
    assert counts.tolist() == FREQUENCIES
    assert int(pairs.guide_legs.sum()) == 199 and int(pairs.guide_legs.gt(0).sum()) == 48
    return pairs, counts


def verify_runs(runs, pairs):
    selected = runs.loc[runs.suite.eq("native") & runs.algorithm.isin(METHODS)].copy()
    run_key = [*KEY, "algorithm"]
    assert len(selected) == 144 * 3 * 3
    assert not selected.duplicated([*run_key, "batch"]).any()
    assert set(selected.batch) == {0, 1, 2} and selected.groupby(run_key).size().eq(3).all()
    assert selected[EXCLUSIVE].sum(axis=1).eq(selected.total_wall_ns).all()
    structural = ["guide_legs", "graph_legs", "success", "graph_stream_success", "valid_legs", "complete_length",
                  "map_hash", "route_hash", "source_hash", "config_hash", "input_hash", "family"]
    assert selected.groupby(run_key)[structural].nunique(dropna=False).eq(1).all().all()
    for target, suffix in [("Revised", "mira"), ("GuideGrid", "base")]:
        method = selected.loc[selected.algorithm.eq(target)]
        mean_ms = method.groupby(KEY).total_wall_ns.mean().div(1e6)
        ids = method.groupby(KEY).run_id.agg(lambda values: tuple(sorted(values)))
        comparison = pairs.set_index(KEY).join(mean_ms.rename("batch_mean_ms")).join(ids.rename("batch_run_ids"))
        np.testing.assert_allclose(comparison.batch_mean_ms, comparison[f"total_ms_{suffix}"], rtol=0, atol=1e-10)
        archived_ids = comparison[f"run_id_{suffix}"].map(lambda code: tuple(sorted(code.split("|"))))
        assert comparison.batch_run_ids.eq(archived_ids).all()
        check = method.loc[method.batch.eq(0)].set_index(KEY)
        for field in structural:
            expected = comparison[f"{field}_{suffix}"].sort_index()
            actual = check[field].sort_index()
            if field == "complete_length":
                np.testing.assert_allclose(actual, expected, rtol=0, atol=1e-9)
            else:
                assert actual.eq(expected).all(), (target, field)
    original = selected.loc[selected.algorithm.eq("Original") & selected.batch.eq(0)].set_index(KEY)
    recovered = pairs.set_index(KEY).guide_legs.gt(0).sort_index()
    assert original.success.eq(0).sort_index().eq(recovered).all()
    return selected


def verify_segments(segments, pairs, runs):
    legs = segments.loc[segments.suite.eq("native") & segments.algorithm.isin(METHODS)].copy()
    request_key = [*KEY, "q"]
    assert len(legs) == 144 * 6 * 3 * 3 and set(legs.batch) == {0, 1, 2}
    assert not legs.duplicated([*request_key, "algorithm", "batch"]).any()
    by_request = legs.groupby([*request_key, "algorithm"])
    assert by_request.size().eq(3).all()
    assert legs.groupby([*KEY, "algorithm", "batch"]).q.agg(lambda v: sorted(v) == list(range(1, 7))).all()
    invariants = ["map_hash", "route_hash", "start", "goal", "source", "declared", "valid", "graph_success", "path", "length"]
    assert by_request[invariants].nunique(dropna=False).eq(1).all().all()

    run_code = [*KEY, "algorithm", "batch", "run_id"]
    assert legs[run_code].drop_duplicates().merge(runs[run_code], on=run_code, how="outer", indicator=True)["_merge"].eq("both").all()
    batch0 = legs.loc[legs.batch.eq(0)].pivot(index=request_key, columns="algorithm", values=invariants)
    for invariant in ("map_hash", "route_hash", "start", "goal"):
        assert batch0[invariant].nunique(axis=1).eq(1).all(), invariant
    hybrid_guide = batch0["source", "Revised"].eq("guide")
    assert hybrid_guide.eq(batch0["source", "Original"].eq("failure")).all()
    assert batch0["source", "Revised"].isin(["guide", "graph"]).all()
    assert batch0["source", "GuideGrid"].eq("guide").all()
    assert batch0[[('valid', 'Revised'), ('valid', 'GuideGrid')]].eq(1).all().all()
    rescue_counts = hybrid_guide.groupby(KEY).sum()
    assert rescue_counts.sort_index().eq(pairs.set_index(KEY).guide_legs.sort_index()).all()

    entirely_guide_keys = pairs.loc[pairs.guide_legs.eq(6)].set_index(KEY).index
    all_guide_legs = batch0.loc[batch0.index.droplevel("q").isin(entirely_guide_keys)]
    assert len(all_guide_legs) == 60
    matches = all_guide_legs["path", "Revised"].eq(all_guide_legs["path", "GuideGrid"])
    assert matches.all()
    return len(legs), int(matches.sum())


def paired_view(pairs, maps, contrasts):
    pairs = pairs.copy()
    np.testing.assert_allclose(pairs.total_ms_mira - pairs.total_ms_base, pairs.time_ms_diff, rtol=0, atol=1e-10)
    np.testing.assert_allclose(pairs.complete_length_mira - pairs.complete_length_base, pairs.path_diff, rtol=0, atol=1e-9)
    checks = {}
    for metric, field in [("time", "time_ms_diff"), ("path", "path_diff")]:
        archived = maps.loc[maps.dataset.eq("native") & maps.baseline.eq("GuideGrid") & maps.metric.eq(metric)]
        calc = pairs.groupby("map_id")[field].mean().sort_index()
        record = contrasts.loc[contrasts.dataset.eq("native") & contrasts.metric.eq(metric) & contrasts.baseline.eq("GuideGrid")].iloc[0]
        np.testing.assert_allclose(archived.set_index("map_id").paired_map_difference.sort_index(), calc, rtol=0, atol=1e-9)
        assert int(record.n_pairs) == len(pairs) and int(record.n_maps) == len(calc)
        assert np.isclose(calc.mean(), record.effect, rtol=0, atol=1e-9)
        checks[metric] = {key: float(record[key]) for key in ["effect", "ci_low", "ci_high", "holm_p"]}
    pairs = pairs.sort_values(["family_mira", *KEY]).reset_index(drop=True)
    pairs["map_number"] = pd.factorize(pairs.map_id, sort=False)[0] + 1
    pairs["map_label"] = pairs.map_number.map(lambda n: f"N{n:02d}")
    map_rank = pairs.groupby("map_id", sort=False).cumcount()
    pairs["stream_position"] = pairs.map_number + np.linspace(-.38, .38, 12)[map_rank]
    pairs["guide_group"] = pairs.guide_legs.map(lambda n: "0" if n == 0 else "6" if n == 6 else "1–5")
    assert list(pairs.groupby("family_mira", sort=False).map_id.nunique()) == [4, 4, 4]
    assert pairs.loc[pairs.guide_legs.eq(6), "path_diff"].eq(0).all()
    return pairs, checks


def make_figure(pairs, counts):
    fig = plt.figure(figsize=(31 * 12 / 72.27, 108 / 25.4))
    hist = fig.add_axes([.103, .735, .867, .197])
    hist.bar(range(7), counts.to_numpy(), width=.61, color=["#C7CED1"] + ["#009E73"] * 6,
             edgecolor=["#59636B"] + ["#005943"] * 6, linewidth=.55)
    for index, count in enumerate(counts):
        hist.text(index, count + 4.2, str(count), ha="center", va="bottom", fontsize=8.4)
    hist.set(xlim=(-.55, 6.55), ylim=(0, 114), xticks=range(7), yticks=[0, 30, 60, 90],
             xlabel="Guide-delivered legs per stream", ylabel="Streams")
    hist.set_title("(a) Rescue burden across 144 native streams", loc="left", fontweight="bold", fontsize=9.35, pad=4)
    hist.tick_params(axis="both", length=2.4, pad=2.5)
    hist.grid(axis="y", color="#E0E6E8", lw=.55)
    hist.set_axisbelow(True)

    specs = [(.205, "time_ms_diff", "(b) Charged wall-service", "Time difference (ms)", (-9, 41), [-5, 0, 10, 20, 30, 40]),
             (.614, "path_diff", "(c) Complete path length", "Length difference (grid units)", (-33, 148), [-25, 0, 50, 100, 140])]
    for left, field, title, xlabel, limits, ticks in specs:
        ax = fig.add_axes([left, .152, .353, .447])
        ax.set(xlim=limits, xticks=ticks, ylim=(12.5, .5), yticks=range(1, 13), xlabel=xlabel)
        ax.set_title(title, loc="left", pad=5, fontsize=9.35, fontweight="bold")
        ax.axhspan(4.5, 8.5, color="#F1F4F5", zorder=0)
        for boundary in (4.5, 8.5):
            ax.axhline(boundary, color="#C4CED2", lw=.65, zorder=1)
        ax.axvline(0, color="#536068", linestyle=(0, (3, 2)), lw=.75, zorder=2)
        ax.tick_params(axis="both", length=2.4, pad=2.6)
        ax.tick_params(axis="y", length=0, pad=3.6)
        if field == "time_ms_diff":
            ax.set_yticklabels([f"N{n:02d}" for n in range(1, 13)])
            for i, label in enumerate(FAMILIES.values()):
                ax.text(-.53, 2.5 + 4 * i, label, transform=ax.get_yaxis_transform(),
                        va="center", fontsize=8.25, color="#44515A")
        else:
            ax.set_yticklabels([])
        for group, (_, marker, fill, border) in STYLES.items():
            subset = pairs.loc[pairs.guide_group.eq(group)]
            ax.plot(subset[field], subset.stream_position, linestyle="", marker=marker, ms=3.3,
                    markerfacecolor=fill, markeredgecolor=border, markeredgewidth=.55, zorder=3)
    handles = [Line2D([], [], linestyle="", label=label, marker=marker, ms=4.1,
                      markerfacecolor=fill, markeredgecolor=border, markeredgewidth=.65)
               for label, marker, fill, border in STYLES.values()]
    fig.legend(handles=handles, loc="center", bbox_to_anchor=(.55, .028), frameon=False, ncol=3,
               handletextpad=.28, columnspacing=1.35)
    return fig


def export(fig, out):
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    w, h = fig.canvas.get_width_height()
    for text in fig.findobj(matplotlib.text.Text):
        if text.get_visible() and text.get_text().strip():
            b = text.get_window_extent(renderer)
            assert b.x0 >= -.5 and b.y0 >= -.5 and b.x1 <= w + .5 and b.y1 <= h + .5, text.get_text()
    for fmt in ("pdf", "eps", "png"):
        options = {"metadata": {"CreationDate": None, "ModDate": None}} if fmt == "pdf" else {}
        fig.savefig(out / f"native_rescue.{fmt}", dpi=600, facecolor="white", **options)
    with Image.open(out / "native_rescue.png") as preview:
        assert min(preview.info["dpi"]) >= 599
        gray = preview.convert("L")
        gray.thumbnail(tuple(round(side * 175 / 600) for side in preview.size), Image.Resampling.LANCZOS)
        gray.save(out / "native_rescue_grayscale.png")
    plt.close(fig)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--archive", type=Path, required=True)
    parser.add_argument("--out", type=Path, default=HERE / "outputs")
    args = parser.parse_args()
    os.environ.setdefault("SOURCE_DATE_EPOCH", "0")
    findfont("Arial", fallback_to_default=False)
    tables, hashes = read_archive(args.archive)
    pairs, counts = guidegrid_pairs(tables[PAIR_MEMBER])
    runs = verify_runs(tables[RUN_MEMBER], pairs)
    leg_rows, matching_paths = verify_segments(tables[SEG_MEMBER], pairs, runs)
    data, checked_archive = paired_view(pairs, tables[MAP_MEMBER], tables[CONTRAST_MEMBER])
    args.out.mkdir(parents=True, exist_ok=True)
    fields = ["map_label", *KEY, "family_mira", "map_hash_mira", "route_hash_mira", "run_id_mira", "run_id_base",
              "source_csv_line", "guide_legs", "guide_group", "total_ms_mira", "total_ms_base", "time_ms_diff",
              "complete_length_mira", "complete_length_base", "path_diff", "stream_position"]
    data[fields].to_csv(args.out / "native_rescue_stream_rows.csv", index=False)
    counts.rename_axis("guides_per_stream").to_csv(args.out / "native_rescue_frequencies.csv")
    with plt.rc_context(RC):
        export(make_figure(data, counts), args.out)
    all_guide = data.loc[data.guide_legs.eq(6)]
    audit = {
        "member_sha256": hashes, "native_maps": 12, "common_success_stream_pairs": len(data),
        "guide_positive_streams": int(data.guide_legs.gt(0).sum()), "guide_delivered_legs": int(data.guide_legs.sum()),
        "compared_batch_run_rows": len(runs), "compared_batch_leg_rows": leg_rows,
        "rescue_equals_graph_only_failure_per_leg": True,
        "all_guide_streams": len(all_guide), "matching_exact_leg_paths_in_all_guide_streams": matching_paths,
        "all_guide_time_excess_range_ms": [float(all_guide.time_ms_diff.min()), float(all_guide.time_ms_diff.max())],
        "archive_equal_map_effects_checked_not_reestimated": checked_archive,
        "matplotlib": matplotlib.__version__, "numpy": np.__version__, "pandas": pd.__version__,
    }
    (args.out / "audit.json").write_text(json.dumps(audit, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
