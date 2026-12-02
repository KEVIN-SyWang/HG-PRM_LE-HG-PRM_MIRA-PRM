from __future__ import annotations

"""Run the MIRA-PRM experiment, analysis, figure, and provenance pipeline.

The paper-facing Exp.1--8 exporter is intentionally invoked only after a
successful paper-mode run and after ``analyze_all.py`` has rebuilt the standard
summary/statistics products.  Quick mode remains an engineering check and must
not generate paper-facing claim tables.
"""

import argparse
import hashlib
import importlib
import importlib.metadata
import json
import os
import platform
import socket
import sys
from dataclasses import asdict
from datetime import datetime, timezone
from pathlib import Path

import pandas as pd

from mira_prm import __version__


ROOT = Path(__file__).resolve().parent
os.environ.setdefault("MPLBACKEND", "Agg")
os.environ.setdefault("MPLCONFIGDIR", str(ROOT / ".matplotlib"))

EXPS = [
    "experiments.exp1_mission_scale",
    "experiments.exp2_query_learning",
    "experiments.exp3_matched_budget",
    "experiments.exp4_target_distribution",
    "experiments.exp5_dynamic_repair",
    "experiments.exp6_ablation",
    "experiments.exp7_extended_benchmark",
    "experiments.exp8_parameter_robustness",
]

# The manuscript-facing confirmation forest is separate from the historical
# supplementary Fig.4 mission-scaling renderer.  Keep both in the pipeline so
# --figures-only cannot leave the formal confirmation figure stale.
FIGS = ["figures.fig1", "figures.fig2"]

PAPER_EXPORTER_MODULE = "tools.analyze_exp1_8_paper"
PAPER_EXPORTER_PATH = ROOT / "tools" / "analyze_exp1_8_paper.py"


def _source_digest() -> str:
    digest = hashlib.sha256()
    files = sorted(
        path
        for path in ROOT.rglob("*.py")
        if "results" not in path.parts
        and ".venv" not in path.parts
        and ".test_deps" not in path.parts
        and not any(
            part.startswith(".")
            for part in path.relative_to(ROOT).parts[:-1]
        )
    )
    for path in files:
        digest.update(path.relative_to(ROOT).as_posix().encode("utf-8"))
        digest.update(path.read_bytes())
    return digest.hexdigest()


def _write_run_metadata(mode: str) -> None:
    from mira_prm.config import ExperimentConfig

    cfg = ExperimentConfig(mode=mode)
    packages: dict[str, str] = {}
    for package in ("numpy", "scipy", "matplotlib", "pandas", "openpyxl"):
        try:
            packages[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError:
            packages[package] = "not-installed"

    metadata = {
        "package_version": __version__,
        "mode": mode,
        "generated_utc": datetime.now(timezone.utc).isoformat(),
        "python": sys.version,
        "platform": platform.platform(),
        "processor": platform.processor() or "not-reported",
        "hostname": socket.gethostname(),
        "logical_cpu_count": os.cpu_count(),
        "timing_schema": "external_dual_clock",
        "wall_clock": (
            "time.perf_counter_ns (monotonic high-resolution wall time)"
        ),
        "cpu_clock": (
            "time.process_time_ns (process CPU time; may exceed wall time "
            "with threaded libraries)"
        ),
        "authoritative_planning_boundary": (
            "complete planner construction + all query calls + common "
            "path-transforming postprocessing"
        ),
        "evaluation_excluded_from_planning": (
            "full-segment clearance, collision audit, reference A*, and "
            "normalized evaluation metrics"
        ),
        "execution_order": (
            "deterministically randomized within mission/seed/condition and "
            "recorded as execution_rank"
        ),
        "benchmark_scope": (
            "configured-profile unless comparison_scope explicitly states "
            "matched_resident"
        ),
        "packages": packages,
        "planner_config": asdict(cfg.planner),
        "mission_count_default": cfg.n_missions,
        "seed_count_default": cfg.n_seeds,
        "source_sha256": _source_digest(),
    }
    destination = ROOT / "results" / f"run_metadata_{mode}.json"
    destination.parent.mkdir(parents=True, exist_ok=True)
    destination.write_text(
        json.dumps(metadata, indent=2), encoding="utf-8"
    )


def _write_dataset_manifest(mode: str) -> None:
    rows: list[dict[str, object]] = []
    for path in sorted((ROOT / "results").glob("exp*/raw.csv")):
        frame = pd.read_csv(path)
        rows.append(
            {
                "experiment": path.parent.name,
                "relative_path": path.relative_to(ROOT).as_posix(),
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rows": int(len(frame)),
                "columns": int(len(frame.columns)),
                "missions": (
                    int(frame.mission_id.nunique())
                    if "mission_id" in frame
                    else 0
                ),
                "planner_seeds": (
                    int(frame.seed.nunique()) if "seed" in frame else 0
                ),
                "algorithms": (
                    ", ".join(sorted(map(str, frame.algorithm.unique())))
                    if "algorithm" in frame
                    else ""
                ),
            }
        )

    manifest = pd.DataFrame(rows)
    destination = ROOT / "results" / f"dataset_manifest_{mode}.csv"
    destination.parent.mkdir(parents=True, exist_ok=True)
    manifest.to_csv(destination, index=False)
    (ROOT / "results" / f"dataset_manifest_{mode}.json").write_text(
        json.dumps(rows, indent=2), encoding="utf-8"
    )


def _write_plot_data_workbook() -> Path | None:
    """Consolidate every figure-source CSV into one reviewable workbook."""
    from openpyxl import load_workbook
    from openpyxl.styles import Alignment, Font, PatternFill

    source_dir = ROOT / "results" / "plot_data"
    sources = sorted(source_dir.glob("*.csv"))
    if not sources:
        return None

    destination = source_dir / "all_figure_plot_data.xlsx"
    used: set[str] = set()
    with pd.ExcelWriter(destination, engine="openpyxl") as writer:
        index_rows: list[dict[str, object]] = []
        for index, path in enumerate(sources, 1):
            base = path.stem.replace("Fig", "F")[:25] or f"sheet_{index}"
            sheet = base
            suffix = 1
            while sheet in used:
                suffix += 1
                sheet = f"{base[:27]}_{suffix}"
            used.add(sheet)

            frame = pd.read_csv(path)
            frame.to_excel(writer, sheet_name=sheet, index=False)
            index_rows.append(
                {
                    "sheet": sheet,
                    "source_csv": path.relative_to(ROOT).as_posix(),
                    "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                    "rows": int(len(frame)),
                    "columns": int(len(frame.columns)),
                }
            )
        pd.DataFrame(index_rows).to_excel(
            writer, sheet_name="INDEX", index=False
        )

    workbook = load_workbook(destination)
    for worksheet in workbook.worksheets:
        worksheet.freeze_panes = "A2"
        if worksheet.max_row >= 1:
            worksheet.auto_filter.ref = worksheet.dimensions
        for cell in worksheet[1]:
            cell.font = Font(bold=True, color="30343B")
            cell.fill = PatternFill("solid", fgColor="EEF1F4")
            cell.alignment = Alignment(
                horizontal="center", vertical="center", wrap_text=True
            )
        for column_cells in worksheet.columns:
            sample = list(column_cells)[:160]
            width = min(
                32,
                max(
                    9,
                    max(
                        (
                            len(str(cell.value))
                            if cell.value is not None
                            else 0
                            for cell in sample
                        ),
                        default=0,
                    )
                    + 2,
                ),
            )
            worksheet.column_dimensions[
                column_cells[0].column_letter
            ].width = width
    workbook.save(destination)
    return destination


def _write_data_lineage_manifest() -> None:
    """Hash raw, processed, statistical, figure-data, and metadata files."""
    rows: list[dict[str, object]] = []
    result_root = ROOT / "results"
    candidates = sorted(
        path
        for path in result_root.rglob("*")
        if path.is_file()
        and path.suffix.lower() in {".csv", ".xlsx", ".json"}
        and path.name != "data_lineage_manifest.csv"
    )

    for path in candidates:
        relative = path.relative_to(ROOT).as_posix()
        parts = path.relative_to(result_root).parts
        if parts[0].startswith("exp") and path.name == "raw.csv":
            layer = "raw"
        elif parts[0] == "processed" or (
            parts[0].startswith("exp") and path.name != "raw.csv"
        ):
            layer = "processed"
        elif parts[0] == "plot_data":
            layer = "plot_data"
        elif parts[0] == "statistical_report":
            layer = "statistics"
        else:
            layer = "metadata"

        row_count = column_count = sheet_count = -1
        sheets = ""
        try:
            if path.suffix.lower() == ".csv":
                frame = pd.read_csv(path)
                row_count, column_count = len(frame), len(frame.columns)
            elif path.suffix.lower() == ".xlsx":
                excel = pd.ExcelFile(path)
                sheet_count = len(excel.sheet_names)
                sheets = ", ".join(excel.sheet_names)
            elif path.suffix.lower() == ".json":
                payload = json.loads(path.read_text(encoding="utf-8"))
                row_count = len(payload) if isinstance(payload, list) else 1
        except Exception:
            # The hash is still authoritative even if a convenience row/sheet
            # count cannot be extracted from an optional artifact.
            pass

        rows.append(
            {
                "relative_path": relative,
                "layer": layer,
                "sha256": hashlib.sha256(path.read_bytes()).hexdigest(),
                "rows": row_count,
                "columns": column_count,
                "sheet_count": sheet_count,
                "sheets": sheets,
            }
        )

    output = result_root / "data_lineage_manifest.csv"
    pd.DataFrame(rows).to_csv(output, index=False)


def _require_paper_exporter() -> None:
    """Fail before a long paper run when the required exporter is absent."""
    if not PAPER_EXPORTER_PATH.is_file():
        raise FileNotFoundError(
            "Required paper exporter is missing. Put "
            "analyze_exp1_8_paper.py at "
            f"{PAPER_EXPORTER_PATH} before starting paper mode."
        )


def _export_exp1_8_paper_analysis() -> None:
    print("\n>>> Exporting paper-facing Exp.1--8 claim tables")
    module = importlib.import_module(PAPER_EXPORTER_MODULE)
    result = module.main()
    if result not in (None, 0):
        raise RuntimeError(
            f"{PAPER_EXPORTER_MODULE}.main() returned non-zero status "
            f"{result!r}"
        )


def main(
    mode: str = "quick",
    skip_experiments: bool = False,
) -> None:
    os.environ["MIRA_RESULT_MODE"] = mode

    if not skip_experiments:
        # Check prerequisites before starting a potentially long paper run.
        if mode == "paper":
            _require_paper_exporter()

        _write_run_metadata(mode)
        for module_name in EXPS:
            print(f"\n>>> Running {module_name} [{mode}]")
            importlib.import_module(module_name).run(mode)

        _write_dataset_manifest(mode)
        print("\n>>> Computing summaries and paired statistics")
        importlib.import_module("analyze_all").main()

        # This exporter rejects quick-mode inputs by design.  Keeping it inside
        # this condition prevents quick engineering runs from being mislabeled
        # as paper evidence.
        if mode == "paper":
            _export_exp1_8_paper_analysis()

    for module_name in FIGS:
        print(f">>> Rendering {module_name}")
        importlib.import_module(module_name).main()

    if mode == "paper":
        importlib.import_module("tools.export_comparison_data").main()
    _write_plot_data_workbook()
    _write_dataset_manifest(mode)
    _write_data_lineage_manifest()
    print(
        "\nDone. See results/, results/processed/, results/plot_data/, "
        "results/statistical_report/, results/analysis_exp1_8_paper/, "
        "and results/figures/."
    )


def _parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--mode", choices=["quick", "paper", "r12-figures"], default="quick"
    )
    parser.add_argument(
        "--figures-only",
        action="store_true",
        help="skip experiments/statistical analysis and refresh figures only",
    )
    parser.add_argument("--archive", type=Path, help="authorized R3.1 archive for r12-figures mode")
    parser.add_argument("--out", type=Path, help="new output directory for r12-figures mode")
    args = parser.parse_args()
    if args.mode == "r12-figures":
        if args.archive is None or args.out is None or args.figures_only:
            parser.error("r12-figures requires --archive and --out and does not use --figures-only")
    elif args.archive is not None or args.out is not None:
        parser.error("--archive and --out require --mode r12-figures")
    return args


if __name__ == "__main__":
    arguments = _parse_args()
    if arguments.mode == "r12-figures":
        from jksuci_r12_figures.workflow import render_all

        try:
            render_all(arguments.archive, arguments.out)
        except (OSError, ValueError) as exc:
            sys.exit(str(exc))
    else:
        main(mode=arguments.mode, skip_experiments=arguments.figures_only)
