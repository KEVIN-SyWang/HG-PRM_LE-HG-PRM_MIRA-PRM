from __future__ import annotations

"""Resume a  paper-profile run from the first incomplete Exp.5--8 output.

This helper deliberately refuses to resume unless Exp.1--4 already contain
complete paper-profile raw tables.  For Exp.5--8 it treats a raw table with the
expected row count, required columns, and a pure paper mode as a completed
checkpoint.  Valid checkpoints are retained; only missing, truncated, quick,
or unreadable outputs are rerun.
"""

import importlib
import os
import sys
from pathlib import Path

import pandas as pd


ROOT = Path(__file__).resolve().parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

PAPER_ROW_COUNTS = {
    "exp1_mission_scale": 50_400,
    "exp2_query_learning": 27_648,
    "exp3_matched_budget": 25_200,
    "exp4_target_distribution": 14_400,
    "exp5_dynamic_repair": 7_680,
    "exp6_ablation": 6_000,
    "exp7_extended_benchmark": 7_920,
    "exp8_parameter_robustness": 3_200,
}

COMPLETED_PREFIX = tuple(list(PAPER_ROW_COUNTS)[:4])
REMAINING_EXPERIMENTS = (
    "experiments.exp5_dynamic_repair",
    "experiments.exp6_ablation",
    "experiments.exp7_extended_benchmark",
    "experiments.exp8_parameter_robustness",
)


def _paper_raw_problem(experiment: str) -> str | None:
    path = ROOT / "results" / experiment / "raw.csv"
    if not path.is_file():
        return f"missing {path.relative_to(ROOT)}"

    wanted = {"mode", "algorithm", "mission_id", "seed"}
    try:
        frame = pd.read_csv(path, usecols=lambda column: column in wanted)
    except (OSError, UnicodeError, ValueError, pd.errors.ParserError) as exc:
        return f"cannot read {path.relative_to(ROOT)}: {exc}"

    expected_rows = PAPER_ROW_COUNTS[experiment]
    if len(frame) != expected_rows:
        return (
            f"{path.relative_to(ROOT)} has {len(frame):,} rows; "
            f"expected {expected_rows:,}"
        )
    if "mode" not in frame.columns:
        return f"{path.relative_to(ROOT)} has no mode column"

    modes = set(frame["mode"].dropna().astype(str).str.lower())
    if modes != {"paper"}:
        return (
            f"{path.relative_to(ROOT)} is not a pure paper-profile table "
            f"(found mode={sorted(modes)!r})"
        )

    required = {"algorithm", "mission_id", "seed"}
    missing = required.difference(frame.columns)
    if missing:
        return f"{path.relative_to(ROOT)} lacks columns {sorted(missing)!r}"

    return None


def _validate_paper_raw(experiment: str) -> None:
    problem = _paper_raw_problem(experiment)
    if problem is not None:
        raise RuntimeError(f"paper resume preflight: {problem}")

    print(
        f"OK  {experiment}: "
        f"{PAPER_ROW_COUNTS[experiment]:,} paper rows"
    )


def main() -> int:
    os.chdir(ROOT)
    os.environ["MIRA_RESULT_MODE"] = "paper"

    print(">>> Checking that Exp.1--4 are complete paper-profile outputs")
    for experiment in COMPLETED_PREFIX:
        _validate_paper_raw(experiment)

    print("\n>>> Checking reusable Exp.5--8 checkpoints")
    for module_name in REMAINING_EXPERIMENTS:
        experiment = module_name.rsplit(".", 1)[-1]
        problem = _paper_raw_problem(experiment)
        if problem is None:
            print(
                f"SKIP {experiment}: existing "
                f"{PAPER_ROW_COUNTS[experiment]:,}-row paper checkpoint is valid"
            )
            continue

        print(f"RERUN {experiment}: {problem}")
        print(f">>> Running {module_name} [paper]")
        importlib.import_module(module_name).run("paper")
        _validate_paper_raw(experiment)

    print("\n>>> Checking the complete Exp.1--9 paper raw set")
    for experiment in PAPER_ROW_COUNTS:
        _validate_paper_raw(experiment)

    # Write provenance only after every experiment has completed, so an
    # interrupted run cannot leave behind apparently complete paper metadata.
    import run_all

    run_all._write_run_metadata("paper")
    run_all._write_dataset_manifest("paper")

    print("\n>>> Computing summaries and paired statistics")
    import analyze_all

    analyze_all.main()
    print("\nPaper experiments and statistical summaries completed.")
    return 0


if __name__ == "__main__":
    try:
        raise SystemExit(main())
    except RuntimeError as exc:
        print(f"ERROR: {exc}", file=sys.stderr)
        raise SystemExit(2) from None
