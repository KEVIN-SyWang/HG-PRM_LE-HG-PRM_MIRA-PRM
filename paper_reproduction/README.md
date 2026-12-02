# MIRA-PRM Paper Reproduction

This directory contains the experiment code, raw outputs, derived tables, statistical analyses, plotting data, figures, tests, and provenance records used to audit the MIRA-PRM manuscript.

## Evidence hierarchy

1. `results/exp1_*/raw.csv` through `results/exp8_*/raw.csv` are the canonical paper-profile development data.
2. `results/exp9_confirmation/confirmation/raw.csv` and `raw.jsonl` are the separate frozen-holdout observations.
3. `results/analysis_exp1_8_paper/`, `results/statistical_report/`, and experiment-level `statistics.xlsx` files are derived analyses.
4. `results/comparison_exports/` contains comparison summaries and plot-ready CSV files.
5. `results/figures/` and `results/paper_figures/` contain rendered figures.
6. `provenance/raw_checksums.json` verifies that the canonical raw evidence has not changed.

Do not treat figures or summary spreadsheets as the primary data when a corresponding raw CSV is available.

## Experiment inventory

| Experiment | Raw file | Rows | Main purpose |
|---|---|---:|---|
| Exp.1 | `results/exp1_mission_scale/raw.csv` | 50,400 | Mission-scale comparison |
| Exp.2 | `results/exp2_query_learning/raw.csv` | 27,648 | Repeated-query learning and interventions |
| Exp.3 | `results/exp3_matched_budget/raw.csv` | 25,200 | Matched-budget comparison |
| Exp.4 | `results/exp4_target_distribution/raw.csv` | 14,400 | Target-distribution sensitivity |
| Exp.5 | `results/exp5_dynamic_repair/raw.csv` | 7,680 | Local repair versus rebuild |
| Exp.6 | `results/exp6_ablation/raw.csv` | 6,000 | Component ablations |
| Exp.7 | `results/exp7_extended_benchmark/raw.csv` | 7,920 | Extended configured-profile baselines |
| Exp.8 | `results/exp8_parameter_robustness/raw.csv` | 3,200 | Parameter robustness |
| Holdout | `results/exp9_confirmation/confirmation/raw.csv` | 864 | Separate frozen confirmation campaign |

Exp.1–8 contain 142,448 rows in total. Exp.7 includes A*, PRM, PRM*, PRM-Rebuild, HG-PRM, LE-HG-PRM, RRT, RRT*, IAPF, MMD-RRT, and MIRA-PRM; none of those baseline outputs need to be discarded.

## Setup

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\Activate.ps1     # Windows PowerShell

python -m pip install --upgrade pip
pip install -r requirements.txt
```

## Validate the delivered package

These commands do not rerun the full experiment campaign:

```bash
python smoke_test.py
python validate_results.py --check-original
python -m pytest tests
```

`validate_results.py --check-original` checks raw SHA-256 values, expected row counts, paper-profile labels, Exp.1–8 comparison exports, the 864-row holdout, the 144 baseline-paired mission rows, and the structural integrity of the required PNG, PDF, and SVG files.

## Regenerate analyses from the delivered raw data

```bash
python analyze_all.py
python tools/analyze_exp1_8_paper.py
python analyze_confirmation.py
python tools/export_comparison_data.py
python run_all.py --mode paper --figures-only
```

The main outputs are:

- `results/analysis_exp1_8_paper/exp1_8_paper_analysis.xlsx`;
- `results/statistical_report/all_experiments_statistics.xlsx`;
- `results/comparison_exports/data_inventory.csv`;
- `results/comparison_exports/<experiment>/summary.csv`;
- `results/comparison_exports/<experiment>/raincloud_long.csv`;
- `results/exp9_confirmation/confirmation/analysis_map_mission/`;
- `results/comparison_exports/paper_plot_data/`.

## R12 figures from frozen R3.1 records

The [R12 workflow](jksuci_r12_figures/README.md) verifies the authorized
verification ZIP and renders Fig. 13–14 and Fig. S19–S20 into a new output
directory. Its inputs and outputs are separate from the files under
`results/` above.

## Dumbbell and raincloud source data

The paper-facing comparison exports are under `results/comparison_exports/paper_plot_data/`.

### Dumbbell plot

Use `dumbbell_summary.csv`. Each row gives a metric and baseline together with:

- `baseline_value`: the mean paired mission value for the comparator;
- `mira_value`: the mean paired mission value for MIRA-PRM;
- `n_missions`: valid paired map-by-mission units contributing to that row;
- `n_maps`: distinct maps represented by those units;
- `baseline_column` and `mira_column`: the original columns in `paired_mission_values.csv`.

The connecting line shows two summaries calculated from the same paired mission units; it is not a time sequence.

### Raincloud plot

Use `raincloud_paired_effects.csv`. `baseline` selects PRM, PRM*, or LE-HG-PRM; `metric` selects speed, path, or PAR-2 improvement; `value` is the paired mission-level effect; and `included` marks whether the value is valid for that metric.

The plotted `n` is the count of non-missing paired mission-level effects after filtering. It is therefore expected to differ by baseline or metric and does not correspond directly to a raw-table row count.

`paired_mission_values.csv` is the audit table linking these plot inputs to `map_hash`, `mission_id`, `mission_seed`, and `route_hash`.

## Full rerun

To rerun Exp.1–8 under the paper profile:

```bash
python run_all.py --mode paper
```

This is substantially more expensive than reanalysis. Use a new output directory or preserve the supplied raw files before starting a new campaign. Do not mix quick-mode outputs with paper-profile evidence.

## Interpretation boundaries

- Exp.1–8 are development and characterization evidence.
- Exp.7 is a broad configured-profile benchmark, not a resource-matched confirmation.
- The frozen holdout is analyzed separately against PRM, PRM*, and LE-HG-PRM.
- The preregistered 5/5 robust-success endpoint is not testable because only three seeds were executed per unseen-core map-by-mission unit. The 3/3 result is secondary.
- Timing values depend on the recorded machine and software environment; paired effects should be interpreted within the declared experimental design.

## Provenance

See `provenance/README.md` for checksum and schema details. Original raw tables are not renamed or cosmetically rewritten because doing so would break their byte-level audit trail.
