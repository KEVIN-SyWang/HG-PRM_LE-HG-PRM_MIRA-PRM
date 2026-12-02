# HG-PRM, LE-HG-PRM, and MIRA-PRM

Research code and reproducibility materials for three probabilistic-roadmap planners for two-dimensional occupancy-grid path planning:

- **HG-PRM**: heuristic-guided probabilistic roadmap planning;
- **LE-HG-PRM**: structure-aware roadmap planning for logistics environments;
- **MIRA-PRM**: mission-informed roadmap planning for ordered inspection tasks.

The repository contains both an installable planner package and the experiment code, raw data, processed tables, statistical outputs, and figure-source data used for the MIRA-PRM manuscript.

## Repository contents

```text
.
├── src/roadmap_planners/        # Installable HG-PRM, LE-HG-PRM, and MIRA-PRM package
├── examples/                    # Minimal usage example
├── tests/                       # Public-package smoke tests
├── configs/                     # Default MIRA-PRM configuration
├── docs/                        # Algorithm notes and source-fidelity record
└── paper_reproduction/
    ├── experiments/             # Exp.1--8 and the separate holdout runner
    ├── mira_prm/                # Experiment-facing planners and baselines
    ├── results/                 # Raw data, statistics, tables, and figures
    ├── tools/                   # Paper-table and comparison-data exporters
    ├── provenance/              # Checksums, run metadata, and schema aliases
    └── tests/                   # Reproduction-pipeline tests
```

The installable API exposes HG-PRM, LE-HG-PRM, and MIRA-PRM. Additional planners under `paper_reproduction/mira_prm/` are comparison implementations used only for the manuscript experiments.

## Requirements and installation

- Python 3.10 or newer
- NumPy 1.24 or newer
- SciPy 1.10 or newer
- NetworkX 3.0 or newer

Create and activate a virtual environment, then install the public package:

```bash
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\Activate.ps1     # Windows PowerShell

python -m pip install --upgrade pip
pip install -e ".[dev]"
```

Run the public example and tests:

```bash
python examples/quickstart.py
pytest tests
```

No GPU is required.

## Minimal MIRA-PRM example

MIRA-PRM plans an ordered mission rather than a single independent start-goal query:

```python
import numpy as np
from roadmap_planners import MIRAPRM, PlannerConfig

grid = np.ones((96, 128), dtype=np.uint8)
mission = [(8, 8), (8, 88), (80, 88), (80, 16)]

planner = MIRAPRM(
    grid,
    mission_points=mission,
    config=PlannerConfig(n_points=420, k_neighbors=10),
    rng=np.random.default_rng(2026),
)

for source, target in zip(mission[:-1], mission[1:]):
    result = planner.query(source, target)
    print(result.success, result.planning_time, result.path)
```

All planners use `(row, column)` coordinates. For direct cross-planner use, provide a binary `uint8` grid with `0` for obstacles and `1` for free space.

## Experimental data

The canonical numerical evidence is stored under `paper_reproduction/results/`. Exp.1–8 contain 142,448 paper-profile rows in total.

| Experiment | Purpose | Raw rows | Main comparisons |
|---|---|---:|---|
| Exp.1 | Mission-scale behavior | 50,400 | A*, PRM, PRM*, PRM-Rebuild, HG-PRM, LE-HG-PRM, MIRA-PRM |
| Exp.2 | Query learning and intervention | 27,648 | PRM, mission-only, feedback-only, MIRA-PRM |
| Exp.3 | Matched-budget comparison | 25,200 | PRM variants, HG-PRM, LE-HG-PRM, MIRA-PRM |
| Exp.4 | Target-distribution sensitivity | 14,400 | A*, PRM, PRM*, HG-PRM, LE-HG-PRM, MIRA-PRM |
| Exp.5 | Dynamic repair | 7,680 | Local repair and full rebuild |
| Exp.6 | Ablation study | 6,000 | MIRA-PRM components and ablations |
| Exp.7 | Extended configured-profile benchmark | 7,920 | A*, PRM family, HG family, RRT family, IAPF, MMD-RRT, MIRA-PRM |
| Exp.8 | Parameter robustness | 3,200 | One-factor-at-a-time MIRA-PRM sensitivity |

Exp.7 retains all configured-profile baseline outputs, including IAPF, RRT, and RRT*. It is development evidence and is not presented as a resource-matched confirmatory test.

The separate frozen holdout contains 864 raw rows. Its paper-facing paired analysis compares MIRA-PRM with PRM, PRM*, and LE-HG-PRM over 48 map-by-mission units. Because the executed holdout has three planner seeds per unit rather than the preregistered five, the 5/5 robust-success endpoint is not testable; the 3/3 result is retained only as a secondary sensitivity analysis.

## Reproducing the analyses and figures

Install the reproduction dependencies and validate the delivered data first:

```bash
cd paper_reproduction
python -m venv .venv
source .venv/bin/activate          # Linux/macOS
# .venv\Scripts\Activate.ps1     # Windows PowerShell

python -m pip install --upgrade pip
pip install -r requirements.txt
python smoke_test.py
python validate_results.py --check-original
python -m pytest tests
```

Rebuild the tables and plots from the delivered raw data without rerunning the experiment campaign:

```bash
python analyze_all.py
python tools/analyze_exp1_8_paper.py
python analyze_confirmation.py
python tools/export_comparison_data.py
python run_all.py --mode paper --figures-only
```

A complete paper-profile rerun is available through `python run_all.py --mode paper`; it is substantially more expensive than validating or reanalyzing the delivered data. See [`paper_reproduction/README.md`](paper_reproduction/README.md) for the evidence hierarchy and exact output locations.

## R12 figure reproduction

The [R12 reproduction guide](paper_reproduction/jksuci_r12_figures/README.md)
lists the programs for the two Native guide-rescue figures and the two
supplementary timing figures. With an authorized copy of the frozen R3.1
verification archive, verify it with
`python paper_reproduction/validate_results.py --r12-archive PATH_TO_ESM_1.zip`
and reproduce all four figures with
`python paper_reproduction/run_all.py --mode r12-figures --archive PATH_TO_ESM_1.zip --out PATH_TO_NEW_OUTPUT`.

## Data for the dumbbell and raincloud plots

The plotting inputs are deliberately exported as ordinary CSV files so the figures can be redrawn in Origin, R, Python, or other software:

- `paper_reproduction/results/comparison_exports/paper_plot_data/dumbbell_summary.csv`: one row per metric and baseline, including `baseline_value`, `mira_value`, `n_missions`, and `n_maps`;
- `paper_reproduction/results/comparison_exports/paper_plot_data/raincloud_paired_effects.csv`: paired mission-level effects used by the raincloud plot;
- `paper_reproduction/results/comparison_exports/paper_plot_data/paired_mission_values.csv`: auditable paired values from which both summaries are derived.

In these files, `n_missions` is the number of valid paired map-by-mission units after the stated metric-specific filtering; it is not the number of raw planner runs.

## Source provenance

HG-PRM and LE-HG-PRM were packaged from author-supplied canonical source files. MIRA-PRM is provided as the current research implementation. Packaging changes include import-path adaptation, English documentation, type annotations, validation, tests, and examples; the source-fidelity record is in [`docs/SOURCE_FIDELITY.md`](docs/SOURCE_FIDELITY.md).

Raw result tables are preserved byte-for-byte and checked by `paper_reproduction/provenance/raw_checksums.json`. Some raw rows retain historical schema identifiers needed to validate the original execution. Those identifiers describe data formats, not public algorithm names or manuscript revisions.

## Author contributions

- **Gongsen Wang:** Software, Experiments, Investigation, Writing – Original Draft, Visualization.
- **Siyuan Wang:** Conceptualization, Supervision, Methodology, Investigation, Writing – Review & Editing, Visualization.
- **Xinyuan Wang:** Methodology, Software, Writing – Original Draft.
- **Yuhan Wen:** Software, Visualization, Writing – Original Draft.
- **Zhen Tian:** Data Curation, Investigation, Writing – Review & Editing.
- **Feng Yang:** Software, Writing – Review & Editing.
- **Hoi Leong Lee:** Supervision, Methodology.

This contribution statement should be checked and approved by all authors before submission or archival release.

## Citation and license

Citation information for MIRA-PRM, HG-PRM, and LE-HG-PRM is provided in [`CITATION.md`](CITATION.md) and [`CITATION.cff`](CITATION.cff).

The software is released under the [MIT License](LICENSE). The license does not grant rights to reproduce text, figures, or other copyrighted material from the cited publications.
