# Release Manifest

## Purpose

This repository releases the HG-PRM, LE-HG-PRM, and MIRA-PRM implementations together with the data and analysis materials needed to inspect and reproduce the MIRA-PRM manuscript results.

## Included

- installable planner package under `src/roadmap_planners/`;
- runnable example and public-package tests;
- experiment implementations for Exp.1–8;
- separate frozen-holdout runner and analysis;
- comparison implementations for A*, PRM, PRM*, PRM-Rebuild, HG-PRM, LE-HG-PRM, RRT, RRT*, IAPF, and MMD-RRT;
- raw paper-profile data for Exp.1–8 and the frozen holdout;
- processed data, descriptive summaries, inferential tables, plot-source CSV files, and rendered figures;
- raw-data checksums, run metadata, schema aliases, and source checksums;
- reproduction tests and continuous-integration configuration;
- citation files, author-contribution statement, algorithm notes, and source-fidelity record;
- MIT software license.

## Evidence boundaries

- Exp.1–8 are development and characterization experiments.
- Exp.7 is a configured-profile comparison across planner families; it is not a resource-matched confirmatory test.
- The frozen holdout is analyzed separately. Its primary paired comparisons are MIRA-PRM versus PRM, PRM*, and LE-HG-PRM.
- The executed holdout has three planner seeds per map-by-mission unit. Consequently, the preregistered 5/5 robust-success endpoint cannot be evaluated; any 3/3 analysis is secondary.
- Raw tables are canonical. Derived spreadsheets and figures can be regenerated from them.

## Intentionally excluded

- private development snapshots and obsolete release archives;
- copied development Git histories;
- manuscript DOCX/PDF working files and third-party publications;
- editor settings, virtual environments, caches, compiled files, and local logs;
- credentials, machine-specific secrets, and private collaboration material.

Historical data-format identifiers remain inside immutable raw evidence where required for validation. They are normalized in memory by `paper_reproduction/provenance/schema_aliases.json` and are not current algorithm or release names.

## Public API versus experiment-only code

The installable package exposes HG-PRM, LE-HG-PRM, and MIRA-PRM. The additional baselines in `paper_reproduction/mira_prm/` are retained for manuscript reproduction and are not part of the stable public package API.

## Integrity checks

From `paper_reproduction/`, run:

```bash
python smoke_test.py
python validate_results.py --check-original
python -m pytest tests
```

The validator checks expected row counts, paper-profile labels, exported comparison data, paired holdout units, required figure existence and file integrity, and SHA-256 hashes of the original raw evidence.
