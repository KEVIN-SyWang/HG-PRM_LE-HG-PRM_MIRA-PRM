# Source Fidelity Record

This document records how the public package relates to the author-supplied research implementations. The release work concerns packaging, documentation, validation, and reproducibility; it does not redesign the planning algorithms.

## Canonical source selection

### HG-PRM

The canonical author-supplied implementation is `HG-PRM/hg_prm.py`, with SHA-256:

```text
9c244b6875e69ac04f0d16d85456af8cfe55197b767195c9e6a8c2468a3def53
```

The supplied LE-HG-PRM project contains a byte-identical copy at `LE-HG-PRM/algorithms/hg_prm.py`. Experimental HG-PRM variants and tuning drafts were not substituted for this canonical implementation.

### LE-HG-PRM

The canonical author-supplied implementation is `LE-HG-PRM/algorithms/le_hg_prm.py`, with SHA-256:

```text
4c6160667e0bc190844404e6683e56b7f46794e4d691e5f22cc5bff0aa0f0986
```

### MIRA-PRM

The public `mira_prm.py` module was adapted from the current author-supplied MIRA-PRM research implementation. The reference algorithm file has SHA-256:

```text
5b808a7bc49cef6ec6165caca286794be8de347029fe6d104713030af642a5ac
```

## Public-package adaptations

The following are packaging or documentation changes:

- translation of comments and docstrings into English;
- removal of unused imports where execution is unaffected;
- addition of type annotations and input validation;
- movement into the `roadmap_planners` package namespace;
- exposure of the original HG-PRM and LE-HG-PRM functional interfaces from the package root;
- addition of installation metadata, tests, examples, and documentation.

## Preserved behavior

### HG-PRM

The public module preserves start and goal insertion, free-cell sampling with `numpy.random.choice`, KDTree-based neighbor selection, Bresenham collision checks, Euclidean edge costs and heuristic, NetworkX A*, farthest-visible path shortcutting, the defaults `n_points=400` and `k_neighbors=6`, timer placement, and the return tuple structure.

### LE-HG-PRM

The public module preserves distance-transform preprocessing, threshold formulas, 3×3 erosion for the channel mask, sampling-weight assignment order, endpoint influence parameters, weighted sampling without replacement, adaptive neighborhood selection, cached Bresenham checks, Euclidean A*, the local shortcut window, the defaults `n_points=500` and `k_neighbors=10`, constructor preprocessing before the `plan()` timer, and compatibility arguments from the original interface.

### MIRA-PRM

The MIRA-PRM planning logic remains aligned with the current author-supplied implementation. Public-package changes are limited to import-path adaptation, constructor convenience and validation, English documentation, and separation of the stable API from experiment-only infrastructure.

## Experiment-facing implementations

The `paper_reproduction/` directory contains the code used to generate and analyze the manuscript experiments. Its baseline implementations are retained for reproducibility but are not exported as stable package APIs. In particular, Exp.7 contains configured-profile results for A*, PRM, PRM*, PRM-Rebuild, HG-PRM, LE-HG-PRM, RRT, RRT*, IAPF, MMD-RRT, and MIRA-PRM.

## Equivalence check

Before packaging the public release, the adapted HG-PRM and LE-HG-PRM modules were executed alongside their canonical sources on the same binary test map with identical parameters and NumPy seeds `1`, `7`, `11`, `42`, and `2026`.

For all five seeds:

- HG-PRM produced the same path, node count, and auxiliary return value as the canonical source;
- LE-HG-PRM produced the same path, node count, and sampled-point list as the canonical source.

Wall-clock values were not required to be identical because import structure and operating-system scheduling affect timing. The check concerns algorithm outputs.

## Raw evidence

The raw tables under `paper_reproduction/results/` are preserved as executed and verified with `paper_reproduction/provenance/raw_checksums.json`. Historical schema identifiers in those raw rows are retained solely to keep the evidence auditable and are normalized in memory during validation. They are data-format labels, not current algorithm or manuscript revisions.
