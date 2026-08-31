# Algorithm Notes

## Scope

The installable package exposes three planners:

- `HGPRM` / `hg_prm`;
- `LEHGPRM` / `le_hg_prm`;
- `MIRAPRM`.

The reproduction bundle additionally contains experiment-only implementations of A*, PRM, PRM*, PRM-Rebuild, RRT, RRT*, IAPF, and MMD-RRT. These are retained to reproduce the manuscript comparisons and are not part of the stable package API.

## Coordinate and occupancy convention

Points are represented as `(row, column)` integer tuples. For direct use across all three public planners, provide a binary grid:

- `1` denotes free space;
- `0` denotes an obstacle.

HG-PRM checks specifically for cells equal to `1`, following the canonical source. LE-HG-PRM and MIRA-PRM use positive-cell tests internally.

## HG-PRM

The released implementation follows the author-supplied canonical `hg_prm.py`. Its main stages are:

```text
start and goal insertion
    -> free-space sampling without replacement
    -> KDTree k-nearest-neighbor roadmap
    -> Bresenham collision checking
    -> Euclidean-cost A*
    -> farthest-visible greedy shortcutting
```

The public defaults are `n_points=400` and `k_neighbors=6`. The implementation uses NumPy's global random state, so set `numpy.random.seed(...)` before each run when deterministic sampling is required.

## LE-HG-PRM

The released implementation follows the author-supplied canonical `le_hg_prm.py`.

The distance transform is used to identify narrow, channel, and wide regions. For a grid of height `H` and width `W`:

```text
narrow_threshold = max(3, min(H, W) // 50)
wide_threshold   = max(10, min(H, W) // 20)
```

The sampling field assigns weights in the source order `0.2`, `0.8`, `0.6`, and `0.1` to free, narrow, channel, and wide masks, respectively. Later assignments overwrite earlier values where masks overlap. Start and goal influence fields use radius `40`, strength `0.7`, Gaussian scale `radius/3`, and a hard cutoff at the radius.

For base neighborhood size `k`, the planner uses `2k` in narrow regions, `int(1.5k)` in channel regions, and `k` elsewhere. It then applies cached Bresenham collision checks, Euclidean A*, and local path shortcutting with a maximum look-ahead of 10 path indices.

The public defaults are `n_points=500` and `k_neighbors=10`.

## MIRA-PRM

MIRA-PRM is intended for ordered, multi-query inspection missions. It constructs one persistent roadmap from a mixture of:

- a geometry prior;
- an ordered mission-flow prior;
- an inspection-point prior;
- a non-zero uniform exploration component.

Query evidence can trigger bounded local refinement. Occupancy-grid changes can be handled by `local_repair(...)` or `full_rebuild(...)`.

## Experiment-only baselines

- **A*** provides a deterministic grid-search reference.
- **PRM** is the classical sampling-based roadmap baseline.
- **PRM*** represents the asymptotically optimal PRM family through its scaling connection rule.
- **PRM-Rebuild** measures the cost of rebuilding a roadmap rather than retaining mission knowledge.
- **HG-PRM** and **LE-HG-PRM** are the closest roadmap-family predecessors.
- **RRT** and **RRT*** provide widely used tree-based sampling comparators.
- **IAPF** represents artificial-potential-field planning.
- **MMD-RRT** represents a goal-directed adaptive RRT-style comparator.

Exp.7 keeps all of these configured-profile results. Comparisons emphasized in the manuscript should distinguish this broad development benchmark from the separate frozen holdout.

## Reproducibility

For HG-PRM and LE-HG-PRM:

```python
np.random.seed(2026)
```

For MIRA-PRM:

```python
rng = np.random.default_rng(2026)
```

Exact wall-clock timing depends on hardware, operating system, Python and dependency versions, and background load. Statistical comparisons should therefore use matched missions and seeds and should report the execution environment.
