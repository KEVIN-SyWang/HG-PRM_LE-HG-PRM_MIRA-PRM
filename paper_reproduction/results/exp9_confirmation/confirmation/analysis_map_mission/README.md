# Frozen Holdout: Map-by-Mission Analysis

This directory contains the mission-level analysis of the separate frozen
holdout. It does not modify `../raw.csv` or `../raw.jsonl`.

## Analysis unit and pairing

1. Pair identical planner seeds within each map-by-mission and baseline.
2. Aggregate continuous paired effects by the within-mission median.
3. Compute paper-facing point estimates from the mission-level table.
4. Resample complete maps within topology family, carrying all missions from
   each sampled map.
5. Apply one randomization sign per map and Holm adjustment within each
   registered metric family.

The core comparison table contains 144 rows: 48 paired map-by-mission units
for each of PRM, PRM*, and LE-HG-PRM versus MIRA-PRM.

`sensitivity_strict_3of3_results.csv` restricts continuous comparisons to
missions for which both algorithms succeeded on all three observed seeds. It
is a secondary sensitivity analysis and does not replace the registered claim
gates.

## Seed-count limitation

The executed unseen-core campaign contains 3 planner seeds per map-by-mission,
whereas the frozen protocol defines robust mission success as 5/5. Therefore
the preregistered robust-success endpoint is `not_testable`; the explicit 3/3
result is secondary.

## Raw source

- raw SHA-256: `4680a4ba6dc2a20a85514429e40341faee480c628d3bad062528a2f6a9fb0e37`;
- raw rows: 864;
- unseen core: 48 map-by-mission units, 3 seeds, 4 algorithms;
- resource campaign: 12 map-by-mission units, 2 seeds, 3 budgets, 4 algorithms.

See `analysis_summary.json` for the complete inferential specification and
claim status.
