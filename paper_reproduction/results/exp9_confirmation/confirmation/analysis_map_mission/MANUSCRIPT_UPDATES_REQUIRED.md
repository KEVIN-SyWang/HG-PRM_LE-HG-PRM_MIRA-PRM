# Manuscript Interpretation Notes for the Map-by-Mission Analysis

These estimates use map-by-mission aggregation and map-cluster inference.
The raw 864-row dataset is unchanged.

## Table 4 values

| Baseline | Metric | Estimate | 95% CI | Holm p | Missions | Maps |
|---|---|---:|---:|---:|---:|---:|
| PRM | success_rate_difference | +0.0972 | [+0.0347, +0.1528] | 0.25 | 48 | 12 |
| PRM | robust_3of3_success_difference | +0.1458 | [+0.0417, +0.2292] | 0.5 | 48 | 12 |
| PRM | e2e_wall_improvement_pct | -52.2307 | [-54.4676, -45.6606] | 0.0234375 | 32 | 8 |
| PRM | par2_improvement_pct | +22.5565 | [+9.0721, +32.2798] | 0.125 | 48 | 12 |
| PRM | path_length_improvement_pct | -0.5380 | [-1.2457, -0.1283] | 0.125 | 32 | 8 |
| PRM | clearance_difference_cells | +0.0000 | [+0.0000, +0.0000] | 1 | 32 | 8 |
| PRM | clearance_p05_difference_cells | +0.0000 | [+0.0000, +0.0297] | 1 | 32 | 8 |
| PRM* | success_rate_difference | +0.0486 | [+0.0139, +0.0903] | 0.25 | 48 | 12 |
| PRM* | robust_3of3_success_difference | +0.0625 | [+0.0000, +0.1250] | 0.5 | 48 | 12 |
| PRM* | e2e_wall_improvement_pct | +16.8871 | [+6.8738, +22.0481] | 0.0625 | 32 | 8 |
| PRM* | par2_improvement_pct | +12.7259 | [+3.8530, +22.2135] | 0.0117188 | 48 | 12 |
| PRM* | path_length_improvement_pct | -1.7655 | [-2.8404, -1.0677] | 0.09375 | 32 | 8 |
| PRM* | clearance_difference_cells | +0.0000 | [+0.0000, +0.0000] | 1 | 32 | 8 |
| PRM* | clearance_p05_difference_cells | +0.0018 | [+0.0000, +0.0173] | 0.09375 | 32 | 8 |
| LE-HG-PRM | success_rate_difference | +0.1806 | [+0.1250, +0.2639] | 0.1875 | 48 | 12 |
| LE-HG-PRM | robust_3of3_success_difference | +0.2292 | [+0.1667, +0.2917] | 0.375 | 48 | 12 |
| LE-HG-PRM | e2e_wall_improvement_pct | +81.0096 | [+79.8575, +82.0383] | 0.0625 | 27 | 7 |
| LE-HG-PRM | par2_improvement_pct | +35.1896 | [+27.3549, +43.2056] | 0.0117188 | 48 | 12 |
| LE-HG-PRM | path_length_improvement_pct | -1.8594 | [-2.7003, -1.0179] | 0.125 | 27 | 7 |
| LE-HG-PRM | clearance_difference_cells | +0.0000 | [+0.0000, +0.0000] | 1 | 27 | 7 |
| LE-HG-PRM | clearance_p05_difference_cells | +0.0276 | [+0.0000, +0.0712] | 0.625 | 27 | 7 |

## Reporting requirements

- Replace seed-pair `n` with map-by-mission `n`; retain common seed-pair counts as a separate audit column.
- Describe 3/3 robust success as a secondary protocol-deviation analysis; the preregistered 5/5 endpoint is not testable.
- State that bootstrap resamples complete maps within topology family and carries all missions.
- Describe LE-HG-PRM as a contextual per-query rebuilding comparator.
- Keep the overall confirmation conclusion as `not proven`.

Overall status: **not_proven** — preregistered 5/5 success is not testable, full resource fairness is unrun, and the registered path gate is not cleared
