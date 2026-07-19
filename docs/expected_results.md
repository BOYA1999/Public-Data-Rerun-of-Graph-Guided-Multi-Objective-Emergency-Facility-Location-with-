# Expected Results

The archived local rerun used seed `42`, a Guangzhou main-urban study window, 89 demand cells, 80 candidate sites, and 12 selected facilities.

Expected metric-level results:

| method | coverage | mean distance (km) | gini |
| --- | ---: | ---: | ---: |
| Random-best | 0.6574 | 4.9006 | 0.3143 |
| Greedy | 0.7539 | 4.6685 | 0.3167 |
| p-median | 0.6794 | 4.0222 | 0.3326 |
| NSGA-II | 0.7432 | 4.6864 | 0.2259 |
| GAT-NSGA-II | 0.7362 | 4.4985 | 0.2610 |

The expected claim boundary is mixed rather than dominant performance: GAT-NSGA-II improves mean distance compared with plain NSGA-II in this run, but has lower coverage and higher inequality. External API responses can change over time, so byte-for-byte reproduction is not guaranteed without archived API caches.
