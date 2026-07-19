# Repeated Experiment Results

The archived repeated run used the completed public-data inputs from `artifacts/run_1784373694`: 89 demand cells, 80 candidate sites, and the archived road-network distance matrix. No counterfactual scenario was included.

## Thirty Paired Seeds

Paired seeds were `42` and `1001`-`1029`. Each seed independently reset Python, NumPy, and PyTorch random states before GAT training and evolutionary search.

| metric | plain NSGA-II mean +/- SD | GAT-guided NSGA-II mean +/- SD | guided - plain | paired Wilcoxon p |
| --- | ---: | ---: | ---: | ---: |
| coverage | 0.7293 +/- 0.0253 | 0.7108 +/- 0.0303 | -0.0185 | 0.0209 |
| mean distance (km) | 4.4879 +/- 0.1274 | 4.5151 +/- 0.1756 | 0.0272 | 0.9515 |
| weighted Gini | 0.2458 +/- 0.0117 | 0.2446 +/- 0.0176 | -0.0013 | 0.7922 |

The repeated result does not support a robust GAT-guided advantage. Coverage is lower for the guided variant, and mean distance and weighted Gini do not show significant paired improvement.

Seed 42 selected facility indices:

- Plain NSGA-II: `5 13 18 19 20 23 46 51 61 67 71 73`
- GAT-guided NSGA-II: `2 5 8 10 27 28 39 54 63 67 73 75`

## Twenty-Seed Ablations

Graph-structure ablation mean distance:

| graph variant | mean distance +/- SD |
| --- | ---: |
| full graph | 4.5263 +/- 0.1579 |
| geographic adjacency only | 4.5102 +/- 0.1407 |
| feature-nearest-neighbor only | 4.4861 +/- 0.1480 |
| self-loop only | 4.4984 +/- 0.1360 |

Guided-fraction ablation mean distance:

| guided fraction | mean distance +/- SD |
| ---: | ---: |
| 20% | 4.5272 +/- 0.0984 |
| 40% | 4.5263 +/- 0.1579 |
| 60% | 4.5027 +/- 0.1328 |
| 80% | 4.5440 +/- 0.1585 |

The ablations do not show a monotonic or decisive improvement from the full graph or from increasing the guided share of the initial population.
