# Reproducibility Checklist

## Software

- Python 3.12
- Dependencies in `requirements.txt`
- CPU-only PyTorch is sufficient

## Deterministic Settings

- `random_seed = 42`
- Repeated paired seeds are `42` and `1001`-`1029`
- NumPy, Python `random`, and PyTorch seeds are set in `src/run_public_rerun.py`
- The repeated experiment independently resets NumPy, Python `random`, and PyTorch states per seed in `src/run_repeated_ablation.py`
- KMeans uses `random_state=42`
- RandomForest surrogate uses `random_state=42`

## External Variability

The rerun depends on live public APIs. These can change because:

- OpenStreetMap edits update road, facility, and water features.
- Nominatim may return a slightly different center over time.
- Overpass public endpoints can time out or return updated OSM data.
- WorldPop API availability and rate limits can affect completion time.

For strict archival reproducibility, archive the generated `data_cache/` folder and cite the archive DOI separately. This repository keeps only code and source URLs, as requested.

The repeated-seed script reads archived local `demand_cells.geojson`, `candidate_sites.geojson`, and `distance_matrix_km.npy`; those generated inputs are excluded from this repository.

## Validation

After a completed run, check:

```powershell
.\.venv\Scripts\python.exe -m compileall src
```

Then inspect:

- `artifacts/run_<timestamp>/baseline_metrics.csv`
- `artifacts/run_<timestamp>/evaluation_summary.json`
- `artifacts/repeated_experiments/repeat_<timestamp>/paired_wilcoxon_summary.csv`
- `figures/F2_public_rerun_fig4_composite_2026-07-18.png`

Expected qualitative result: the 30-seed rerun should not show a clean GAT-guided dominance claim.
