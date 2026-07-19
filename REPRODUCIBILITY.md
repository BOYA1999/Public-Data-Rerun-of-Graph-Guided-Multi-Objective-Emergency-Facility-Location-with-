# Reproducibility Checklist

## Software

- Python 3.12
- Dependencies in `requirements.txt`
- CPU-only PyTorch is sufficient

## Deterministic Settings

- `random_seed = 42`
- NumPy, Python `random`, and PyTorch seeds are set in `src/run_public_rerun.py`
- KMeans uses `random_state=42`
- RandomForest surrogate uses `random_state=42`

## External Variability

The rerun depends on live public APIs. These can change because:

- OpenStreetMap edits update road, facility, and water features.
- Nominatim may return a slightly different center over time.
- Overpass public endpoints can time out or return updated OSM data.
- WorldPop API availability and rate limits can affect completion time.

For strict archival reproducibility, archive the generated `data_cache/` folder and cite the archive DOI separately. This repository keeps only code and source URLs, as requested.

## Validation

After a completed run, check:

```powershell
.\.venv\Scripts\python.exe -m compileall src
```

Then inspect:

- `artifacts/run_<timestamp>/baseline_metrics.csv`
- `artifacts/run_<timestamp>/evaluation_summary.json`
- `figures/F2_public_rerun_fig4_composite_2026-07-18.png`

Expected qualitative result: the rerun should show mixed GAT-guided performance, not a clean dominance claim.

