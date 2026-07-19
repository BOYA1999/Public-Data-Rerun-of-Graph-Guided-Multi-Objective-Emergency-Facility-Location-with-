

- Builds a 4-km demand-cell grid for the Guangzhou study window.
- Fetches OSM roads, public-facility candidates, and water features.
- Fetches 2020 population totals from the WorldPop API.
- Builds a road-network distance matrix.
- Compares Random-best, Greedy, p-median, plain NSGA-II, and GAT-guided NSGA-II.
- Runs 30 paired random seeds for plain NSGA-II and GAT-guided NSGA-II from archived inputs.
- Produces surrogate explanation tables and paper-facing figures.

## Data Sources

No raw data files are included in this repository. Data are downloaded or queried from public services at runtime:

- Nominatim search API: https://nominatim.openstreetmap.org/search
- Overpass API primary endpoint: https://overpass-api.de/api/interpreter
- Overpass API fallback endpoint: https://overpass.kumi.systems/api/interpreter
- WorldPop REST API base: https://api.worldpop.org/v1
- WorldPop stats endpoint used by the code: https://api.worldpop.org/v1/services/stats
- WorldPop task endpoint used by the code: https://api.worldpop.org/v1/tasks/{taskid}

The configured WorldPop dataset is `wpgppop`, year `2020`.

## Environment

Python 3.12 was used for the rerun. A clean environment is recommended:

```powershell
python -m venv .venv
.\.venv\Scripts\python.exe -m pip install --upgrade pip
.\.venv\Scripts\python.exe -m pip install -r requirements.txt
```

If installing CPU-only PyTorch separately is needed on Windows:

```powershell
.\.venv\Scripts\python.exe -m pip install torch==2.13.0 --index-url https://download.pytorch.org/whl/cpu
```

## Reproduce

Run the full public-data experiment:

```powershell
.\.venv\Scripts\python.exe src\run_public_rerun.py
```

This creates:

- `artifacts/run_<timestamp>/baseline_metrics.csv`
- `artifacts/run_<timestamp>/run_summary.json`
- `artifacts/run_<timestamp>/evaluation_summary.json`
- `artifacts/run_<timestamp>/demand_cells.geojson`
- `artifacts/run_<timestamp>/candidate_sites.geojson`
- `artifacts/run_<timestamp>/distance_matrix_km.npy`

Then redraw the paper figures from the latest run:

```powershell
.\.venv\Scripts\python.exe src\redraw_public_rerun_figures.py
.\.venv\Scripts\python.exe src\make_fig1_schematic.py
```

Figures are written to `figures/`.

Run the repeated-seed and ablation experiment from archived local inputs:

```powershell
.\.venv\Scripts\python.exe src\run_repeated_ablation.py
```

This script expects a completed local run directory containing `demand_cells.geojson`, `candidate_sites.geojson`, and `distance_matrix_km.npy`. These generated inputs are excluded from the repository; see `docs/repeated_experiment_results.md` for the archived metric-level results.

## Reproducibility Notes

- Main seed: `42`
- Place: `Guangzhou, Guangdong, China`
- Study window: center returned by Nominatim, plus/minus `0.15` latitude degrees and `0.18` longitude degrees
- Demand grid: `4000 m`
- Candidate limit: `80`
- Selected facilities: `12`
- Service distance threshold: `5 km`
- NSGA-II population: `80`
- NSGA-II generations: `60`
- GAT epochs: `180`

External APIs can change over time. Exact byte-for-byte reproduction is not guaranteed unless the API responses are cached and archived. Metric-level reproduction should remain close when the same public-service responses are returned.

## Expected Claim Boundary

The 30-seed public-data repeated experiment does not support a clean claim that GAT-guided NSGA-II dominates plain NSGA-II. It shows lower mean coverage for GAT-guided NSGA-II and no significant paired advantage on mean distance or weighted Gini.
