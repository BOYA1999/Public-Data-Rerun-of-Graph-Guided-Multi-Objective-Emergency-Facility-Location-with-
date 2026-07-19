# Upload Manifest

Included:

- `src/run_public_rerun.py`: full public-data rerun computation
- `src/run_repeated_ablation.py`: repeated-seed and ablation experiment script
- `src/redraw_public_rerun_figures.py`: paper-facing figure redraw script
- `src/make_fig1_schematic.py`: workflow schematic script
- `README.md`: setup, data URLs, and run commands
- `DATA_AVAILABILITY.md`: public source URLs and exclusion policy
- `REPRODUCIBILITY.md`: deterministic settings and validation notes
- `docs/expected_results.md`: expected metric-level results from the archived rerun
- `docs/repeated_experiment_results.md`: 30-seed paired and 20-seed ablation results
- `requirements.txt`: pinned Python dependencies
- `.gitignore`: excludes generated data and caches

Excluded:

- downloaded OSM/WorldPop cache files
- generated GeoJSON, NumPy distance matrices, and run artifacts
- generated figures
- manuscript `.docx` files
- local virtual environments
- Python bytecode
