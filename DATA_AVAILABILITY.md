# Data Availability

This repository intentionally excludes downloaded raw data, API caches, run artifacts, and generated distance matrices.

The computation code retrieves public data from these services:

| Source | URL | Use in rerun |
| --- | --- | --- |
| Nominatim search API | https://nominatim.openstreetmap.org/search | Resolve the Guangzhou center used to define the bounded study window |
| Overpass API | https://overpass-api.de/api/interpreter | Retrieve OSM roads, facilities, and water features |
| Overpass API fallback | https://overpass.kumi.systems/api/interpreter | Backup Overpass endpoint |
| WorldPop REST API | https://api.worldpop.org/v1 | Query population totals |
| WorldPop stats service | https://api.worldpop.org/v1/services/stats | Submit per-cell population total requests |
| WorldPop task service | https://api.worldpop.org/v1/tasks/{taskid} | Poll WorldPop asynchronous tasks |

The configured WorldPop request uses:

- dataset: `wpgppop`
- year: `2020`
- geometry: generated 4-km demand cells inside the Guangzhou study window

Generated local folders:

- `data_cache/`: API response caches
- `artifacts/`: run outputs and derived spatial layers
- `figures/`: generated figures

These folders are excluded from version control by `.gitignore`.

