# Data Availability

The study uses public data from OpenStreetMap and WorldPop. The analysis retrieves these data through the Nominatim, Overpass, and WorldPop APIs.

| Source | URL | Use in the benchmark |
| --- | --- | --- |
| Nominatim search API | https://nominatim.openstreetmap.org/search | Resolves the Guangzhou center used to define the bounded study window |
| Overpass API | https://overpass-api.de/api/interpreter | Retrieves OSM roads, public-facility candidates, and water features |
| Overpass API fallback | https://overpass.kumi.systems/api/interpreter | Provides a backup Overpass endpoint |
| WorldPop REST API | https://api.worldpop.org/v1 | Provides access to population services |
| WorldPop statistics service | https://api.worldpop.org/v1/services/stats | Submits per-cell population-total requests |
| WorldPop task service | https://api.worldpop.org/v1/tasks/{taskid} | Polls asynchronous WorldPop tasks |

The configured WorldPop request uses:

- dataset: `wpgppop`
- year: `2020`
- geometry: generated 4 km demand cells within the Guangzhou study window

The repository provides code and instructions for regenerating:

- demand cells
- candidate sites
- road-network distance matrices
- benchmark metrics
- surrogate explanation tables
- manuscript figures

Raw API responses, local caches, generated spatial layers, distance matrices, run artifacts, and generated figures are excluded from version control because they are obtained or produced at runtime. For strict archival reproducibility, the generated `data_cache/` and `artifacts/` directories should be deposited in a versioned research-data archive and cited with a DOI.
