# Architecture

ParkSeg Benchmark separates source data, immutable experiment artifacts and the application interface.

- `src/parkseg` contains acquisition, manifests, models, validation, training, inference, the FastAPI service and CLI workflows.
- The FastAPI application is `parkseg.api:app`; it reads local manifests and artifacts and returns explicit unavailable states when they do not exist.
- `apps/web` is a Next.js App Router research interface. Dataset, segmentation lab, inference and atlas views use installed local data and artifacts without inventing results.
- `data/raw` and `artifacts` are ignored by Git. Keep original imagery and weights outside source control.

The current public dataset schema contains `mask`, `rgb` and `nir` image columns. City identifiers and georeferencing are unavailable in that schema. Geographic experiments therefore require an evidence-bearing metadata import before split creation can be considered.
