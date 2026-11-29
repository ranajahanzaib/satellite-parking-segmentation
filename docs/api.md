# API

Start the read API with `make api`; OpenAPI is served at `/docs` on port 8001 by default. Set `PARKSEG_API_PORT` to use another port. The Next app proxies `/api/research/*` to this local service.

Implemented endpoints include health, dataset status/statistics, paginated manifest samples, sample metadata, source RGB/NIR/mask PNG assets, model registry metadata, geographic split audits, experiment JSON records, benchmark status and atlas layer availability.

Local inference jobs are submitted with `POST /api/v1/inference-jobs`, listed with `GET /api/v1/inference-jobs`, read with `GET /api/v1/inference-jobs/{job_id}`, cancelled with `POST /api/v1/inference-jobs/{job_id}/cancel`, and streamed through `/events` using Server-Sent Events. Completed masks, probability rasters and JSON metadata are available from `/artifacts/{kind}`. Job lifecycle and progress persist in local SQLite; the single-process service runs one inference job at a time and marks interrupted jobs failed after restart. Write operations require a local API client. Inputs must be in `data/raw`, `data/processed` or `artifacts/uploads`, and checkpoints must be in `artifacts/checkpoints`.

Inference artifacts are GeoTIFFs. COG generation, vector serialization, annotation APIs, and broader artifact/experiment write endpoints remain unimplemented. Other unsupported API paths return HTTP 501.

The app is intended for local development. It has no authentication or production deployment security layer.
