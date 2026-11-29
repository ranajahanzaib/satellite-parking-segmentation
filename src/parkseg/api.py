"""Local research API backed by explicit data and inference artifacts."""

from __future__ import annotations

import asyncio
import json
from contextlib import asynccontextmanager
from datetime import UTC, datetime
from functools import lru_cache
from io import BytesIO
from pathlib import Path
from uuid import uuid4

from fastapi import BackgroundTasks, FastAPI, HTTPException, Query, Request
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse, StreamingResponse
from pydantic import BaseModel, Field

from parkseg.models.registry import list_models

MANIFEST = Path("data/manifests/parkseg12k.parquet")
RUNS = Path("artifacts/metrics")
JOB_DB_PATH = Path("artifacts/job-state.sqlite3")
PROJECT_ROOT = Path.cwd().resolve()


@asynccontextmanager
async def _lifespan(_application: FastAPI):
    from parkseg.jobs.store import recover_interrupted_jobs
    recover_interrupted_jobs(JOB_DB_PATH)
    yield


app = FastAPI(title="ParkSeg Benchmark API", version="0.1.0", description="Reproducible parking lot segmentation research API", lifespan=_lifespan)
app.add_middleware(CORSMiddleware, allow_origin_regex=r"https?://(localhost|127\.0\.0\.1)(:\d+)?", allow_methods=["GET", "POST", "PATCH"], allow_headers=["*"])


class InferenceJobRequest(BaseModel):
    input_path: str
    checkpoint_path: str
    bands: list[int] | None = None
    scales: list[float] | None = None
    tile_size: int = Field(default=512, ge=32, le=2048)
    overlap: int = Field(default=64, ge=0, le=2047)
    threshold: float = Field(default=0.5, ge=0, le=1)
    device: str | None = None


@app.get("/api/v1/health")
def health() -> dict[str, str]:
    return {"status": "ok", "dataset": "manifest available" if MANIFEST.exists() else "not acquired", "geographic_benchmark": "blocked"}


@app.get("/api/v1/datasets")
def datasets() -> list[dict[str, object]]:
    count = _manifest_rows()
    return [{"id": "parkseg12k", "name": "ParkSeg12k", "source": "https://huggingface.co/datasets/UTEL-UIUC/parkseg12k", "status": "local manifest available" if count is not None else "available upstream; local assets not yet acquired", "local_sample_count": count, "geography_status": "unavailable"}]


@app.get("/api/v1/datasets/statistics")
def dataset_statistics() -> dict[str, object]:
    if not MANIFEST.exists():
        return {"dataset": "parkseg12k", "local_manifest": False, "statistics": None, "reason": "Acquire and validate imagery before reporting local statistics."}
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(MANIFEST, columns=["width", "height", "foreground_coverage", "rgb_nir_aligned_by_dimensions"])
    coverage = table["foreground_coverage"]
    return {"dataset": "parkseg12k", "local_manifest": True, "statistics": {"sample_count": table.num_rows, "width_values": sorted(set(table["width"].to_pylist())), "height_values": sorted(set(table["height"].to_pylist())), "mean_foreground_coverage": pc.mean(coverage).as_py(), "rgb_nir_dimension_match_count": pc.sum(pc.cast(table["rgb_nir_aligned_by_dimensions"], "int64")).as_py()}}


@app.get("/api/v1/samples")
def samples(page: int = Query(1, ge=1), page_size: int = Query(24, ge=1, le=100), source_split: str | None = None, geography_status: str | None = None, sort_by: str = "sample_id", descending: bool = False) -> dict[str, object]:
    if not MANIFEST.exists():
        return {"items": [], "page": page, "page_size": page_size, "total": 0, "status": "dataset not acquired"}
    if sort_by not in {"sample_id", "foreground_coverage", "width", "height"}:
        raise HTTPException(status_code=422, detail="Unsupported sample sort field.")
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(MANIFEST)
    if source_split:
        table = table.filter(pc.equal(table["source_split"], source_split))
    if geography_status:
        table = table.filter(pc.equal(table["geography_status"], geography_status))
    table = table.take(pc.sort_indices(table, sort_keys=[(sort_by, "descending" if descending else "ascending")]))
    start = (page - 1) * page_size
    return {"items": table.slice(start, page_size).to_pylist(), "page": page, "page_size": page_size, "total": table.num_rows, "status": "available"}


@app.get("/api/v1/samples/{sample_id}")
def sample(sample_id: str) -> dict[str, object]:
    if not MANIFEST.exists():
        raise HTTPException(status_code=404, detail="No local sample manifest exists.")
    import pyarrow.compute as pc
    import pyarrow.parquet as pq
    table = pq.read_table(MANIFEST)
    matched = table.filter(pc.equal(table["sample_id"], sample_id))
    if matched.num_rows == 0:
        raise HTTPException(status_code=404, detail="Sample not found.")
    return matched.slice(0, 1).to_pylist()[0]


@app.get("/api/v1/samples/{sample_id}/assets")
def sample_assets(sample_id: str) -> dict[str, object]:
    record = sample(sample_id)
    return {"sample_id": sample_id, "assets": {channel: f"/api/v1/samples/{sample_id}/assets/{channel}" for channel in ("rgb", "nir", "mask")}, "width": record["width"], "height": record["height"]}


@app.get("/api/v1/samples/{sample_id}/assets/{channel}")
def sample_asset(sample_id: str, channel: str) -> StreamingResponse:
    if channel not in {"rgb", "nir", "mask"}:
        raise HTTPException(status_code=404, detail="Asset channel must be rgb, nir or mask.")
    record = sample(sample_id)
    try:
        index = int(str(sample_id).rsplit("-", 1)[1])
        image = _local_dataset(str(Path("data/raw/parkseg12k") / str(record["source_split"])))[index][channel]
    except (ValueError, IndexError, KeyError, FileNotFoundError) as exc:
        raise HTTPException(status_code=404, detail="The source image asset is not present locally.") from exc
    if channel == "nir":
        image = image.convert("L").convert("RGB")
    elif channel == "mask":
        image = image.convert("L")
    buffer = BytesIO()
    image.save(buffer, format="PNG")
    buffer.seek(0)
    return StreamingResponse(buffer, media_type="image/png", headers={"Cache-Control": "private, max-age=600"})


@app.get("/api/v1/splits/{split_id}/audit")
def split_audit(split_id: str) -> dict[str, object]:
    from parkseg.splitting.audit import audit_group_splits
    if not MANIFEST.exists():
        return {"split_id": split_id, "eligible": False, "status": "unavailable", "reason": "No verified city assignments or frozen geographic splits are available."}
    import pyarrow.parquet as pq
    rows = pq.read_table(MANIFEST, columns=["sample_id", "city_id", "geography_status", "source_split", "rgb_sha256"]).to_pylist()
    for row in rows:
        row["split"] = "train" if row["source_split"] == "train" else "test"
    return {"split_id": split_id, **audit_group_splits(rows)}


@app.get("/api/v1/models")
def models() -> list[dict[str, object]]:
    return list_models()


@app.get("/api/v1/benchmark")
def benchmark() -> dict[str, object]:
    records = experiments()
    benchmark_records = [record for record in records if record.get("kind") == "benchmark" and record.get("status") == "completed" and record.get("benchmark_eligible") is True]
    status = "available" if benchmark_records else "blocked" if not records else "no_eligible_benchmark_runs"
    return {"status": status, "geographic_status": "blocked", "results": benchmark_records, "recorded_runs": len(records), "message": "Development holdouts and smoke runs are not benchmark-eligible. Geographic evaluation remains blocked pending verified city data and independent annotations."}


@app.get("/api/v1/experiments")
def experiments() -> list[object]:
    if not RUNS.exists():
        return []
    return [json.loads(path.read_text()) for path in sorted(RUNS.glob("*.json"))]


@app.get("/api/v1/atlas/layers")
def atlas_layers() -> dict[str, object]:
    return {"layers": [], "status": "no georeferenced imagery or reference polygons installed", "reference_data_notice": "Parking-Lot-15cities is not independent segmentation ground truth."}


@app.post("/api/v1/inference-jobs", status_code=202)
def submit_inference_job(payload: InferenceJobRequest, background_tasks: BackgroundTasks, request: Request) -> dict[str, object]:
    _require_local_client(request)
    if payload.tile_size % 32 or payload.overlap >= payload.tile_size:
        raise HTTPException(status_code=422, detail="tile_size must be a multiple of 32 and overlap must be smaller than the tile.")
    if payload.bands is not None and (not payload.bands or any(band < 1 for band in payload.bands)):
        raise HTTPException(status_code=422, detail="Input band indices must be positive one-based integers.")
    if payload.scales is not None and (not payload.scales or any(scale <= 0 for scale in payload.scales)):
        raise HTTPException(status_code=422, detail="Scale divisors must be positive.")
    if payload.bands is not None and payload.scales is not None and len(payload.bands) != len(payload.scales):
        raise HTTPException(status_code=422, detail="Provide one scale divisor per selected band.")
    if payload.device and payload.device not in {"cpu", "mps", "cuda"}:
        raise HTTPException(status_code=422, detail="device must be cpu, mps, cuda or omitted for automatic selection.")
    try:
        input_path = _resolve_workspace_file(payload.input_path, (Path("data/raw"), Path("data/processed"), Path("artifacts/uploads")))
        checkpoint_path = _resolve_workspace_file(payload.checkpoint_path, (Path("artifacts/checkpoints"),))
    except ValueError as exc:
        raise HTTPException(status_code=422, detail=str(exc)) from exc
    job_id = uuid4().hex
    output_dir = Path("artifacts/predictions/jobs") / job_id
    outputs = {"mask": str(output_dir / "mask.tif"), "probability": str(output_dir / "probability.tif")}
    job_request = payload.model_dump() | {"input_path": str(input_path), "checkpoint_path": str(checkpoint_path)}
    from parkseg.jobs.store import create_job
    try:
        job = create_job(JOB_DB_PATH, job_id, job_request, outputs, datetime.now(UTC).isoformat())
    except ValueError as exc:
        raise HTTPException(status_code=409, detail=str(exc)) from exc
    background_tasks.add_task(_execute_inference_job, job_id)
    return job


@app.get("/api/v1/inference-jobs")
def inference_jobs(request: Request, limit: int = Query(25, ge=1, le=100)) -> list[dict[str, object]]:
    _require_local_client(request)
    from parkseg.jobs.store import list_jobs
    return list_jobs(JOB_DB_PATH, limit=limit)


@app.get("/api/v1/inference-jobs/{job_id}")
def inference_job(job_id: str, request: Request) -> dict[str, object]:
    _require_local_client(request)
    from parkseg.jobs.store import get_job
    job = get_job(JOB_DB_PATH, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Inference job not found.")
    return job


@app.post("/api/v1/inference-jobs/{job_id}/cancel")
def cancel_inference_job(job_id: str, request: Request) -> dict[str, object]:
    _require_local_client(request)
    from parkseg.jobs.store import request_cancel
    job = request_cancel(JOB_DB_PATH, job_id)
    if not job:
        raise HTTPException(status_code=404, detail="Inference job not found.")
    return job


@app.get("/api/v1/inference-jobs/{job_id}/events")
async def inference_job_events(job_id: str, request: Request):
    _require_local_client(request)
    from parkseg.jobs.store import get_job
    if not get_job(JOB_DB_PATH, job_id):
        raise HTTPException(status_code=404, detail="Inference job not found.")

    async def event_stream():
        previous = None
        while True:
            job = get_job(JOB_DB_PATH, job_id)
            if job is None:
                return
            event = json.dumps(job)
            if event != previous:
                yield f"data: {event}\n\n"
                previous = event
            if job["status"] in {"completed", "failed", "cancelled"}:
                return
            await asyncio.sleep(0.75)

    return StreamingResponse(event_stream(), media_type="text/event-stream", headers={"Cache-Control": "no-cache", "X-Accel-Buffering": "no"})


@app.get("/api/v1/inference-jobs/{job_id}/artifacts/{kind}")
def inference_job_artifact(job_id: str, kind: str, request: Request) -> FileResponse:
    _require_local_client(request)
    from parkseg.jobs.store import get_job
    job = get_job(JOB_DB_PATH, job_id)
    if not job or job["status"] != "completed":
        raise HTTPException(status_code=404, detail="Completed inference artifact not found.")
    filenames = {"mask": job["outputs"]["mask"], "probability": job["outputs"]["probability"]}
    if kind == "metadata" and job.get("result"):
        filename = job["result"].get("metadata_output")
    else:
        filename = filenames.get(kind)
    if not filename:
        raise HTTPException(status_code=404, detail="Unknown inference artifact.")
    path = Path(filename).resolve()
    if not path.is_relative_to((Path("artifacts/predictions/jobs") / job_id).resolve()) or not path.is_file():
        raise HTTPException(status_code=404, detail="Inference artifact is unavailable.")
    return FileResponse(path)


@app.get("/api/v1/{path:path}")
def unsupported(path: str) -> None:
    raise HTTPException(status_code=501, detail=f"Endpoint '{path}' is not implemented until its underlying artifact workflow exists.")


def _manifest_rows() -> int | None:
    if not MANIFEST.exists():
        return None
    import pyarrow.parquet as pq
    return pq.ParquetFile(MANIFEST).metadata.num_rows


@lru_cache(maxsize=4)
def _local_dataset(path: str):
    from datasets import load_from_disk
    return load_from_disk(path)


def _require_local_client(request: Request) -> None:
    if request.client is None or request.client.host not in {"127.0.0.1", "::1", "localhost", "testclient"}:
        raise HTTPException(status_code=403, detail="Write operations are restricted to the local research instance.")


def _resolve_workspace_file(value: str, allowed_roots: tuple[Path, ...]) -> Path:
    root = PROJECT_ROOT
    candidate = Path(value).expanduser()
    if not candidate.is_absolute():
        candidate = root / candidate
    try:
        resolved = candidate.resolve(strict=True)
    except OSError as exc:
        raise ValueError("File path does not exist or cannot be accessed.") from exc
    allowed = [(root / directory).resolve() for directory in allowed_roots]
    if not any(resolved.is_relative_to(directory) for directory in allowed):
        raise ValueError("File path must be under an approved local data or artifact directory.")
    if not resolved.is_file():
        raise ValueError("File path must refer to a regular file.")
    return resolved


def _execute_inference_job(job_id: str) -> None:
    from parkseg.inference.tiling import InferenceCancelled, run_raster_inference
    from parkseg.jobs.store import cancellation_requested, get_job, update_job

    job = get_job(JOB_DB_PATH, job_id)
    if not job or job["status"] != "queued":
        return
    if cancellation_requested(JOB_DB_PATH, job_id):
        update_job(JOB_DB_PATH, job_id, status="cancelled", finished_at=datetime.now(UTC).isoformat())
        return
    update_job(JOB_DB_PATH, job_id, status="running", started_at=datetime.now(UTC).isoformat())
    try:
        request = job["request"]
        output = job["outputs"]

        def progress(current: int, total: int) -> None:
            if cancellation_requested(JOB_DB_PATH, job_id):
                raise InferenceCancelled("Inference cancelled by the user.")
            if current == 1 or current % 8 == 0 or current == total:
                update_job(JOB_DB_PATH, job_id, progress_current=current, progress_total=total)

        result = run_raster_inference(
            Path(request["input_path"]),
            Path(request["checkpoint_path"]),
            Path(output["mask"]),
            Path(output["probability"]),
            bands=tuple(request["bands"]) if request["bands"] else None,
            scales=tuple(request["scales"]) if request["scales"] else None,
            tile_size=request["tile_size"],
            overlap=request["overlap"],
            threshold=request["threshold"],
            device=request["device"],
            progress=progress,
        )
        result["artifact_urls"] = {kind: f"/api/v1/inference-jobs/{job_id}/artifacts/{kind}" for kind in ("mask", "probability", "metadata")}
        if cancellation_requested(JOB_DB_PATH, job_id):
            import shutil
            shutil.rmtree(Path(output["mask"]).parent, ignore_errors=True)
            update_job(JOB_DB_PATH, job_id, status="cancelled", finished_at=datetime.now(UTC).isoformat())
            return
        progress_state = get_job(JOB_DB_PATH, job_id)
        update_job(JOB_DB_PATH, job_id, status="completed", finished_at=datetime.now(UTC).isoformat(), result_json=result, progress_current=progress_state["progress_total"] if progress_state else 0, error=None)
    except InferenceCancelled:
        update_job(JOB_DB_PATH, job_id, status="cancelled", finished_at=datetime.now(UTC).isoformat())
    # Background tasks must persist all ordinary job failures for polling clients.
    except Exception as exc:  # noqa: BLE001
        update_job(JOB_DB_PATH, job_id, status="failed", finished_at=datetime.now(UTC).isoformat(), error=f"{type(exc).__name__}: {exc}"[:500])
