import json

import pyarrow as pa
import pyarrow.parquet as pq
from fastapi.testclient import TestClient
from PIL import Image

from parkseg import api


def test_local_sample_manifest_and_image_assets(tmp_path, monkeypatch) -> None:
    manifest = tmp_path / "samples.parquet"
    pq.write_table(pa.Table.from_pylist([{
        "sample_id": "parkseg12k-train-000000",
        "source_split": "train",
        "width": 8,
        "height": 8,
        "foreground_coverage": .25,
        "rgb_nir_aligned_by_dimensions": True,
        "geography_status": "unavailable",
        "city_id": None,
    }]), manifest)
    monkeypatch.setattr(api, "MANIFEST", manifest)
    monkeypatch.setattr(api, "_local_dataset", lambda _path: [{"rgb": Image.new("RGB", (8, 8)), "nir": Image.new("L", (8, 8)), "mask": Image.new("L", (8, 8))}])

    client = TestClient(api.app)
    listing = client.get("/api/v1/samples?page=1&page_size=4")
    assert listing.status_code == 200
    assert listing.json()["total"] == 1
    sample_id = listing.json()["items"][0]["sample_id"]
    assets = client.get(f"/api/v1/samples/{sample_id}/assets")
    assert set(assets.json()["assets"]) == {"rgb", "nir", "mask"}
    rgb = client.get(f"/api/v1/samples/{sample_id}/assets/rgb")
    assert rgb.status_code == 200
    assert rgb.headers["content-type"] == "image/png"


def test_missing_sample_returns_404(tmp_path, monkeypatch) -> None:
    manifest = tmp_path / "empty.parquet"
    pq.write_table(pa.table({"sample_id": pa.array([], type=pa.string())}), manifest)
    monkeypatch.setattr(api, "MANIFEST", manifest)
    client = TestClient(api.app)
    assert client.get("/api/v1/samples/no-such-sample").status_code == 404


def test_benchmark_excludes_development_and_unfinished_runs(tmp_path, monkeypatch) -> None:
    runs = tmp_path / "metrics"
    runs.mkdir()
    records = [
        {"run_id": "dev", "kind": "development_experiment", "status": "completed", "benchmark_eligible": False},
        {"run_id": "unfinished", "kind": "benchmark", "status": "running", "benchmark_eligible": True},
    ]
    for record in records:
        (runs / f"{record['run_id']}.json").write_text(json.dumps(record))
    monkeypatch.setattr(api, "RUNS", runs)
    response = TestClient(api.app).get("/api/v1/benchmark").json()
    assert response["status"] == "no_eligible_benchmark_runs"
    assert response["results"] == []
    assert response["geographic_status"] == "blocked"


def test_inference_job_is_persisted_and_input_paths_are_scoped(tmp_path, monkeypatch) -> None:
    from parkseg.jobs.store import update_job

    root = tmp_path / "workspace"
    raw = root / "data" / "raw"
    checkpoints = root / "artifacts" / "checkpoints"
    raw.mkdir(parents=True)
    checkpoints.mkdir(parents=True)
    (raw / "scene.tif").write_bytes(b"raster fixture")
    (checkpoints / "model.pt").write_bytes(b"checkpoint fixture")
    monkeypatch.setattr(api, "PROJECT_ROOT", root)
    monkeypatch.setattr(api, "JOB_DB_PATH", tmp_path / "jobs.sqlite3")

    def complete_job(job_id: str) -> None:
        update_job(api.JOB_DB_PATH, job_id, status="completed", progress_current=1, progress_total=1)

    monkeypatch.setattr(api, "_execute_inference_job", complete_job)
    client = TestClient(api.app)
    response = client.post("/api/v1/inference-jobs", json={"input_path": "data/raw/scene.tif", "checkpoint_path": "artifacts/checkpoints/model.pt", "tile_size": 32, "overlap": 8})
    assert response.status_code == 202
    job_id = response.json()["job_id"]
    assert response.json()["status"] == "queued"
    assert client.get(f"/api/v1/inference-jobs/{job_id}").json()["status"] == "completed"

    outside = client.post("/api/v1/inference-jobs", json={"input_path": str(tmp_path / "outside.tif"), "checkpoint_path": "artifacts/checkpoints/model.pt"})
    assert outside.status_code == 422
