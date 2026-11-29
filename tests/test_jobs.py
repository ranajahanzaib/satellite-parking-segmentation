import pytest

from parkseg.jobs.store import (
    cancellation_requested,
    create_job,
    get_job,
    recover_interrupted_jobs,
    request_cancel,
    update_job,
)


def test_job_state_persists_progress_and_cancellation(tmp_path) -> None:
    database = tmp_path / "jobs.sqlite3"
    queued = create_job(database, "job-1", {"tile_size": 32}, {"mask": "mask.tif"}, "2026-11-29T00:00:00Z")
    assert queued["status"] == "queued"
    with pytest.raises(ValueError, match="already queued or running"):
        create_job(database, "job-2", {}, {}, "2026-11-29T00:00:01Z")
    update_job(database, "job-1", status="running", progress_current=2, progress_total=5)
    cancelled = request_cancel(database, "job-1")
    assert cancelled["status"] == "running"
    assert cancellation_requested(database, "job-1") is True
    update_job(database, "job-1", status="cancelled")
    assert get_job(database, "job-1")["status"] == "cancelled"
    assert create_job(database, "job-2", {}, {}, "2026-11-29T00:00:02Z")["status"] == "queued"
    assert get_job(database, "job-1")["progress_total"] == 5


def test_startup_marks_interrupted_jobs_failed(tmp_path) -> None:
    database = tmp_path / "jobs.sqlite3"
    create_job(database, "job-2", {}, {}, "2026-11-29T00:00:00Z")
    recover_interrupted_jobs(database)
    job = get_job(database, "job-2")
    assert job["status"] == "failed"
    assert "restarted" in job["error"]
