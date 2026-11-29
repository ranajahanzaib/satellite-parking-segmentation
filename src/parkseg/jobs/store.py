"""SQLite storage for local inference jobs."""

from __future__ import annotations

import json
import sqlite3
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from threading import Lock
from typing import Any

JOB_FIELDS = {"status", "started_at", "finished_at", "result_json", "error", "progress_current", "progress_total", "cancel_requested"}
_INITIALIZED_PATHS: set[str] = set()
_INITIALIZATION_LOCK = Lock()


def _connect(path: Path) -> sqlite3.Connection:
    path.parent.mkdir(parents=True, exist_ok=True)
    connection = sqlite3.connect(path, timeout=30)
    connection.row_factory = sqlite3.Row
    connection.execute("PRAGMA busy_timeout = 30000")
    canonical_path = str(path.resolve())
    if canonical_path not in _INITIALIZED_PATHS:
        with _INITIALIZATION_LOCK:
            if canonical_path not in _INITIALIZED_PATHS:
                connection.execute(
                    """CREATE TABLE IF NOT EXISTS inference_jobs (
                    job_id TEXT PRIMARY KEY,
                    status TEXT NOT NULL,
                    created_at TEXT NOT NULL,
                    started_at TEXT,
                    finished_at TEXT,
                    request_json TEXT NOT NULL,
                    outputs_json TEXT NOT NULL,
                    result_json TEXT,
                    error TEXT,
                    progress_current INTEGER NOT NULL DEFAULT 0,
                    progress_total INTEGER NOT NULL DEFAULT 0,
                    cancel_requested INTEGER NOT NULL DEFAULT 0
                    )"""
                )
                connection.execute("CREATE UNIQUE INDEX IF NOT EXISTS one_active_inference_job ON inference_jobs ((1)) WHERE status IN ('queued','running')")
                connection.commit()
                _INITIALIZED_PATHS.add(canonical_path)
    return connection


@contextmanager
def _session(path: Path) -> Iterator[sqlite3.Connection]:
    connection = _connect(path)
    try:
        yield connection
        connection.commit()
    except Exception:
        connection.rollback()
        raise
    finally:
        connection.close()


def create_job(path: Path, job_id: str, request: dict[str, Any], outputs: dict[str, str], created_at: str) -> dict[str, Any]:
    try:
        with _session(path) as connection:
            connection.execute(
                "INSERT INTO inference_jobs (job_id,status,created_at,request_json,outputs_json) VALUES (?,?,?,?,?)",
                (job_id, "queued", created_at, json.dumps(request), json.dumps(outputs)),
            )
    except sqlite3.IntegrityError as exc:
        raise ValueError("An inference job is already queued or running.") from exc
    return get_job(path, job_id)


def get_job(path: Path, job_id: str) -> dict[str, Any] | None:
    with _session(path) as connection:
        row = connection.execute("SELECT * FROM inference_jobs WHERE job_id=?", (job_id,)).fetchone()
    return _decode(row) if row else None


def list_jobs(path: Path, limit: int = 50) -> list[dict[str, Any]]:
    with _session(path) as connection:
        rows = connection.execute("SELECT * FROM inference_jobs ORDER BY created_at DESC LIMIT ?", (limit,)).fetchall()
    return [_decode(row) for row in rows]


def recover_interrupted_jobs(path: Path) -> None:
    """Fail jobs that could not survive a local API process restart."""
    if not path.exists():
        return
    with _session(path) as connection:
        connection.execute(
            "UPDATE inference_jobs SET status='failed', finished_at=datetime('now'), error='Local API restarted before the job completed.' WHERE status IN ('queued','running')"
        )


def update_job(path: Path, job_id: str, **fields: Any) -> None:
    unknown = set(fields) - JOB_FIELDS
    if unknown:
        raise ValueError(f"Unsupported job fields: {sorted(unknown)}")
    if not fields:
        return
    assignments = ",".join(f"{field}=?" for field in fields)
    values = [json.dumps(value) if field == "result_json" and value is not None else value for field, value in fields.items()]
    with _session(path) as connection:
        connection.execute(f"UPDATE inference_jobs SET {assignments} WHERE job_id=?", (*values, job_id))


def request_cancel(path: Path, job_id: str) -> dict[str, Any] | None:
    with _session(path) as connection:
        row = connection.execute("SELECT status FROM inference_jobs WHERE job_id=?", (job_id,)).fetchone()
        if not row:
            return None
        if row["status"] == "queued":
            connection.execute("UPDATE inference_jobs SET status='cancelled', cancel_requested=1 WHERE job_id=?", (job_id,))
        elif row["status"] == "running":
            connection.execute("UPDATE inference_jobs SET cancel_requested=1 WHERE job_id=?", (job_id,))
    return get_job(path, job_id)


def cancellation_requested(path: Path, job_id: str) -> bool:
    with _connect(path) as connection:
        row = connection.execute("SELECT cancel_requested FROM inference_jobs WHERE job_id=?", (job_id,)).fetchone()
    return bool(row["cancel_requested"]) if row else True


def _decode(row: sqlite3.Row) -> dict[str, Any]:
    result = dict(row)
    result["request"] = json.loads(result.pop("request_json"))
    result["outputs"] = json.loads(result.pop("outputs_json"))
    result["result"] = json.loads(result.pop("result_json")) if result.get("result_json") else None
    result["cancel_requested"] = bool(result["cancel_requested"])
    return result
