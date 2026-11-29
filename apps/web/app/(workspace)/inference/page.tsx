"use client";

import { apiBase } from "@/lib/api";
import {
  Activity,
  ArrowDownToLine,
  Ban,
  CircleAlert,
  Cpu,
  Play,
  Radio,
  RefreshCw,
} from "lucide-react";
import { type FormEvent, useEffect, useMemo, useState } from "react";
import styles from "./inference.module.css";

type Job = {
  job_id: string;
  status: "queued" | "running" | "completed" | "failed" | "cancelled";
  created_at: string;
  progress_current: number;
  progress_total: number;
  error?: string | null;
  request: { input_path: string; checkpoint_path: string };
  result?: {
    artifact_urls?: Record<string, string>;
    tiles_processed?: number;
  } | null;
};

async function readJson<T>(path: string, init?: RequestInit): Promise<T> {
  const response = await fetch(`${apiBase}${path}`, init);
  if (!response.ok) {
    const body = await response.json().catch(() => ({}));
    throw new Error(body.detail ?? `Research API returned ${response.status}`);
  }
  return response.json() as Promise<T>;
}

export default function InferenceWorkspace() {
  const [jobs, setJobs] = useState<Job[]>([]);
  const [selectedId, setSelectedId] = useState("");
  const [inputPath, setInputPath] = useState("");
  const [checkpointPath, setCheckpointPath] = useState("");
  const [bands, setBands] = useState("");
  const [scales, setScales] = useState("");
  const [tileSize, setTileSize] = useState("512");
  const [overlap, setOverlap] = useState("64");
  const [threshold, setThreshold] = useState("0.5");
  const [device, setDevice] = useState("auto");
  const [submitting, setSubmitting] = useState(false);
  const [loading, setLoading] = useState(true);
  const [error, setError] = useState("");

  const selected = useMemo(
    () => jobs.find((job) => job.job_id === selectedId) ?? null,
    [jobs, selectedId],
  );

  useEffect(() => {
    let alive = true;
    readJson<Job[]>("/inference-jobs")
      .then((rows) => {
        if (alive) {
          setJobs(rows);
          setSelectedId(rows[0]?.job_id ?? "");
        }
      })
      .catch((reason: Error) => {
        if (alive) setError(reason.message);
      })
      .finally(() => {
        if (alive) setLoading(false);
      });
    return () => {
      alive = false;
    };
  }, []);

  useEffect(() => {
    if (
      !selectedId ||
      !selected ||
      !["queued", "running"].includes(selected.status)
    )
      return;
    const update = (job: Job) => {
      setJobs((current) =>
        current.map((item) => (item.job_id === job.job_id ? job : item)),
      );
      if (["completed", "failed", "cancelled"].includes(job.status))
        stream.close();
    };
    const stream = new EventSource(
      `${apiBase}/inference-jobs/${selectedId}/events`,
    );
    stream.onmessage = (event) => {
      try {
        update(JSON.parse(event.data) as Job);
      } catch {
        setError("The job event was not valid JSON.");
      }
    };
    const poll = window.setInterval(() => {
      readJson<Job>(`/inference-jobs/${selectedId}`)
        .then(update)
        .catch((reason: Error) => setError(reason.message));
    }, 3000);
    return () => {
      stream.close();
      window.clearInterval(poll);
    };
  }, [selected, selectedId]);

  async function submit(event: FormEvent<HTMLFormElement>) {
    event.preventDefault();
    setSubmitting(true);
    setError("");
    try {
      const created = await readJson<Job>("/inference-jobs", {
        method: "POST",
        headers: { "Content-Type": "application/json" },
        body: JSON.stringify({
          input_path: inputPath.trim(),
          checkpoint_path: checkpointPath.trim(),
          bands: bands.trim() ? bands.split(",").map(Number) : null,
          scales: scales.trim() ? scales.split(",").map(Number) : null,
          tile_size: Number(tileSize),
          overlap: Number(overlap),
          threshold: Number(threshold),
          device: device === "auto" ? null : device,
        }),
      });
      setJobs((current) => [
        created,
        ...current.filter((job) => job.job_id !== created.job_id),
      ]);
      setSelectedId(created.job_id);
    } catch (reason) {
      setError(
        reason instanceof Error
          ? reason.message
          : "Could not submit inference job.",
      );
    } finally {
      setSubmitting(false);
    }
  }

  async function cancel(jobId: string) {
    setError("");
    try {
      const job = await readJson<Job>(`/inference-jobs/${jobId}/cancel`, {
        method: "POST",
      });
      setJobs((current) =>
        current.map((item) => (item.job_id === job.job_id ? job : item)),
      );
    } catch (reason) {
      setError(
        reason instanceof Error
          ? reason.message
          : "Could not cancel inference job.",
      );
    }
  }

  const progress = selected?.progress_total
    ? Math.round((selected.progress_current / selected.progress_total) * 100)
    : 0;

  return (
    <div className={styles.page}>
      <div className={styles.kicker}>
        <span /> GEOSPATIAL INFERENCE <b>/</b> LOCAL JOBS
      </div>
      <header className={styles.titleRow}>
        <div>
          <h1>Inference workspace</h1>
          <p>
            Run tiled predictions on georeferenced imagery. Outputs retain the
            source CRS, affine transform and nodata mask.
          </p>
        </div>
        <span className={styles.localBadge}>
          <Radio size={13} /> LOCAL PROCESSING
        </span>
      </header>

      <div className={styles.layout}>
        <section className={styles.panel}>
          <div className={styles.panelHeading}>
            <span>NEW INFERENCE RUN</span>
            <Cpu size={16} />
          </div>
          <div className={styles.pathNote}>
            Place inputs under <code>data/raw/</code> or{" "}
            <code>data/processed/</code>. Checkpoints must be under{" "}
            <code>artifacts/checkpoints/</code>. Enter repository-relative
            paths.
          </div>
          <form className={styles.form} onSubmit={submit}>
            <label>
              GEORASTER INPUT
              <input
                required
                value={inputPath}
                onChange={(event) => setInputPath(event.target.value)}
                placeholder="data/raw/imagery/scene.tif"
                autoComplete="off"
              />
            </label>
            <label>
              MODEL CHECKPOINT
              <input
                required
                value={checkpointPath}
                onChange={(event) => setCheckpointPath(event.target.value)}
                placeholder="artifacts/checkpoints/model.pt"
                autoComplete="off"
              />
            </label>
            <div className={styles.fieldsTwo}>
              <label>
                ONE-BASED BANDS
                <input
                  value={bands}
                  onChange={(event) => setBands(event.target.value)}
                  placeholder="Auto · 1,2,3 or 1,2,3,4"
                />
              </label>
              <label>
                PER-BAND SCALE DIVISORS
                <input
                  value={scales}
                  onChange={(event) => setScales(event.target.value)}
                  placeholder="Auto from raster dtypes"
                />
              </label>
            </div>
            <div className={styles.fieldsThree}>
              <label>
                TILE SIZE
                <input
                  type="number"
                  min="32"
                  max="2048"
                  step="32"
                  value={tileSize}
                  onChange={(event) => setTileSize(event.target.value)}
                />
              </label>
              <label>
                OVERLAP
                <input
                  type="number"
                  min="0"
                  max="2047"
                  value={overlap}
                  onChange={(event) => setOverlap(event.target.value)}
                />
              </label>
              <label>
                THRESHOLD
                <input
                  type="number"
                  min="0"
                  max="1"
                  step="0.01"
                  value={threshold}
                  onChange={(event) => setThreshold(event.target.value)}
                />
              </label>
            </div>
            <div className={styles.formBottom}>
              <label className={styles.device}>
                DEVICE
                <select
                  value={device}
                  onChange={(event) => setDevice(event.target.value)}
                >
                  <option value="auto">Automatic</option>
                  <option value="cpu">CPU</option>
                  <option value="mps">Apple MPS</option>
                  <option value="cuda">CUDA</option>
                </select>
              </label>
              <button
                className={styles.submit}
                type="submit"
                disabled={submitting}
              >
                <Play size={14} />
                {submitting ? "QUEUEING…" : "QUEUE INFERENCE"}
              </button>
            </div>
          </form>
          {error && (
            <div className={styles.error}>
              <CircleAlert size={15} />
              {error}
            </div>
          )}
          <div className={styles.integrity}>
            <b>Research constraints</b>
            <span>
              Input and checkpoint paths are restricted to workspace data
              folders. A raster without a CRS remains image-space; this job does
              not create geographic evidence.
            </span>
          </div>
        </section>

        <section className={styles.panel}>
          <div className={styles.panelHeading}>
            <span>JOB QUEUE</span>
            <button
              className={styles.iconButton}
              onClick={() =>
                readJson<Job[]>("/inference-jobs")
                  .then(setJobs)
                  .catch((reason: Error) => setError(reason.message))
              }
              aria-label="Refresh inference jobs"
            >
              <RefreshCw size={14} />
            </button>
          </div>
          {loading ? (
            <div className={styles.empty}>Loading persisted local jobs…</div>
          ) : jobs.length === 0 ? (
            <div className={styles.empty}>
              <Activity size={22} />
              <b>No inference jobs yet.</b>
              <span>
                Queue a raster and model checkpoint to create the first
                prediction.
              </span>
            </div>
          ) : (
            <div className={styles.jobs}>
              {jobs.map((job) => (
                <button
                  type="button"
                  key={job.job_id}
                  className={`${styles.job} ${selectedId === job.job_id ? styles.jobActive : ""}`}
                  onClick={() => setSelectedId(job.job_id)}
                >
                  <span
                    className={`${styles.status} ${styles[`status_${job.status}`]}`}
                  />
                  <span className={styles.jobText}>
                    <b>{job.request.input_path.split(/[\\/]/).at(-1)}</b>
                    <small>
                      {job.job_id.slice(0, 12)} ·{" "}
                      {new Date(job.created_at).toLocaleString()}
                    </small>
                  </span>
                  <em>{job.status.replaceAll("_", " ").toUpperCase()}</em>
                </button>
              ))}
            </div>
          )}
          {selected && (
            <div className={styles.details}>
              <div className={styles.detailHeader}>
                <div>
                  <span>SELECTED JOB</span>
                  <b>{selected.status.toUpperCase()}</b>
                </div>
                {["queued", "running"].includes(selected.status) && (
                  <button
                    className={styles.cancel}
                    onClick={() => cancel(selected.job_id)}
                  >
                    <Ban size={13} /> CANCEL
                  </button>
                )}
              </div>
              {selected.status === "running" ||
              selected.status === "completed" ? (
                <>
                  <div className={styles.progressLabel}>
                    <span>TILES</span>
                    <span>
                      {selected.progress_current} /{" "}
                      {selected.progress_total || "—"}
                    </span>
                  </div>
                  <div className={styles.progress}>
                    <i style={{ width: `${progress}%` }} />
                  </div>
                </>
              ) : null}
              {selected.error && (
                <div className={styles.error}>
                  <CircleAlert size={14} />
                  {selected.error}
                </div>
              )}
              {selected.status === "completed" && (
                <div className={styles.outputs}>
                  <span>
                    OUTPUTS ·{" "}
                    {selected.result?.tiles_processed ??
                      selected.progress_total}{" "}
                    TILES
                  </span>
                  <a
                    href={`${apiBase}/inference-jobs/${selected.job_id}/artifacts/mask`}
                  >
                    <ArrowDownToLine size={14} /> MASK GEOTIFF
                  </a>
                  <a
                    href={`${apiBase}/inference-jobs/${selected.job_id}/artifacts/probability`}
                  >
                    <ArrowDownToLine size={14} /> PROBABILITY GEOTIFF
                  </a>
                  <a
                    href={`${apiBase}/inference-jobs/${selected.job_id}/artifacts/metadata`}
                  >
                    <ArrowDownToLine size={14} /> RUN METADATA
                  </a>
                </div>
              )}
            </div>
          )}
        </section>
      </div>
    </div>
  );
}
