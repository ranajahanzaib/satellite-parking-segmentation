"use client";

import { apiBase } from "@/lib/api";
import { ArrowUpRight, FileSearch } from "lucide-react";
import { useEffect, useState } from "react";

type State = {
  samples: number | null;
  smokeRuns: number;
  developmentRuns: number;
  benchmarkRuns: number;
  otherRuns: number;
  online: boolean;
};

export function WorkspaceStatus() {
  const [state, setState] = useState<State>({
    samples: null,
    smokeRuns: 0,
    developmentRuns: 0,
    benchmarkRuns: 0,
    otherRuns: 0,
    online: false,
  });
  useEffect(() => {
    const controller = new AbortController();
    Promise.all([
      fetch(`${apiBase}/datasets`, { signal: controller.signal }).then(
        (response) => response.json(),
      ),
      fetch(`${apiBase}/experiments`, { signal: controller.signal }).then(
        (response) => response.json(),
      ),
    ])
      .then(([datasets, experiments]) => {
        const completed = experiments.filter(
          (run: { status?: string }) => run.status === "completed",
        );
        const smokeRuns = completed.filter(
          (run: { kind?: string }) => run.kind === "smoke",
        ).length;
        const developmentRuns = completed.filter(
          (run: { kind?: string }) => run.kind === "development_experiment",
        ).length;
        const benchmarkRuns = completed.filter(
          (run: { kind?: string; benchmark_eligible?: boolean }) =>
            run.kind === "benchmark" && run.benchmark_eligible === true,
        ).length;
        setState({
          samples: datasets[0]?.local_sample_count ?? null,
          smokeRuns,
          developmentRuns,
          benchmarkRuns,
          otherRuns:
            completed.length - smokeRuns - developmentRuns - benchmarkRuns,
          online: true,
        });
      })
      .catch(() =>
        setState({
          samples: null,
          smokeRuns: 0,
          developmentRuns: 0,
          benchmarkRuns: 0,
          otherRuns: 0,
          online: false,
        }),
      );
    return () => controller.abort();
  }, []);
  const sampleValue = !state.online
    ? "API unavailable"
    : state.samples === null
      ? "Not acquired"
      : `${state.samples} local samples`;
  const sampleNote = !state.online
    ? "Start the local API to inspect data"
    : state.samples === null
      ? "Download a bounded real subset"
      : "Official imagery · manifest-backed";
  const recordedRuns =
    state.smokeRuns +
    state.developmentRuns +
    state.benchmarkRuns +
    state.otherRuns;
  const runValue = !state.online
    ? "—"
    : recordedRuns
      ? `${recordedRuns} completed run${recordedRuns === 1 ? "" : "s"}`
      : "—";
  const runNote = state.benchmarkRuns
    ? `${state.benchmarkRuns} benchmark-eligible · geography remains separate`
    : recordedRuns
      ? `${state.smokeRuns} smoke · ${state.developmentRuns} development · ${state.otherRuns} other · excluded from benchmark`
      : "No completed runs recorded";
  return (
    <div className="status-cells">
      <div className="status-cell">
        <div className="status-label">REFERENCE DATASET</div>
        <div className="status-value">
          ParkSeg12k{" "}
          <span className="status-mark external">
            <ArrowUpRight size={13} />
          </span>
        </div>
        <small>Official source · RGB / NIR / mask</small>
      </div>
      <div className="status-cell">
        <div className="status-label">LOCAL DATA</div>
        <div className="status-value">{sampleValue}</div>
        <small>{sampleNote}</small>
      </div>
      <div className="status-cell">
        <div className="status-label">GEOGRAPHIC EVALUATION</div>
        <div className="status-value">
          Unavailable{" "}
          <span className="state-pill state-warn">METADATA REQUIRED</span>
        </div>
        <small>City assignments are not in public schema</small>
      </div>
      <div className="status-cell">
        <div className="status-label">COMPLETED EXPERIMENTS</div>
        <div className="status-value">
          {runValue}
          <span className="status-mark">
            <FileSearch size={15} />
          </span>
        </div>
        <small>{runNote}</small>
      </div>
    </div>
  );
}
