"use client";

import { apiBase } from "@/lib/api";
import { useEffect, useState } from "react";

export function LocalDatasetStatus() {
  const [count, setCount] = useState<number | null | undefined>();
  useEffect(() => {
    const controller = new AbortController();
    fetch(`${apiBase}/datasets`, { signal: controller.signal })
      .then((response) => response.json())
      .then((rows) => setCount(rows[0]?.local_sample_count ?? null))
      .catch(() => setCount(null));
    return () => controller.abort();
  }, []);
  if (count === undefined)
    return (
      <>
        <h3>Checking local manifest…</h3>
        <p>The dataset status is read from the local research API.</p>
      </>
    );
  if (count === null)
    return (
      <>
        <h3>Local API unavailable.</h3>
        <p>
          Start <code>make api</code> to verify whether samples are acquired.
        </p>
      </>
    );
  if (count === 0)
    return (
      <>
        <h3>No samples acquired yet.</h3>
        <p>
          Download a bounded subset from the official source, then build its
          local manifest.
        </p>
      </>
    );
  return (
    <>
      <h3>{count} source tiles acquired.</h3>
      <p>
        Official imagery cached locally for sample inspection. A smoke run is
        separate from benchmark evaluation.
      </p>
    </>
  );
}
