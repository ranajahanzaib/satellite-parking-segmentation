"use client";

import { imageUrl, loadSamples, Sample } from "@/lib/api";
import { ArrowRight, ImageOff, Satellite } from "lucide-react";
import Link from "next/link";
import { useEffect, useState } from "react";

export function LabViewer() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [selected, setSelected] = useState("");
  const [offline, setOffline] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    loadSamples(controller.signal)
      .then((rows) => {
        setSamples(rows);
        setSelected(rows[0]?.sample_id ?? "");
      })
      .catch(() => setOffline(true));
    return () => controller.abort();
  }, []);
  if (offline)
    return (
      <div className="lab-viewport">
        <div className="viewport-grid" />
        <div className="viewport-message">
          <ImageOff size={25} />
          <h2>Local image service is offline.</h2>
          <p>Start FastAPI to inspect acquired imagery and reference masks.</p>
          <code>make api</code>
        </div>
      </div>
    );
  if (!selected)
    return (
      <div className="lab-viewport">
        <div className="viewport-grid" />
        <div className="viewport-message">
          <Satellite size={25} />
          <h2>Waiting for an acquired sample.</h2>
          <p>
            Explore the dataset to download and validate real RGB, NIR and mask
            assets.
          </p>
          <Link href="/dataset" className="button button-primary">
            Dataset explorer <ArrowRight size={14} />
          </Link>
        </div>
      </div>
    );
  return (
    <>
      <div className="lab-sample-select">
        <label htmlFor="sample-select">SAMPLE</label>
        <select
          id="sample-select"
          value={selected}
          onChange={(event) => setSelected(event.target.value)}
        >
          {samples.map((sample) => (
            <option key={sample.sample_id} value={sample.sample_id}>
              {sample.sample_id}
            </option>
          ))}
        </select>
        <span>Prediction artifact: none</span>
      </div>
      <div className="lab-image-pair">
        <figure>
          <img
            src={imageUrl(selected, "rgb")}
            alt={`RGB aerial imagery for ${selected}`}
          />
          <figcaption>
            <b>RGB SOURCE</b>
            <span>512 × 512 · {selected}</span>
          </figcaption>
        </figure>
        <figure>
          <img
            src={imageUrl(selected, "mask")}
            alt={`Reference mask for ${selected}`}
          />
          <figcaption>
            <b>REFERENCE MASK</b>
            <span>Original annotation · no model output</span>
          </figcaption>
        </figure>
      </div>
    </>
  );
}
