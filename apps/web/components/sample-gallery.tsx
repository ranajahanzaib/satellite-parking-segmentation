"use client";

import { imageUrl, loadSamples, Sample } from "@/lib/api";
import { ImageOff, Satellite } from "lucide-react";
import { useEffect, useState } from "react";

export function SampleGallery() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [error, setError] = useState(false);
  useEffect(() => {
    const controller = new AbortController();
    loadSamples(controller.signal)
      .then(setSamples)
      .catch(() => setError(true));
    return () => controller.abort();
  }, []);
  if (error)
    return (
      <div className="gallery-empty">
        <ImageOff size={17} />
        <span>Start the API to browse acquired local image assets.</span>
        <code>make api</code>
      </div>
    );
  if (samples.length === 0)
    return (
      <div className="gallery-empty">
        <Satellite size={17} />
        <span>Loading validated sample manifest…</span>
      </div>
    );
  return (
    <div className="sample-gallery">
      {samples.map((sample) => (
        <article className="sample-card" key={sample.sample_id}>
          <div className="sample-images">
            <figure>
              <img
                src={imageUrl(sample.sample_id, "rgb")}
                alt={`RGB aerial image for ${sample.sample_id}`}
              />
              <figcaption>RGB</figcaption>
            </figure>
            <figure>
              <img
                src={imageUrl(sample.sample_id, "mask")}
                alt={`Reference parking mask for ${sample.sample_id}`}
              />
              <figcaption>REFERENCE MASK</figcaption>
            </figure>
          </div>
          <div className="sample-meta">
            <b>{sample.sample_id}</b>
            <span>
              {sample.width} × {sample.height} · {sample.source_split}
            </span>
          </div>
          <div className="sample-tags">
            <span>
              {(sample.foreground_coverage * 100).toFixed(1)}% labeled pixels
            </span>
            <span>
              {sample.rgb_nir_aligned_by_dimensions
                ? "RGB/NIR dimensions match"
                : "RGB/NIR dimensions differ"}
            </span>
            <span>Geography unavailable</span>
          </div>
        </article>
      ))}
    </div>
  );
}
