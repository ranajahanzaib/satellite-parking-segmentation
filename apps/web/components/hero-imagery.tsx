"use client";

import { imageUrl, loadSamples, Sample } from "@/lib/api";
import { ImageOff, Satellite } from "lucide-react";
import { useEffect, useState } from "react";
import styles from "./hero-imagery.module.css";

type Overlay = "mask" | "nir";

export function HeroImagery() {
  const [samples, setSamples] = useState<Sample[]>([]);
  const [selected, setSelected] = useState("");
  const [overlay, setOverlay] = useState<Overlay>("mask");
  const [divider, setDivider] = useState(54);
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

  if (offline || !selected) {
    return (
      <div className={`${styles.card} ${styles.empty}`} aria-live="polite">
        <div className={styles.header}>
          <span>OBSERVED SAMPLE</span>
          <span>{offline ? "API OFFLINE" : "NO LOCAL DATA"}</span>
        </div>
        <div className={styles.emptyMessage}>
          {offline ? <ImageOff size={22} /> : <Satellite size={22} />}
          <b>
            {offline
              ? "Image service unavailable"
              : "Acquire a local sample to view imagery"}
          </b>
          <span>
            {offline
              ? "Start the API to load source imagery."
              : "This view does not substitute synthetic imagery for research data."}
          </span>
          <code>
            {offline ? "make api" : "uv run parkseg data download --limit 8"}
          </code>
        </div>
        <div className={styles.footer}>
          <span>RGB / NIR / REFERENCE</span>
          <span>NO GENERATED TILE</span>
        </div>
      </div>
    );
  }

  return (
    <section
      className={styles.card}
      aria-label="Interactive source imagery comparison"
    >
      <div className={styles.header}>
        <span>ACQUIRED PARKSEG12K SAMPLE</span>
        <label className={styles.samplePicker}>
          <span className={styles.visuallyHidden}>Select source sample</span>
          <select
            value={selected}
            onChange={(event) => setSelected(event.target.value)}
          >
            {samples.map((sample) => (
              <option key={sample.sample_id} value={sample.sample_id}>
                {sample.sample_id}
              </option>
            ))}
          </select>
        </label>
      </div>
      <div className={styles.comparison}>
        <img
          className={styles.rgb}
          src={imageUrl(selected, "rgb")}
          alt={`ParkSeg12k RGB source sample ${selected}`}
        />
        <img
          className={styles.overlay}
          src={imageUrl(selected, overlay)}
          alt={
            overlay === "mask"
              ? `Original reference mask for ${selected}`
              : `Near-infrared image for ${selected}`
          }
          style={{ clipPath: `inset(0 ${100 - divider}% 0 0)` }}
        />
        <div
          className={styles.divider}
          style={{ left: `${divider}%` }}
          aria-hidden="true"
        >
          <span />
        </div>
        <span className={`${styles.tag} ${styles.rgbTag}`}>RGB SOURCE</span>
        <span className={`${styles.tag} ${styles.overlayTag}`}>
          {overlay === "mask" ? "REFERENCE MASK" : "NIR SOURCE"}
        </span>
        <input
          className={styles.range}
          type="range"
          min="0"
          max="100"
          value={divider}
          onChange={(event) => setDivider(Number(event.target.value))}
          aria-label="Move comparison divider"
        />
      </div>
      <div className={styles.footer}>
        <span>{selected} · 512 × 512</span>
        <div className={styles.modes} aria-label="Comparison layer">
          <button
            type="button"
            className={overlay === "mask" ? styles.active : ""}
            onClick={() => setOverlay("mask")}
          >
            MASK
          </button>
          <button
            type="button"
            className={overlay === "nir" ? styles.active : ""}
            onClick={() => setOverlay("nir")}
          >
            NIR
          </button>
        </div>
      </div>
    </section>
  );
}
