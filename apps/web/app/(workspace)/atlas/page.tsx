import {
  ArrowRight,
  CircleAlert,
  FileCheck2,
  MapPinned,
  ShieldCheck,
} from "lucide-react";
import Link from "next/link";

export default function AtlasPage() {
  return (
    <div className="subpage">
      <div className="eyebrow">
        <span className="eyebrow-line" /> SPATIAL GENERALIZATION{" "}
        <span className="eyebrow-sep">/</span> GEOGRAPHIC EVALUATION
      </div>
      <div className="subpage-title-row">
        <div>
          <span className="section-kicker">CITY ATLAS</span>
          <h1>
            Geography is <em>evidence.</em>
          </h1>
          <p className="subpage-lede">
            A city-level benchmark requires source-backed assignments, frozen
            splits and a passing leakage audit.
          </p>
        </div>
        <div className="blocked-badge">
          <CircleAlert size={14} /> GEOGRAPHIC EVALUATION BLOCKED
        </div>
      </div>
      <div className="atlas-layout">
        <section className="atlas-map">
          <div className="map-header">
            <span>
              <MapPinned size={15} /> GEOGRAPHIC COVERAGE
            </span>
            <span>VERIFIED FEATURES: 0</span>
          </div>
          <div className="map-empty">
            <div className="map-grid-lines" />
            <div className="map-state">
              <div className="map-state-icon">
                <MapPinned size={23} />
              </div>
              <span className="section-kicker">NO VERIFIED GEOMETRIES</span>
              <h2>Atlas awaits source evidence.</h2>
              <p>
                ParkSeg12k’s public schema does not contain city IDs,
                coordinates or bounding boxes. No city map can be drawn
                responsibly from the available metadata.
              </p>
            </div>
            <div className="map-scale">
              <span>0</span>
              <i />
              <span>NO SPATIAL EXTENT</span>
            </div>
          </div>
          <div className="map-legend">
            <span>
              <i className="legend-train" /> TRAIN CITY
            </span>
            <span>
              <i className="legend-validation" /> VALIDATION CITY
            </span>
            <span>
            <i className="legend-test" /> TEST CITY
            </span>
          </div>
        </section>
        <aside className="protocol-panel">
          <div className="section-kicker">ELIGIBILITY CHECKLIST</div>
          <h3>Before a city becomes a test.</h3>
          <div className="protocol-step">
            <span className="step-number">01</span>
            <div>
              <b>Verified city assignment</b>
              <p>
                Stable sample ID or checksum linked to an authoritative record.
              </p>
              <span className="check-state blocked">BLOCKED · UNAVAILABLE</span>
            </div>
          </div>
          <div className="protocol-step">
            <span className="step-number">02</span>
            <div>
              <b>Frozen city-level split</b>
              <p>
                70 / 15 / 15 target allocation by city, with group balancing.
              </p>
              <span className="check-state pending">PENDING · METADATA</span>
            </div>
          </div>
          <div className="protocol-step">
            <span className="step-number">03</span>
            <div>
              <b>Spatial leakage audit</b>
              <p>
                No city, sample, duplicate or overlapping footprint crosses
                partitions.
              </p>
              <span className="check-state pending">PENDING · MANIFEST</span>
            </div>
          </div>
          <div className="protocol-step">
            <span className="step-number">04</span>
            <div>
              <b>Independent annotation</b>
              <p>
                Reviewed, frozen labels not derived from the UTEL reference
                pipeline.
              </p>
              <span className="check-state pending">PENDING · COLLECTION</span>
            </div>
          </div>
          <div className="protocol-notice">
            <ShieldCheck size={15} />
            <p>
              Track A (official split reproduction) is separate from geographic
              Track B. The 15cities polygons are contextual reference data,
              never independent ground truth.
            </p>
          </div>
          <Link href="/dataset" className="button button-outline full-button">
            Review dataset metadata <ArrowRight size={14} />
          </Link>
        </aside>
      </div>
      <div className="atlas-note">
        <FileCheck2 size={16} />
        <div>
          <b>Machine-readable audits fail closed.</b>
          <span>
            {" "}
            Missing or conflicting evidence prevents geographic benchmark
            registration.
          </span>
        </div>
      </div>
    </div>
  );
}
