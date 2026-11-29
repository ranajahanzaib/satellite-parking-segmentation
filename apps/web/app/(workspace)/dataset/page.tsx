import { LocalDatasetStatus } from "@/components/local-dataset-status";
import { SampleGallery } from "@/components/sample-gallery";
import {
  ArrowUpRight,
  Database,
  Download,
  FileCheck2,
  Info,
  Layers,
  ShieldAlert,
} from "lucide-react";
import Link from "next/link";

export default function DatasetPage() {
  return (
    <div className="subpage">
      <div className="eyebrow">
        <span className="eyebrow-line" /> DATA FOUNDATION{" "}
        <span className="eyebrow-sep">/</span> SOURCE INSPECTION
      </div>
      <div className="subpage-title-row">
        <div>
          <span className="section-kicker">DATASET EXPLORER</span>
          <h1>
            ParkSeg<span className="title-light">12k</span>
          </h1>
          <p className="subpage-lede">
            Inspect the official dataset schema, track acquisition, and validate
            each sample before training.
          </p>
        </div>
        <a
          className="button button-primary"
          href="https://huggingface.co/datasets/UTEL-UIUC/parkseg12k"
          target="_blank"
          rel="noreferrer"
        >
          <ArrowUpRight size={15} /> Open official dataset
        </a>
      </div>
      <div className="dataset-overview">
        <div className="dataset-main">
          <div className="panel-head">
            <div className="panel-icon">
              <Database size={17} />
            </div>
            <div>
              <b>Official source</b>
              <small>UTEL-UIUC / ParkSeg12k</small>
            </div>
            <span className="source-badge">HUGGING FACE</span>
          </div>
          <h2>
            12,617 <span>image–mask pairs</span>
          </h2>
          <p className="dataset-description">
            The public dataset viewer exposes two splits and three image
            columns. The published tiles are 512 × 512 pixels.
          </p>
          <div className="schema-row">
            <div>
              <span>RGB imagery</span>
              <b>rgb</b>
              <small>3 channel image</small>
            </div>
            <div>
              <span>Near infrared</span>
              <b>nir</b>
              <small>1 image channel</small>
            </div>
            <div>
              <span>Segmentation target</span>
              <b>mask</b>
              <small>Binary values 0 / 255 in local samples</small>
            </div>
          </div>
          <div className="notice-box">
            <Info size={16} />
            <p>
              The public schema exposes <code>mask</code>, <code>rgb</code> and{" "}
              <code>nir</code>. It does not expose city IDs or coordinates.
              These fields remain null until verified records are imported.
            </p>
          </div>
          <div className="source-splits">
            <div className="split-title">
              UPSTREAM SPLITS <span>source metadata retained</span>
            </div>
            <div className="split-row">
              <span>
                <i /> train
              </span>
              <b>11.4k rows</b>
              <span className="split-bar">
                <i style={{ width: "90%" }} />
              </span>
            </div>
            <div className="split-row">
              <span>
                <i /> test
              </span>
              <b>~1.2k rows</b>
              <span className="split-bar">
                <i style={{ width: "10%" }} />
              </span>
            </div>
            <small className="source-note">
              Split proportions from the upstream repository description. Exact
              counts come from the dataset at acquisition.
            </small>
          </div>
        </div>
        <aside className="dataset-side">
          <div className="side-panel">
            <div className="side-panel-kicker">LOCAL ACQUISITION</div>
            <div className="acquisition-icon">
              <Download size={18} />
            </div>
            <LocalDatasetStatus />
            <div className="command-box">
              <span>$</span> parkseg data download --limit 32
            </div>
            <div className="command-box">
              <span>$</span> parkseg data prepare --split train
            </div>
            <div className="side-divider" />
            <div className="ready-row">
              <FileCheck2 size={15} />
              <span>Resumable Hub source cache</span>
              <b>READY</b>
            </div>
            <div className="ready-row">
              <Layers size={15} />
              <span>Validated Parquet manifest · 8 rows</span>
              <b>READY</b>
            </div>
            <Link href="/lab" className="button button-outline full-button">
              Open segmentation lab <ArrowUpRight size={14} />
            </Link>
          </div>
          <div className="warning-panel">
            <ShieldAlert size={17} />
            <div>
              <b>Geography remains blocked</b>
              <p>
                No city assignment is inferred from image appearance or row
                order.
              </p>
              <Link href="/atlas">
                Review metadata status <ArrowUpRight size={12} />
              </Link>
            </div>
          </div>
        </aside>
      </div>
      <section className="sample-gallery-section">
        <div className="gallery-heading">
          <div>
            <span className="section-kicker">ACQUIRED SOURCE TILES</span>
            <h2>Local sample inspection</h2>
          </div>
          <span className="gallery-count">MANIFEST-BACKED SAMPLES</span>
        </div>
        <SampleGallery />
      </section>
      <div className="source-citation">
        <span>DATASET CITATION</span>
        <p>
          Qiam, S., Devunuri, S. & Lehe, L. J.{" "}
          <i>
            A Pipeline and NIR-Enhanced Dataset for Parking Lot Segmentation.
          </i>{" "}
          WACV 2025.
        </p>
        <a
          href="https://arxiv.org/abs/2412.13179"
          target="_blank"
          rel="noreferrer"
        >
          Paper <ArrowUpRight size={12} />
        </a>
      </div>
    </div>
  );
}
