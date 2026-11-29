import { LabViewer } from "@/components/lab-viewer";
import {
  ArrowRight,
  CircleHelp,
  Layers3,
  ScanLine,
  SlidersHorizontal,
  Sparkles,
} from "lucide-react";
import Link from "next/link";

export default function LabPage() {
  return (
    <div className="subpage">
      <div className="eyebrow">
        <span className="eyebrow-line" /> MODEL ANALYSIS{" "}
        <span className="eyebrow-sep">/</span> CONTROLLED COMPARISON
      </div>
      <div className="subpage-title-row">
        <div>
          <span className="section-kicker">SEGMENTATION LAB</span>
          <h1>
            See what the model <em>sees.</em>
          </h1>
          <p className="subpage-lede">
            Inspect acquired RGB imagery alongside its reference mask. Model
            prediction is not yet available.
          </p>
        </div>
        <div className="lab-badge">
          <i /> SOURCE DATA LOADED
        </div>
      </div>
      <section className="lab-empty">
        <div className="lab-tools">
          <div className="lab-tool-active">
            <ScanLine size={16} /> Image comparison
          </div>
          <div className="lab-tool-disabled">
            <Layers3 size={16} /> Overlay controls
          </div>
          <div className="lab-tool-disabled">
            <SlidersHorizontal size={16} /> Threshold
          </div>
          <div className="lab-tool-disabled">
            <CircleHelp size={16} /> Error analysis
          </div>
        </div>
        <LabViewer />
        <div className="lab-foot">
          <span>
            <i /> IMAGE ALIGNMENT <b>512 × 512</b>
          </span>
          <span>
            REFERENCE SOURCE <b>UTEL / PARKSEG12K</b>
          </span>
          <span>
            MODEL OUTPUT <b>NONE</b>
          </span>
        </div>
      </section>
      <section className="lab-method">
        <div className="method-icon">
          <Sparkles size={17} />
        </div>
        <div>
          <span className="section-kicker">CONTROLLED EVALUATION</span>
          <h3>Paired comparisons preserve the experiment.</h3>
          <p>
            RGB and RGB+NIR views use the same sample IDs and spatial
            transforms. Predictions appear only when a completed run artifact is
            recorded.
          </p>
        </div>
        <Link href="/atlas">
          Geographic eligibility <ArrowRight size={14} />
        </Link>
      </section>
    </div>
  );
}
