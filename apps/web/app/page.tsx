import { HeroImagery } from "@/components/hero-imagery";
import { WorkspaceStatus } from "@/components/workspace-status";
import {
  ArrowDownRight,
  ArrowRight,
  ArrowUpRight,
  CircleDot,
  Database,
  FlaskConical,
  MapPinned,
  ScanLine,
  ShieldCheck,
} from "lucide-react";
import Link from "next/link";

const stages = [
  {
    number: "01",
    title: "Acquire",
    body: "Retrieve the official RGB, NIR and mask triplets. Preserve the source split and revision.",
    icon: Database,
    state: "READY TO BEGIN",
    href: "/dataset",
  },
  {
    number: "02",
    title: "Validate",
    body: "Check paired imagery, mask encoding, duplicates and provenance before an experiment.",
    icon: ShieldCheck,
    state: "AWAITING DATA",
    href: "/dataset",
  },
  {
    number: "03",
    title: "Generalize",
    body: "Run controlled comparisons, then test only on cities verified as unseen.",
    icon: MapPinned,
    state: "GEOGRAPHY BLOCKED",
    href: "/atlas",
  },
];

export default function Home() {
  return (
    <>
      <div className="eyebrow">
        <span className="eyebrow-line" /> EARTH OBSERVATION{" "}
        <span className="eyebrow-sep">/</span> RESEARCH PLATFORM{" "}
        <span className="eyebrow-index">PLATFORM 01.0</span>
      </div>
      <section className="hero-grid">
        <div className="hero-copy">
          <div className="hero-kicker">
            <CircleDot size={12} /> OPEN COMPUTER VISION BENCHMARK
          </div>
          <h1>
            Mapping the spaces <em>between</em> buildings.
          </h1>
          <p className="hero-lede">
            A reproducible research platform to understand how parking lot
            segmentation holds up in cities a model has never seen.
          </p>
          <div className="hero-actions">
            <Link href="/lab" className="button button-primary">
              <ScanLine size={16} /> Open segmentation lab{" "}
              <ArrowRight size={15} />
            </Link>
            <Link href="/dataset" className="button button-quiet">
              Explore dataset <ArrowUpRight size={14} />
            </Link>
          </div>
          <div className="hero-proof">
            <span className="proof-icon">
              <ShieldCheck size={14} />
            </span>
            <span>Evidence first</span>
            <i />
            <span>No invented metrics</span>
            <i />
            <span>Geography-aware</span>
          </div>
        </div>
        <HeroImagery />
      </section>
      <section className="status-strip">
        <div className="strip-heading">
          <span>BENCHMARK STATUS</span>
          <span className="live-tag">
            <i /> CURRENT STATE
          </span>
        </div>
        <WorkspaceStatus />
      </section>
      <section className="research-section">
        <div className="section-heading">
          <div>
            <span className="section-kicker">A TRACEABLE RESEARCH PATH</span>
            <h2>From image tile to evidence.</h2>
          </div>
          <p>
            Each stage leaves a record. A geographic benchmark stays blocked
            until source evidence supports it.
          </p>
        </div>
        <div className="stage-grid">
          {stages.map(({ number, title, body, icon: Icon, state, href }) => (
            <Link href={href} className="stage-card" key={number}>
              <div className="stage-top">
                <span>
                  {number} <ArrowDownRight size={13} />
                </span>
                <Icon size={18} />
              </div>
              <h3>{title}</h3>
              <p>{body}</p>
              <div className="stage-state">
                <i
                  className={state === "READY TO BEGIN" ? "state-ready" : ""}
                />
                {state}
                <ArrowRight size={14} />
              </div>
            </Link>
          ))}
        </div>
      </section>
      <section className="question-band">
        <div className="question-icon">
          <FlaskConical size={20} />
        </div>
        <div>
          <span className="section-kicker">THE RESEARCH QUESTION</span>
          <h2>How well does a model travel?</h2>
          <p>
            Can it recognize parking surfaces in urban environments held out
            from every stage of training?
          </p>
        </div>
        <Link href="/atlas" className="question-link">
          Read geographic protocol <ArrowRight size={15} />
        </Link>
      </section>
    </>
  );
}
