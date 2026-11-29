"use client";

import {
  Activity,
  ArrowUpRight,
  BookOpen,
  Boxes,
  Database,
  FlaskConical,
  Layers3,
  Map,
  Menu,
  Satellite,
  ScanLine,
  Waypoints,
} from "lucide-react";
import Link from "next/link";
import { usePathname } from "next/navigation";
import { useState } from "react";

const links = [
  { href: "/", label: "Overview", icon: Layers3 },
  { href: "/dataset", label: "Dataset explorer", icon: Database },
  { href: "/lab", label: "Segmentation lab", icon: FlaskConical },
  { href: "/inference", label: "Raster inference", icon: ScanLine },
  { href: "/atlas", label: "City atlas", icon: Map },
];

export function Shell({ children }: { children: React.ReactNode }) {
  const pathname = usePathname();
  const [open, setOpen] = useState(false);
  return (
    <div className="app-shell">
      <aside className={`sidebar ${open ? "sidebar-open" : ""}`}>
        <Link href="/" className="brand" onClick={() => setOpen(false)}>
          <span className="brand-mark">
            <Waypoints size={22} />
          </span>
          <span>
            <strong>ParkSeg</strong>
            <small>BENCHMARK</small>
          </span>
        </Link>
        <div className="workspace-label">
          RESEARCH WORKSPACE <span>LOCAL</span>
        </div>
        <nav>
          {links.map(({ href, label, icon: Icon }) => (
            <Link
              key={href}
              href={href}
              onClick={() => setOpen(false)}
              className={`nav-link ${pathname === href ? "active" : ""}`}
            >
              <Icon size={17} />
              <span>{label}</span>
              {label === "Segmentation lab" && <i className="nav-dot" />}
            </Link>
          ))}
        </nav>
        <div className="side-divider" />
        <div className="side-section-title">RESEARCH</div>
        <Link className="nav-link muted-link" href="/dataset">
          <Boxes size={17} />
          <span>Models & experiments</span>
        </Link>
        <Link className="nav-link muted-link" href="/atlas">
          <Satellite size={17} />
          <span>Geographic protocol</span>
        </Link>
        <div className="sidebar-spacer" />
        <div className="integrity-card">
          <div className="integrity-icon">
            <Activity size={15} />
          </div>
          <div>
            <b>Research integrity</b>
            <p>No benchmark results until real experiments complete.</p>
          </div>
        </div>
        <Link href="/dataset" className="nav-link muted-link">
          <BookOpen size={17} />
          <span>Methodology</span>
          <ArrowUpRight size={13} className="nav-external" />
        </Link>
        <div className="profile">
          <div className="avatar">PS</div>
          <div>
            <b>ParkSeg workspace</b>
            <small>Local research instance</small>
          </div>
        </div>
      </aside>
      {open && (
        <button
          aria-label="Close navigation"
          className="scrim"
          onClick={() => setOpen(false)}
        />
      )}
      <main className="main-area">
        <header className="topbar">
          <button
            aria-label="Open navigation"
            className="mobile-menu"
            onClick={() => setOpen(!open)}
          >
            <Menu size={19} />
          </button>
          <div className="breadcrumbs">
            <span>ParkSeg Benchmark</span>
            <span className="crumb-slash">/</span>
            <b>{links.find((x) => x.href === pathname)?.label ?? "Overview"}</b>
          </div>
          <div className="topbar-right">
            <div className="system-status">
              <i /> <span>LOCAL SYSTEM</span>
            </div>
          </div>
        </header>
        <div className="page-content">{children}</div>
        <footer className="app-footer">
          <span>
            ParkSeg Benchmark <b>·</b> Mapping the spaces between buildings.
          </span>
          <span>Research builds on verified evidence.</span>
        </footer>
      </main>
    </div>
  );
}
