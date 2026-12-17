import React from "react";
import { C } from "../lib/colors.js";
import { n1 } from "../lib/format.js";

export function Sparkline({ values, w = 96, h = 26 }) {
  const v = values.map((x) => (x == null ? null : x));
  const nums = v.filter((x) => x != null);
  if (nums.length < 2) return null;
  const lo = Math.min(...nums), hi = Math.max(...nums), span = hi - lo || 1;
  const pts = v.map((x, i) => (x == null ? null : [(i / (v.length - 1)) * w, h - 2 - ((x - lo) / span) * (h - 4)])).filter(Boolean);
  return (
    <svg width={w} height={h} viewBox={`0 0 ${w} ${h}`} aria-hidden="true">
      <polyline points={pts.map((p) => p.join(",")).join(" ")} fill="none" stroke={C.green} strokeWidth="1.6" strokeLinejoin="round" />
      <circle cx={pts[pts.length - 1][0]} cy={pts[pts.length - 1][1]} r="2.2" fill={C.green} />
    </svg>
  );
}

/** Weekday x meal heat-map built from plain HTML (no chart library needed). */
export function Heatmap({ rows, cols, cells, unit = "kg" }) {
  const vals = Object.values(cells).filter((v) => v != null);
  const lo = Math.min(...vals), hi = Math.max(...vals), span = hi - lo || 1;
  return (
    <div className="heatmap" style={{ gridTemplateColumns: `90px repeat(${cols.length}, 1fr)` }} role="table">
      <span />
      {cols.map((c) => <b key={c}>{c}</b>)}
      {rows.map((r) => (
        <React.Fragment key={r}>
          <b className="rowlabel">{r}</b>
          {cols.map((c) => {
            const v = cells[r + "|" + c];
            const t = v == null ? 0 : (v - lo) / span;
            return (
              <span key={c} title={`${r} · ${c}: ${n1(v)} ${unit}`} style={{ background: `rgba(23,107,75,${0.08 + t * 0.55})`, color: t > 0.6 ? "#fff" : "#1c3a2f" }}>
                {v == null ? "–" : n1(v)}
              </span>
            );
          })}
        </React.Fragment>
      ))}
    </div>
  );
}
