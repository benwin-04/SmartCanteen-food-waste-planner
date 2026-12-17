import React, { useMemo, useState } from "react";
import { ArrowRight, Search } from "lucide-react";
import { Loading, Metric, PageTitle, Panel } from "../components/ui.jsx";
import CostPanel from "../components/CostPanel.jsx";
import OutletSelect from "../components/OutletSelect.jsx";
import { Sparkline } from "../components/svg.jsx";
import { useOutlet } from "../lib/outlet.js";
import { useApp } from "../lib/store.jsx";
import { criticalRatio, unitCosts } from "../lib/decision.js";
import { n0, n1, n2, pct } from "../lib/format.js";

export default function Menu({ go }) {
  const { centers, center, series, error, pickOutlet } = useOutlet();
  const { costs, setSel } = useApp();
  const [q, setQ] = useState("");
  const [sort, setSort] = useState({ key: "a8", dir: -1 });

  const rows = useMemo(() => {
    if (!series) return [];
    return series.meals.map((m) => {
      const { cu, co, unitCost } = unitCosts(m.cp, m.bp, costs);
      const last = [...m.h].reverse().find((v) => v != null);
      const prev = m.h.slice(-9, -1).filter((v) => v != null);
      const avgPrev = prev.length ? prev.reduce((a, b) => a + b, 0) / prev.length : null;
      return { ...m, unitCost, cu, co, cr: criticalRatio(cu, co), last, disc: 1 - m.cp / m.bp, trend: avgPrev ? last / avgPrev - 1 : null };
    });
  }, [series, costs]);

  const shown = useMemo(() => {
    const f = rows.filter((r) => !q || String(r.m).includes(q.trim()));
    return [...f].sort((a, b) => ((a[sort.key] ?? -1e9) - (b[sort.key] ?? -1e9)) * sort.dir);
  }, [rows, q, sort]);

  if (error || !centers || !series) return <><PageTitle kicker="CATALOGUE" title="Menu & cost matrix" /><Loading error={error} /></>;

  const th = (key, label, num = true) => (
    <th className={"sortable" + (num ? " num" : "")} onClick={() => setSort((s) => ({ key, dir: s.key === key ? -s.dir : -1 }))} aria-sort={sort.key === key ? (sort.dir < 0 ? "descending" : "ascending") : "none"}>
      {label}{sort.key === key ? (sort.dir < 0 ? " ▾" : " ▴") : ""}
    </th>
  );
  const total = rows.reduce((a, r) => a + (r.a8 || 0), 0);
  const onPromo = rows.filter((r) => r.pr).length;

  return (
    <>
      <PageTitle kicker="CATALOGUE" title="Menu & cost matrix" sub="The items each outlet sells, with the price and cost matrix the planner uses. Pick an item to plan its next week." />
      <div className="grid4">
        <Metric label="Menu items in outlet" value={n0(rows.length)} sub={`Outlet ${center}`} />
        <Metric label="Units / week" value={n0(total)} sub="Average of the last 8 weeks" />
        <Metric label="On promotion last week" value={n0(onPromo)} sub="Promotion e-mail sent" />
        <Metric label="Avg menu price" value={n0(rows.reduce((a, r) => a + r.bp, 0) / rows.length)} sub="Base price per portion" />
      </div>
      <CostPanel />
      <div>
        <Panel title="Menu" sub="Click a column to sort. Prices and demand are the real values of the latest week in the data."
          actions={
            <div style={{ display: "flex", gap: 8, alignItems: "end", flexWrap: "wrap" }}>
              <OutletSelect centers={centers} center={center} onChange={pickOutlet} />
              <label className="field"><span>Find item</span>
                <span style={{ position: "relative", display: "block" }}>
                  <Search size={14} style={{ position: "absolute", left: 9, top: 11, color: "#8a9a92" }} />
                  <input className="search-input" style={{ paddingLeft: 28, width: 120 }} placeholder="item #" value={q} onChange={(e) => setQ(e.target.value)} inputMode="numeric" />
                </span>
              </label>
            </div>}>
          <div className="table-wrap table-scroll">
            <table>
              <thead>
                <tr>
                  {th("m", "Item", false)}{th("bp", "Base price")}{th("cp", "Price now")}{th("a8", "Avg units/wk")}{th("last", "Last week")}
                  <th>52-wk trend</th>{th("unitCost", "Unit cost")}{th("cu", "Short costs")}{th("co", "Left-over costs")}{th("cr", "Stock to")}<th />
                </tr>
              </thead>
              <tbody>
                {shown.map((r) => (
                  <tr key={r.m}>
                    <td><b>Item {r.m}</b>{r.pr ? <> <span className="pill amber">promo</span></> : null}{r.ft ? <> <span className="pill">featured</span></> : null}</td>
                    <td className="num">{n2(r.bp)}</td>
                    <td className="num">{n2(r.cp)}{r.disc > 0.02 && <span className="pill grey" style={{ marginLeft: 6 }}>−{Math.round(r.disc * 100)}%</span>}</td>
                    <td className="num">{n0(r.a8)}</td>
                    <td className="num">{n0(r.last)} {r.trend != null && <small style={{ color: r.trend >= 0 ? "#176b4b" : "#c0564a" }}>{r.trend >= 0 ? "▲" : "▼"}{Math.abs(r.trend * 100).toFixed(0)}%</small>}</td>
                    <td><Sparkline values={r.h} /></td>
                    <td className="num">{n1(r.unitCost)}</td>
                    <td className="num">{n1(r.cu)}</td>
                    <td className="num">{n1(r.co)}</td>
                    <td className="num">P{Math.round(r.cr * 100)}</td>
                    <td><button className="btn small" onClick={() => { setSel((s) => ({ ...s, meal: r.m })); go("predict"); }}>Plan <ArrowRight size={13} /></button></td>
                  </tr>
                ))}
              </tbody>
            </table>
          </div>
          <p className="footnote">{shown.length} of {rows.length} items · "Short costs" = lost margin + shortage penalty per portion not served; "Left-over costs" = unit cost minus salvage; "Stock to" = percentile of demand the plan covers ({pct(0.5, 0)} would be the median).</p>
        </Panel>
      </div>
    </>
  );
}
