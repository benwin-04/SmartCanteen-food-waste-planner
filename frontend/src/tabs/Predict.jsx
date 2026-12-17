import React, { useMemo, useState } from "react";
import { Download, FileText, RotateCcw } from "lucide-react";
import { Field, Loading, Notice, PageTitle, Panel, Segmented, Toggle } from "../components/ui.jsx";
import CostPanel from "../components/CostPanel.jsx";
import OutletSelect from "../components/OutletSelect.jsx";
import { ForecastChart } from "../components/lazyCharts.jsx";
import { useOutlet } from "../lib/outlet.js";
import { useApp } from "../lib/store.jsx";
import { useData } from "../lib/data.js";
import { buildPlan, PLAN_COLUMNS, scenarioLabel } from "../lib/plan.js";
import { saveCSV } from "../lib/csv.js";
import { makePDF } from "../lib/pdf.js";
import { n0, n1, pct } from "../lib/format.js";

export default function Predict() {
  const { centers, center, series, error, pickOutlet } = useOutlet();
  const cal = useData("calibration.json");
  const meta = useData("meta.json");
  const model = useData("model.json");
  const { costs, scenario, setScenario, overrides, setOverride, clearOverrides, sel, setSel } = useApp();
  const [busy, setBusy] = useState(false);

  const plan = useMemo(() => (series && cal.data ? buildPlan(series, cal.data, scenario, costs, overrides) : []), [series, cal.data, scenario, costs, overrides]);
  const err = error || cal.error || meta.error;
  if (err || !centers || !series || !cal.data || !meta.data) return <><PageTitle kicker="FORECAST" title="Predict next week" /><Loading error={err} /></>;

  const nextWeek = meta.data.demand.next_week;
  const row = plan.find((r) => r.meal.m === sel.meal) || plan[0];
  const edited = plan.filter((r) => r.override != null);
  const totals = {
    rec: plan.reduce((a, r) => a + r.qty, 0),
    fin: plan.reduce((a, r) => a + r.finalQty, 0),
    cost: plan.reduce((a, r) => a + r.cost, 0),
  };
  const vsLast = row.last ? row.p50 / row.last - 1 : null;

  const edit = (r, patch) => {
    const next = { ...(overrides[r.key] || {}), ...patch };
    const empty = (next.qty === "" || next.qty == null) && !next.reason;
    setOverride(r.key, empty ? null : next);
  };

  const csv = () => saveCSV(`prep_plan_outlet${center}_week${nextWeek}.csv`, plan, PLAN_COLUMNS(nextWeek, center, scenario));
  const pdf = async () => {
    setBusy(true);
    try {
      const m = model.data;
      const g = m?.metrics.find((x) => x.model.startsWith("Gradient"));
      const best = m ? Math.min(...m.metrics.filter((x) => !x.model.startsWith("Gradient") && !x.model.startsWith("Poisson")).map((x) => x.wape)) : null;
      await makePDF({
        title: `Preparation plan – outlet ${center}, week ${nextWeek}`,
        subtitle: `Generated ${new Date().toLocaleString("en-GB")} · horizon: 1 week ahead · scenario: ${scenarioLabel(scenario)}`,
        filename: `prep_plan_outlet${center}_week${nextWeek}.pdf`,
        blocks: [
          { type: "h", text: "Summary" },
          { type: "p", text: `${plan.length} menu items. Model-recommended total: ${n0(totals.rec)} units. Planned total after manager overrides: ${n0(totals.fin)} units (${edited.length} item(s) overridden). Expected cost of the plan (left-over + lost sales): Rs ${n0(totals.cost)}.` },
          { type: "h", text: "Assumptions (declared costs, horizon and data)" },
          { type: "p", text: `Unit cost = ${Math.round(costs.costRatio * 100)}% of menu price; salvage = ${Math.round(costs.salvageRatio * 100)}% of unit cost; shortage penalty = ${Math.round(costs.penaltyRatio * 100)}% of price; safety cap = ${costs.capMult.toFixed(1)} x the busiest week of the last year. Each quantity is the demand percentile where the cost of one unit short balances the cost of one unit left over (newsvendor rule). Costs are assumptions, not measured accounting data.` },
          { type: "p", text: `Model: gradient-boosted trees trained on the real Kaggle Food Demand Forecasting data (weekly orders, ${n0(meta.data.demand.rows)} records). ${g ? `On 7 unseen weeks it was off by ${pct(g.wape)} (best simple rule: ${pct(best)}) and its P10-P90 range contained ${pct(m.intervals.coverage)} of actual orders (target 80%).` : ""} Weekly orders are used as demand: the data has no sold-out information, so true demand may be higher.` },
          { type: "h", text: "Plan" },
          { type: "table", head: ["Item", "Last wk", "Forecast", "P10-P90", "Recommended", "Final qty", "Note", "Exp. left", "Exp. short", "Exp. cost (Rs)"],
            body: plan.map((r) => [r.meal.m, n0(r.last), n0(r.p50), `${n0(r.p10)}-${n0(r.p90)}`, n0(r.qty), n0(r.finalQty),
              [r.capped ? "capped by safety limit" : "", r.override != null ? `override${r.reason ? ": " + r.reason : ""}` : ""].filter(Boolean).join("; "),
              n1(r.left), n1(r.short), n0(r.cost)]) },
        ],
      });
    } finally {
      setBusy(false);
    }
  };

  return (
    <>
      <PageTitle kicker="FORECAST & DECISION" title={`Predict week ${nextWeek}`} sub="Pick an outlet, set what is planned for next week, and get a preparation quantity for every menu item with its uncertainty.">
        <button className="btn" onClick={csv}><Download size={15} /> CSV</button>
        <button className="btn primary" onClick={pdf} disabled={busy}><FileText size={15} /> {busy ? "Building…" : "PDF plan"}</button>
      </PageTitle>
      <Notice>
        One-week-ahead forecast from real weekly orders. Orders are treated as demand (the data has no sold-out flag), and the cost matrix is an assumption you can edit.
        {model.data && <> On 7 unseen weeks the model's error was <b>{pct(model.data.metrics[3].wape)}</b> versus {pct(Math.min(model.data.metrics[0].wape, model.data.metrics[1].wape))} for the best simple rule.</>}
      </Notice>

      <Panel title="What is planned for next week?" sub="Scenario controls apply to every item of the selected outlet.">
        <div className="controls">
          <OutletSelect centers={centers} center={center} onChange={pickOutlet} />
          <Field label="Item to inspect">
            <select value={row.meal.m} onChange={(e) => setSel((s) => ({ ...s, meal: Number(e.target.value) }))}>
              {plan.map((r) => <option key={r.meal.m} value={r.meal.m}>Item {r.meal.m} · {n0(r.meal.a8)} units/wk</option>)}
            </select>
          </Field>
          <div>
            <Toggle checked={scenario.promo} onChange={(v) => setScenario((s) => ({ ...s, promo: v ? 1 : 0 }))} label="Promotion e-mail sent" />
            <Toggle checked={scenario.feat} onChange={(v) => setScenario((s) => ({ ...s, feat: v ? 1 : 0 }))} label="Featured on homepage" />
          </div>
          <Field label="Discount vs base price">
            <Segmented label="Discount" value={scenario.disc} onChange={(v) => setScenario((s) => ({ ...s, disc: v }))}
              options={[{ value: 0, label: "0%" }, { value: 1, label: "10%" }, { value: 2, label: "20%" }, { value: 3, label: "30%" }]} />
          </Field>
        </div>
        {scenario.disc > 0 && <p className="footnote">A discount raises expected orders but lowers the margin on each portion, so the plan stocks to a lower percentile of demand: the quantity can move less than the forecast.</p>}
      </Panel>

      <div className="grid21">
        <Panel title={`Item ${row.meal.m} · outlet ${center}`} sub={`Scenario: ${scenarioLabel(scenario)}`}>
          <div className="result-cards">
            <div className="result main"><span>Prepare</span><b>{n0(row.finalQty)}</b><small>{row.override != null ? "manager override" : `covers ${Math.round(row.cr * 100)}% of likely demand`}</small></div>
            <div className="result"><span>Forecast (median)</span><b>{n0(row.p50)}</b><small>{vsLast != null ? `${vsLast >= 0 ? "+" : ""}${(vsLast * 100).toFixed(0)}% vs last week (${n0(row.last)})` : "no last-week value"}</small></div>
            <div className="result"><span>Likely range (P10–P90)</span><b>{n0(row.p10)}–{n0(row.p90)}</b><small>8 in 10 weeks fall inside</small></div>
            <div className="result"><span>Expected left over</span><b>{n1(row.left)}</b><small>units · cost {n0(row.co * row.left)}</small></div>
            <div className="result"><span>Expected short</span><b>{n1(row.short)}</b><small>units · cost {n0(row.cu * row.short)}</small></div>
          </div>
          {row.capped && <Notice tone="warn">The unconstrained optimum ({n0(row.raw)}) was cut to the safety cap of {n0(row.cap)} units.</Notice>}
          <ForecastChart meal={row.meal} week0={series.weeks[0]} nextWeek={nextWeek} testFrom={series.test_weeks[0]} plan={row} />
          <p className="legend-note">Last 26 weeks. Orange dots show what the model would have forecast one week ahead for the last 7 weeks (weeks it never saw in training). The red dot is the quantity to prepare.</p>
        </Panel>
        <CostPanel compact />
      </div>

      <Panel title={`Outlet ${center} plan – all items`} sub="Click a row to inspect it. Type a quantity to override the model; it is capped by the safety limit and logged in the downloads."
        actions={edited.length ? <button className="btn small" onClick={clearOverrides}><RotateCcw size={14} /> Clear {edited.length} override{edited.length > 1 ? "s" : ""}</button> : null}>
        <div className="result-cards">
          <div className="result"><span>Recommended total</span><b>{n0(totals.rec)}</b><small>units for next week</small></div>
          <div className="result"><span>Planned total</span><b>{n0(totals.fin)}</b><small>{edited.length} override(s)</small></div>
          <div className="result"><span>Expected cost</span><b>{n0(totals.cost)}</b><small>left-over + lost sales</small></div>
        </div>
        <div className="table-wrap table-scroll">
          <table>
            <thead><tr><th>Item</th><th className="num">Last week</th><th className="num">Forecast</th><th className="num">P10–P90</th><th className="num">Recommended</th><th className="num">Your quantity</th><th>Reason</th><th className="num">Exp. left</th><th className="num">Exp. short</th><th className="num">Exp. cost</th></tr></thead>
            <tbody>
              {plan.map((r) => (
                <tr key={r.key} className={(r.meal.m === row.meal.m ? "sel " : "") + (r.override != null ? "edited" : "")} onClick={() => setSel((s) => ({ ...s, meal: r.meal.m }))}>
                  <td><b>Item {r.meal.m}</b></td>
                  <td className="num">{n0(r.last)}</td>
                  <td className="num">{n0(r.p50)}</td>
                  <td className="num">{n0(r.p10)}–{n0(r.p90)}</td>
                  <td className="num"><b>{n0(r.qty)}</b>{r.capped && <span className="pill amber" style={{ marginLeft: 6 }}>cap</span>}</td>
                  <td className="num" onClick={(e) => e.stopPropagation()}>
                    <input type="number" min="0" step="1" inputMode="numeric" aria-label={`Override quantity for item ${r.meal.m}`} placeholder={String(r.qty)}
                      value={overrides[r.key]?.qty ?? ""} onChange={(e) => edit(r, { qty: e.target.value })} />
                    {r.overrideCapped && <span className="pill red" style={{ marginLeft: 6 }} title="Limited to the safety cap">cap</span>}
                  </td>
                  <td onClick={(e) => e.stopPropagation()}>
                    <input type="text" maxLength={80} aria-label={`Reason for item ${r.meal.m}`} placeholder={r.override != null ? "why?" : ""} value={overrides[r.key]?.reason ?? ""} onChange={(e) => edit(r, { reason: e.target.value })} />
                  </td>
                  <td className="num">{n1(r.left)}</td>
                  <td className="num">{n1(r.short)}</td>
                  <td className="num">{n0(r.cost)}</td>
                </tr>
              ))}
            </tbody>
          </table>
        </div>
        <p className="footnote">Overrides are stored in this browser only. "Exp." values are averages over the model's predictive distribution for the quantity in the "Your quantity" column (or the recommendation if blank).</p>
      </Panel>
    </>
  );
}
