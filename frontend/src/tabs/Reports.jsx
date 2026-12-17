import React, { useMemo, useState } from "react";
import { Download, FileText, ArrowRight } from "lucide-react";
import { Loading, Notice, PageTitle } from "../components/ui.jsx";
import { downloadUrl, expandWaste, useData } from "../lib/data.js";
import { groupSum, kpis } from "../lib/waste.js";
import { saveCSV } from "../lib/csv.js";
import { makePDF } from "../lib/pdf.js";
import { useApp } from "../lib/store.jsx";
import { compact, n0, n1, n2, pct } from "../lib/format.js";

function Card({ badge, title, text, children }) {
  return (
    <div className="dl">
      <div className="badge">{badge}</div>
      <h3>{title}</h3>
      <p>{text}</p>
      <div className="row">{children}</div>
    </div>
  );
}
const A = ({ file, label }) => <a className="btn" href={downloadUrl(file)} download><Download size={14} /> {label}</a>;

export default function Reports({ go }) {
  const model = useData("model.json");
  const waste = useData("waste_log.json");
  const meta = useData("meta.json");
  const { overrides } = useApp();
  const [busy, setBusy] = useState("");
  const rows = useMemo(() => (waste.data ? expandWaste(waste.data) : []), [waste.data]);
  const err = model.error || waste.error || meta.error;
  if (err || !model.data || !waste.data || !meta.data) return <><PageTitle kicker="EXPORT" title="Downloads" /><Loading error={err} /></>;
  const m = model.data;

  const ov = Object.entries(overrides).map(([k, v]) => { const [c, i] = k.split("-"); return { outlet: c, item: i, qty: v.qty ?? "", reason: v.reason || "" }; });

  const wastePDF = async () => {
    setBusy("waste");
    try {
      const k = kpis(rows);
      const tbl = (key) => groupSum(rows, key).map((g) => [g.name, n0(g.n), n2(g.kg), "Rs " + n0(g.cost)]);
      await makePDF({
        title: "Canteen food-waste summary", subtitle: `Real records ${waste.data.dates[0]} to ${waste.data.dates[waste.data.dates.length - 1]} · generated ${new Date().toLocaleString("en-GB")}`,
        filename: "canteen_waste_summary.pdf",
        blocks: [
          { type: "h", text: "Key figures" },
          { type: "table", head: ["Total waste (kg)", "Cost of waste (Rs)", "Entries", "Service days", "Avg kg / entry"], body: [[n2(k.kg), n0(k.cost), n0(k.n), n0(k.days), n2(k.avg)]] },
          { type: "h", text: "By food category" }, { type: "table", head: ["Category", "Entries", "Waste (kg)", "Cost loss (Rs)"], body: tbl("category") },
          { type: "h", text: "By meal" }, { type: "table", head: ["Meal", "Entries", "Waste (kg)", "Cost loss (Rs)"], body: tbl("meal") },
          { type: "h", text: "By canteen section" }, { type: "table", head: ["Section", "Entries", "Waste (kg)", "Cost loss (Rs)"], body: tbl("section") },
          { type: "p", text: "Source: Kaggle “Food Waste Dataset from a University Canteen”. Cost loss = waste weight × unit price per kg. The file records waste only (no quantities prepared or sold) and shows no learnable pattern, so it is not used to forecast." },
        ],
      });
    } finally { setBusy(""); }
  };

  const modelPDF = async () => {
    setBusy("model");
    try {
      const g = m.metrics[3]; const p = m.policy;
      await makePDF({
        title: "Model & validation summary", subtitle: `Gradient boosting trained on real weekly orders · generated ${new Date().toLocaleString("en-GB")}`,
        filename: "model_validation_summary.pdf",
        blocks: [
          { type: "h", text: "Protocol" },
          { type: "p", text: `Data: Kaggle Food Demand Forecasting, ${n0(m.meta.rows)} weekly records, ${m.meta.centers} outlets x ${m.meta.meals} items, weeks 1-${m.meta.weeks[1]}. Split by time: train to week ${m.meta.split.train_end}, choose rounds on weeks ${m.meta.split.train_end + 1}-${m.meta.split.val_end}, calibrate ranges on weeks 121-${m.meta.split.cal_end}, test on weeks ${m.meta.split.cal_end + 1}-${m.meta.split.test_end} (${n0(m.meta.n_eval_rows)} rows), one week ahead.` },
          { type: "h", text: "Accuracy on unseen weeks" },
          { type: "table", head: ["Model", "WAPE", "RMSLE", "MAE", "Bias"], body: m.metrics.map((x) => [x.model, pct(x.wape), n2(x.rmsle), n1(x.mae), pct(x.bias)]) },
          { type: "p", text: `P10-P90 range contained ${pct(m.intervals.coverage)} of actual orders (target 80%).` },
          { type: "h", text: "Decision backtest (assumed costs: unit cost 40% of price, no salvage, shortage penalty 25% of price)" },
          { type: "table", head: ["Policy", "Left over", "Orders served", "Waste cost (Rs)", "Lost-sales cost (Rs)", "Total (Rs)", "Saving vs manager"],
            body: ["A", "B", "C"].map((k) => [{ A: "Manager rule", B: "Forecast + 10%", C: "Newsvendor" }[k], pct(p[k].waste_pct), pct(p[k].fill_rate), compact(p[k].waste_cost), compact(p[k].lost_cost), compact(p[k].total_cost), k === "A" ? "-" : `${pct(p[k].saving_vs_A)} (${pct(p[k].saving_ci95[0], 0)}-${pct(p[k].saving_ci95[1], 0)})`]) },
          { type: "h", text: "Limits" },
          { type: "p", text: "Weekly orders are used as demand: the data has no sold-out flag, so true demand may be higher. The demand dataset comes from a meal-delivery business and stands in for canteen outlets. Costs are assumptions. The canteen waste log has no learnable signal (every model scored R2 <= 0 against the plain mean) and is used for history only." },
        ],
      });
    } finally { setBusy(""); }
  };

  return (
    <>
      <PageTitle kicker="EXPORT" title="Downloads" sub="PDF and CSV files generated in your browser from the same numbers shown in the app – nothing is uploaded anywhere." />
      <div className="dl-grid">
        <Card badge="PLAN" title="Preparation plan (selected outlet)" text="Every item with forecast, P10–P90, recommended quantity, your overrides and expected cost. Built on the Predict tab so it reflects your scenario and cost settings.">
          <button className="btn primary" onClick={() => go("predict")}>Open Predict <ArrowRight size={14} /></button>
        </Card>
        <Card badge="CSV" title="Next-week forecast – all outlets" text={`${n0(meta.data.demand.forecast_series)} outlet-item rows for week ${meta.data.demand.next_week} with P10/P50/P90 and recommended quantity at the default costs (no promotion, no discount).`}>
          <A file="next_week_forecast_all_outlets.csv" label="CSV" />
        </Card>
        <Card badge="CSV" title="Backtest on unseen weeks" text={`Actual vs forecast for all ${n0(m.meta.n_eval_rows)} test rows with the three policies' quantities – lets anyone re-check the accuracy figures.`}>
          <A file="backtest_test_weeks.csv" label="CSV" />
        </Card>
        <Card badge="PDF" title="Model & validation summary" text="Protocol, accuracy table, 3-policy cost comparison, assumptions and limits – ready to attach to the report.">
          <button className="btn primary" onClick={modelPDF} disabled={busy === "model"}><FileText size={14} /> {busy === "model" ? "Building…" : "PDF"}</button>
          <A file="model_metrics.csv" label="Metrics CSV" />
        </Card>
        <Card badge="PDF" title="Canteen waste summary" text="Totals and breakdowns by category, meal and section from the real canteen records.">
          <button className="btn primary" onClick={wastePDF} disabled={busy === "waste"}><FileText size={14} /> {busy === "waste" ? "Building…" : "PDF"}</button>
          <A file="canteen_waste_log_clean.csv" label={`All ${n0(rows.length)} rows CSV`} />
        </Card>
        <Card badge="LOG" title="Manager override log" text={ov.length ? `${ov.length} override(s) saved in this browser.` : "No overrides yet. Type a quantity on the Predict tab and it appears here."}>
          <button className="btn" disabled={!ov.length} onClick={() => saveCSV("manager_overrides.csv", ov, [{ label: "outlet", key: "outlet" }, { label: "item", key: "item" }, { label: "override_qty", key: "qty" }, { label: "reason", key: "reason" }])}><Download size={14} /> CSV</button>
        </Card>
      </div>
      <Notice>Dataset sources: Kaggle “Food Demand Forecasting” and Kaggle “Food Waste Dataset from a University Canteen”. Cite them in the report; check each dataset's licence before republishing the raw files.</Notice>
    </>
  );
}
