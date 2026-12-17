import React from "react";
import { Loading, Metric, Notice, PageTitle, Panel } from "../components/ui.jsx";
import { GroupedBars, ScatterPlot, SimpleBars, SweepChart, PolicyBars } from "../components/lazyCharts.jsx";
import { C } from "../lib/colors.js";
import { useData } from "../lib/data.js";
import { compact, n0, n1, n2, pct } from "../lib/format.js";
const r2 = (v) => (Math.abs(v) < 0.005 ? "0.00" : v.toFixed(2));

const FEATURE_LABEL = {
  m26: "Average of last 26 weeks", m4: "Average of last 4 weeks", lag1: "Orders last week", meal_id: "Which menu item",
  lcp: "Price this week", center_id: "Which outlet", promo: "Promotion e-mail", m8: "Average of last 8 weeks", disc: "Discount depth",
  dprice: "Price change vs last week", woy: "Week of the year", feat: "Featured on homepage", sd8: "Recent volatility", lag2: "Orders 2 weeks ago",
  lag3: "Orders 3 weeks ago", lag4: "Orders 4 weeks ago", lag52: "Orders a year ago", ly3: "Same weeks last year", age: "Weeks of history", lbp: "Base price",
  promo_l1: "Promotion last week", feat_l1: "Featured last week",
};
const COVER = [
  ["FR-01 prepared = sold + leftover", "none", "Not testable: neither dataset records prepared, sold or leftover units."],
  ["FR-02 baseline + candidate model", "yes", "4 baselines/candidates compared with the final model on 7 unseen weeks."],
  ["FR-03 safe quantity + censoring", "part", "Safety cap implemented. Sold-out censoring cannot be measured (no stock-out flag); orders are treated as demand and this is declared."],
  ["FR-04 waste vs lost-sales, 3 policies", "yes", "Replay on 21,797 outlet-item-weeks with bootstrap confidence interval."],
  ["FR-05 uncertainty + manager override", "yes", "P10–P90 per item; overrides are capped, logged and exported."],
  ["NFR-01 safety / shelf-life constraints", "part", "Capacity cap enforced on every quantity; no real shelf-life data exists in the datasets."],
  ["NFR-02 declare costs, assumptions, horizon", "yes", "Cost panel, scenario label and horizon appear in the screen, CSV and PDF."],
  ["NFR-03 manual correction of closure days", "none", "Not implemented in this version."],
  ["AT-01 best seller sells out → sales ≠ demand", "none", "Needs sold-out information that these real datasets do not contain."],
  ["AT-02 event cancelled → advice changes", "yes", "Switch the promotion / homepage feature off on the Predict tab and the quantities change."],
  ["AT-03 shortage penalty ↑ → quantity & cost trade-off", "yes", "Penalty slider on Predict/Menu; sweep chart below."],
];
const STATUS = { yes: ["Covered", ""], part: ["Partly", "amber"], none: ["Not covered", "red"] };

export default function Model() {
  const { data: m, error } = useData("model.json");
  if (error || !m) return <><PageTitle kicker="VALIDATION" title="Model & evidence" /><Loading error={error} /></>;

  const g = m.metrics[3];
  const bestSimple = Math.min(m.metrics[0].wape, m.metrics[1].wape);
  const wasteSig = m.waste_signal;
  const mdl = m.meta;
  const wapeBars = [
    ...m.metrics.map((x) => ({ name: x.model.replace(" (final)", "").replace("Gradient boosting", "Gradient boosting ★"), wape: x.wape, color: x.model.startsWith("Gradient") ? C.green : "#9aa9a2" })),
  ];
  const segBars = m.segments.map((s) => ({ name: s.segment.replace(" series", "").replace("No promotion / feature", "No promo").replace("Promotion or feature", "Promo"), last_week: s.last_week, rolling4: s.rolling4, model: s.model }));
  const sweep = m.penalty_sweep.map((s) => ({ mult: s.penalty_mult, A: s.A.total_cost, B: s.B.total_cost, C: s.C.total_cost }));
  const polBars = ["A", "B", "C"].map((k) => ({ name: { A: "Manager rule", B: "Forecast + 10%", C: "Newsvendor" }[k], waste: m.policy[k].waste_cost, lost: m.policy[k].lost_cost }));
  const imp = m.importance.slice(0, 10).map((x) => ({ name: FEATURE_LABEL[x.feature] || x.feature, v: x.wape_increase }));
  const cov = m.intervals.coverage;

  return (
    <>
      <PageTitle kicker="VALIDATION" title="Model & evidence" sub="Which model, trained on what, tested how, and what the tests show – including what does not work." />
      <div className="grid4">
        <Metric tone="good" label="Final model" value="Gradient boosting" sub={`Poisson loss, ${mdl.n_iter} rounds, monotone what-if constraints`} />
        <Metric tone="good" label="Error on unseen weeks" value={pct(g.wape)} sub={`best simple rule ${pct(bestSimple)} → ${pct(1 - g.wape / bestSimple, 0)} lower`} />
        <Metric label="Training data" value={n0(mdl.rows)} sub={`weekly records · ${mdl.centers} outlets × ${mdl.meals} items`} />
        <Metric label="Test rows" value={n0(mdl.n_eval_rows)} sub={`weeks ${mdl.split.cal_end + 1}–${mdl.split.test_end}, never used to choose anything`} />
      </div>

      <div className="grid2">
        <Panel title="Data and how it was split" sub="Strictly by time – the model never sees the future.">
          <dl className="kv">
            <dt>Real dataset 1</dt><dd>Kaggle “Food Demand Forecasting” – weekly orders per outlet × item (weeks 1–{mdl.weeks[1]})</dd>
            <dt>Real dataset 2</dt><dd>Kaggle “Food Waste Dataset from a University Canteen” – {n0(wasteSig.rows)} records, {wasteSig.days} days</dd>
            <dt>Train</dt><dd>weeks ≤ {mdl.split.train_end} ({n0(mdl.rows_train)} rows) – then re-fitted on all earlier weeks at each later step</dd>
            <dt>Choose rounds</dt><dd>weeks {mdl.split.train_end + 1}–{mdl.split.val_end} ({n0(mdl.rows_val)} rows)</dd>
            <dt>Calibrate ranges</dt><dd>three rolling 6-week windows, weeks 121–{mdl.split.cal_end} ({n0(mdl.rows_cal)} residuals)</dd>
            <dt>Test</dt><dd>weeks {mdl.split.cal_end + 1}–{mdl.split.test_end}, one week ahead, last week's real orders as input</dd>
            <dt>Live forecast</dt><dd>model re-fitted on all {mdl.weeks[1]} weeks → week {mdl.next_week}</dd>
          </dl>
          <p className="footnote">Inputs for week t use orders of weeks before t only. Price, promotion and homepage-feature flags of week t are treated as planned and known in advance.</p>
        </Panel>
        <Panel title="Accuracy on 7 unseen weeks" sub="WAPE = total absolute error ÷ total orders (lower is better).">
          <SimpleBars data={wapeBars} dataKey="wape" fmt={(v) => pct(v, 0)} unit="" h={240} horizontal />
          <div className="table-wrap"><table>
            <thead><tr><th>Model</th><th className="num">WAPE</th><th className="num">RMSLE</th><th className="num">MAE</th><th className="num">Bias</th></tr></thead>
            <tbody>
              {m.metrics.map((x) => <tr key={x.model} className={x.model.startsWith("Gradient") ? "sel" : ""}><td><b>{x.model}</b></td><td className="num">{pct(x.wape)}</td><td className="num">{n2(x.rmsle)}</td><td className="num">{n1(x.mae)}</td><td className="num">{pct(x.bias)}</td></tr>)}
              <tr><td>{m.seasonal.model}</td><td className="num">{pct(m.seasonal.wape)}</td><td className="num">{n2(m.seasonal.rmsle)}</td><td className="num">{n1(m.seasonal.mae)}</td><td className="num">{pct(m.seasonal.bias)}</td></tr>
            </tbody></table></div>
          <p className="footnote">Bias −{Math.abs(g.bias * 100).toFixed(1)}% means the model under-forecast the test weeks by that much on average (demand drifted up).</p>
        </Panel>
      </div>

      <div className="grid2">
        <Panel title="Where the model helps" sub="WAPE by segment – the model beats both simple rules everywhere.">
          <GroupedBars data={segBars} keys={[{ key: "last_week", label: "Last week", color: "#b9c6bf" }, { key: "rolling4", label: "Rolling 4-week mean", color: "#d6a052" }, { key: "model", label: "Model", color: C.green }]} />
        </Panel>
        <Panel title="Forecast vs actual" sub="1,500 random test rows on log scales; the red line is a perfect forecast.">
          <ScatterPlot points={m.scatter} />
        </Panel>
      </div>

      <div className="grid2">
        <Panel title="How reliable is the range?" sub="P10–P90 should contain 80% of actual orders.">
          <div className="result-cards">
            <div className="result"><span>Inside P10–P90</span><b className={Math.abs(cov - 0.8) < 0.03 ? "cov-ok" : "cov-mid"}>{pct(cov)}</b><small>target 80%</small></div>
            <div className="result"><span>Below P10</span><b>{pct(m.intervals.below_p10)}</b><small>target 10%</small></div>
            <div className="result"><span>Above P90</span><b>{pct(m.intervals.above_p90)}</b><small>target 10%</small></div>
            <div className="result"><span>With promotion</span><b className="cov-mid">{pct(m.intervals.coverage_flag)}</b><small>promo weeks are harder</small></div>
          </div>
          <p className="footnote">Ranges come from the model's own past errors (three rolling windows), grouped by forecast size and by whether a promotion is running, so no distribution is assumed. Orders above P90 occur slightly more often than 10% – demand rose in the test weeks.</p>
        </Panel>
        <Panel title="What drives the forecast" sub="Increase in test error when a feature is scrambled (permutation importance).">
          <SimpleBars data={imp} dataKey="v" fmt={(v) => "+" + (v * 100).toFixed(1) + " pt"} h={290} horizontal color={C.green} />
        </Panel>
      </div>

      <Panel title="What-if levers the planner uses" sub="Average change in predicted orders on the test rows if a lever is switched on for every row. Constrained so that more promotion or discount never lowers the forecast.">
        <div className="cost-grid">
          {Object.entries(m.effects).map(([k, v]) => <div className="result" key={k}><span>{k.replace(" (vs actual)", "")}</span><b>{v >= 1 ? "+" : ""}{((v - 1) * 100).toFixed(0)}%</b><small>orders vs as-run</small></div>)}
        </div>
      </Panel>

      <div className="grid2">
        <Panel title="Three ways to choose the quantity" sub="Replay on the test weeks against real orders. Costs are assumptions (unit cost 40% of price, no salvage, shortage penalty 25% of price).">
          <PolicyBars data={polBars} />
          <div className="table-wrap"><table>
            <thead><tr><th>Policy</th><th className="num">Left over</th><th className="num">Orders served</th><th className="num">Total cost</th><th className="num">Saving vs manager</th></tr></thead>
            <tbody>
              {["A", "B", "C"].map((k) => { const p = m.policy[k]; return (
                <tr key={k}><td><b>{{ A: "Manager rule", B: "Forecast + 10%", C: "Newsvendor" }[k]}</b></td><td className="num">{pct(p.waste_pct)}</td><td className="num">{pct(p.fill_rate)}</td><td className="num">₹{compact(p.total_cost)}</td>
                  <td className="num">{k === "A" ? "–" : `${pct(p.saving_vs_A)} (${pct(p.saving_ci95[0], 0)}–${pct(p.saving_ci95[1], 0)})`}</td></tr>); })}
            </tbody></table></div>
          <p className="footnote">Manager rule = average of the last 4 weeks + 10%; Forecast + 10% = model forecast plus a 10% buffer; Newsvendor = the demand percentile that balances the two costs. Almost all of the saving comes from the better forecast. Forecast + 10% and the newsvendor quantity are statistically tied at these costs; the newsvendor rule matters when costs change (next chart).</p>
        </Panel>
        <Panel title="Change the shortage penalty" sub="Total cost of each policy as the penalty for turning a customer away goes from 0× to 4× the assumed value.">
          <SweepChart data={sweep} />
          <div className="table-wrap"><table>
            <thead><tr><th>Penalty</th><th className="num">Units prepared (newsvendor)</th><th className="num">Left over</th><th className="num">Orders served</th></tr></thead>
            <tbody>{m.penalty_sweep.map((s) => <tr key={s.penalty_mult}><td>{s.penalty_mult}×</td><td className="num">{compact(s.C.prepared)}</td><td className="num">{pct(s.C.waste_pct)}</td><td className="num">{pct(s.C.fill_rate)}</td></tr>)}</tbody></table></div>
          <p className="footnote">The fixed rules prepare the same units whatever the penalty; the newsvendor quantity moves with it – more stock, fewer lost sales, more leftovers.</p>
        </Panel>
      </div>

      <Panel title="Can the canteen waste log be predicted? No." sub={`Chronological test: train on records up to ${wasteSig.cutoff} (${n0(wasteSig.train_rows)} rows), test on the last ${n0(wasteSig.test_rows)}.`}>
        <Notice tone="warn">
          <b>Every model scored below the plain average.</b> R² ≤ 0 means no better than predicting the training mean. Waste weights are spread evenly between {wasteSig.uniform_fit.min} and {wasteSig.uniform_fit.max} kg (uniform-distribution test p = {n2(wasteSig.uniform_fit.ks_p_value)}), categories are perfectly balanced and the best single factor explains {pct(Math.max(...wasteSig.anova.map((a) => a.variance_explained)))} of the variation.
          A better algorithm cannot fix this – there is nothing to learn from these columns. The file is therefore used for history and cost context only, and nothing in this app forecasts waste kilograms.
        </Notice>
        <div style={{ display: "grid", gap: 14 }}>
          <div className="table-wrap"><table>
            <thead><tr><th>Model</th><th className="num">Hold-out MAE (kg)</th><th className="num">Hold-out R²</th><th className="num">Rolling-origin R²</th></tr></thead>
            <tbody>{wasteSig.holdout.map((h, i) => <tr key={h.model}><td>{h.model}</td><td className="num">{n2(h.mae)}</td><td className="num">{r2(h.r2)}</td><td className="num">{r2(wasteSig.rolling[i].r2)}</td></tr>)}</tbody></table></div>
          <div className="table-wrap"><table>
            <thead><tr><th>Factor</th><th className="num">ANOVA p</th><th className="num">Variance explained</th></tr></thead>
            <tbody>{wasteSig.anova.map((a) => <tr key={a.factor}><td>{a.factor}</td><td className="num">{a.p_value.toFixed(3)}</td><td className="num">{pct(a.variance_explained, 2)}</td></tr>)}</tbody></table></div>
        </div>
        <p className="footnote">The Kaggle page has no description of how the file was collected. Day-to-day autocorrelation of total waste is {n2(wasteSig.daily_autocorr.lag1)} (lag 1) and {n2(wasteSig.daily_autocorr.lag7)} (lag 7) – essentially none.</p>
      </Panel>

      <Panel title="Coverage of the project brief" sub="What this version demonstrates on real data, and what it cannot.">
        <div className="table-wrap"><table>
          <thead><tr><th>Requirement</th><th>Status</th><th>Evidence / limit</th></tr></thead>
          <tbody>{COVER.map(([r, s, e]) => <tr key={r}><td><b>{r}</b></td><td><span className={"pill " + STATUS[s][1]}>{STATUS[s][0]}</span></td><td style={{ whiteSpace: "normal", minWidth: 260 }}>{e}</td></tr>)}</tbody></table></div>
      </Panel>
      <Notice>
        <b>Limits to state in any report:</b> weekly orders are fulfilled orders, so true demand may be higher when items sold out; the Kaggle demand data comes from a meal-delivery business, used here as a stand-in for canteen outlets and items; costs are assumptions; the 7-week test shows the model drifted slightly low (−{Math.abs(g.bias * 100).toFixed(0)}%).
      </Notice>
    </>
  );
}
