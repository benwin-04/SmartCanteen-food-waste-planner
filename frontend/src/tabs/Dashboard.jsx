import React, { useMemo } from "react";
import { ArrowRight, Database, IndianRupee, Scale, ShieldCheck, TrendingDown, Target } from "lucide-react";
import { Loading, Metric, Notice, PageTitle, Panel } from "../components/ui.jsx";
import { DailyArea, PolicyBars, SimpleBars, WeeklyChart } from "../components/lazyCharts.jsx";
import { useData, expandWaste } from "../lib/data.js";
import { daily, groupSum, kpis } from "../lib/waste.js";
import { compact, n0, pct } from "../lib/format.js";

export default function Dashboard({ go }) {
  const model = useData("model.json");
  const waste = useData("waste_log.json");
  const rows = useMemo(() => (waste.data ? expandWaste(waste.data) : []), [waste.data]);
  const err = model.error || waste.error;
  if (err || !model.data || !waste.data) return <><PageTitle kicker="OVERVIEW" title="Smart Canteen dashboard" /><Loading error={err} /></>;

  const m = model.data;
  const gbm = m.metrics[3];
  const bestSimple = Math.min(m.metrics[0].wape, m.metrics[1].wape);
  const pol = m.policy;
  const k = kpis(rows);
  const policyBars = [
    { name: "Manager rule", waste: pol.A.waste_cost, lost: pol.A.lost_cost },
    { name: "Forecast + 10%", waste: pol.B.waste_cost, lost: pol.B.lost_cost },
    { name: "Newsvendor", waste: pol.C.waste_cost, lost: pol.C.lost_cost },
  ];

  return (
    <>
      <PageTitle kicker="OVERVIEW" title="Plan food by forecast, not by guesswork" sub="A demand model trained on real weekly-order data decides how much to prepare, and the real canteen waste log shows what over-preparing costs." >
        <button className="btn primary" onClick={() => go("predict")}>Plan next week <ArrowRight size={15} /></button>
      </PageTitle>

      <div className="grid4">
        <Metric Icon={Target} tone="good" label="Forecast error (WAPE)" value={pct(gbm.wape)} sub={`vs ${pct(bestSimple)} for the best simple rule · 7 unseen weeks`} />
        <Metric Icon={TrendingDown} tone="good" label="Backtest cost saving" value={pct(pol.C.saving_vs_A)} sub={`vs manager rule · 95% CI ${pct(pol.C.saving_ci95[0], 0)}–${pct(pol.C.saving_ci95[1], 0)}`} />
        <Metric Icon={ShieldCheck} label="Range reliability" value={pct(m.intervals.coverage)} sub="of actual orders inside the P10–P90 range (target 80%)" />
        <Metric Icon={Scale} label="Canteen waste on record" value={n0(k.kg) + " kg"} sub={`₹${n0(k.cost)} · ${n0(k.n)} entries · ${k.days} days`} />
      </div>

      <div className="grid21">
        <Panel title="Model vs reality on weeks it never saw" sub="Total weekly orders across all outlets and menu items (test weeks 139–145; the model was trained on earlier weeks only).">
          <WeeklyChart data={m.weekly} />
        </Panel>
        <Panel title="What each policy costs" sub="Replay of 3 ways to decide the quantity, on the same 21,797 outlet-item-weeks (costs assumed, see Model tab).">
          <PolicyBars data={policyBars} />
          <p className="footnote">Total cost: manager rule ₹{compact(pol.A.total_cost)} · forecast + 10% ₹{compact(pol.B.total_cost)} · newsvendor ₹{compact(pol.C.total_cost)}.</p>
        </Panel>
      </div>

      <div className="grid2">
        <Panel title="Daily food waste in the canteen" sub={`Kilograms recorded per day, ${rows.length ? waste.data.dates[0] : ""} to ${waste.data.dates[waste.data.dates.length - 1]}.`}>
          <DailyArea data={daily(rows)} />
        </Panel>
        <Panel title="Waste by food category" sub="Total kilograms recorded.">
          <SimpleBars data={groupSum(rows, "category")} dataKey="kg" unit=" kg" h={250} />
          <p className="footnote">Meat costs most per kg (₹8) so it dominates the money lost even though weights are similar.</p>
        </Panel>
      </div>

      <Panel title="How it works">
        <div className="how">
          <div><i>1</i><b>Learn from real data</b>Gradient-boosted trees learn from {n0(m.meta.rows)} real weekly order records: recent sales, price, promotions and which item and outlet it is.</div>
          <div><i>2</i><b>Forecast with a range</b>Every item gets a median forecast plus a calibrated P10–P90 range, so the manager sees how sure the model is.</div>
          <div><i>3</i><b>Decide with costs</b>The quantity balances the cost of leftovers against the cost of running out, within a safety cap. The manager can override and the override is logged.</div>
        </div>
      </Panel>
      <Notice tone="warn">
        <b>Honest limit:</b> the canteen waste log (kg wasted per section/category) contains no sales or quantities, and no model can predict its waste weights better than their plain average (tested on the Model tab).
        That is why quantities come from the weekly-orders model and the waste log is used for history and cost context.
      </Notice>
    </>
  );
}
