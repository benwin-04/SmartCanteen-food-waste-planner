import React, { useMemo, useState } from "react";
import { Download } from "lucide-react";
import { Field, Loading, Metric, Notice, PageTitle, Pager, Panel } from "../components/ui.jsx";
import { DailyArea, SimpleBars } from "../components/lazyCharts.jsx";
import { Heatmap } from "../components/svg.jsx";
import { useData, expandWaste } from "../lib/data.js";
import { daily, groupSum, kpis, orderMeals, weekdayMeal } from "../lib/waste.js";
import { saveCSV } from "../lib/csv.js";
import { longDate, n0, n2 } from "../lib/format.js";

const PAGE = 20;
const COLS = [
  { label: "Date", key: "date" }, { label: "Meal", key: "meal" }, { label: "Canteen section", key: "section" },
  { label: "Food category", key: "category" }, { label: "Waste weight (kg)", key: "kg" }, { label: "Unit price per kg", key: "price" }, { label: "Cost loss", key: "cost" },
];

export default function HistoryTab() {
  const { data, error } = useData("waste_log.json");
  const all = useMemo(() => (data ? expandWaste(data) : []), [data]);
  const [f, setF] = useState({ from: "", to: "", meal: "", section: "", category: "" });
  const [page, setPage] = useState(0);
  const [sort, setSort] = useState({ key: "date", dir: -1 });

  const rows = useMemo(
    () => all.filter((r) => (!f.from || r.date >= f.from) && (!f.to || r.date <= f.to) && (!f.meal || r.meal === f.meal) && (!f.section || r.section === f.section) && (!f.category || r.category === f.category)),
    [all, f]
  );
  const sorted = useMemo(() => [...rows].sort((a, b) => (a[sort.key] > b[sort.key] ? 1 : a[sort.key] < b[sort.key] ? -1 : 0) * sort.dir), [rows, sort]);
  if (error || !data) return <><PageTitle kicker="REAL RECORDS" title="Canteen history" /><Loading error={error} /></>;

  const set = (patch) => { setF((x) => ({ ...x, ...patch })); setPage(0); };
  const k = kpis(rows);
  const pages = Math.ceil(sorted.length / PAGE);
  const hm = weekdayMeal(rows, orderMeals(data.meals));
  const th = (key, label, num) => (
    <th className={"sortable" + (num ? " num" : "")} onClick={() => setSort((s) => ({ key, dir: s.key === key ? -s.dir : -1 }))}>{label}{sort.key === key ? (sort.dir < 0 ? " ▾" : " ▴") : ""}</th>
  );
  const dMin = data.dates[0], dMax = data.dates[data.dates.length - 1];

  return (
    <>
      <PageTitle kicker="REAL RECORDS" title="Canteen history" sub={`${n0(all.length)} real food-waste records from a university canteen, ${longDate(dMin)} to ${longDate(dMax)}. Filter, explore and download.`}>
        <button className="btn primary" onClick={() => saveCSV("canteen_waste_history_filtered.csv", sorted, COLS)}><Download size={15} /> Download {n0(rows.length)} rows (CSV)</button>
      </PageTitle>

      <Panel title="Filters">
        <div className="controls">
          <Field label="From"><input type="date" min={dMin} max={dMax} value={f.from} onChange={(e) => set({ from: e.target.value })} /></Field>
          <Field label="To"><input type="date" min={dMin} max={dMax} value={f.to} onChange={(e) => set({ to: e.target.value })} /></Field>
          <Field label="Meal"><select value={f.meal} onChange={(e) => set({ meal: e.target.value })}><option value="">All meals</option>{orderMeals(data.meals).map((x) => <option key={x}>{x}</option>)}</select></Field>
          <Field label="Section"><select value={f.section} onChange={(e) => set({ section: e.target.value })}><option value="">All sections</option>{data.sections.map((x) => <option key={x}>{x}</option>)}</select></Field>
          <Field label="Food category"><select value={f.category} onChange={(e) => set({ category: e.target.value })}><option value="">All categories</option>{data.categories.map((x) => <option key={x}>{x}</option>)}</select></Field>
          <button className="btn" onClick={() => { setF({ from: "", to: "", meal: "", section: "", category: "" }); setPage(0); }}>Clear filters</button>
        </div>
      </Panel>

      <div className="grid4">
        <Metric label="Food wasted" value={n0(k.kg) + " kg"} sub={`${k.days} service days`} />
        <Metric label="Cost of waste" value={"₹" + n0(k.cost)} sub="weight × unit price" />
        <Metric label="Average per entry" value={n2(k.avg) + " kg"} sub={`${n0(k.n)} entries`} />
        <Metric label="Per service day" value={k.days ? n2(k.kg / k.days) + " kg" : "–"} sub="all sections together" />
      </div>
      {rows.length === 0 ? <Notice tone="warn">No records match these filters.</Notice> : (
        <>
          <div className="grid21">
            <Panel title="Daily waste" sub="Total kilograms per day for the filtered records."><DailyArea data={daily(rows)} /></Panel>
            <Panel title="Average waste by weekday and meal" sub="Kilograms per entry – darker is more.">
              <Heatmap {...hm} />
              <p className="footnote">Differences are small: weekday and meal explain well under 1% of the variation (see Model tab).</p>
            </Panel>
          </div>
          <div className="grid3">
            <Panel title="By food category" sub="kg wasted"><SimpleBars data={groupSum(rows, "category")} dataKey="kg" unit=" kg" h={200} /></Panel>
            <Panel title="By meal" sub="kg wasted"><SimpleBars data={groupSum(rows, "meal")} dataKey="kg" unit=" kg" color="#5fae8c" h={200} /></Panel>
            <Panel title="Cost by section" sub="₹ lost"><SimpleBars data={groupSum(rows, "section")} dataKey="cost" unit="" color="#d6a052" h={200} fmt={(v) => "₹" + n0(v)} /></Panel>
          </div>
        </>
      )}
      <Panel title="Records" sub={`${n0(rows.length)} matching records, ${PAGE} per page`}>
        <div className="table-wrap">
          <table>
            <thead><tr>{th("date", "Date")}{th("meal", "Meal")}{th("section", "Section")}{th("category", "Category")}{th("kg", "Waste kg", 1)}{th("price", "Price / kg", 1)}{th("cost", "Cost loss", 1)}</tr></thead>
            <tbody>
              {sorted.slice(page * PAGE, page * PAGE + PAGE).map((r, i) => (
                <tr key={i}><td>{r.date}</td><td>{r.meal}</td><td>{r.section}</td><td>{r.category}</td><td className="num">{n2(r.kg)}</td><td className="num">₹{n2(r.price)}</td><td className="num">₹{n2(r.cost)}</td></tr>
              ))}
            </tbody>
          </table>
        </div>
        <Pager page={page} pages={pages} onChange={setPage} />
      </Panel>
    </>
  );
}
