import React from "react";
import {
  Area, AreaChart, Bar, BarChart, CartesianGrid, ComposedChart, Legend, Line, LineChart, ReferenceDot, ReferenceLine,
  ResponsiveContainer, Scatter, ScatterChart, Tooltip, XAxis, YAxis, Cell,
} from "recharts";
import { compact, n0, n1 } from "../lib/format.js";

import { C } from "../lib/colors.js";
export { C };
const axis = { fontSize: 11, fill: "#6b7f76" };
const grid = <CartesianGrid strokeDasharray="3 3" stroke="#e5ede8" vertical={false} />;
const tip = { contentStyle: { borderRadius: 10, border: "1px solid #dfe8e2", fontSize: 12 }, labelStyle: { fontWeight: 700 } };

const Box = ({ h = 260, children }) => (
  <div className="chart" style={{ height: h }}>
    <ResponsiveContainer width="100%" height="100%">{children}</ResponsiveContainer>
  </div>
);

export function WeeklyChart({ data }) {
  return (
    <Box>
      <LineChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
        {grid}
        <XAxis dataKey="week" tick={axis} tickFormatter={(w) => "wk " + w} />
        <YAxis tick={axis} tickFormatter={compact} width={48} />
        <Tooltip {...tip} formatter={(v) => n0(v)} labelFormatter={(w) => "Week " + w} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <Line name="Actual orders" dataKey="actual" stroke={C.ink} strokeWidth={2.5} dot={{ r: 3 }}  isAnimationActive={false}/>
        <Line name="Model forecast" dataKey="model" stroke={C.green} strokeWidth={2.5} dot={{ r: 3 }}  isAnimationActive={false}/>
        <Line name="Last week's orders" dataKey="last_week" stroke={C.grey} strokeDasharray="5 4" strokeWidth={2} dot={false}  isAnimationActive={false}/>
      </LineChart>
    </Box>
  );
}

export function PolicyBars({ data }) {
  return (
    <Box h={250}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
        {grid}
        <XAxis dataKey="name" tick={axis} />
        <YAxis tick={axis} tickFormatter={compact} width={48} />
        <Tooltip {...tip} formatter={(v) => "₹" + compact(v)} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <Bar name="Waste cost (left over)" dataKey="waste" stackId="a" fill={C.amber}  isAnimationActive={false}/>
        <Bar name="Lost-sales cost (ran out)" dataKey="lost" stackId="a" fill={C.blue} radius={[6, 6, 0, 0]}  isAnimationActive={false}/>
      </BarChart>
    </Box>
  );
}

export function DailyArea({ data }) {
  return (
    <Box>
      <AreaChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
        <defs>
          <linearGradient id="fillg" x1="0" y1="0" x2="0" y2="1">
            <stop offset="0%" stopColor={C.green} stopOpacity={0.25} />
            <stop offset="100%" stopColor={C.green} stopOpacity={0} />
          </linearGradient>
        </defs>
        {grid}
        <XAxis dataKey="label" tick={axis} minTickGap={28} />
        <YAxis tick={axis} width={36} />
        <Tooltip {...tip} formatter={(v) => n1(v) + " kg"} />
        <Area name="Waste (kg)" dataKey="kg" stroke={C.green} fill="url(#fillg)" strokeWidth={2}  isAnimationActive={false}/>
      </AreaChart>
    </Box>
  );
}

export function SimpleBars({ data, dataKey, nameKey = "name", color = C.green, unit = "", h = 220, fmt = n0, horizontal = false }) {
  return (
    <Box h={h}>
      <BarChart data={data} layout={horizontal ? "vertical" : "horizontal"} margin={{ top: 8, right: 14, left: horizontal ? 8 : 0, bottom: 0 }}>
        <CartesianGrid strokeDasharray="3 3" stroke="#e5ede8" horizontal={!horizontal} vertical={horizontal} />
        {horizontal ? (
          <>
            <XAxis type="number" tick={axis} tickFormatter={fmt} />
            <YAxis type="category" dataKey={nameKey} tick={axis} width={150} />
          </>
        ) : (
          <>
            <XAxis dataKey={nameKey} tick={axis} />
            <YAxis tick={axis} tickFormatter={fmt} width={44} />
          </>
        )}
        <Tooltip {...tip} formatter={(v) => fmt(v) + unit} />
        <Bar dataKey={dataKey} radius={horizontal ? [0, 6, 6, 0] : [6, 6, 0, 0]} isAnimationActive={false}>
          {data.map((d, i) => <Cell key={i} fill={d.color || color} />)}
        </Bar>
      </BarChart>
    </Box>
  );
}

export function GroupedBars({ data, keys, h = 260, fmt = (v) => (v * 100).toFixed(0) + "%" }) {
  return (
    <Box h={h}>
      <BarChart data={data} margin={{ top: 8, right: 8, left: 0, bottom: 0 }}>
        {grid}
        <XAxis dataKey="name" tick={axis} interval={0} />
        <YAxis tick={axis} tickFormatter={fmt} width={42} />
        <Tooltip {...tip} formatter={(v) => fmt(v)} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        {keys.map((k) => <Bar key={k.key} name={k.label} dataKey={k.key} fill={k.color} radius={[4, 4, 0, 0]}  isAnimationActive={false}/>)}
      </BarChart>
    </Box>
  );
}

/** History + backtest + next-week forecast with P10–P90 band and the recommended quantity. */
export function ForecastChart({ meal, week0, nextWeek, testFrom, plan }) {
  const rows = meal.h.map((v, i) => ({ week: week0 + i, actual: v }));
  meal.bt.forEach((v, i) => {
    const r = rows.find((x) => x.week === testFrom + i);
    if (r) r.backtest = v;
  });
  const last = rows[rows.length - 1];
  last.fc = last.actual;
  last.band = [last.actual, last.actual];
  rows.push({ week: nextWeek, fc: plan.p50, band: [plan.p10, plan.p90] });
  const shown = rows.slice(-27); // last 26 weeks + the forecast week
  return (
    <Box h={300}>
      <ComposedChart data={shown} margin={{ top: 10, right: 12, left: 0, bottom: 0 }}>
        {grid}
        <XAxis dataKey="week" tick={axis} tickFormatter={(w) => "wk " + w} minTickGap={24} />
        <YAxis tick={axis} tickFormatter={compact} width={46} domain={[0, "auto"]} />
        <Tooltip {...tip} labelFormatter={(w) => (w === nextWeek ? `Week ${w} (forecast)` : "Week " + w)}
          formatter={(v, n) => [Array.isArray(v) ? `${n0(v[0])} – ${n0(v[1])}` : n0(v), n]} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <Area name="P10–P90 range" dataKey="band" stroke="none" fill={C.green2} fillOpacity={0.3} connectNulls isAnimationActive={false} />
        <Line name="Actual orders" dataKey="actual" stroke={C.ink} strokeWidth={2} dot={false} connectNulls={false} isAnimationActive={false} />
        <Line name="Model (past weeks)" dataKey="backtest" stroke={C.amber} strokeWidth={2} dot={{ r: 2.5 }} isAnimationActive={false} />
        <Line name="Forecast" dataKey="fc" stroke={C.green} strokeWidth={2.5} strokeDasharray="5 4" dot={{ r: 4 }} connectNulls isAnimationActive={false} />
        <ReferenceDot x={nextWeek} y={plan.qty} r={6} fill={C.red} stroke="#fff" strokeWidth={2} ifOverflow="extendDomain" />
      </ComposedChart>
    </Box>
  );
}

export function SweepChart({ data }) {
  return (
    <Box h={250}>
      <LineChart data={data} margin={{ top: 8, right: 12, left: 0, bottom: 0 }}>
        {grid}
        <XAxis dataKey="mult" tick={axis} tickFormatter={(m) => m + "×"} />
        <YAxis tick={axis} tickFormatter={compact} width={46} domain={["auto", "auto"]} />
        <Tooltip {...tip} formatter={(v) => compact(v)} labelFormatter={(m) => `Shortage penalty ${m}×`} />
        <Legend wrapperStyle={{ fontSize: 12 }} />
        <Line name="Manager rule" dataKey="A" stroke={C.grey} strokeWidth={2}  isAnimationActive={false}/>
        <Line name="Forecast + 10%" dataKey="B" stroke={C.amber} strokeWidth={2}  isAnimationActive={false}/>
        <Line name="Newsvendor" dataKey="C" stroke={C.green} strokeWidth={2.5}  isAnimationActive={false}/>
      </LineChart>
    </Box>
  );
}

export function ScatterPlot({ points }) {
  const data = points.filter((p) => p[0] > 0 && p[1] > 0).map(([a, p]) => ({ actual: a, forecast: p }));
  return (
    <Box h={300}>
      <ScatterChart margin={{ top: 8, right: 14, left: 0, bottom: 14 }}>
        {grid}
        <XAxis type="number" dataKey="actual" name="Actual" scale="log" domain={[10, 10000]} ticks={[10, 100, 1000, 10000]} tick={axis} tickFormatter={compact}
          label={{ value: "Actual orders (log scale)", position: "insideBottom", offset: -8, fontSize: 11, fill: "#6b7f76" }} />
        <YAxis type="number" dataKey="forecast" name="Forecast" scale="log" domain={[10, 10000]} ticks={[10, 100, 1000, 10000]} tick={axis} tickFormatter={compact} width={44} />
        <Tooltip {...tip} cursor={{ strokeDasharray: "3 3" }} formatter={(v) => n0(v)} />
        <ReferenceLine segment={[{ x: 10, y: 10 }, { x: 10000, y: 10000 }]} stroke={C.red} strokeDasharray="4 4" />
        <Scatter data={data} fill={C.green} fillOpacity={0.35} isAnimationActive={false} />
      </ScatterChart>
    </Box>
  );
}
