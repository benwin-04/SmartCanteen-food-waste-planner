import React, { Suspense, lazy } from "react";
import { Skeleton } from "./ui.jsx";

// recharts is ~110 KB gzipped: load it after the first screen so KPIs and tables appear immediately.
const make = (name, h) => {
  const L = lazy(() => import("./charts.jsx").then((m) => ({ default: m[name] })));
  const Wrapped = (props) => (
    <Suspense fallback={<Skeleton h={props.h ?? h} />}>
      <L {...props} />
    </Suspense>
  );
  Wrapped.displayName = name;
  return Wrapped;
};
export const WeeklyChart = make("WeeklyChart", 260);
export const PolicyBars = make("PolicyBars", 250);
export const DailyArea = make("DailyArea", 260);
export const SimpleBars = make("SimpleBars", 220);
export const GroupedBars = make("GroupedBars", 260);
export const ForecastChart = make("ForecastChart", 300);
export const SweepChart = make("SweepChart", 250);
export const ScatterPlot = make("ScatterPlot", 300);
