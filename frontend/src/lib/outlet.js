import { useEffect } from "react";
import { useData } from "./data.js";
import { useApp } from "./store.jsx";

/** Centres list + the series file of the selected outlet (loaded on demand, ~20 KB each). */
export function useOutlet() {
  const { sel, pickOutlet } = useApp();
  const centers = useData("centers.json");
  const list = centers.data;
  const valid = list && list.some((c) => c.id === sel.center);
  const center = list ? (valid ? sel.center : [...list].sort((a, b) => b.weekly_units - a.weekly_units)[0].id) : null;
  useEffect(() => {
    if (list && !valid) pickOutlet(center);
  }, [list, valid, center, pickOutlet]);
  const series = useData(center != null ? `series/c${center}.json` : null);
  return { centers: list, center, series: series.data, error: centers.error || series.error, pickOutlet };
}
