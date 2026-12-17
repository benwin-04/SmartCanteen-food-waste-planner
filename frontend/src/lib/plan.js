import { DISCOUNTS, expectedGap, planItem } from "./decision.js";

export const scenarioLabel = (s) =>
  [s.promo ? "promotion email" : "", s.feat ? "homepage feature" : "", s.disc ? `${DISCOUNTS[s.disc] * 100}% discount` : ""]
    .filter(Boolean).join(" + ") || "no promotion, not featured, no discount";

/** One row per menu item of an outlet: model plan + the manager's override (capped by the safety limit). */
export function buildPlan(series, cal, scenario, costs, overrides) {
  return series.meals.map((meal) => {
    const p = planItem(cal, meal, scenario, costs);
    const key = `${series.center}-${meal.m}`;
    const o = overrides[key];
    const has = o && o.qty !== undefined && o.qty !== "" && o.qty !== null && !Number.isNaN(Number(o.qty));
    const wanted = has ? Math.max(0, Math.round(Number(o.qty))) : null;
    const finalQty = has ? Math.min(wanted, p.cap) : p.qty;
    const gap = has ? expectedGap(cal, p.mu, p.flag, finalQty) : { left: p.left, short: p.short };
    return {
      key, meal, ...p, override: wanted, overrideCapped: has && wanted > p.cap, reason: o?.reason || "",
      finalQty, left: gap.left, short: gap.short, cost: p.co * gap.left + p.cu * gap.short,
    };
  });
}

export const PLAN_COLUMNS = (week, outlet, scenario) => [
  { label: "week", get: () => week },
  { label: "outlet", get: () => outlet },
  { label: "menu_item", get: (r) => r.meal.m },
  { label: "scenario", get: () => scenarioLabel(scenario) },
  { label: "base_price", get: (r) => r.meal.bp },
  { label: "price_used", get: (r) => r.price.toFixed(2) },
  { label: "last_week_orders", get: (r) => r.last },
  { label: "forecast_p10", get: (r) => r.p10.toFixed(1) },
  { label: "forecast_p50", get: (r) => r.p50.toFixed(1) },
  { label: "forecast_p90", get: (r) => r.p90.toFixed(1) },
  { label: "critical_ratio", get: (r) => r.cr.toFixed(3) },
  { label: "recommended_qty", get: (r) => r.qty },
  { label: "safety_cap", get: (r) => r.cap },
  { label: "manager_override_qty", get: (r) => (r.override ?? "") },
  { label: "override_reason", get: (r) => r.reason },
  { label: "final_qty", get: (r) => r.finalQty },
  { label: "expected_leftover_units", get: (r) => r.left.toFixed(1) },
  { label: "expected_short_units", get: (r) => r.short.toFixed(1) },
  { label: "expected_cost", get: (r) => r.cost.toFixed(0) },
];
