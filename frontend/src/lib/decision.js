// Predictive quantiles + newsvendor decision maths.
// Mirrors src/real_demand.py exactly (verified by frontend/tests/decision.test.mjs against Python output).

export const DISCOUNTS = [0, 0.1, 0.2, 0.3];

export function scenarioIndex({ promo, feat, disc }) {
  return promo * 8 + feat * 4 + disc;
}

function cellIndex(cal, mu, flag) {
  let b = 0;
  while (b < cal.edges.length && cal.edges[b] <= mu) b++;
  return b * 2 + flag;
}

/** Predictive quantile of next-week orders at probability u. */
export function quantileAt(cal, mu, flag, u) {
  const L = cal.levels;
  const K = L.length;
  const row = cal.table[cellIndex(cal, mu, flag)];
  const step = L[1] - L[0];
  let pos = (u - L[0]) / step;
  pos = Math.min(Math.max(pos, 0), K - 1);
  const i0 = Math.floor(pos);
  const i1 = Math.min(i0 + 1, K - 1);
  const w = pos - i0;
  const r = row[i0] * (1 - w) + row[i1] * w;
  return Math.max((mu + 1) * Math.exp(r) - 1, 0);
}

/** The K quantile values used to approximate expectations. */
export function quantileValues(cal, mu, flag) {
  const row = cal.table[cellIndex(cal, mu, flag)];
  return row.map((r) => Math.max((mu + 1) * Math.exp(r) - 1, 0));
}

export function unitCosts(price, base, c) {
  const cost = c.costRatio * base;
  const salvage = c.salvageRatio * cost;
  return { cu: price - cost + c.penaltyRatio * price, co: cost - salvage, unitCost: cost, salvage };
}

export const criticalRatio = (cu, co) => (cu > 0 ? cu / (cu + co) : 0);

export function recommendQty(cal, mu, flag, cr) {
  if (cr <= 0) return 0;
  const L = cal.levels;
  const u = Math.min(Math.max(cr, L[0]), L[L.length - 1]);
  return Math.ceil(quantileAt(cal, mu, flag, u));
}

/** Expected leftover units E[(Q-D)+] and expected short units E[(D-Q)+]. */
export function expectedGap(cal, mu, flag, qty) {
  const v = quantileValues(cal, mu, flag);
  let left = 0;
  let short = 0;
  for (const x of v) {
    left += Math.max(qty - x, 0);
    short += Math.max(x - qty, 0);
  }
  return { left: left / v.length, short: short / v.length };
}

/** Everything the planner shows for one menu item under a scenario and cost assumptions. */
export function planItem(cal, meal, scenario, costs) {
  const mu = meal.f[scenarioIndex(scenario)];
  const flag = scenario.promo || scenario.feat ? 1 : 0;
  const price = meal.bp * (1 - DISCOUNTS[scenario.disc]);
  const { cu, co, unitCost } = unitCosts(price, meal.bp, costs);
  const cr = criticalRatio(cu, co);
  const raw = recommendQty(cal, mu, flag, cr);
  const peak = Math.max(0, ...meal.h.filter((v) => v != null));
  const cap = Math.max(1, Math.ceil(costs.capMult * peak));
  const qty = Math.min(raw, cap);
  const { left, short } = expectedGap(cal, mu, flag, qty);
  return {
    mu, flag, price, unitCost, cu, co, cr, raw, cap, qty, capped: raw > cap, left, short,
    cost: co * left + cu * short,
    p10: quantileAt(cal, mu, flag, 0.1), p50: quantileAt(cal, mu, flag, 0.5), p90: quantileAt(cal, mu, flag, 0.9),
    last: [...meal.h].reverse().find((v) => v != null) ?? null,
  };
}
