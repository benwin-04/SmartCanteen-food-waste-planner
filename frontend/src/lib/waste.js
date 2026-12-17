import { shortDate } from "./format.js";

export const WEEKDAYS = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"];
export const weekdayOf = (iso) => (new Date(iso + "T00:00:00").getDay() + 6) % 7;

const MEAL_ORDER = ["Breakfast", "Lunch", "Dinner"];
const rank = (key, name) => (key === "meal" && MEAL_ORDER.includes(name) ? MEAL_ORDER.indexOf(name) : 99);
export const orderMeals = (list) => [...list].sort((a, b) => rank("meal", a) - rank("meal", b) || a.localeCompare(b));

export function groupSum(rows, key) {
  const m = new Map();
  for (const r of rows) {
    const g = m.get(r[key]) || { name: r[key], kg: 0, cost: 0, n: 0 };
    g.kg += r.kg; g.cost += r.cost; g.n += 1;
    m.set(r[key], g);
  }
  return [...m.values()].sort((a, b) => rank(key, a.name) - rank(key, b.name) || a.name.localeCompare(b.name)).map((g) => ({ ...g, kg: Math.round(g.kg * 100) / 100, cost: Math.round(g.cost * 100) / 100 }));
}

export function daily(rows) {
  const m = new Map();
  for (const r of rows) m.set(r.date, (m.get(r.date) || 0) + r.kg);
  return [...m.entries()].sort().map(([date, kg]) => ({ date, label: shortDate(date), kg: Math.round(kg * 100) / 100 }));
}

export function kpis(rows) {
  const kg = rows.reduce((a, r) => a + r.kg, 0);
  const cost = rows.reduce((a, r) => a + r.cost, 0);
  return { kg, cost, n: rows.length, avg: rows.length ? kg / rows.length : 0, days: new Set(rows.map((r) => r.date)).size };
}

export function weekdayMeal(rows, meals) {
  const acc = {};
  for (const r of rows) {
    const k = WEEKDAYS[weekdayOf(r.date)] + "|" + r.meal;
    (acc[k] ||= []).push(r.kg);
  }
  const cells = {};
  for (const k in acc) cells[k] = acc[k].reduce((a, b) => a + b, 0) / acc[k].length;
  return { rows: WEEKDAYS, cols: meals, cells };
}
