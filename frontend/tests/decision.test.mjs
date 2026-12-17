// Checks that the browser-side quantile + newsvendor maths equals the Python implementation.
import test from "node:test";
import assert from "node:assert/strict";
import { readFileSync } from "node:fs";
import { quantileAt, unitCosts, criticalRatio, recommendQty, expectedGap, scenarioIndex, planItem } from "../src/lib/decision.js";

const cal = JSON.parse(readFileSync(new URL("../public/data/calibration.json", import.meta.url)));
const fx = JSON.parse(readFileSync(new URL("./parity.json", import.meta.url)));
const c = { costRatio: fx.cost_params.cost_ratio, salvageRatio: fx.cost_params.salvage_ratio, penaltyRatio: fx.cost_params.penalty_ratio };

test("quantiles match python", () => {
  for (const k of fx.cases) for (const [u, v] of Object.entries(k.quantiles))
    assert.ok(Math.abs(quantileAt(cal, k.mu, k.flag, Number(u)) - v) < 1e-6, `u=${u} mu=${k.mu}`);
});

test("unit costs and recommended quantity match python", () => {
  let exact = 0;
  for (const k of fx.cases) {
    const { cu, co } = unitCosts(k.price, k.base, c);
    assert.ok(Math.abs(cu - k.cu) < 1e-9 && Math.abs(co - k.co) < 1e-9);
    const q = recommendQty(cal, k.mu, k.flag, criticalRatio(cu, co));
    assert.ok(Math.abs(q - k.qty) <= 1);
    if (q === k.qty) exact++;
  }
  assert.ok(exact / fx.cases.length > 0.99, "quantities should match exactly (ceil edge cases aside)");
});

test("expected leftover / short match python", () => {
  for (const k of fx.cases) {
    const g = expectedGap(cal, k.mu, k.flag, k.qty);
    assert.ok(Math.abs(g.left - k.left) < 1e-6 && Math.abs(g.short - k.short) < 1e-6);
  }
});

test("scenario index layout and monotone quantiles", () => {
  assert.equal(scenarioIndex({ promo: 1, feat: 1, disc: 3 }), 15);
  assert.equal(scenarioIndex({ promo: 0, feat: 1, disc: 2 }), 6);
  for (const k of fx.cases) {
    let prev = -1;
    for (let u = 0.05; u < 0.96; u += 0.05) {
      const q = quantileAt(cal, k.mu, k.flag, u);
      assert.ok(q >= prev - 1e-9);
      prev = q;
    }
  }
});

test("a higher shortage penalty never lowers the recommendation; cap binds", () => {
  const meal = { bp: 100, f: Array(16).fill(200), h: [180, 220, 210] };
  const sc = { promo: 0, feat: 0, disc: 0 };
  const lo = planItem(cal, meal, sc, { ...c, penaltyRatio: 0, capMult: 5 });
  const hi = planItem(cal, meal, sc, { ...c, penaltyRatio: 1, capMult: 5 });
  assert.ok(hi.qty >= lo.qty);
  const capped = planItem(cal, meal, sc, { ...c, penaltyRatio: 1, capMult: 0.5 });
  assert.equal(capped.qty, Math.ceil(0.5 * 220));
  assert.ok(capped.capped);
});

test("price below unit cost -> nothing to prepare", () => {
  const meal = { bp: 100, f: Array(16).fill(200), h: [200] };
  const p = planItem(cal, meal, { promo: 0, feat: 0, disc: 3 }, { costRatio: 0.9, salvageRatio: 0, penaltyRatio: 0, capMult: 3 });
  assert.equal(p.qty, 0);
});
