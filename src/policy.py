"""FR-03 (quantity rule), FR-04 (policy simulation), FR-05 (uncertainty + override), NFR-01/02.

Newsvendor logic
    Cu (cost of one unit SHORT) = price - unit_cost + shortage_penalty
    Co (cost of one unit EXTRA) = unit_cost - salvage
    prepare the demand quantile at the critical ratio  Cu / (Cu + Co),
    then clip at the shelf-life cap (max_prep_qty).  The cap is never overridden (NFR-01).
"""
from datetime import datetime

import numpy as np
import pandas as pd
from scipy.stats import nbinom

from .common import OVERRIDE_LOG


# ---------------------------------------------------------------- costs
def item_costs(cfg, item, penalty_override=None):
    p = cfg["items"][item]
    pen = p["shortage_penalty"]
    if isinstance(penalty_override, dict):
        pen = penalty_override.get(item, pen)
    elif penalty_override is not None:
        pen = penalty_override
    return dict(Cu=p["price"] - p["unit_cost"] + pen, Co=p["unit_cost"] - p["salvage"],
                penalty=pen, cap=p["max_prep_qty"])


def expected_costs(mu, alpha, q, Cu, Co):
    """Closed-form expected waste / shortage units and costs under NB(mu, alpha)."""
    mu, q, Cu, Co = (np.atleast_1d(np.asarray(a, float)) for a in (mu, q, Cu, Co))
    n, p = 1.0 / alpha, (1.0 / alpha) / (1.0 / alpha + mu)
    kmax = int(nbinom.ppf(0.999999, n, p).max()) + 40
    ks = np.arange(0, kmax + 1)[None, :]
    pm = nbinom.pmf(ks, n, p[:, None])
    over = (np.clip(q[:, None] - ks, 0, None) * pm).sum(1)
    under = (np.clip(ks - q[:, None], 0, None) * pm).sum(1)
    return dict(exp_waste_units=over, exp_short_units=under, exp_waste_cost=over * Co,
                exp_lost_sales_cost=under * Cu, exp_total_cost=over * Co + under * Cu)


# ---------------------------------------------------------------- recommendation
def recommend(model, rows, cfg, penalty_override=None, q_interval=None):
    """One recommendation row per input row (order preserved)."""
    rows = rows.reset_index(drop=True)
    lo, hi = q_interval or cfg["interval"]
    mu = model.predict_mu(rows)
    n, p = 1.0 / model.alpha_, (1.0 / model.alpha_) / (1.0 / model.alpha_ + mu)
    costs = [item_costs(cfg, i, penalty_override) for i in rows["item_id"]]
    Cu, Co = np.array([c["Cu"] for c in costs]), np.array([c["Co"] for c in costs])
    cap = np.array([c["cap"] for c in costs])
    cr = np.clip(Cu / (Cu + Co), 1e-6, 1 - 1e-6)
    q_free = nbinom.ppf(cr, n, p)
    q = np.minimum(q_free, cap)                                   # NFR-01: shelf-life cap
    out = pd.DataFrame({
        "service_date": rows["service_date"], "item_id": rows["item_id"],
        "mean_demand": mu, "p10": nbinom.ppf(lo, n, p), "p90": nbinom.ppf(hi, n, p),
        "shortage_penalty": [c["penalty"] for c in costs], "Cu": Cu, "Co": Co,
        "critical_ratio": cr, "q_unconstrained": q_free, "shelf_life_cap": cap,
        "recommended_qty": q.astype(int), "cap_binding": q_free > cap})
    return pd.concat([out, pd.DataFrame(expected_costs(mu, model.alpha_, q, Cu, Co))], axis=1)


# ---------------------------------------------------------------- FR-05 override
def log_override(model, row, override_qty, reason, cfg, penalty_override=None, path=None):
    """Log a manager override with the expected cost change vs. the model advice."""
    row = row.to_frame().T if isinstance(row, pd.Series) else row
    rec = recommend(model, row, cfg, penalty_override).iloc[0]
    if override_qty < 0 or override_qty > rec["shelf_life_cap"]:
        raise ValueError(f"override {override_qty} outside 0..{rec['shelf_life_cap']} "
                         "(shelf-life cap, NFR-01)")
    ec = expected_costs([rec["mean_demand"]], model.alpha_, [override_qty], [rec["Cu"]], [rec["Co"]])
    delta = float(ec["exp_total_cost"][0] - rec["exp_total_cost"])
    record = dict(timestamp=datetime.now().isoformat(timespec="seconds"),
                  service_date=str(row["service_date"].iloc[0])[:10], item_id=rec["item_id"],
                  model_qty=int(rec["recommended_qty"]), override_qty=int(override_qty),
                  reason=reason, expected_cost_model=round(float(rec["exp_total_cost"]), 2),
                  expected_cost_override=round(float(ec["exp_total_cost"][0]), 2),
                  expected_cost_delta=round(delta, 2))
    path = path or OVERRIDE_LOG
    path.parent.mkdir(exist_ok=True)
    pd.DataFrame([record]).to_csv(path, mode="a", header=not path.exists(), index=False)
    return record


# ---------------------------------------------------------------- FR-04 simulation
def _eval_policy(q, D, cw, cl):
    sold = np.minimum(D, q[:, None])
    waste, lost = (q[:, None] - sold) * cw[:, None], (D - sold) * cl[:, None]
    return waste, lost, sold


def simulate_policies(cfg, model, test, truth, n_draws=None, seed=None, source="oracle"):
    """Compare 3 policies on the test horizon.
    source='oracle': draw demand from the synthetic generator's TRUE distribution (fair, not the
                     model's own belief).  source='model': draw from the model's predictive NB
                     (use this with real data, where the true distribution is unknown)."""
    n_draws, seed = n_draws or cfg["mc_draws"], seed if seed is not None else cfg["seed"]
    rows = test.reset_index(drop=True).merge(truth, on=["service_date", "item_id"], how="left")
    mu, R = model.predict_mu(rows), len(rows)
    rec = recommend(model, rows, cfg)
    cap = rec["shelf_life_cap"].to_numpy()
    cw = np.array([item_costs(cfg, i)["Co"] for i in rows["item_id"]])
    cl = np.array([item_costs(cfg, i)["Cu"] for i in rows["item_id"]])
    policies = {
        "1_current_manager_rule": rows["units_prepared"].to_numpy(float),
        "2_forecast_plus_10pct_buffer": np.minimum(np.ceil(mu * (1 + cfg["buffer_policy_pct"])), cap),
        "3_quantile_newsvendor": rec["recommended_qty"].to_numpy(float)}
    rng = np.random.default_rng(seed)
    if source == "oracle":
        k = float(rows["gamma_shape"].iloc[0])
        D = rng.poisson(rows["true_mean"].to_numpy()[:, None] * rng.gamma(k, 1 / k, size=(R, n_draws)))
    else:
        n, p = 1.0 / model.alpha_, (1.0 / model.alpha_) / (1.0 / model.alpha_ + mu)
        D = rng.negative_binomial(n, p[:, None], size=(R, n_draws))
    D_real = rows["true_demand"].to_numpy(float)[:, None]

    out, by_item = [], []
    for name, q in policies.items():
        assert (q <= cap + 1e-9).all(), "policy exceeded the shelf-life cap (NFR-01)"
        w, l, s = _eval_policy(q, D, cw, cl)
        tot = (w + l).sum(0)
        wr, lr, _ = _eval_policy(q, D_real, cw, cl)
        out.append(dict(policy=name, mc_waste_cost=w.sum(0).mean(), mc_lost_sales_cost=l.sum(0).mean(),
                        mc_total_cost=tot.mean(), mc_total_p05=np.percentile(tot, 5),
                        mc_total_p95=np.percentile(tot, 95),
                        mc_fill_rate=float(np.mean(s.sum(0) / D.sum(0))),
                        mc_stockout_prob=float((D > q[:, None]).mean()), units_prepared=q.sum(),
                        realized_waste_cost=wr.sum(), realized_lost_sales_cost=lr.sum(),
                        realized_total_cost=(wr + lr).sum()))
        bi = pd.DataFrame({"item_id": rows["item_id"], "total": (w + l).mean(1)}).groupby("item_id").sum()
        by_item.append(bi.rename(columns={"total": name}))
    return pd.DataFrame(out), pd.concat(by_item, axis=1).reset_index(), policies, rows


def savings_statement(cfg, policy_df, n_days, n_items, source="oracle"):
    """NFR-02: every savings number declares its costs, assumptions and time horizon."""
    base = policy_df.set_index("policy")
    b, a = base.loc["1_current_manager_rule", "mc_total_cost"], base.loc["3_quantile_newsvendor", "mc_total_cost"]
    lines = [
        "SAVINGS ESTIMATE (NFR-02)", "=" * 60,
        f"Time horizon : {n_days} service days (the held-out test week), {n_items} items.",
        f"Baseline     : current manager rule (prepare {cfg['manager_rule']['buffer']} x mean of last "
        f"{cfg['manager_rule']['window']} days' sales, sell-out days counted x{cfg['manager_rule']['stockout_uplift']}).",
        f"Alternative  : quantile (newsvendor) policy from the censor-aware NB model.",
        f"Expected total cost (waste + lost sales): Rs {b:,.0f} -> Rs {a:,.0f}  "
        f"(saving Rs {b - a:,.0f} = {100 * (b - a) / b:.1f}% over the horizon).",
        "", "Cost assumptions (Rs per unit; from config.yaml):",
        "  item | price | unit_cost | salvage | shortage_penalty | shelf_life_h | max_prep_qty"]
    for i, p in cfg["items"].items():
        lines.append(f"  {i} | {p['price']} | {p['unit_cost']} | {p['salvage']} | {p['shortage_penalty']} "
                     f"| {p['shelf_life_hours']} | {p['max_prep_qty']}")
    lines += ["", "Other assumptions:",
              f"  - waste cost = leftover x (unit_cost - salvage); lost-sales cost = shortage x "
              f"(price - unit_cost + shortage_penalty).",
              f"  - {cfg['mc_draws']} Monte Carlo draws, seed {cfg['seed']}; demand drawn from the "
              f"{'synthetic generator (true distribution)' if source == 'oracle' else 'fitted model'}.",
              "  - Savings do NOT extrapolate beyond this horizon; no labour, energy or food-safety "
              "judgement is included. Quantities never exceed the shelf-life cap (NFR-01)."]
    return "\n".join(lines)
