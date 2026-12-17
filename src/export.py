"""Build every static file the website reads (JSON + CSV). Run via scripts/build_artifacts.py."""
from __future__ import annotations

import json
import time
from pathlib import Path

import numpy as np
import pandas as pd

from src import real_demand as rd
from src.waste_log import signal_check
from src.waste_model import load_and_validate

NEXT_WEEKS_SHOWN = 52
TEST_WEEKS = list(range(rd.SPLIT["cal_end"] + 1, rd.SPLIT["test_end"] + 1))


def _num(v, nd=None):
    if v is None or (isinstance(v, float) and np.isnan(v)):
        return None
    v = float(v)
    return round(v, nd) if nd is not None else (int(v) if v == int(v) else v)


def _dump(obj, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, separators=(",", ":"), default=lambda o: o.item() if hasattr(o, "item") else str(o)), encoding="utf-8")


def build_all(demand_csv, waste_csv, out_dir, log=print, n_boot=2000, seed=0):
    out = Path(out_dir)
    t0 = time.time()
    df = rd.load_demand(demand_csv)
    R = rd.run_protocol(df, log=log, n_boot=n_boot)
    cal, te, P, N, mu_grid = R["calibration"], R["test"], R["panel"], R["next_rows"], R["mu_grid"]
    cp = R["cost_params"]
    nxt = R["meta"]["next_week"]

    # ---------------- waste log (real canteen records)
    raw_waste = pd.read_csv(waste_csv)
    waste = load_and_validate(raw_waste)
    sig = signal_check(raw_waste)
    dates = sorted(waste.Date.dt.strftime("%Y-%m-%d").unique())
    di = {d: i for i, d in enumerate(dates)}
    cats = {c: sorted(waste[c].unique()) for c in ["Meal", "Canteen_Section", "Food_Category"]}
    rows = [[di[d.strftime("%Y-%m-%d")], cats["Meal"].index(m), cats["Canteen_Section"].index(s), cats["Food_Category"].index(c),
             round(float(k), 2), round(float(p), 2)]
            for d, m, s, c, k, p in zip(waste.Date, waste.Meal, waste.Canteen_Section, waste.Food_Category,
                                        waste.Waste_Weight_kg, waste.Unit_Price_per_kg)]
    _dump(dict(dates=dates, meals=cats["Meal"], sections=cats["Canteen_Section"], categories=cats["Food_Category"],
               columns=["date", "meal", "section", "category", "kg", "price_per_kg"], rows=rows), out / "waste_log.json")

    # ---------------- per-centre series files
    n_series = 0
    centers = []
    keys = P.keys
    last_obs = P.orders.loc[nxt - NEXT_WEEKS_SHOWN:nxt - 1]
    bt = te.set_index(["sid", "week"]).mu
    for cid, grp in N.groupby("center_id"):
        meals = []
        for i in grp.index:
            sid = int(N.sid[i])
            hist = last_obs[sid].values
            h = [None if np.isnan(v) else int(v) for v in hist]
            btv = [(_num(bt.get((sid, w)), 1)) for w in TEST_WEEKS]
            tail8 = hist[-8:]
            meals.append(dict(m=int(N.meal_id[i]), bp=_num(np.exp(N.lbp[i]), 2), cp=_num(R["last_cp"][i], 2),
                              pr=int(N.promo_l1[i]), ft=int(N.feat_l1[i]),
                              a8=_num(np.nanmean(tail8), 1), h=h, bt=btv, f=[_num(v, 1) for v in mu_grid[i]]))
        meals.sort(key=lambda r: -(r["a8"] or 0))
        n_series += len(meals)
        _dump(dict(center=int(cid), weeks=[nxt - NEXT_WEEKS_SHOWN, nxt - 1], test_weeks=[TEST_WEEKS[0], TEST_WEEKS[-1]],
                   meals=meals), out / "series" / f"c{int(cid)}.json")
        centers.append(dict(id=int(cid), meals=len(meals), weekly_units=_num(sum(m["a8"] or 0 for m in meals), 0),
                            promo_last_week=int(sum(m["pr"] for m in meals))))
    centers.sort(key=lambda r: r["id"])
    _dump(centers, out / "centers.json")
    _dump(cal, out / "calibration.json")
    log(f"[{time.time()-t0:5.0f}s] wrote {n_series:,} series in {len(centers)} centre files")

    # ---------------- model card
    rng = np.random.default_rng(seed)
    samp = te.sample(1500, random_state=seed)
    weekly = te.groupby("week").agg(actual=("y", "sum"), model=("mu", "sum"), last_week=("b_last", "sum"),
                                    rolling4=("b_roll4", "sum")).reset_index()
    pb = R["policy"]
    model = dict(
        meta=R["meta"], cost_params=cp, metrics=R["metrics"], seasonal=R["seasonal"], segments=R["segments"],
        intervals=R["intervals"], policy=pb, penalty_sweep=R["penalty_sweep"], importance=R["importance"][:12],
        effects={k: v for k, v in R["effects"].items() if not k.startswith("_")}, iteration_curve=R["iteration_curve"],
        weekly=weekly.round(0).to_dict("records"),
        scatter=[[int(a), _num(b, 1)] for a, b in zip(samp.y, samp.mu)],
        waste_signal=sig,
        scenarios=dict(promo=list(rd.PROMO_GRID), feat=list(rd.FEAT_GRID), disc=list(rd.DISC_GRID)),
    )
    _dump(model, out / "model.json")

    waste_meta = dict(rows=int(len(waste)), days=int(waste.Date.nunique()), date_min=str(waste.Date.min().date()),
                      date_max=str(waste.Date.max().date()))
    _dump(dict(built=time.strftime("%Y-%m-%d"), demand=dict(rows=R["meta"]["rows"], centers=R["meta"]["centers"], meals=R["meta"]["meals"],
                series=R["meta"]["series"], forecast_series=n_series, weeks=R["meta"]["weeks"], next_week=nxt),
               waste=waste_meta, cost_params=cp), out / "meta.json")

    # ---------------- downloads
    dl = out / "downloads"
    dl.mkdir(parents=True, exist_ok=True)
    qty, cu, co = rd.policy_quantities(te, cal, cp)
    bt_csv = pd.DataFrame(dict(week=te.week.values, center_id=te.center_id.values, meal_id=te.meal_id.values,
                               actual_orders=te.y.values.astype(int), forecast=te.mu.round(1).values,
                               p10=te.p10.round(1).values, p50=te.p50.round(1).values, p90=te.p90.round(1).values,
                               last_week_orders=te.b_last.values, rolling_4wk_mean=te.b_roll4.round(1).values,
                               poisson_regression=te.glm.round(1).values, prep_manager_rule=qty["A"],
                               prep_forecast_plus10=qty["B"], prep_newsvendor=qty["C"]))
    bt_csv.to_csv(dl / "backtest_test_weeks.csv", index=False)

    base_idx = rd.scenario_list().index((0, 0, 0.0))
    mu0 = mu_grid[:, base_idx]
    price0 = np.exp(N.lbp.values)
    flag0 = np.zeros(len(N), int)
    cu0, co0 = rd.unit_costs(price0, price0, cp["cost_ratio"], cp["salvage_ratio"], cp["penalty_ratio"])
    nf = pd.DataFrame(dict(week=nxt, center_id=N.center_id.values, meal_id=N.meal_id.values,
                           base_price=price0.round(2), last_checkout_price=np.round(R["last_cp"], 2),
                           last_week_orders=np.round(np.expm1(N.lag1.values)).astype(int),
                           forecast=mu0.round(1), p10=rd.quantile_at(cal, mu0, flag0, 0.10).round(1),
                           p50=rd.quantile_at(cal, mu0, flag0, 0.50).round(1), p90=rd.quantile_at(cal, mu0, flag0, 0.90).round(1),
                           critical_ratio=rd.critical_ratio(cu0, co0).round(3),
                           recommended_qty=rd.recommend_qty(cal, mu0, flag0, cu0, co0).astype(int),
                           scenario="no promotion, not featured, no discount"))
    nf.to_csv(dl / "next_week_forecast_all_outlets.csv", index=False)
    pd.DataFrame(R["metrics"]).to_csv(dl / "model_metrics.csv", index=False)
    waste.assign(Date=waste.Date.dt.strftime("%Y-%m-%d")).to_csv(dl / "canteen_waste_log_clean.csv", index=False)

    # ---------------- JS parity fixture (the web app re-implements the quantile + newsvendor maths)
    pick = te.sample(250, random_state=seed)
    cu_p, co_p = rd.unit_costs(pick.price, pick.base, cp["cost_ratio"], cp["salvage_ratio"], cp["penalty_ratio"])
    q_p = rd.recommend_qty(cal, pick.mu.values, pick.flag.values, cu_p, co_p)
    left, short = rd.expected_gap(cal, pick.mu.values, pick.flag.values, q_p)
    us = [0.05, 0.1, 0.25, 0.5, 0.75, 0.9, 0.95]
    cases = []
    for i, (mu, fl, pr, bs) in enumerate(zip(pick.mu.values, pick.flag.values, pick.price.values, pick.base.values)):
        cases.append(dict(mu=float(mu), flag=int(fl), price=float(pr), base=float(bs), cu=float(cu_p[i]), co=float(co_p[i]),
                          qty=float(q_p[i]), left=float(left[i]), short=float(short[i]),
                          quantiles={str(u): float(rd.quantile_at(cal, np.array([mu]), np.array([fl]), u)[0]) for u in us}))
    _dump(dict(cost_params=cp, cases=cases), out.parent.parent / "tests" / "parity.json")
    log(f"[{time.time()-t0:5.0f}s] build complete -> {out}")
    return R, sig
