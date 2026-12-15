"""Evidence builders shared by run_all.py (files/plots) and tests (assertions)."""
import numpy as np
import pandas as pd

from .forecast import last_week_baseline, rolling_baseline
from .policy import expected_costs, item_costs, recommend
from .validate import add_censor_flag


def metrics(actual, pred):
    a, p = np.asarray(actual, float), np.asarray(pred, float)
    return dict(MAE=np.abs(a - p).mean(), WAPE=np.abs(a - p).sum() / a.sum(), Bias=(p - a).mean())


def censoring_summary(train):
    t = add_censor_flag(train[train["closure_flag"] == 0])
    g = t.groupby("item_id")
    return pd.DataFrame({"services": g.size(), "stockout_services": g["censored"].sum(),
                         "censored_share": g["censored"].mean(), "avg_prepared": g["units_prepared"].mean(),
                         "avg_sold": g["units_sold"].mean(), "avg_leftover": g["leftover_units"].mean()}
                        ).reset_index()


def fr02_table(cfg, log, test, naive, aware, truth):
    """Baselines vs candidate on the time-based test week."""
    rows = test.reset_index(drop=True).merge(truth, on=["service_date", "item_id"], how="left")
    preds = {"A_same_weekday_last_week": last_week_baseline(log, rows),
             "B_rolling_7day_mean": rolling_baseline(log, rows),
             "C1_NB_GLM_naive (sales=demand)": naive.predict_mu(rows),
             "C2_NB_GLM_censor_aware": aware.predict_mu(rows)}
    out = []
    for name, p in preds.items():
        m = metrics(rows["true_demand"], p)
        row = dict(model=name, MAE_vs_true_demand=m["MAE"], WAPE_vs_true_demand=m["WAPE"],
                   Bias_vs_true_demand=m["Bias"], WAPE_vs_observed_sales=metrics(rows["units_sold"], p)["WAPE"])
        if name.startswith("C"):
            mdl = naive if name.startswith("C1") else aware
            lo, hi = mdl.quantile(rows, cfg["interval"][0]), mdl.quantile(rows, cfg["interval"][1])
            row["P10_P90_coverage_of_true_demand"] = float(((rows["true_demand"] >= lo) &
                                                            (rows["true_demand"] <= hi)).mean())
        out.append(row)
    return pd.DataFrame(out)


def at01_evidence(train, naive, aware, truth):
    """Best seller sells out early: censored rows, naive vs censor-aware forecast vs truth."""
    t = add_censor_flag(train[train["closure_flag"] == 0]).merge(truth, on=["service_date", "item_id"])
    best = t.groupby("item_id")["units_sold"].sum().idxmax()
    rows = t[(t["item_id"] == best) & (t["censored"] == 1)].copy()
    rows["naive_forecast"] = naive.predict_mu(rows)
    rows["censor_aware_forecast"] = aware.predict_mu(rows)
    cols = ["service_date", "item_id", "units_prepared", "units_sold", "leftover_units", "censored",
            "naive_forecast", "censor_aware_forecast", "true_demand"]
    allc = t[t["censored"] == 1].copy()
    allc["naive_forecast"], allc["censor_aware_forecast"] = naive.predict_mu(allc), aware.predict_mu(allc)
    per_item = allc.groupby("item_id")[["units_sold", "naive_forecast", "censor_aware_forecast",
                                        "true_demand"]].mean().reset_index()
    return best, rows[cols], per_item


def at01_advice(cfg, naive, aware, next_rows, item):
    r = next_rows[next_rows["item_id"] == item]
    out = []
    for nm, m in [("naive (sales = demand)", naive), ("censor-aware", aware)]:
        rec = recommend(m, r, cfg).iloc[0]
        out.append(dict(model=nm, item_id=item, forecast_mean=rec["mean_demand"], p90=rec["p90"],
                        recommended_qty=rec["recommended_qty"]))
    return pd.DataFrame(out)


def at02_evidence(cfg, aware, event_rows):
    """Planned event cancelled: flip event_flag 1 -> 0 and compare advice."""
    cancelled = event_rows.copy()
    cancelled["event_flag"] = 0
    a, b = recommend(aware, event_rows, cfg), recommend(aware, cancelled, cfg)
    return pd.DataFrame({"service_date": a["service_date"], "item_id": a["item_id"],
                         "forecast_with_event": a["mean_demand"], "forecast_event_cancelled": b["mean_demand"],
                         "qty_with_event": a["recommended_qty"], "qty_event_cancelled": b["recommended_qty"],
                         "qty_change": b["recommended_qty"] - a["recommended_qty"]})


def at03_evidence(cfg, aware, rows, scales=(0.0, 0.5, 1.0, 2.0, 4.0)):
    """Mentor changes the shortage penalty: quantity and expected-cost trade-off."""
    base = recommend(aware, rows, cfg)
    out = []
    for s in scales:
        ov = {i: cfg["items"][i]["shortage_penalty"] * s for i in cfg["items"]}
        r = recommend(aware, rows, cfg, penalty_override=ov)
        stale = expected_costs(r["mean_demand"], aware.alpha_, base["recommended_qty"], r["Cu"], r["Co"])
        out.append(pd.DataFrame({
            "penalty_scale": s, "item_id": r["item_id"], "shortage_penalty": r["shortage_penalty"],
            "critical_ratio": r["critical_ratio"], "recommended_qty": r["recommended_qty"],
            "exp_waste_units": r["exp_waste_units"], "exp_short_units": r["exp_short_units"],
            "exp_waste_cost": r["exp_waste_cost"], "exp_lost_sales_cost": r["exp_lost_sales_cost"],
            "exp_total_cost": r["exp_total_cost"], "qty_if_penalty_unchanged": base["recommended_qty"],
            "exp_total_cost_if_qty_unchanged": stale["exp_total_cost"],
            "regret_of_not_updating": stale["exp_total_cost"] - r["exp_total_cost"]}))
    return pd.concat(out, ignore_index=True)


def spot_check(cfg, aware, spot):
    """Score the model on the 2 real spot-count days (data/spot_counts.csv, same schema as the log)."""
    s = add_censor_flag(spot)
    s["forecast_mean"] = aware.predict_mu(s)
    s["abs_error"] = (s["forecast_mean"] - s["units_sold"]).abs()
    s["note"] = np.where(s["censored"] == 1, "sold out: observed sales are a LOWER bound on demand", "")
    return s[["service_date", "item_id", "units_prepared", "units_sold", "censored", "forecast_mean",
              "abs_error", "note"]]
