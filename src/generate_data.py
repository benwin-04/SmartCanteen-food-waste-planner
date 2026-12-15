"""Transparent synthetic canteen log.

Demand model (all parameters are in config.yaml):
    lambda = base * dow * day_type * event * rain * promo   (* closure 0.15) (* surprise)
    demand ~ Poisson(lambda * Gamma(k, 1/k))                 (over-dispersed)
    prepared = manager rule (1.10 x mean of last 6 days' sales, sell-out days x1.15) capped by shelf life
    sold = min(demand, prepared)         <- stock-outs CENSOR demand
    leftover = prepared - sold - other_disposal

TRUE demand is written to a separate file used ONLY for evaluation.
"""
import numpy as np
import pandas as pd

from .common import DATA, LOG_PATH, TRUTH_PATH, load_config

DOW = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat"]


def service_dates(cfg):
    start = pd.Timestamp(cfg["start_date"])
    assert start.dayofweek == 0, "start_date must be a Monday"
    return [start + pd.Timedelta(days=7 * w + d) for w in range(cfg["n_weeks"]) for d in range(6)]


def generate(cfg):
    rng = np.random.default_rng(cfg["seed"])
    cal, items = cfg["calendar"], cfg["items"]
    win, buf = cfg["manager_rule"]["window"], cfg["manager_rule"]["buffer"]
    uplift = cfg["manager_rule"]["stockout_uplift"]
    k = cfg["gamma_shape"]
    history = {i: [] for i in items}
    rows, truth = [], []

    for idx, date in enumerate(service_dates(cfg)):
        week, dow = idx // 6, DOW[idx % 6]
        if week == cal["exam_week"]:
            day_type = "exam"
        elif idx in cal["pre_holiday_days"]:
            day_type = "pre_holiday"
        else:
            day_type = "normal"
        event = int(idx in cal["event_days"])
        closure = int(idx in cal["closure_days"])
        rain = int(rng.random() < cal["rain_prob"])

        for item, p in items.items():
            promo = int(rng.random() < cal["promo_prob"])
            lam = p["base_demand"] * cfg["dow_multiplier"][dow] * cfg["day_type_multiplier"][day_type]
            lam *= cfg["event_multiplier"][p["meal_slot"]] if event else 1.0
            lam *= cfg["rain_multiplier"] if rain else 1.0
            lam *= cfg["promo_multiplier"] if promo else 1.0
            if closure:
                lam *= 0.15
            if idx == cal["surprise"]["day"] and item in cal["surprise"]["items"]:
                lam *= cal["surprise"]["multiplier"]
            demand = int(rng.poisson(lam * rng.gamma(k, 1.0 / k)))

            h = history[item]
            prepared = p["base_demand"] if len(h) < win else round(buf * np.mean(h[-win:]))
            prepared = int(min(prepared, p["max_prep_qty"]))
            sold = min(demand, prepared)
            if not closure:                      # manager knows a closure day was abnormal
                h.append(sold * uplift if sold >= prepared else sold)   # rule of thumb on sell-outs

            rows.append(dict(
                service_date=date.date().isoformat(), meal_slot=p["meal_slot"], item_id=item,
                units_prepared=prepared, units_sold=sold, leftover_units=prepared - sold,
                other_disposal_units=0, price_band="promo" if promo else "regular",
                event_flag=event, day_type=day_type, rain_flag=rain, closure_flag=closure))
            truth.append(dict(service_date=date.date().isoformat(), item_id=item,
                              true_demand=demand, true_mean=lam, gamma_shape=k))

    df, tr = pd.DataFrame(rows), pd.DataFrame(truth)

    # Document 3 disposal events (spoiled / staff meal): balance still holds WITH disposal
    cand = df.index[(df.leftover_units >= 3) & (df.closure_flag == 0)].to_numpy()
    for i in rng.choice(cand, size=3, replace=False):
        df.loc[i, "other_disposal_units"] = 3
        df.loc[i, "leftover_units"] -= 3
    return df, tr


def write_all(cfg=None):
    cfg = cfg or load_config()
    DATA.mkdir(exist_ok=True)
    df, tr = generate(cfg)
    df.to_csv(LOG_PATH, index=False)
    tr.to_csv(TRUTH_PATH, index=False)
    sd = cfg["calendar"]["surprise"]
    date = service_dates(cfg)[sd["day"]].date()
    (DATA / "surprise_day_note.md").write_text(
        f"# Surprising demand day (Section 08)\n\n"
        f"- Date: {date}\n- Items: {', '.join(sd['items'])}\n"
        f"- What happened: unannounced department fest, demand x{sd['multiplier']} vs. the normal level.\n"
        f"- event_flag was 0 (the event was NOT in the calendar), so no model feature could predict it.\n"
        f"- Because the manager's prep was normal, these items sold out early -> the sales are CENSORED "
        f"and understate the real demand.\n"
        f"- Replace this note with your own observation from the real spot-count days.\n")
    return df, tr


if __name__ == "__main__":
    d, _ = write_all()
    print(f"wrote {len(d)} rows to {LOG_PATH}")
