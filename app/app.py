"""Smart Canteen Food Waste Planner - manager app.   Run:  streamlit run app/app.py

FR-05  per-item uncertainty (P10-P90) + manager override (logged with expected cost change)
NFR-01 recommendations and overrides can never exceed the shelf-life cap
NFR-03 closure / unusual days can be excluded from training by hand
AT-02  tick/untick 'event today'      AT-03  change the shortage-penalty multiplier
"""
import sys
import warnings
from pathlib import Path

import matplotlib.pyplot as plt
import pandas as pd
import streamlit as st

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
from src.common import (OVERRIDE_LOG, load_config, load_log, load_manual_exclusions,  # noqa: E402
                        save_manual_exclusions)
from src.forecast import DemandModel  # noqa: E402
from src.policy import log_override, recommend  # noqa: E402

st.set_page_config(page_title="Smart Canteen Planner", layout="wide")
cfg, log = load_config(), load_log()


@st.cache_resource
def fit_model(excl_key):
    return DemandModel(cfg, censor_aware=True).fit(log, list(excl_key))


excl = load_manual_exclusions()
model = fit_model(tuple(str(d) for d in excl))

st.title("Smart Canteen Food Waste Planner")
st.caption(f"Censor-aware demand model trained on {model.n_train_} item-services "
           f"({model.n_censored_} sold-out services treated as 'demand >= sold'; "
           f"{model.n_excluded_} closure/excluded rows left out).")

# ------------------------------------------------------------ inputs
with st.sidebar:
    st.header("Next service")
    last = log["service_date"].max()
    nxt = last + pd.Timedelta(days=1)
    if nxt.dayofweek == 6:
        nxt += pd.Timedelta(days=1)
    date = st.date_input("Service date", nxt.date())
    day_type = st.selectbox("Day type", ["normal", "exam", "pre_holiday"])
    event = st.checkbox("Planned event today (event_flag)", value=False)
    rain = st.checkbox("Rain expected", value=False)
    promo = st.checkbox("Promo price band", value=False)
    mult = st.slider("Shortage-penalty multiplier (x config)", 0.0, 4.0, 1.0, 0.25)
    st.caption("1.0 = penalties from config.yaml. Raising it means stock-outs hurt more.")

rows = pd.DataFrame({"service_date": pd.Timestamp(date), "item_id": list(cfg["items"])})
rows["meal_slot"] = rows["item_id"].map(lambda i: cfg["items"][i]["meal_slot"])
rows["price_band"] = "promo" if promo else "regular"
rows["event_flag"], rows["day_type"], rows["rain_flag"] = int(event), day_type, int(rain)
ov = {i: cfg["items"][i]["shortage_penalty"] * mult for i in cfg["items"]}
rec = recommend(model, rows, cfg, penalty_override=ov)

# ------------------------------------------------------------ recommendations
st.subheader(f"Recommended prep quantities - {date:%a %d %b %Y}")
show = rec[["item_id", "mean_demand", "p10", "p90", "critical_ratio", "shelf_life_cap",
            "recommended_qty", "exp_waste_cost", "exp_lost_sales_cost", "exp_total_cost"]].copy()
show["note"] = ["capped by shelf life" if b else "" for b in rec["cap_binding"]]
st.dataframe(show.round(2), hide_index=True)

fig, ax = plt.subplots(figsize=(8, 3))
y = range(len(rec))
ax.hlines(y, rec["p10"], rec["p90"], color="#2F6DB5", lw=6, alpha=0.35, label="P10-P90 demand")
ax.plot(rec["mean_demand"], y, "o", color="#2F6DB5", label="forecast mean")
ax.plot(rec["recommended_qty"], y, "s", color="#3A9A5B", label="recommended qty")
ax.set_yticks(list(y), rec["item_id"]), ax.invert_yaxis(), ax.legend(fontsize=7)
ax.set_xlabel("units")
ax.set_title("Per-item demand uncertainty")
st.pyplot(fig)
st.caption("Costs: Rs per unit from config.yaml. Expected costs are for this single service under the model.")

# ------------------------------------------------------------ manager override
st.subheader("Manager override (FR-05)")
reason = st.text_input("Reason for override (required)", placeholder="e.g. department fest announced")
cols = st.columns(3)
new_q = {}
for k, r in rec.iterrows():
    with cols[k % 3]:
        new_q[r["item_id"]] = st.number_input(f"{r['item_id']} (cap {int(r['shelf_life_cap'])})", 0,
                                              int(r["shelf_life_cap"]), int(r["recommended_qty"]), key=f"q_{k}")
if st.button("Save overrides to log"):
    changed = [i for i, r in rec.set_index("item_id").iterrows() if new_q[i] != int(r["recommended_qty"])]
    if not reason.strip():
        st.error("Please give a reason.")
    elif not changed:
        st.info("No quantity differs from the model advice.")
    else:
        for i in changed:
            out = log_override(model, rows[rows["item_id"] == i].iloc[0], new_q[i], reason, cfg, penalty_override=ov)
            st.success(f"{i}: {out['model_qty']} -> {out['override_qty']} "
                       f"(expected cost change Rs {out['expected_cost_delta']:+.0f})")
if OVERRIDE_LOG.exists():
    with st.expander("Override log"):
        st.dataframe(pd.read_csv(OVERRIDE_LOG), hide_index=True)

# ------------------------------------------------------------ closure days
st.subheader("Unusual / closure days (NFR-03)")
dates = sorted(log["service_date"].dt.date.unique())
chosen = st.multiselect("Exclude these days from training", dates, default=[d.date() for d in excl
                                                                           if d.date() in dates])
if st.button("Save exclusions and retrain"):
    save_manual_exclusions(chosen, "manual correction in app")
    st.cache_resource.clear()
    st.rerun()
st.caption("Days flagged closure_flag = 1 in the log are always excluded automatically.")
