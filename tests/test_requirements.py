"""Requirement-to-test mapping: one or more tests per FR / NFR / AT.
Run:  pytest -v        (run_all.py saves the log to outputs/test_log.txt)
"""
import numpy as np
import pandas as pd
import pytest
from scipy.stats import nbinom

from src import evidence as ev
from src.forecast import DemandModel
from src.policy import log_override, recommend, savings_statement, simulate_policies
from src.validate import add_censor_flag, check_balance, inject_errors, validate


# ------------------------------------------------------------------ FR-01
def test_FR01_clean_data_passes_balance_check(data):
    assert len(validate(data["log"])["balance"]) == 0


def test_FR01_catches_injected_errors(data):
    bad, idx = inject_errors(data["log"], n=5, seed=1)
    assert set(check_balance(bad).index) == set(idx)


def test_FR01_documented_disposal_is_accepted_undocumented_is_flagged(data):
    r = data["log"][data["log"]["other_disposal_units"] > 0]
    assert len(r) > 0
    assert len(check_balance(r)) == 0                       # documented -> passes
    undocumented = r.assign(other_disposal_units=0)
    assert len(check_balance(undocumented)) == len(r)       # undocumented -> flagged


# ------------------------------------------------------------------ FR-02
def test_FR02_time_split_has_no_leakage(data):
    assert data["train"]["service_date"].max() < data["test"]["service_date"].min()


def test_FR02_candidate_beats_both_baselines_on_true_demand(cfg, data, models):
    naive, aware = models
    t = ev.fr02_table(cfg, data["log"], data["test"], naive, aware, data["truth"]).set_index("model")
    w = t["WAPE_vs_true_demand"]
    assert w["C2_NB_GLM_censor_aware"] < w["A_same_weekday_last_week"]
    assert w["C2_NB_GLM_censor_aware"] < w["B_rolling_7day_mean"]


# ------------------------------------------------------------------ FR-03
def test_FR03_censor_flag_marks_sold_out_rows(data):
    c = add_censor_flag(data["log"])
    assert c["censored"].sum() > 0
    assert (c.loc[c["censored"] == 1, "leftover_units"] == 0).all()
    assert (c.loc[c["leftover_units"] > 0, "censored"] == 0).all()


def test_FR03_quantity_rule_matches_critical_ratio(cfg, data, models):
    _, aware = models
    r = recommend(aware, data["test"], cfg)
    r = r[~r["cap_binding"]]
    mu, a = r["mean_demand"].to_numpy(), aware.alpha_
    n, p = 1 / a, (1 / a) / (1 / a + mu)
    q = r["recommended_qty"].to_numpy()
    assert (nbinom.cdf(q, n, p) >= r["critical_ratio"].to_numpy() - 1e-9).all()
    assert (nbinom.cdf(q - 1, n, p) < r["critical_ratio"].to_numpy()).all()


# ------------------------------------------------------------------ FR-04
def test_FR04_three_policies_costs_add_up_and_match_manual_replay(cfg, data, models):
    _, aware = models
    pol, _, _, rows = simulate_policies(cfg, aware, data["test"], data["truth"], n_draws=300)
    assert len(pol) == 3
    assert np.allclose(pol["mc_total_cost"], pol["mc_waste_cost"] + pol["mc_lost_sales_cost"])
    # independent hand calculation of the manager policy on the realised test week
    co = rows["item_id"].map(lambda i: cfg["items"][i]["unit_cost"] - cfg["items"][i]["salvage"])
    cu = rows["item_id"].map(lambda i: cfg["items"][i]["price"] - cfg["items"][i]["unit_cost"]
                             + cfg["items"][i]["shortage_penalty"])
    q, d = rows["units_prepared"], rows["true_demand"]
    waste = ((q - np.minimum(q, d)) * co).sum()
    lost = ((d - np.minimum(q, d)) * cu).sum()
    m = pol.set_index("policy").loc["1_current_manager_rule"]
    assert m["realized_waste_cost"] == pytest.approx(waste)
    assert m["realized_lost_sales_cost"] == pytest.approx(lost)


# ------------------------------------------------------------------ FR-05
def test_FR05_per_item_uncertainty_band_is_ordered(cfg, data, models):
    _, aware = models
    r = recommend(aware, data["test"], cfg)
    assert (r["p10"] < r["p90"]).all()
    assert ((r["p10"] <= r["mean_demand"]) & (r["mean_demand"] <= r["p90"])).all()


def test_FR05_override_is_logged_with_expected_cost_delta(cfg, data, models, tmp_path):
    _, aware = models
    rows = data["test"].reset_index(drop=True)
    rec = recommend(aware, rows, cfg)
    i = int(rec.index[(~rec["cap_binding"]) & (rec["recommended_qty"] + 10 <= rec["shelf_life_cap"])][0])
    path = tmp_path / "override_log.csv"
    out = log_override(aware, rows.iloc[i], rec.loc[i, "recommended_qty"] + 10, "test: extra for fest",
                       cfg, path=path)
    logged = pd.read_csv(path)
    assert len(logged) == 1 and logged.loc[0, "override_qty"] == out["override_qty"]
    assert out["expected_cost_delta"] > 0          # model qty is the cost-minimising quantity


def test_FR05_override_above_shelf_life_cap_is_rejected(cfg, data, models, tmp_path):
    _, aware = models
    row = data["test"].reset_index(drop=True).iloc[0]
    cap = cfg["items"][row["item_id"]]["max_prep_qty"]
    with pytest.raises(ValueError):
        log_override(aware, row, cap + 1, "too many", cfg, path=tmp_path / "x.csv")


# ------------------------------------------------------------------ NFR
def test_NFR01_cap_never_exceeded_even_with_extreme_penalty(cfg, data, models):
    _, aware = models
    r = recommend(aware, data["test"], cfg, penalty_override=1e6)
    assert (r["recommended_qty"] <= r["shelf_life_cap"]).all()
    assert r["cap_binding"].any()


def test_NFR02_savings_statement_declares_costs_assumptions_horizon(cfg, data, models):
    _, aware = models
    pol, *_ = simulate_policies(cfg, aware, data["test"], data["truth"], n_draws=200)
    txt = savings_statement(cfg, pol, n_days=6, n_items=len(cfg["items"]))
    for needle in ["Time horizon", "Cost assumptions", "shortage_penalty", "Monte Carlo", *cfg["items"]]:
        assert needle in txt


def test_NFR03_manual_exclusion_removes_day_from_training(cfg, data, models):
    _, aware = models
    closure = pd.Timestamp(data["log"].loc[data["log"]["closure_flag"] == 1, "service_date"].iloc[0])
    assert closure not in aware.train_dates_                       # flagged closure day auto-excluded
    day = pd.Timestamp(data["train"].loc[data["train"]["closure_flag"] == 0, "service_date"].iloc[5])
    m2 = DemandModel(cfg, True).fit(data["train"], manual_exclusions=[day])
    assert day not in m2.train_dates_ and m2.n_excluded_ > aware.n_excluded_
    assert np.abs(m2.predict_mu(data["test"]) - aware.predict_mu(data["test"])).max() > 0


# ------------------------------------------------------------------ Acceptance tests
def test_AT01_best_seller_sells_out_early__sales_are_not_demand(cfg, data, models):
    naive, aware = models
    best, rows, per_item = ev.at01_evidence(data["train"], naive, aware, data["truth"])
    assert len(rows) > 0 and (rows["censored"] == 1).all()
    assert (rows["units_sold"] <= rows["true_demand"]).all()
    assert rows["units_sold"].mean() < rows["true_demand"].mean()       # sales understate demand
    assert rows["censor_aware_forecast"].mean() > rows["naive_forecast"].mean()
    err = lambda c: abs(rows[c].mean() - rows["true_demand"].mean())    # noqa: E731
    assert err("censor_aware_forecast") < err("naive_forecast")
    nxt = data["test"][data["test"]["service_date"] == data["test"]["service_date"].min()]
    adv = ev.at01_advice(cfg, naive, aware, nxt, best).set_index("model")
    assert adv.loc["censor-aware", "recommended_qty"] > adv.loc["naive (sales = demand)", "recommended_qty"]


def test_AT02_event_cancelled__advice_responds_to_event_feature(cfg, data, models):
    _, aware = models
    ev_rows = data["test"][data["test"]["event_flag"] == 1]
    assert len(ev_rows) > 0
    out = ev.at02_evidence(cfg, aware, ev_rows)
    assert (out["forecast_event_cancelled"] < out["forecast_with_event"]).all()
    assert (out["qty_change"] <= 0).all() and out["qty_change"].sum() < 0


def test_AT03_penalty_change__quantity_and_cost_tradeoff(cfg, data, models):
    _, aware = models
    day = data["test"][data["test"]["service_date"] == data["test"]["service_date"].min()]
    out = ev.at03_evidence(cfg, aware, day)
    q = out.pivot(index="item_id", columns="penalty_scale", values="recommended_qty")
    assert (q.diff(axis=1).iloc[:, 1:] >= 0).all().all()                # higher penalty -> never fewer
    assert q[4.0].sum() > q[0.0].sum()
    g = out.groupby("penalty_scale")[["exp_short_units", "exp_waste_units"]].sum()
    assert g["exp_short_units"].is_monotonic_decreasing                 # fewer shortages ...
    assert g["exp_waste_units"].is_monotonic_increasing                 # ... bought with more waste
    assert (out["regret_of_not_updating"] >= -1e-9).all()               # keeping old qty never cheaper
