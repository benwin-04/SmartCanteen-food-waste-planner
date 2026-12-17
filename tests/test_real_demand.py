"""Unit tests for the real-data demand pipeline (small synthetic fixtures, no Kaggle files needed)."""
import numpy as np
import pandas as pd
import pytest

from src import real_demand as rd


def toy(weeks=70, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for c in (10, 20, 30):
        for m in (1, 2):
            base = rng.uniform(80, 300)
            for w in range(1, weeks + 1):
                promo = int(rng.random() < 0.1)
                price = 100.0 * (0.8 if promo else 1.0)
                rows.append(dict(id=len(rows), week=w, center_id=c, meal_id=m, checkout_price=price, base_price=100.0,
                                 emailer_for_promotion=promo, homepage_featured=0,
                                 num_orders=int(rng.poisson(base * (1.8 if promo else 1.0)) + 1)))
    return pd.DataFrame(rows)


def test_load_demand_rejects_bad_files():
    good = toy()
    assert len(rd.load_demand(good)) == len(good)
    with pytest.raises(ValueError, match="Missing columns"):
        rd.load_demand(good.drop(columns=["num_orders"]))
    with pytest.raises(ValueError, match="Duplicate"):
        rd.load_demand(pd.concat([good, good.iloc[[0]]]))
    bad = good.copy(); bad.loc[0, "num_orders"] = 0
    with pytest.raises(ValueError, match="positive"):
        rd.load_demand(bad)


def test_features_never_look_at_the_future():
    df = rd.load_demand(toy())
    t = 40
    X1 = rd.Panel(df).features()
    future = df.copy()
    future.loc[future.week >= t, "num_orders"] *= 7          # change demand from week t onwards
    X2 = rd.Panel(future).features()
    demand_cols = ["lag1", "lag2", "lag3", "lag4", "lag52", "m4", "m8", "m26", "sd8", "ly3", "age"]
    a, b = X1[X1.week == t].sort_values("sid"), X2[X2.week == t].sort_values("sid")
    pd.testing.assert_frame_equal(a[demand_cols].reset_index(drop=True), b[demand_cols].reset_index(drop=True))
    a1, b1 = X1[X1.week == t + 1].sort_values("sid"), X2[X2.week == t + 1].sort_values("sid")
    assert not np.allclose(a1.lag1.values, b1.lag1.values)    # but next week does see the change


def test_lag_features_are_calendar_aligned():
    df = rd.load_demand(toy())
    X = rd.Panel(df).features()
    row = X[(X.sid == 0) & (X.week == 30)].iloc[0]
    prev = df[(df.center_id == 10) & (df.meal_id == 1) & (df.week == 29)].num_orders.iloc[0]
    assert row.lag1 == pytest.approx(np.log1p(prev))
    assert row.promo == df[(df.center_id == 10) & (df.meal_id == 1) & (df.week == 30)].emailer_for_promotion.iloc[0]


def test_split_is_chronological():
    s = rd.SPLIT
    assert s["train_end"] < s["val_end"] < s["cal_end"] < s["test_end"]


def test_scenario_index_layout_matches_web_app():
    sc = rd.scenario_list()
    assert len(sc) == 16
    assert sc[0] == (0, 0, 0.0) and sc[15] == (1, 1, 0.30)
    assert sc[1 * 8 + 0 * 4 + 2] == (1, 0, 0.20) and sc[0 * 8 + 1 * 4 + 3] == (0, 1, 0.30)


def test_calibrated_quantiles_are_monotone_and_cover():
    rng = np.random.default_rng(1)
    mu = rng.uniform(20, 800, 12000)
    flag = (rng.random(12000) < 0.1).astype(int)
    y = rng.poisson(mu * np.where(flag == 1, 1.0, 1.0)) + 0.0
    cal = rd.calibrate(mu[:8000], flag[:8000], y[:8000])
    assert np.asarray(cal["table"]).shape == (12, rd.K_LEVELS)
    assert all(np.all(np.diff(r) >= 0) for r in cal["table"])
    q = [rd.quantile_at(cal, mu[8000:], flag[8000:], u) for u in (0.1, 0.5, 0.9)]
    assert np.all(q[0] <= q[1]) and np.all(q[1] <= q[2])
    cover = np.mean((y[8000:] >= q[0]) & (y[8000:] <= q[2]))
    assert 0.74 < cover < 0.86


def test_newsvendor_unit_costs_and_critical_ratio():
    cu, co = rd.unit_costs(100.0, 100.0, cost_ratio=0.4, salvage_ratio=0.0, penalty_ratio=0.25)
    assert cu == pytest.approx(85.0) and co == pytest.approx(40.0)
    assert rd.critical_ratio(cu, co) == pytest.approx(85 / 125)
    # price below cost with no penalty: a unit short costs nothing -> nothing to prepare
    cu2, co2 = rd.unit_costs(30.0, 100.0, 0.4, 0.0, 0.0)
    assert cu2 < 0 and rd.critical_ratio(cu2, co2) == 0


def test_recommendation_grows_with_penalty_and_respects_cap():
    rng = np.random.default_rng(2)
    mu = rng.uniform(50, 500, 3000)
    flag = np.zeros(3000, int)
    cal = rd.calibrate(mu, flag, rng.poisson(mu))
    price = np.full(len(mu), 100.0)
    q = []
    for pen in (0.0, 0.25, 0.5, 1.0):
        cu, co = rd.unit_costs(price, price, 0.4, 0.0, pen)
        q.append(rd.recommend_qty(cal, mu, flag, cu, co))
    assert all(np.all(q[i + 1] >= q[i]) for i in range(3))
    capped = rd.recommend_qty(cal, mu, flag, *rd.unit_costs(price, price, 0.4, 0.0, 1.0), cap=100)
    assert capped.max() <= 100


def test_expected_gap_balances_at_the_optimal_quantity():
    rng = np.random.default_rng(3)
    mu = np.full(1, 300.0); flag = np.zeros(1, int)
    cal = rd.calibrate(rng.uniform(50, 600, 5000), np.zeros(5000, int), rng.poisson(rng.uniform(50, 600, 5000)))
    low, _ = rd.expected_gap(cal, mu, flag, np.array([100.0]))
    high, _ = rd.expected_gap(cal, mu, flag, np.array([600.0]))
    assert high > low                                   # more stock -> more expected leftovers
    _, s_low = rd.expected_gap(cal, mu, flag, np.array([100.0]))
    _, s_high = rd.expected_gap(cal, mu, flag, np.array([600.0]))
    assert s_low > s_high                               # less stock -> more expected shortage


def test_policy_backtest_costs_are_consistent():
    rng = np.random.default_rng(4)
    n = 4000
    mu = rng.uniform(50, 500, n)
    T = pd.DataFrame(dict(sid=rng.integers(0, 200, n), y=rng.poisson(mu).astype(float), mu=mu, flag=0,
                          price=100.0, base=100.0, b_roll4=mu * rng.uniform(0.7, 1.3, n)))
    cal = rd.calibrate(mu, T.flag.values, T.y.values)
    out = rd.policy_backtest(T, cal, rd.DEFAULT_COSTS, 1.0, n_boot=100)
    for k in "ABC":
        assert out[k]["total_cost"] == pytest.approx(out[k]["waste_cost"] + out[k]["lost_cost"])
        assert 0 <= out[k]["fill_rate"] <= 1
    assert out["B"]["saving_vs_A"] > 0 and out["C"]["saving_vs_A"] > 0       # the model beats a noisy manager rule
    lo, hi = out["C"]["saving_ci95"]
    assert lo <= out["C"]["saving_vs_A"] <= hi
    # shortage penalty up -> newsvendor prepares more
    assert rd.policy_backtest(T, cal, rd.DEFAULT_COSTS, 4.0, n_boot=10)["C"]["prepared"] > out["C"]["prepared"]
