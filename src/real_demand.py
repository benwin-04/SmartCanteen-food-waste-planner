"""Real-data demand forecasting for the Smart Canteen planner.

Data: Kaggle "Food Demand Forecasting" (weekly orders per fulfilment centre x meal).
The file has NO prepared / leftover / stock-out columns, so `num_orders` is treated as
realised demand (documented limitation).

Protocol (one-week-ahead, expanding window, strictly time ordered):
  select    train <= 126, validate 127-132   -> choose model + number of boosting rounds
  calibrate refit <= 132, residuals on 133-138 -> predictive-quantile tables
  test      refit <= 138, score 139-145        -> never used for any choice
  produce   refit <= 145, forecast week 146
Every feature for week t uses demand from weeks < t only; price / promotion / homepage-feature
flags of week t are treated as *planned* inputs that the manager knows in advance.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

REQUIRED = ["id", "week", "center_id", "meal_id", "checkout_price", "base_price",
            "emailer_for_promotion", "homepage_featured", "num_orders"]

SPLIT = dict(train_end=126, val_end=132, cal_end=138, test_end=145)

FEATURES = ["center_id", "meal_id", "lag1", "lag2", "lag3", "lag4", "lag52", "m4", "m8", "m26",
            "sd8", "ly3", "age", "promo", "feat", "promo_l1", "feat_l1", "lcp", "lbp", "disc",
            "dprice", "woy"]
# What-if inputs must move predictions in the economically sensible direction.
MONOTONIC = {"promo": 1, "feat": 1, "disc": 1, "lcp": -1, "dprice": -1}


def load_demand(source) -> pd.DataFrame:
    """Read + validate the weekly-orders table."""
    df = pd.read_csv(source) if not isinstance(source, pd.DataFrame) else source.copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing columns: " + ", ".join(missing))
    df = df[REQUIRED].dropna()
    if (df[["checkout_price", "base_price", "num_orders"]] <= 0).any().any():
        raise ValueError("Prices and orders must be positive.")
    if df.duplicated(["week", "center_id", "meal_id"]).any():
        raise ValueError("Duplicate (week, center, meal) rows.")
    for c in ["week", "center_id", "meal_id", "emailer_for_promotion", "homepage_featured"]:
        df[c] = df[c].astype(int)
    return df.sort_values(["week", "center_id", "meal_id"]).reset_index(drop=True)


class Panel:
    """Week x series matrices (series = centre x meal) used to build leakage-free features."""

    def __init__(self, df: pd.DataFrame, horizon_weeks: int = 0):
        self.df = df
        self.weeks = np.arange(1, int(df.week.max()) + 1 + horizon_weeks)
        keys = df[["center_id", "meal_id"]].drop_duplicates().sort_values(["center_id", "meal_id"])
        self.keys = keys.reset_index(drop=True)
        self.sid = {(c, m): i for i, (c, m) in enumerate(zip(keys.center_id, keys.meal_id))}
        d = df.assign(sid=[self.sid[(c, m)] for c, m in zip(df.center_id, df.meal_id)])
        self.d = d

        def piv(col):
            return (d.pivot(index="week", columns="sid", values=col)
                    .reindex(index=self.weeks, columns=range(len(keys))))
        self.orders = piv("num_orders")
        self.cp = piv("checkout_price")
        self.bp = piv("base_price")
        self.promo = piv("emailer_for_promotion")
        self.feat = piv("homepage_featured")
        self.lo = np.log1p(self.orders)

    def features(self) -> pd.DataFrame:
        """Feature table for every observed (week, series) row."""
        lo, S = self.lo, len(self.keys)
        sh = lambda m, k: m.shift(k)
        past = lo.shift(1)
        lcp, lbp = np.log(self.cp), np.log(self.bp)
        F = {
            "lag1": sh(lo, 1), "lag2": sh(lo, 2), "lag3": sh(lo, 3), "lag4": sh(lo, 4), "lag52": sh(lo, 52),
            "m4": past.rolling(4, min_periods=2).mean(),
            "m8": past.rolling(8, min_periods=3).mean(),
            "m26": past.rolling(26, min_periods=6).mean(),
            "sd8": past.rolling(8, min_periods=4).std(),
            "ly3": lo.shift(51).rolling(3, min_periods=2).mean(),   # weeks t-53..t-51
            "age": lo.notna().astype(float).cumsum().shift(1),
            "promo": self.promo, "feat": self.feat,
            "promo_l1": sh(self.promo, 1), "feat_l1": sh(self.feat, 1),
            "lcp": lcp, "lbp": lbp, "disc": (self.bp - self.cp) / self.bp,
            "dprice": lcp - lcp.shift(1),
        }
        long = {k: v.stack(future_stack=True) for k, v in F.items()}
        X = pd.DataFrame(long)
        X.index.names = ["week", "sid"]
        X = X.reset_index()
        X["woy"] = (X.week - 1) % 52
        X["center_id"] = self.keys.center_id.values[X.sid]
        X["meal_id"] = self.keys.meal_id.values[X.sid]
        X["y"] = self.orders.stack(future_stack=True).reindex(pd.MultiIndex.from_frame(X[["week", "sid"]])).values
        # raw-order baselines on the same rows
        raw_past = self.orders.shift(1)
        X["b_last"] = raw_past.stack(future_stack=True).reindex(pd.MultiIndex.from_frame(X[["week", "sid"]])).values
        r4 = raw_past.rolling(4, min_periods=2).mean()
        X["b_roll4"] = r4.stack(future_stack=True).reindex(pd.MultiIndex.from_frame(X[["week", "sid"]])).values
        s52 = self.orders.shift(52)
        X["b_seas52"] = s52.stack(future_stack=True).reindex(pd.MultiIndex.from_frame(X[["week", "sid"]])).values
        return X


def observed_rows(X: pd.DataFrame, need_history: bool = True) -> pd.DataFrame:
    """Rows that have a realised order count; optionally require last week's orders + >=2 of last 4."""
    o = X[X.y.notna()]
    if need_history:
        o = o[o.lag1.notna() & o.m4.notna()]
    return o.reset_index(drop=True)


# ------------------------------------------------------------------ metrics
def wape(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float(np.abs(y - p).sum() / y.sum())


def rmsle(y, p):
    return float(np.sqrt(np.mean((np.log1p(np.maximum(p, 0)) - np.log1p(y)) ** 2)))


def bias(y, p):
    y, p = np.asarray(y, float), np.asarray(p, float)
    return float((p.sum() - y.sum()) / y.sum())


def mae(y, p):
    return float(np.mean(np.abs(np.asarray(y, float) - np.asarray(p, float))))


def pinball(y, q, tau):
    d = np.asarray(y, float) - np.asarray(q, float)
    return float(np.mean(np.maximum(tau * d, (tau - 1) * d)))


# ------------------------------------------------------------------ models
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import HistGradientBoostingRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import PoissonRegressor
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

GBM_PARAMS = dict(loss="poisson", learning_rate=0.08, max_leaf_nodes=63, min_samples_leaf=40,
                  l2_regularization=1.0, categorical_features="from_dtype",
                  monotonic_cst=MONOTONIC, early_stopping=False, random_state=0)
GLM_NUM = ["lag1", "lag2", "lag3", "lag4", "m4", "m8", "m26", "sd8", "promo", "feat",
           "promo_l1", "feat_l1", "lcp", "disc", "dprice"]


def as_model_frame(X: pd.DataFrame, centers, meals) -> pd.DataFrame:
    """Feature frame with centre / meal as fixed-category dtypes (needed by the GBM)."""
    F = X[FEATURES].copy()
    F["center_id"] = pd.Categorical(F["center_id"], categories=centers)
    F["meal_id"] = pd.Categorical(F["meal_id"], categories=meals)
    return F


def fit_gbm(F: pd.DataFrame, y, n_iter: int) -> HistGradientBoostingRegressor:
    return HistGradientBoostingRegressor(max_iter=int(n_iter), **GBM_PARAMS).fit(F, np.asarray(y, float))


def select_iterations(F_tr, y_tr, F_va, y_va, max_iter=800, step=25):
    """Fit once, read validation WAPE at every `step` rounds, return best round count + curve."""
    g = HistGradientBoostingRegressor(max_iter=max_iter, **GBM_PARAMS).fit(F_tr, np.asarray(y_tr, float))
    curve = []
    for i, p in enumerate(g.staged_predict(F_va), 1):
        if i % step == 0:
            curve.append((i, wape(y_va, p)))
    best = min(curve, key=lambda t: t[1])
    return best[0], curve


def fit_glm(X_tr: pd.DataFrame, y_tr):
    cat = ["center_id", "meal_id"]
    pre = ColumnTransformer([
        ("n", Pipeline([("i", SimpleImputer(strategy="median")), ("s", StandardScaler())]), GLM_NUM),
        ("c", OneHotEncoder(handle_unknown="ignore"), cat)])
    m = Pipeline([("p", pre), ("m", PoissonRegressor(alpha=1e-3, max_iter=500))])
    return m.fit(X_tr[GLM_NUM + cat].astype({c: str for c in cat}), np.asarray(y_tr, float))


def predict_glm(m, X):
    cat = ["center_id", "meal_id"]
    return m.predict(X[GLM_NUM + cat].astype({c: str for c in cat}))


# ------------------------------------------------------------------ predictive distribution
K_LEVELS = 40
LEVELS = (np.arange(K_LEVELS) + 0.5) / K_LEVELS
N_BUCKETS = 6


def _cell(mu, flag, edges):
    b = np.searchsorted(np.asarray(edges), np.asarray(mu, float), side="right")  # count of edges <= mu
    return b * 2 + np.asarray(flag, int)


def calibrate(mu, flag, y, n_buckets=N_BUCKETS, min_rows=200):
    """Empirical quantiles of log((y+1)/(mu+1)) per (forecast-size bucket x marketing flag).

    This is a distribution-free predictive interval: Q(u) = (mu+1) * exp(r_u) - 1.
    Returns a JSON-able dict; the web app evaluates the same formula.
    """
    mu, flag, y = np.asarray(mu, float), np.asarray(flag, int), np.asarray(y, float)
    edges = list(np.quantile(mu, np.linspace(0, 1, n_buckets + 1)[1:-1]))
    resid = np.log((y + 1) / (mu + 1))
    cells = _cell(mu, flag, edges)
    table = []
    for c in range(n_buckets * 2):
        r = resid[cells == c]
        if len(r) < min_rows:  # fall back to the bucket without the flag split
            r = resid[(cells // 2) == c // 2]
        table.append([round(float(v), 4) for v in np.quantile(r, LEVELS)])
    return {"levels": [round(float(u), 5) for u in LEVELS], "edges": [round(float(e), 4) for e in edges],
            "table": table, "n": int(len(mu))}


def quantile_matrix(cal, mu, flag):
    """Return (n, K) matrix of predictive quantile values at LEVELS for each row."""
    mu = np.asarray(mu, float)
    R = np.asarray(cal["table"])[_cell(mu, flag, cal["edges"])]
    return np.maximum((mu[:, None] + 1) * np.exp(R) - 1, 0)


def quantile_at(cal, mu, flag, u):
    """Predictive quantile at per-row probability u (linear interpolation between levels)."""
    mu = np.asarray(mu, float)
    u = np.broadcast_to(np.asarray(u, float), mu.shape)
    R = np.asarray(cal["table"])[_cell(mu, flag, cal["edges"])]
    pos = np.clip((u - LEVELS[0]) / (LEVELS[1] - LEVELS[0]), 0, K_LEVELS - 1)
    i0 = np.floor(pos).astype(int)
    i1 = np.minimum(i0 + 1, K_LEVELS - 1)
    w = pos - i0
    r = R[np.arange(len(mu)), i0] * (1 - w) + R[np.arange(len(mu)), i1] * w
    return np.maximum((mu + 1) * np.exp(r) - 1, 0)


# ------------------------------------------------------------------ decision layer (newsvendor)
DEFAULT_COSTS = dict(cost_ratio=0.40, salvage_ratio=0.0, penalty_ratio=0.25, buffer=0.10)


def unit_costs(price, base_price, cost_ratio, salvage_ratio, penalty_ratio):
    """Cu (cost of one unit short) and Co (cost of one unit left over)."""
    c = cost_ratio * np.asarray(base_price, float)
    s = salvage_ratio * c
    p = np.asarray(price, float)
    cu = (p - c) + penalty_ratio * p
    co = c - s
    return cu, co


def critical_ratio(cu, co):
    cu, co = np.asarray(cu, float), np.asarray(co, float)
    cr = np.where(cu > 0, cu / (cu + co), 0.0)
    return cr


def recommend_qty(cal, mu, flag, cu, co, cap=None):
    """Newsvendor quantity = predictive quantile at Cu/(Cu+Co); 0 if a unit short costs nothing."""
    cr = critical_ratio(cu, co)
    q = quantile_at(cal, mu, flag, np.clip(cr, LEVELS[0], LEVELS[-1]))
    q = np.where(cr > 0, np.ceil(q), 0.0)
    if cap is not None:
        q = np.minimum(q, cap)
    return q


def expected_gap(cal, mu, flag, qty):
    """E[(Q-D)+] (leftover units) and E[(D-Q)+] (short units) under the predictive distribution."""
    V = quantile_matrix(cal, mu, flag)
    q = np.asarray(qty, float)[:, None]
    return np.maximum(q - V, 0).mean(1), np.maximum(V - q, 0).mean(1)


def realised_costs(qty, demand, cu, co):
    q, d = np.asarray(qty, float), np.asarray(demand, float)
    left, short = np.maximum(q - d, 0), np.maximum(d - q, 0)
    return dict(waste_cost=co * left, lost_cost=cu * short, left=left, short=short)


def policy_quantities(T: pd.DataFrame, cal, cost_params, penalty_mult=1.0):
    """Preparation quantity of each policy for every row of T (needs price, base, mu, flag, b_roll4)."""
    cp = dict(cost_params)
    cu, co = unit_costs(T.price, T.base, cp["cost_ratio"], cp["salvage_ratio"], cp["penalty_ratio"] * penalty_mult)
    qty = {"A": np.ceil(T.b_roll4.values * (1 + cp["buffer"])),
           "B": np.ceil(T.mu.values * (1 + cp["buffer"])),
           "C": recommend_qty(cal, T.mu.values, T.flag.values, cu, co)}
    return qty, cu, co


def policy_backtest(T: pd.DataFrame, cal, cost_params, penalty_mult=1.0, n_boot=2000, seed=0):
    """Replay 3 prep policies on held-out weeks against the realised orders.

    A  manager rule      : (mean of last 4 weeks) x (1 + buffer)
    B  forecast + buffer : model forecast x (1 + buffer)
    C  newsvendor        : predictive quantile at Cu/(Cu+Co)
    """
    qty, cu, co = policy_quantities(T, cal, cost_params, penalty_mult)
    out, per_series = {}, {}
    for k, q in qty.items():
        r = realised_costs(q, T.y.values, cu, co)
        tot = r["waste_cost"] + r["lost_cost"]
        out[k] = dict(prepared=float(q.sum()), demand=float(T.y.sum()), left=float(r["left"].sum()),
                      short=float(r["short"].sum()), waste_cost=float(r["waste_cost"].sum()),
                      lost_cost=float(r["lost_cost"].sum()), total_cost=float(tot.sum()),
                      waste_pct=float(r["left"].sum() / q.sum()), fill_rate=float(1 - r["short"].sum() / T.y.sum()))
        per_series[k] = pd.Series(tot).groupby(T.sid.values).sum()
    rng = np.random.default_rng(seed)
    ids = per_series["A"].index.values
    arrs = {k: v.reindex(ids).values for k, v in per_series.items()}
    boot = {"B": [], "C": []}
    for _ in range(n_boot):
        pick = rng.integers(0, len(ids), len(ids))
        a = arrs["A"][pick].sum()
        for k in boot:
            boot[k].append(1 - arrs[k][pick].sum() / a)
    for k in ("B", "C"):
        out[k]["saving_vs_A"] = float(1 - out[k]["total_cost"] / out["A"]["total_cost"])
        out[k]["saving_ci95"] = [float(np.quantile(boot[k], .025)), float(np.quantile(boot[k], .975))]
    out["A"]["saving_vs_A"] = 0.0
    out["A"]["saving_ci95"] = [0.0, 0.0]
    return out


def what_if_effects(model, F_test: pd.DataFrame):
    """Average predicted multiplier when a lever is changed counterfactually on the test rows."""
    base = model.predict(F_test)
    out = {}
    def eff(name, mod):
        F = F_test.copy(); mod(F)
        out[name] = float(model.predict(F).sum() / base.sum())
    def promo_on(F): F["promo"] = 1.0
    def feat_on(F): F["feat"] = 1.0
    out["_base"] = float(base.sum())
    eff("promotion email on (vs actual)", promo_on)
    eff("homepage feature on (vs actual)", feat_on)
    for d in (0.10, 0.20, 0.30):
        def disc(F, d=d):
            F["disc"] = d
            F["lcp"] = F["lbp"] + np.log(1 - d)
        eff(f"{int(d*100)}% discount (vs actual)", disc)
    return out


# ------------------------------------------------------------------ full protocol
PROMO_GRID = (0, 1)
FEAT_GRID = (0, 1)
DISC_GRID = (0.0, 0.10, 0.20, 0.30)


def scenario_list():
    """Order matters: index = promo*8 + feat*4 + discount_index (the web app uses the same formula)."""
    return [(p, f, d) for p in PROMO_GRID for f in FEAT_GRID for d in DISC_GRID]


def run_protocol(df: pd.DataFrame, log=print, n_boot=2000):
    import time
    t0 = time.time()
    tick = lambda msg: log(f"[{time.time() - t0:5.0f}s] {msg}")
    S = SPLIT
    P = Panel(df)
    X = P.features()
    O = observed_rows(X)
    O["flag"] = ((O.promo > 0) | (O.feat > 0)).astype(int)
    centers = sorted(P.keys.center_id.unique())
    meals = sorted(P.keys.meal_id.unique())
    mf = lambda A: as_model_frame(A, centers, meals)
    W = O.week.values
    tr, va = O[W <= S["train_end"]], O[(W > S["train_end"]) & (W <= S["val_end"])]
    cal_set = O[(W > S["val_end"]) & (W <= S["cal_end"])]
    te = O[(W > S["cal_end"]) & (W <= S["test_end"])].copy()
    tick(f"rows: train {len(tr):,} | val {len(va):,} | calibration {len(cal_set):,} | test {len(te):,}")

    # 1) select boosting rounds on validation weeks
    n_iter, curve = select_iterations(mf(tr), tr.y, mf(va), va.y)
    tick(f"selected {n_iter} boosting rounds (validation WAPE {dict(curve)[n_iter]:.4f})")

    # 2) calibrate predictive quantiles from three rolling windows (18 weeks, all before the test weeks):
    #    fit <= e, residuals on weeks e+1..e+6 for e in (120, 126, 132)
    res_mu, res_flag, res_y = [], [], []
    for e in (S["val_end"] - 12, S["val_end"] - 6, S["val_end"]):
        fit_e = O[W <= e]
        win = O[(W > e) & (W <= e + 6)]
        g_e = fit_gbm(mf(fit_e), fit_e.y, n_iter)
        res_mu.append(g_e.predict(mf(win)))
        res_flag.append(((win.promo > 0) | (win.feat > 0)).astype(int).values)
        res_y.append(win.y.values)
    cal = calibrate(np.concatenate(res_mu), np.concatenate(res_flag), np.concatenate(res_y))
    cal["windows"] = [S["val_end"] - 12 + 1, S["cal_end"]]
    cal_set = O[(W > S["val_end"] - 12) & (W <= S["cal_end"])]
    tick(f"calibration tables built from {cal['n']:,} residuals (weeks {cal['windows'][0]}-{cal['windows'][1]})")

    # 3) test: refit on everything <= cal_end, score the untouched final weeks
    fit_set = O[W <= S["cal_end"]]
    g_te = fit_gbm(mf(fit_set), fit_set.y, n_iter)
    glm = fit_glm(fit_set, fit_set.y)
    te["mu"] = g_te.predict(mf(te))
    te["glm"] = predict_glm(glm, te)
    te["p10"] = quantile_at(cal, te.mu.values, te.flag.values, 0.10)
    te["p50"] = quantile_at(cal, te.mu.values, te.flag.values, 0.50)
    te["p90"] = quantile_at(cal, te.mu.values, te.flag.values, 0.90)
    y = te.y.values
    models = {"Last week's orders": te.b_last.values, "Rolling 4-week mean": te.b_roll4.values,
              "Poisson regression": te.glm.values, "Gradient boosting (final)": te.mu.values}
    metrics = []
    for name, p in models.items():
        metrics.append(dict(model=name, wape=wape(y, p), rmsle=rmsle(y, p), mae=mae(y, p), bias=bias(y, p)))
    m52 = te.b_seas52.notna().values
    seasonal = dict(model="Same week last year (weeks > 52 only)", wape=wape(y[m52], te.b_seas52.values[m52]),
                    rmsle=rmsle(y[m52], te.b_seas52.values[m52]), mae=mae(y[m52], te.b_seas52.values[m52]),
                    bias=bias(y[m52], te.b_seas52.values[m52]), n=int(m52.sum()))
    tick("test metrics: " + ", ".join(f"{m['model']} {m['wape']:.3f}" for m in metrics))

    # segments
    seg = []
    lvl = pd.qcut(te.m8.fillna(te.m4), 3, labels=["low volume", "mid volume", "high volume"])
    for label, mask in [("All rows", np.ones(len(te), bool)),
                        ("No promotion / feature", te.flag.values == 0), ("Promotion or feature", te.flag.values == 1),
                        ("Low-volume series", (lvl == "low volume").values), ("Mid-volume series", (lvl == "mid volume").values),
                        ("High-volume series", (lvl == "high volume").values)]:
        seg.append(dict(segment=label, n=int(mask.sum()), last_week=wape(y[mask], te.b_last.values[mask]),
                        rolling4=wape(y[mask], te.b_roll4.values[mask]), model=wape(y[mask], te.mu.values[mask])))
    # interval quality
    intervals = dict(
        nominal=0.80,
        coverage=float(((y >= te.p10) & (y <= te.p90)).mean()),
        coverage_no_flag=float(((y >= te.p10) & (y <= te.p90))[te.flag == 0].mean()),
        coverage_flag=float(((y >= te.p10) & (y <= te.p90))[te.flag == 1].mean()),
        below_p10=float((y < te.p10).mean()), above_p90=float((y > te.p90).mean()),
        pinball={str(t): pinball(y, quantile_at(cal, te.mu.values, te.flag.values, t), t) for t in (0.1, 0.5, 0.9)},
    )
    tick(f"P10-P90 coverage on test: {intervals['coverage']:.3f} (nominal 0.80)")

    # decision backtest
    te["price"], te["base"] = np.exp(te.lcp), np.exp(te.lbp)
    pb = policy_backtest(te, cal, DEFAULT_COSTS, 1.0, n_boot=n_boot)
    sweep = []
    for mult in (0, 0.5, 1, 2, 4):
        r = policy_backtest(te, cal, DEFAULT_COSTS, mult, n_boot=200)
        sweep.append(dict(penalty_mult=mult, **{k: {kk: r[k][kk] for kk in ("prepared", "waste_cost", "lost_cost", "total_cost", "waste_pct", "fill_rate")} for k in ("A", "B", "C")}))
    tick("policy backtest done: " + ", ".join(f"{k}: {pb[k]['total_cost']:,.0f}" for k in "ABC"))

    # importance + what-if effects (on the test model)
    Fte = mf(te)
    base_w = wape(y, g_te.predict(Fte))
    rng = np.random.default_rng(0)
    imp = []
    for f in FEATURES:
        inc = []
        for _ in range(3):
            Fp = Fte.copy(); Fp[f] = Fp[f].sample(frac=1, random_state=int(rng.integers(1e9))).values
            inc.append(wape(y, g_te.predict(Fp)) - base_w)
        imp.append(dict(feature=f, wape_increase=float(np.mean(inc))))
    imp = sorted(imp, key=lambda r: -r["wape_increase"])
    effects = what_if_effects(g_te, Fte)
    emp = {}
    rel = np.log1p(te.y) - te.m8
    emp["promotion email on (vs actual)"] = None
    tick("importance + what-if effects done")

    # 4) production model + next-week scenario grid
    n_week = int(df.week.max())
    nxt = n_week + 1
    g_pr = fit_gbm(mf(O), O.y, n_iter)
    P2 = Panel(df, horizon_weeks=1)
    for M in (P2.bp, P2.cp):
        M.loc[nxt] = M.loc[n_week]
    P2.promo.loc[nxt] = 0.0
    P2.feat.loc[nxt] = 0.0
    X2 = P2.features()
    N = X2[(X2.week == nxt) & X2.lag1.notna() & X2.m4.notna()].reset_index(drop=True)
    last_cp = P2.cp.loc[n_week].values[N.sid.values]
    scen = scenario_list()
    mu_grid = np.zeros((len(N), len(scen)))
    for j, (pr, ft, d) in enumerate(scen):
        F = N.copy()
        F["promo"], F["feat"] = float(pr), float(ft)
        F["disc"] = d
        F["lcp"] = F["lbp"] + np.log(1 - d)
        F["dprice"] = F["lcp"] - np.log(last_cp)
        mu_grid[:, j] = g_pr.predict(mf(F))
    tick(f"next-week forecasts for {len(N):,} series x {len(scen)} scenarios")

    return dict(
        meta=dict(rows=int(len(df)), series=int(len(P.keys)), centers=len(centers), meals=len(meals),
                  weeks=[1, n_week], next_week=nxt, split=S, n_iter=int(n_iter), n_eval_rows=int(len(te)),
                  rows_train=int(len(tr)), rows_val=int(len(va)), rows_cal=int(cal["n"]),
                  history_coverage=float(len(O) / df.shape[0])),
        iteration_curve=[dict(iter=i, wape=w) for i, w in curve], metrics=metrics, seasonal=seasonal,
        segments=seg, intervals=intervals, policy=pb, penalty_sweep=sweep, importance=imp, effects=effects,
        calibration=cal, test=te, panel=P2, next_rows=N, mu_grid=mu_grid, scenarios=scen, last_cp=last_cp,
        cost_params=DEFAULT_COSTS,
    )
