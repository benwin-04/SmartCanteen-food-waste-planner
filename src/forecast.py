"""FR-02 / FR-03: baselines and the candidate demand model.

Candidate model = pooled Negative-Binomial GLM (log link) over all items.
  * naive          : treats units_sold as demand (WRONG when stock-outs happen)
  * censor_aware   : treats a sold-out row as 'demand >= sold' (right-censored) and fits by EM:
        E-step  y_i <- E[D | D >= sold_i]  for censored rows
        M-step  refit the GLM; update the dispersion alpha by censored maximum likelihood
"""
import warnings

import numpy as np
import pandas as pd
import statsmodels.api as sm
from scipy.optimize import minimize_scalar
from scipy.stats import nbinom

warnings.filterwarnings("ignore")

DOW7 = ["Mon", "Tue", "Wed", "Thu", "Fri", "Sat", "Sun"]
DAY_TYPES = ["normal", "exam", "pre_holiday"]


# ---------------------------------------------------------------- features
def make_X(df, cfg):
    items = list(cfg["items"])
    d = pd.to_datetime(df["service_date"])
    dow = d.dt.dayofweek.map(lambda i: DOW7[i])
    X = pd.DataFrame(index=df.index)
    X["const"] = 1.0
    for it in items[1:]:
        X[f"item_{it}"] = (df["item_id"] == it).astype(float)
    for dn in DOW7[1:6]:
        X[f"dow_{dn}"] = (dow == dn).astype(float)
    for t in DAY_TYPES[1:]:
        X[f"daytype_{t}"] = (df["day_type"] == t).astype(float)
    X["event"] = df["event_flag"].astype(float)
    X["event_x_lunch"] = df["event_flag"].astype(float) * (df["meal_slot"] == "lunch")
    X["promo"] = (df["price_band"] == "promo").astype(float)
    X["rain"] = df["rain_flag"].astype(float)
    return X


# ---------------------------------------------------------------- NB helpers
def _nb(mu, alpha):
    n = 1.0 / alpha
    return n, n / (n + np.asarray(mu, float))


def expected_given_ge(c, mu, alpha):
    """E[D | D >= c] for D ~ NB(mu, alpha) (E-step for censored rows)."""
    n, p = _nb(mu, alpha)
    out = np.empty(len(c))
    for i, (ci, pi) in enumerate(zip(c, p)):
        kmax = int(nbinom.ppf(0.999999, n, pi)) + 30
        ks = np.arange(int(ci), max(kmax, int(ci) + 30))
        pm = nbinom.pmf(ks, n, pi)
        tail = pm.sum()
        out[i] = (ks * pm).sum() / tail if tail > 1e-12 else ci
    return out


def _censored_nll(alpha, y, mu, cens):
    n, p = _nb(mu, alpha)
    ll = np.where(cens, nbinom.logsf(y - 1, n, p), nbinom.logpmf(y, n, p))
    return -ll.sum()


class DemandModel:
    def __init__(self, cfg, censor_aware=True, n_iter=40):
        self.cfg, self.censor_aware, self.n_iter = cfg, censor_aware, n_iter

    def fit(self, train, manual_exclusions=()):
        t = train.copy()
        t["service_date"] = pd.to_datetime(t["service_date"])
        keep = pd.Series(True, index=t.index)
        if "closure_flag" in t:                                    # NFR-03: closure days
            keep &= t["closure_flag"] == 0
        if len(manual_exclusions):                                 # NFR-03: manual corrections
            keep &= ~t["service_date"].isin(pd.to_datetime(list(manual_exclusions)))
        self.n_excluded_ = int((~keep).sum())
        t = t[keep]
        self.train_index_ = t.index.to_numpy()
        self.train_dates_ = set(t["service_date"])

        X = make_X(t, self.cfg)
        self.columns_ = list(X.columns)
        y = t["units_sold"].to_numpy(float)
        c = y.copy()
        cens_true = ((t["units_sold"] >= t["units_prepared"]) &
                     (t["leftover_units"] == 0)).to_numpy()
        cens = cens_true if self.censor_aware else np.zeros_like(cens_true)
        self.n_train_, self.n_censored_ = len(t), int(cens_true.sum())

        alpha, y_imp, prev_mu = 0.1, y.copy(), None
        for _ in range(self.n_iter):
            res = sm.GLM(y_imp, X, family=sm.families.NegativeBinomial(alpha=alpha)).fit()
            mu = np.asarray(res.predict(X))
            alpha = minimize_scalar(_censored_nll, bounds=(1e-3, 2.0), args=(y, mu, cens),
                                    method="bounded").x
            y_imp = np.where(cens, expected_given_ge(c, mu, alpha), y)
            if prev_mu is not None and np.max(np.abs(mu - prev_mu)) < 1e-4:
                break
            prev_mu = mu
        self.res_, self.alpha_ = res, float(alpha)
        return self

    # ---- prediction
    def predict_mu(self, df):
        return np.asarray(self.res_.predict(make_X(df, self.cfg)[self.columns_]))

    def quantile(self, df, q):
        n, p = _nb(self.predict_mu(df), self.alpha_)
        return nbinom.ppf(q, n, p)

    def coef_table(self):
        return pd.DataFrame({"coef": self.res_.params, "multiplier_exp_coef": np.exp(self.res_.params)})


# ---------------------------------------------------------------- baselines
def _sold_pivot(log):
    d = log.copy()
    d["service_date"] = pd.to_datetime(d["service_date"])
    if "closure_flag" in d:
        d.loc[d["closure_flag"] == 1, "units_sold"] = np.nan
    return d.pivot(index="service_date", columns="item_id", values="units_sold").sort_index()


def rolling_baseline(log, rows, window=7):
    """Baseline B: mean of the last `window` services of the item (past only)."""
    piv, out = _sold_pivot(log), []
    for d, i in zip(pd.to_datetime(rows["service_date"]), rows["item_id"]):
        h = piv.loc[piv.index < d, i].dropna().tail(window)
        out.append(h.mean() if len(h) else np.nan)
    return np.array(out)


def last_week_baseline(log, rows):
    """Baseline A: same weekday last week (falls back to the rolling mean if missing)."""
    piv, out = _sold_pivot(log), []
    for d, i in zip(pd.to_datetime(rows["service_date"]), rows["item_id"]):
        out.append(piv[i].get(d - pd.Timedelta(days=7), np.nan))
    out = np.array(out, float)
    return np.where(np.isnan(out), rolling_baseline(log, rows), out)
