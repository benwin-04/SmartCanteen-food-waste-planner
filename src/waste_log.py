"""Honest predictability check for the Kaggle 'University Canteen' waste log.

The table holds: Date, Meal, Canteen_Section, Food_Category, Waste_Weight_kg, Unit_Price_per_kg, Cost_Loss.
Before putting any model on top of it we test whether the recorded attributes carry signal about waste
weight at all (chronological hold-out + rolling-origin CV + classical tests).
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from scipy import stats
from sklearn.ensemble import HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.metrics import mean_absolute_error, r2_score

from src.waste_model import (CAT_COLS, FEATURES, NUM_COLS, _rf_pipeline, add_date_features,
                             chronological_split, load_and_validate)


def _gbm():
    return HistGradientBoostingRegressor(max_iter=200, learning_rate=0.05, max_leaf_nodes=15,
                                         min_samples_leaf=30, categorical_features="from_dtype", random_state=0)


def _frame(df: pd.DataFrame) -> pd.DataFrame:
    X = df[FEATURES].copy()
    for c in CAT_COLS:
        X[c] = X[c].astype("category")
    return X


def _fit_predict(name: str, train: pd.DataFrame, test: pd.DataFrame) -> np.ndarray:
    y = train["Waste_Weight_kg"].values
    if name == "Always predict the training mean":
        return np.full(len(test), y.mean())
    if name == "Category-median baseline":
        med = train.groupby(CAT_COLS)["Waste_Weight_kg"].median()
        g = float(np.median(y))
        return np.array([float(med.get(tuple(r), g)) for r in test[CAT_COLS].itertuples(index=False, name=None)])
    if name == "Random forest":
        m = _rf_pipeline()
        m.set_params(model__n_estimators=200)
        return m.fit(train[FEATURES], y).predict(test[FEATURES])
    if name == "Gradient boosting":
        cats = {c: sorted(set(train[c]) | set(test[c])) for c in CAT_COLS}
        def prep(d):
            X = d[FEATURES].copy()
            for c in CAT_COLS:
                X[c] = pd.Categorical(X[c], categories=cats[c])
            return X
        return _gbm().fit(prep(train), y).predict(prep(test))
    raise ValueError(name)


MODELS = ["Always predict the training mean", "Category-median baseline", "Random forest", "Gradient boosting"]


def signal_check(raw: pd.DataFrame, n_blocks: int = 6) -> dict:
    d = add_date_features(load_and_validate(raw))
    train, test, cutoff = chronological_split(d)
    holdout = []
    for name in MODELS:
        p = np.maximum(0, _fit_predict(name, train, test))
        holdout.append(dict(model=name, mae=float(mean_absolute_error(test.Waste_Weight_kg, p)),
                            r2=float(r2_score(test.Waste_Weight_kg, p))))
    # rolling-origin: expanding window over date blocks
    dates = np.array(sorted(d.Date.unique()))
    blocks = np.array_split(dates, n_blocks)
    ytrue, preds = [], {m: [] for m in MODELS}
    for k in range(2, n_blocks):
        tr = d[d.Date.isin(np.concatenate(blocks[:k]))]
        te = d[d.Date.isin(blocks[k])]
        ytrue.append(te.Waste_Weight_kg.values)
        for m in MODELS:
            preds[m].append(np.maximum(0, _fit_predict(m, tr, te)))
    yt = np.concatenate(ytrue)
    rolling = [dict(model=m, mae=float(mean_absolute_error(yt, np.concatenate(preds[m]))),
                    r2=float(r2_score(yt, np.concatenate(preds[m])))) for m in MODELS]
    # classical tests
    kg = d.Waste_Weight_kg
    d = d.assign(weekday=d.Date.dt.dayofweek)
    anova = []
    for col, label in [("Meal", "Meal"), ("Canteen_Section", "Canteen section"), ("Food_Category", "Food category"), ("weekday", "Weekday")]:
        groups = [g.Waste_Weight_kg.values for _, g in d.groupby(col)]
        f, p = stats.f_oneway(*groups)
        eta2 = float(sum(len(g) * (g.mean() - kg.mean()) ** 2 for g in groups) / ((kg - kg.mean()) ** 2).sum())
        anova.append(dict(factor=label, p_value=float(p), variance_explained=eta2))
    ks = stats.kstest(kg, "uniform", args=(kg.min(), kg.max() - kg.min()))
    daily = d.groupby("Date").Waste_Weight_kg.sum()
    best = max(r["r2"] for r in holdout if r["model"] != MODELS[0] and r["model"] != MODELS[1])
    return dict(
        rows=int(len(d)), days=int(d.Date.nunique()), cutoff=str(cutoff.date()),
        train_rows=int(len(train)), test_rows=int(len(test)),
        holdout=holdout, rolling=rolling, anova=anova,
        uniform_fit=dict(min=float(kg.min()), max=float(kg.max()), ks_p_value=float(ks.pvalue)),
        daily_autocorr=dict(lag1=float(daily.autocorr(1)), lag7=float(daily.autocorr(7))),
        category_shares={k: float(v) for k, v in d.Food_Category.value_counts(normalize=True).items()},
        best_model_r2=float(best),
        verdict=("no_signal" if best < 0.02 else "weak_signal" if best < 0.15 else "signal"),
    )
