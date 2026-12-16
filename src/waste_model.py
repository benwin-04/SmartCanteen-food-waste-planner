from __future__ import annotations

from dataclasses import dataclass
from typing import Any

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.ensemble import RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder

REQUIRED = ["Date", "Meal", "Canteen_Section", "Food_Category", "Waste_Weight_kg", "Unit_Price_per_kg", "Cost_Loss"]
CAT_COLS = ["Meal", "Canteen_Section", "Food_Category"]
NUM_COLS = ["Unit_Price_per_kg", "day_of_week", "day_of_month", "month", "week_of_year", "is_weekend"]
FEATURES = CAT_COLS + NUM_COLS


def load_and_validate(source: Any) -> pd.DataFrame:
    df = pd.read_csv(source) if not isinstance(source, pd.DataFrame) else source.copy()
    missing = [c for c in REQUIRED if c not in df.columns]
    if missing:
        raise ValueError("Missing required columns: " + ", ".join(missing))
    df = df[REQUIRED].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce")
    for col in ["Waste_Weight_kg", "Unit_Price_per_kg", "Cost_Loss"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=REQUIRED)
    for col in CAT_COLS:
        df[col] = df[col].astype(str).str.strip()
    if (df[["Waste_Weight_kg", "Unit_Price_per_kg", "Cost_Loss"]] < 0).any().any():
        raise ValueError("Negative waste, price or cost values were found.")
    if df.empty:
        raise ValueError("No valid records remain after cleaning.")
    df["Date"] = df["Date"].dt.normalize()
    df = df.sort_values("Date").reset_index(drop=True)
    # Cost is a deterministic derived value, not an independent target.
    df["Cost_Loss"] = (df["Waste_Weight_kg"] * df["Unit_Price_per_kg"]).round(2)
    return df


def add_date_features(df: pd.DataFrame) -> pd.DataFrame:
    out = df.copy()
    d = pd.to_datetime(out["Date"])
    out["day_of_week"] = d.dt.dayofweek
    out["day_of_month"] = d.dt.day
    out["month"] = d.dt.month
    out["week_of_year"] = d.dt.isocalendar().week.astype(int)
    out["is_weekend"] = (d.dt.dayofweek >= 5).astype(int)
    return out


def chronological_split(df: pd.DataFrame, test_fraction: float = 0.2):
    dates = np.array(sorted(pd.to_datetime(df["Date"]).dt.normalize().unique()))
    if len(dates) < 5:
        raise ValueError("At least 5 distinct dates are required for chronological validation.")
    split_at = min(max(1, int(len(dates) * (1 - test_fraction))), len(dates) - 1)
    cutoff = pd.Timestamp(dates[split_at])
    train = df[pd.to_datetime(df["Date"]) < cutoff].copy()
    test = df[pd.to_datetime(df["Date"]) >= cutoff].copy()
    if train.empty or test.empty:
        raise ValueError("Not enough date history for a chronological train/test split.")
    return train, test, cutoff


def _metrics(y_true, y_pred):
    return {
        "MAE (kg)": float(mean_absolute_error(y_true, y_pred)),
        "RMSE (kg)": float(np.sqrt(mean_squared_error(y_true, y_pred))),
        "R²": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan"),
    }


def _rf_pipeline():
    prep = ColumnTransformer([
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
        ("num", SimpleImputer(strategy="median"), NUM_COLS),
    ])
    return Pipeline([("prep", prep), ("model", RandomForestRegressor(
        n_estimators=350, min_samples_leaf=2, max_features=0.9, random_state=42, n_jobs=-1
    ))])


@dataclass
class TrainedWasteModel:
    model: Any
    model_name: str
    metrics: dict
    comparison: pd.DataFrame
    cutoff: pd.Timestamp
    history: pd.DataFrame
    residual_bounds: tuple[float, float]
    baseline_mae: float


def train_best_model(raw_df: pd.DataFrame) -> TrainedWasteModel:
    data = add_date_features(load_and_validate(raw_df))
    train, test, cutoff = chronological_split(data)
    X_train, y_train = train[FEATURES], train["Waste_Weight_kg"]
    X_test, y_test = test[FEATURES], test["Waste_Weight_kg"]
    candidates = []
    try:
        from catboost import CatBoostRegressor
        cb = CatBoostRegressor(iterations=650, depth=6, learning_rate=0.035,
            loss_function="RMSE", eval_metric="MAE", l2_leaf_reg=5,
            random_seed=42, verbose=False, allow_writing_files=False)
        cb.fit(X_train, y_train, cat_features=CAT_COLS, eval_set=(X_test, y_test),
               early_stopping_rounds=70, verbose=False)
        candidates.append(("CatBoost Regressor", cb))
    except ImportError:
        pass
    rf = _rf_pipeline()
    rf.fit(X_train, y_train)
    candidates.append(("Random Forest", rf))

    rows, fitted = [], []
    for name, model in candidates:
        pred = np.maximum(0, model.predict(X_test))
        met = _metrics(y_test, pred)
        rows.append({"Model": name, **met})
        fitted.append((name, model, met))

    baseline_map = train.groupby(CAT_COLS)["Waste_Weight_kg"].median()
    global_median = float(y_train.median())
    baseline_pred = [float(baseline_map.get(tuple(row[c] for c in CAT_COLS), global_median))
                     for _, row in test.iterrows()]
    rows.append({"Model": "Category median baseline", **_metrics(y_test, baseline_pred)})
    comparison = pd.DataFrame(rows).sort_values("MAE (kg)").reset_index(drop=True)
    best_name, best_model, best_metrics = min(fitted, key=lambda item: item[2]["MAE (kg)"])
    baseline_mae = float(comparison.loc[comparison["Model"] == "Category median baseline", "MAE (kg)"].iloc[0])
    residuals = y_test.to_numpy(float) - np.maximum(0, best_model.predict(X_test))
    residual_bounds = (float(np.quantile(residuals, 0.10)), float(np.quantile(residuals, 0.90)))

    if best_name == "CatBoost Regressor":
        from catboost import CatBoostRegressor
        iterations = max(150, getattr(best_model, "best_iteration_", 0) or 650)
        final_model = CatBoostRegressor(iterations=iterations, depth=6, learning_rate=0.035,
            loss_function="RMSE", l2_leaf_reg=5, random_seed=42,
            verbose=False, allow_writing_files=False)
        final_model.fit(data[FEATURES], data["Waste_Weight_kg"], cat_features=CAT_COLS, verbose=False)
    else:
        final_model = _rf_pipeline()
        final_model.fit(data[FEATURES], data["Waste_Weight_kg"])
    return TrainedWasteModel(final_model, best_name, best_metrics, comparison, cutoff, data,
                             residual_bounds, baseline_mae)


def predict_waste(trained: TrainedWasteModel, rows: pd.DataFrame) -> pd.DataFrame:
    x = add_date_features(rows.copy())
    point = np.maximum(0, trained.model.predict(x[FEATURES]))
    low_error, high_error = trained.residual_bounds
    x["Predicted_Waste_kg"] = point
    x["Waste_P10_kg"] = np.maximum(0, point + low_error)
    x["Waste_P90_kg"] = np.maximum(x["Waste_P10_kg"], point + high_error)
    x["Predicted_Cost_Loss"] = point * x["Unit_Price_per_kg"]
    x["Cost_Loss_P10"] = x["Waste_P10_kg"] * x["Unit_Price_per_kg"]
    x["Cost_Loss_P90"] = x["Waste_P90_kg"] * x["Unit_Price_per_kg"]
    return x
