from __future__ import annotations

from dataclasses import dataclass
from typing import Any
import re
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

ALIASES = {
    "date": "Date", "day": "Date", "meal": "Meal", "meal_type": "Meal",
    "canteen_section": "Canteen_Section", "section": "Canteen_Section",
    "food_category": "Food_Category", "category": "Food_Category",
    "waste_weight_kg": "Waste_Weight_kg", "waste_weight_kg_": "Waste_Weight_kg",
    "waste_weight": "Waste_Weight_kg", "unit_price_per_kg": "Unit_Price_per_kg",
    "unit_price_per_kg_": "Unit_Price_per_kg", "unit_price": "Unit_Price_per_kg",
    "cost_loss": "Cost_Loss", "cost_loss_": "Cost_Loss"
}

def normalize_columns(df: pd.DataFrame) -> pd.DataFrame:
    rename = {}
    for col in df.columns:
        key = re.sub(r"[^a-z0-9]+", "_", str(col).strip().lower()).strip("_")
        if key in ALIASES:
            rename[col] = ALIASES[key]
    df = df.rename(columns=rename)
    missing = [c for c in REQUIRED if c not in df.columns]
    # Some versions of this public dataset omit meal or cost loss. Meal is
    # represented as an explicit unknown category; cost loss is derived below.
    if "Meal" in missing:
        df["Meal"] = "Unspecified"
        missing.remove("Meal")
    if "Cost_Loss" in missing:
        df["Cost_Loss"] = np.nan
        missing.remove("Cost_Loss")
    if missing:
        raise ValueError("Missing required dataset columns: " + ", ".join(missing) +
                         ". Expected Date, Canteen Section, Food Category, Waste Weight kg and Unit Price per kg.")
    return df

def load_and_validate(source: Any) -> pd.DataFrame:
    """Load the Kaggle university-canteen CSV and normalize its human-readable headers."""
    df = pd.read_csv(source) if not isinstance(source, pd.DataFrame) else source.copy()
    def key(value: str) -> str:
        return "".join(ch.lower() for ch in str(value).replace("\\ufeff", "") if ch.isalnum())
    aliases = {
        "Date": {"date", "servicedate", "wastedate", "recorddate"},
        "Meal": {"meal", "mealtime", "mealtype", "service"},
        "Canteen_Section": {"canteensection", "section", "canteenarea"},
        "Food_Category": {"foodcategory", "category", "foodtype"},
        "Waste_Weight_kg": {"wasteweightkg", "wasteweight", "wastekg", "weightkg"},
        "Unit_Price_per_kg": {"unitpriceperkg", "priceperkg", "unitpricekg", "pricekg"},
        "Cost_Loss": {"costloss", "financialloss", "wasteloss", "loss"},
    }
    actual = {key(c): c for c in df.columns}
    rename = {}
    for canonical, choices in aliases.items():
        found = next((actual[x] for x in choices if x in actual), None)
        if found is not None:
            rename[found] = canonical
    df = df.rename(columns=rename)
    required = ["Canteen_Section", "Food_Category", "Waste_Weight_kg", "Unit_Price_per_kg"]
    missing = [c for c in required if c not in df.columns]
    if missing:
        raise ValueError("Dataset columns not recognized: " + ", ".join(missing) +
                         ". Expected canteen section, food category, waste weight (kg), and unit price per kg.")
    # This Kaggle table is expected to include date and meal. Do not fabricate timestamps.
    if "Date" not in df.columns:
        raise ValueError("The dataset is missing a Date column. A chronological ML validation cannot be performed.")
    if "Meal" not in df.columns:
        df["Meal"] = "Unspecified"
    if "Cost_Loss" not in df.columns:
        df["Cost_Loss"] = pd.NA
    df = df[["Date", "Meal", "Canteen_Section", "Food_Category", "Waste_Weight_kg", "Unit_Price_per_kg", "Cost_Loss"]].copy()
    df["Date"] = pd.to_datetime(df["Date"], errors="coerce", dayfirst=True)
    for col in ["Waste_Weight_kg", "Unit_Price_per_kg", "Cost_Loss"]:
        df[col] = pd.to_numeric(df[col], errors="coerce")
    df = df.dropna(subset=["Date", "Canteen_Section", "Food_Category", "Waste_Weight_kg", "Unit_Price_per_kg"])
    for col in CAT_COLS:
        df[col] = df[col].astype(str).str.strip()
    if (df[["Waste_Weight_kg", "Unit_Price_per_kg"]] < 0).any().any():
        raise ValueError("Negative waste or unit-price values were found.")
    if df.empty:
        raise ValueError("No valid records remain after cleaning.")
    df["Date"] = df["Date"].dt.normalize()
    df = df.sort_values("Date").reset_index(drop=True)
    # The screenshot's Cost Loss column is consistent with waste weight × unit price.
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
    return {"MAE (kg)": float(mean_absolute_error(y_true, y_pred)),
            "RMSE (kg)": float(np.sqrt(mean_squared_error(y_true, y_pred))),
            "R²": float(r2_score(y_true, y_pred)) if len(y_true) > 1 else float("nan")}

def _rf_pipeline():
    prep = ColumnTransformer([
        ("cat", Pipeline([("imputer", SimpleImputer(strategy="most_frequent")),
                          ("onehot", OneHotEncoder(handle_unknown="ignore"))]), CAT_COLS),
        ("num", SimpleImputer(strategy="median"), NUM_COLS)])
    return Pipeline([("prep", prep), ("model", RandomForestRegressor(
        n_estimators=300, min_samples_leaf=2, max_features=0.9, random_state=42, n_jobs=-1))])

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
        cb = CatBoostRegressor(iterations=500, depth=6, learning_rate=0.04,
            loss_function="RMSE", eval_metric="MAE", l2_leaf_reg=5,
            random_seed=42, verbose=False, allow_writing_files=False, thread_count=-1)
        cb.fit(X_train, y_train, cat_features=CAT_COLS, verbose=False)
        candidates.append(("CatBoost Regressor", cb))
    except ImportError:
        pass
    rf = _rf_pipeline()
    rf.fit(X_train, y_train)
    candidates.append(("Random Forest", rf))
    rows, fitted = [], []
    for name, fitted_model in candidates:
        pred = np.maximum(0, fitted_model.predict(X_test))
        met = _metrics(y_test, pred)
        rows.append({"Model": name, **met})
        fitted.append((name, fitted_model, met))
    baseline_map = train.groupby(CAT_COLS)["Waste_Weight_kg"].median()
    global_median = float(y_train.median())
    baseline_pred = [float(baseline_map.get(tuple(row[c] for c in CAT_COLS), global_median))
                     for _, row in test.iterrows()]
    rows.append({"Model": "Category median baseline", **_metrics(y_test, baseline_pred)})
    comparison = pd.DataFrame(rows).sort_values("MAE (kg)").reset_index(drop=True)
    best_name, best_model, best_metrics = min(fitted, key=lambda item: item[2]["MAE (kg)"])
    baseline_mae = float(comparison.loc[comparison["Model"] == "Category median baseline", "MAE (kg)"].iloc[0])
    residuals = y_test.to_numpy(float) - np.maximum(0, best_model.predict(X_test))
    residual_bounds = (float(np.quantile(residuals, .10)), float(np.quantile(residuals, .90)))
    if best_name == "CatBoost Regressor":
        from catboost import CatBoostRegressor
        final_model = CatBoostRegressor(iterations=500, depth=6, learning_rate=.04,
            loss_function="RMSE", l2_leaf_reg=5, random_seed=42,
            verbose=False, allow_writing_files=False, thread_count=-1)
        final_model.fit(data[FEATURES], data["Waste_Weight_kg"], cat_features=CAT_COLS, verbose=False)
    else:
        final_model = _rf_pipeline()
        final_model.fit(data[FEATURES], data["Waste_Weight_kg"])
    return TrainedWasteModel(final_model, best_name, best_metrics, comparison, cutoff,
                             data, residual_bounds, baseline_mae)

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
