"""FR-01: data validation  (prepared = sold + leftover [+ documented other disposal])
FR-03 (part 1): stock-out censoring flag."""
import numpy as np
import pandas as pd

REQUIRED = ["service_date", "meal_slot", "item_id", "units_prepared", "units_sold",
            "leftover_units", "price_band", "event_flag", "day_type"]


def check_balance(df):
    """Rows violating prepared == sold + leftover (+ other_disposal_units when documented)."""
    other = df["other_disposal_units"].fillna(0) if "other_disposal_units" in df else 0
    expected = df["units_sold"] + df["leftover_units"] + other
    bad = df[df["units_prepared"] != expected].copy()
    bad["expected_prepared"] = expected[bad.index]
    bad["gap_units"] = bad["units_prepared"] - bad["expected_prepared"]
    bad["reason"] = np.where(bad.get("other_disposal_units", 0) > 0,
                             "mismatch even after the documented disposal",
                             "prepared != sold + leftover and no disposal documented")
    return bad


def validate(df):
    """Full FR-01 report -> dict of issue tables (all empty when the data is clean)."""
    issues = {}
    issues["missing_columns"] = [c for c in REQUIRED if c not in df.columns]
    num = df[["units_prepared", "units_sold", "leftover_units"]]
    issues["negative_values"] = df[(num < 0).any(axis=1)]
    issues["sold_gt_prepared"] = df[df["units_sold"] > df["units_prepared"]]
    issues["balance"] = check_balance(df)
    issues["duplicates"] = df[df.duplicated(["service_date", "item_id", "meal_slot"], keep=False)]
    return issues


def add_censor_flag(df):
    """Stock-out => demand >= sold (right-censored). censored = sold out with nothing left."""
    out = df.copy()
    out["censored"] = ((out["units_sold"] >= out["units_prepared"]) &
                       (out["leftover_units"] == 0) & (out["units_prepared"] > 0)).astype(int)
    return out


def inject_errors(df, n=5, seed=0):
    """Deliberately corrupt n rows (undocumented extra leftover) to prove the check catches them."""
    rng = np.random.default_rng(seed)
    out = df.copy()
    idx = rng.choice(out.index[out["other_disposal_units"] == 0], size=n, replace=False)
    out.loc[idx, "leftover_units"] += rng.integers(1, 6, size=n)
    return out, list(idx)
