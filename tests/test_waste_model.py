"""Tests for the real-log waste-weight prediction workflow."""
import pandas as pd
import pytest

from src.waste_model import load_and_validate, chronological_split, add_date_features


def sample_data():
    rows = []
    for day in pd.date_range("2025-01-01", periods=8, freq="D"):
        for meal in ("Breakfast", "Lunch"):
            rows.append({"Date": day, "Meal": meal, "Canteen_Section": "A",
                         "Food_Category": "Rice", "Waste_Weight_kg": 1.5,
                         "Unit_Price_per_kg": 40, "Cost_Loss": 999})
    return pd.DataFrame(rows)


def test_validation_recomputes_derived_cost():
    clean = load_and_validate(sample_data())
    assert (clean["Cost_Loss"] == 60).all()
    assert clean["Date"].is_monotonic_increasing


def test_validation_rejects_missing_required_columns():
    with pytest.raises(ValueError, match="Dataset columns not recognized"):
        load_and_validate(pd.DataFrame({"Date": ["2025-01-01"]}))


def test_validation_rejects_negative_measurements():
    data = sample_data()
    data.loc[0, "Waste_Weight_kg"] = -1
    with pytest.raises(ValueError, match="Negative"):
        load_and_validate(data)


def test_chronological_split_has_no_future_leakage():
    data = add_date_features(load_and_validate(sample_data()))
    train, test, cutoff = chronological_split(data)
    assert train["Date"].max() < cutoff
    assert test["Date"].min() == cutoff
    assert set(train["Date"]).isdisjoint(set(test["Date"]))
