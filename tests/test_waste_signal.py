import numpy as np
import pandas as pd

from src.waste_log import signal_check


def fake(strong_effect: bool, n_days=60, seed=0):
    rng = np.random.default_rng(seed)
    rows = []
    for d in pd.date_range("2025-06-01", periods=n_days):
        for meal in ("Breakfast", "Lunch", "Dinner"):
            for cat, price in (("Rice", 2), ("Meat", 8)):
                for sec in "AB":
                    kg = rng.uniform(0.1, 5)
                    if strong_effect and cat == "Meat" and meal == "Lunch":
                        kg = 4.5 + rng.normal(0, 0.1)
                    if strong_effect and cat == "Rice":
                        kg = 0.8 + rng.normal(0, 0.1)
                    rows.append(dict(Date=d, Meal=meal, Canteen_Section=sec, Food_Category=cat,
                                     Waste_Weight_kg=max(kg, 0.1), Unit_Price_per_kg=price, Cost_Loss=0))
    return pd.DataFrame(rows)


def test_random_waste_is_reported_as_unpredictable():
    r = signal_check(fake(False))
    assert r["verdict"] == "no_signal"
    assert r["best_model_r2"] < 0.02


def test_real_structure_is_detected():
    r = signal_check(fake(True))
    assert r["verdict"] == "signal" and r["best_model_r2"] > 0.3
