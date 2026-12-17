"""Consistency checks on the committed website data (frontend/public/data). Skipped if not built yet."""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

D = Path(__file__).resolve().parents[1] / "frontend" / "public" / "data"
pytestmark = pytest.mark.skipif(not (D / "model.json").exists(), reason="run scripts/build_artifacts.py first")


def load(name):
    return json.loads((D / name).read_text(encoding="utf-8"))


def test_model_beats_baselines_on_unseen_weeks():
    m = load("model.json")
    wape = {x["model"]: x["wape"] for x in m["metrics"]}
    final = wape["Gradient boosting (final)"]
    assert final < wape["Last week's orders"] and final < wape["Rolling 4-week mean"] and final < wape["Poisson regression"]


def test_prediction_range_is_calibrated():
    m = load("model.json")
    assert 0.74 <= m["intervals"]["coverage"] <= 0.86


def test_policy_savings_are_positive_with_ci():
    p = load("model.json")["policy"]
    for k in "BC":
        assert p[k]["saving_ci95"][0] > 0
    assert p["C"]["total_cost"] < p["A"]["total_cost"]


def test_penalty_sweep_moves_newsvendor_quantity():
    s = load("model.json")["penalty_sweep"]
    prepared = [r["C"]["prepared"] for r in s]
    assert prepared == sorted(prepared) and prepared[-1] > prepared[0]
    assert len({r["A"]["prepared"] for r in s}) == 1          # the fixed rule does not react to costs


def test_waste_verdict_matches_thresholds():
    w = load("model.json")["waste_signal"]
    expected = "no_signal" if w["best_model_r2"] < 0.02 else "weak_signal" if w["best_model_r2"] < 0.15 else "signal"
    assert w["verdict"] == expected
    assert w["rows"] == len(load("waste_log.json")["rows"])


def test_calibration_tables_are_valid():
    c = load("calibration.json")
    t = np.asarray(c["table"])
    assert t.shape == (12, 40) and len(c["edges"]) == 5 and c["edges"] == sorted(c["edges"])
    assert np.all(np.diff(t, axis=1) >= 0)


def test_series_files_have_consistent_shapes_and_monotone_what_if():
    meta = load("meta.json")
    files = sorted((D / "series").glob("c*.json"))
    assert len(files) == meta["demand"]["centers"] == len(load("centers.json"))
    n = 0
    for f in files:
        for m in json.loads(f.read_text())["meals"]:
            n += 1
            assert len(m["h"]) == 52 and len(m["bt"]) == 7 and len(m["f"]) == 16
            f_ = np.asarray(m["f"], float).reshape(2, 2, 4)           # promo, feature, discount
            assert np.all(np.diff(f_, axis=2) >= -0.11)               # deeper discount never lowers orders (rounding to 0.1)
            assert np.all(f_[1] >= f_[0] - 0.11) and np.all(f_[:, 1] >= f_[:, 0] - 0.11)
    assert n == meta["demand"]["forecast_series"]


def test_downloads_match_the_model_card():
    meta, m = load("meta.json"), load("model.json")
    nf = list(csv.DictReader((D / "downloads" / "next_week_forecast_all_outlets.csv").open()))
    assert len(nf) == meta["demand"]["forecast_series"]
    assert all(float(r["p10"]) <= float(r["p50"]) <= float(r["p90"]) and int(r["recommended_qty"]) >= 0 for r in nf)
    bt = list(csv.DictReader((D / "downloads" / "backtest_test_weeks.csv").open()))
    assert len(bt) == m["meta"]["n_eval_rows"]
    assert min(int(r["week"]) for r in bt) == m["meta"]["split"]["cal_end"] + 1


def test_js_parity_fixture_exists():
    fx = json.loads((D.parents[1] / "tests" / "parity.json").read_text())
    assert len(fx["cases"]) >= 200
