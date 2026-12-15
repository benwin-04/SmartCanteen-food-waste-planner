"""Shared paths and loaders."""
from pathlib import Path

import pandas as pd
import yaml

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = ROOT / "outputs"
LOG_PATH = DATA / "canteen_log.csv"
TRUTH_PATH = DATA / "_eval_only_true_demand.csv"   # synthetic data only; NEVER used for training
EXCL_PATH = DATA / "manual_exclusions.csv"          # NFR-03: manually corrected unusual days
OVERRIDE_LOG = OUT / "override_log.csv"             # FR-05: manager overrides


def load_config(path=None):
    with open(path or ROOT / "config.yaml") as f:
        return yaml.safe_load(f)


def load_log(path=None):
    return pd.read_csv(path or LOG_PATH, parse_dates=["service_date"])


def load_truth():
    if TRUTH_PATH.exists():
        return pd.read_csv(TRUTH_PATH, parse_dates=["service_date"])
    return None


def split_by_time(df, cfg):
    """Time-based split: first `train_weeks` weeks train, the rest test. Never random."""
    dates = sorted(df["service_date"].unique())
    cutoff = dates[cfg["train_weeks"] * 6 - 1]
    return df[df.service_date <= cutoff].copy(), df[df.service_date > cutoff].copy()


def load_manual_exclusions():
    if EXCL_PATH.exists():
        e = pd.read_csv(EXCL_PATH, parse_dates=["service_date"])
        return list(e["service_date"])
    return []


def save_manual_exclusions(dates, reason="manual correction"):
    pd.DataFrame({"service_date": pd.to_datetime(list(dates)), "reason": reason}).to_csv(
        EXCL_PATH, index=False)
