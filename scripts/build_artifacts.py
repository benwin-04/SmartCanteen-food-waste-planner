"""Train on the real datasets and write the static files the website reads.

    python scripts/build_artifacts.py --demand data/raw/train_1.csv --waste data/raw/Dataset_Propely.csv

Takes ~1 minute. The web app needs no server: it only reads frontend/public/data/.
"""
import argparse
import sys
import warnings
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
warnings.filterwarnings("ignore")

from src.export import build_all  # noqa: E402

ap = argparse.ArgumentParser()
ap.add_argument("--demand", required=True, help="Kaggle Food Demand Forecasting train csv (weekly orders)")
ap.add_argument("--waste", required=True, help="Kaggle University Canteen food-waste csv")
ap.add_argument("--out", default=str(ROOT / "frontend" / "public" / "data"))
ap.add_argument("--boot", type=int, default=2000, help="bootstrap draws for the saving interval")
a = ap.parse_args()
build_all(a.demand, a.waste, a.out, n_boot=a.boot)
