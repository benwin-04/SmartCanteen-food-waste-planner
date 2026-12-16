from pathlib import Path
import subprocess
import sys

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
TARGET = DATA / "Dataset Propely.csv"
DATA.mkdir(exist_ok=True)

cmd = [sys.executable, "-m", "kaggle", "datasets", "download",
       "-d", "rahuljangir78/food-waste-dataset-from-a-university-canteen",
       "-p", str(DATA), "--unzip", "--force"]
print("Downloading the real University Canteen dataset from Kaggle...")
try:
    subprocess.run(cmd, check=True)
except FileNotFoundError:
    raise SystemExit("Install Kaggle CLI first: py -m pip install kaggle")
except subprocess.CalledProcessError:
    raise SystemExit("Kaggle download failed. Configure your Kaggle API token, then run this script again.")

csvs = [p for p in DATA.glob("*.csv") if p.name != TARGET.name]
if not csvs:
    raise SystemExit("Kaggle download completed but no CSV was found in data/. Check the dataset archive.")
if len(csvs) > 1:
    print("CSV files found:", ", ".join(p.name for p in csvs))
    print("Using the first CSV. If the archive contains multiple tables, select the waste-record CSV manually.")
source = max(csvs, key=lambda p: p.stat().st_size)
if source != TARGET:
    source.replace(TARGET)
print(f"Dataset ready: {TARGET} ({TARGET.stat().st_size:,} bytes)")
