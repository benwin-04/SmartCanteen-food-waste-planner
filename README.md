# Smart Canteen Food Waste Planner

A React + Vite dashboard, FastAPI backend, and machine-learning workflow using the real Kaggle dataset **Food Waste Dataset from a University Canteen**.

## Dataset setup (required)

Dataset: https://www.kaggle.com/datasets/rahuljangir78/food-waste-dataset-from-a-university-canteen

1. Install the Kaggle CLI: `python -m pip install kaggle`.
2. Configure your Kaggle API token (Kaggle → Settings → API → Create New Token).
3. From the project root, download and extract the dataset:

```bash
kaggle datasets download rahuljangir78/food-waste-dataset-from-a-university-canteen -p data --unzip
```

Keep the downloaded CSV in `data/`. The API automatically detects a CSV there. If more than one CSV is present, set `CANTEEN_DATASET` to the exact file path.

**The app does not generate, train on, or fall back to synthetic data.** The dataset itself is downloaded by you from Kaggle and is not committed to this repository.

## Run on Windows

Run these commands from the project root:

```powershell
python -m venv .venv
.venv\Scripts\activate
python -m pip install -r requirements.txt
cd frontend
npm install
npm run build
cd ..
python -m uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000.

For frontend development, keep the API running in one terminal. In a second terminal:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## Model and validation

The loader normalizes the Kaggle CSV headers (including `Canteen Section`, `Food Category`, `Waste Weight kg`, `Unit Price per kg`, and `Cost Loss`). It validates required fields, parses dates, removes invalid rows, rejects negative measurements, and recalculates cost loss as waste weight × unit price.

The training workflow compares CatBoost (if installed), Random Forest, and a category-median baseline. It uses a chronological holdout from the latest 20% of distinct dates and reports MAE, RMSE, and R². The selected model is refitted on all valid real records.

**Important limitation:** the Kaggle table records food waste, food category, canteen section, date and price. It does not contain attendance, quantity prepared, quantity sold or stock-outs. Therefore, the model estimates recorded waste weight only; it cannot learn customer demand or recommend how much food to prepare. Treat predictions as experimental and validate them against future observations.

## Features

- Responsive React dashboard and waste visualizations.
- Real-data KPIs and historical record filters.
- CatBoost / Random Forest model training and comparison.
- Waste-weight estimates with a residual-based P10–P90 range.
- Menu/category reference management.
- PDF summary and CSV report downloads.
- No dataset upload control and no synthetic-data generator.
