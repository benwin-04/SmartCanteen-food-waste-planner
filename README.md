# Smart Canteen Food Waste Planner

A React + Vite dashboard backed by FastAPI for real university-canteen food-waste analysis.

## Dataset (real Kaggle data only)

Primary source: [Food Waste Dataset from a University Canteen](https://www.kaggle.com/datasets/rahuljangir78/food-waste-dataset-from-a-university-canteen).

The app does not generate, substitute, or silently mix synthetic records. Download the Kaggle dataset and place its CSV at `data/Dataset Propely.csv`.

### Download on Windows

1. Install the Kaggle CLI: `py -m pip install kaggle`.
2. Configure your Kaggle API token using Kaggle's Account > API instructions.
3. Run:

```powershell
kaggle datasets download -d rahuljangir78/food-waste-dataset-from-a-university-canteen -p data --unzip
```

4. Rename the downloaded dataset CSV to `Dataset Propely.csv` (if its filename differs).

The loader normalizes common Kaggle column spellings such as `Canteen Section`, `Food Category`, `Waste Weight kg`, `Unit Price per kg` and `Cost Loss`. It requires a date column for chronological validation. If Meal is not supplied, it is labeled `Unspecified`; cost loss is recalculated as waste weight × unit price.

## Run locally (Windows)

Terminal 1 — backend:

```powershell
py -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
uvicorn api.main:app --reload
```

Terminal 2 — React frontend:

```powershell
cd frontend
npm install
npm run dev
```

Open http://localhost:5173. For a single-origin production build, run `npm run build` in `frontend`, then start the API with `uvicorn api.main:app`.

## Features

- Dashboard KPIs and daily/category/meal/section waste charts.
- Food-category menu and reference price management.
- CatBoost and Random Forest regression compared against a category-median baseline.
- Chronological 80/20 holdout validation with MAE, RMSE and R².
- Waste estimate with empirical P10–P90 residual range.
- Historical record filters and full CSV export.
- PDF summary report and CSV data download.
- No dataset upload interface.

## Model scope and honest limitations

The model predicts recorded waste weight (kg), not customer demand or preparation quantities. The supplied dataset fields shown in the Kaggle preview do not include diners, portions prepared, portions sold, or stock-out indicators. Therefore preparation recommendations cannot be learned reliably from this table alone. The app reports validation metrics and includes a category-median baseline; if the ML model does not beat that baseline, treat its predictions as experimental.

External datasets with different collection protocols should be benchmarked separately rather than concatenated into this canteen table.
