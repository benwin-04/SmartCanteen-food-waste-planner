# Smart Canteen Food Waste Planner

A unified Streamlit application for canteen managers and project demonstrations. All functionality runs in **one browser page** with a single sidebar navigation — there are no separate Streamlit pages or browser windows.

## Run locally (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
python run_all.py --regen
streamlit run app/app.py
```

Open the local URL printed by Streamlit (normally http://localhost:8501).

## Unified workspaces

- **Dashboard:** KPI cards, daily waste trend, category, meal and section charts.
- **Demand Planner:** original censor-aware Negative-Binomial demand model, recommended preparation quantities, service-day controls, shelf-life caps, manager overrides with reasons, override history and manual training-date exclusions.
- **Menu Management:** add, edit, activate/deactivate and save menu items, meal slots, food categories and reference prices. The editable menu catalog is saved locally to `data/menu_catalog.csv`.
- **Waste Analytics:** filter recorded waste by meal, category and canteen section; view waste and financial-loss summaries.
- **Predictions:** compare CatBoost and Random Forest against a category-median baseline using a chronological holdout; predict waste weight and estimated cost loss.
- **Historical Data:** date-filtered history, meal trends, search and CSV export.
- **Reports & Downloads:** export all records, filtered records, an Excel workbook and a text summary.
- **Settings:** inspect the active data source, data types, missing values and dataset preview.

## Waste dataset

Place the supplied CSV at:

```
data/Dataset Propely.csv
```

Or upload a CSV from the left sidebar. Required columns:

`Date`, `Meal`, `Canteen_Section`, `Food_Category`, `Waste_Weight_kg`, `Unit_Price_per_kg`, `Cost_Loss`.

The app validates and cleans the input. If the file is absent, the unified app still opens and the demand-planning/menu workspaces remain available; waste analytics, historical views and waste predictions ask for a dataset.

## Important ML limitations

The waste model predicts **recorded waste weight**, not customer demand or the quantity that should be prepared. The supplied 2,600-row dataset covers 61 dates (11 June–10 August 2025) and does not include diner counts, quantities prepared/sold, named dish identifiers or stock-out indicators. Prior chronological validation found weak signal (CatBoost MAE about 1.21 kg and R² near zero), so treat predictions as experimental.

The original demand-planning workflow is retained, but its demonstration demand log is synthetic. For real operational use, collect item-level sales, stock-outs, attendance, prepared quantities, menu changes and relevant events, then retrain and validate on those observations.

## Project validation

```bash
python -m py_compile app/app.py src/waste_model.py
pytest -v
```

See `data/EXTERNAL_DATASETS.md` for external research datasets and their measurement limitations.
