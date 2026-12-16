# Smart Canteen Food Waste Planner

A unified, single-window canteen operations workspace with two distinct ML workflows:

1. **Demand & preparation planner** — censor-aware Negative-Binomial GLM, P10–P90 demand ranges, newsvendor preparation quantities, shelf-life caps, manager overrides and unusual-day exclusions.
2. **Food-waste analytics** — CatBoost / Random Forest regression compared with a category-median baseline, plus waste trends, cost analysis and historical records.

The application uses one Streamlit interface with integrated tabs: Dashboard, Menu Management, Demand & Prep, Waste Analytics, Historical Records, Reports, and Data & Settings. The duplicate analytics page has been removed.

These targets remain intentionally separate. The waste CSV does not contain diners, quantities prepared, quantities sold or stock-out flags, so it cannot train or validate the demand/preparation model.

## Run locally (Windows)

```bash
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
streamlit run app/app.py
```

For macOS/Linux, activate with `source .venv/bin/activate`. Run `pytest -v` to execute the tests. The previous `python run_all.py --regen` command regenerates the synthetic demand example and is not required just to launch the integrated UI.

## Integrated application tabs

- **Dashboard:** food-waste KPIs, daily/category/meal/section charts and next-service preparation snapshot.
- **Menu Management:** edit menu properties, add and remove items, save menu overrides locally, and export the menu as JSON. Newly added menu items can be managed immediately; demand forecasts for them require historical service observations and model features.
- **Demand & Prep:** forecasts, P10–P90 ranges, recommended quantities, shortage/waste costs, shelf-life caps, manager overrides and training-date exclusions.
- **Waste Analytics:** category, meal, section and time trends; train/evaluate waste-weight model; predict waste kilograms and estimated financial loss.
- **Historical Records:** browse/filter uploaded waste records and inspect the demand-service log.
- **Reports:** download CSV, Excel and text summaries, menu JSON and override history.
- **Data & Settings:** upload/data validation information and model limitations.

## Food-waste CSV

Expected columns:

`Date`, `Meal`, `Canteen_Section`, `Food_Category`, `Waste_Weight_kg`, `Unit_Price_per_kg`, `Cost_Loss`.

Place the supplied file at `data/Dataset Propely.csv`, or upload it from the application sidebar. The uploaded file remains in the current Streamlit session; the application does not silently commit it to GitHub. Menu edits are saved locally to `data/menu_overrides.json`.

## Model validation and limitations

- Waste target: `Waste_Weight_kg`; cost loss is recalculated as waste weight × unit price.
- Validation: chronological holdout on the latest 20% of distinct dates.
- Candidates: CatBoost and Random Forest; compared with a category-median baseline.
- Metrics: MAE, RMSE and R².
- Previous evaluation of the 2,600-row, 61-day sample found weak predictive signal (CatBoost MAE about 1.21 kg; R² about 0.005, only marginally ahead of the category-median baseline). The interface flags this and labels predictions experimental.
- The waste dataset has no diners/attendance, prepared quantity, sold quantity, menu item name, weather, events or stock-out indicators. Collecting these fields is necessary for stronger forecasting and practical prep recommendations.
- P10–P90 waste bounds are approximate empirical residual ranges, not guaranteed confidence intervals.

## Original demand-planning workflow

The original project is retained: `config.yaml` defines example items and costs; `src/generate_data.py` creates transparent synthetic demand; `src/validate.py` checks data; `src/forecast.py` fits demand models; `src/policy.py` implements preparation recommendations and policy simulation; `src/evidence.py` generates evidence. Synthetic true demand is evaluation-only and must never be used as a training feature.

See `data/EXTERNAL_DATASETS.md` for additional real-world food-waste dataset references. Datasets with different collection protocols are not silently merged into the supplied table.
