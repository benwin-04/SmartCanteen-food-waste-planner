# Smart Canteen Food Waste Planner (ML-05)

A canteen decision-support project with **two separate ML workflows**:

1. **Demand & preparation planner** — the original synthetic-data workflow: censor-aware Negative-Binomial GLM, P10–P90 demand ranges, newsvendor preparation quantities, shelf-life caps, manager overrides and policy simulation.
2. **Food-waste analytics** — a new Streamlit page using the supplied historical waste CSV to analyse recorded waste and estimate waste weight for a selected meal/category/section/date.

These targets are intentionally separate. The waste CSV does not contain diners, quantities prepared, quantities sold or stock-out flags, so it cannot train or validate a demand/preparation model.

## Run locally

```bash
python -m venv .venv
# Windows: .venv\Scripts\activate
# macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt
python run_all.py --regen
streamlit run app/app.py
pytest -v
```

When Streamlit starts, use its page navigation to switch between **Demand Planner** and **Waste Analytics**. The original demand-planning manager interface remains at `app/app.py`; the new waste dashboard is at `app/pages/2_Waste_Analytics.py`.

## Waste analytics page

- **Overview:** total waste, estimated cost loss, daily trend and category/meal/section breakdowns.
- **Menu:** filter meal, food category and canteen section to find high-waste combinations.
- **Historical Data:** filter dates, inspect source records and download the filtered history.
- **Predictions:** train and compare CatBoost Regressor and Random Forest against a category-median baseline using a chronological holdout; predict waste weight and estimated cost loss with an empirical residual range.
- **Downloads:** export source data, filtered records, Excel workbook and a summary report.
- Upload a newer CSV from the page sidebar to replace the bundled example for that session.

### Waste dataset columns

`Date`, `Meal`, `Canteen_Section`, `Food_Category`, `Waste_Weight_kg`, `Unit_Price_per_kg`, `Cost_Loss`. Place the supplied CSV at `data/Dataset Propely.csv`, or upload it through the Waste Analytics page sidebar. The file is not embedded in Git history; this keeps the repository lightweight and avoids committing an unverified transformed copy.

### Model validation and limitations

- Target: `Waste_Weight_kg`; cost loss is recalculated as waste weight × unit price.
- Split: chronological holdout on the latest 20% of distinct dates; no random row split.
- Candidates: CatBoost (native categorical support) and Random Forest; a category-median baseline is reported for context.
- Metrics: MAE, RMSE and R². The dashboard warns when ML performance is close to baseline or R² is low.
- The bundled dataset has 2,600 rows over 61 dates (11 June–10 August 2025). The previous holdout check found weak signal (CatBoost MAE about 1.21 kg; R² about 0.005, barely ahead of the category-median baseline). Treat forecasts as experimental, not production guidance.
- Add current records and useful predictors such as diners/attendance, prepared quantity, sold quantity, menu item, weather, events and stock-outs.
- The displayed P10–P90 range is an approximate empirical residual interval from the chronological holdout, not a guaranteed confidence interval.

## External datasets and research context

See [`data/EXTERNAL_DATASETS.md`](data/EXTERNAL_DATASETS.md) for the Finland school food-waste dataset, FAO Food Loss and Waste Database and HPI plate-leftover image dataset. Their units and collection protocols differ; they are not silently merged into the uploaded item-level table.

## Original demand-planning workflow

The original project is retained: `config.yaml` defines the item set and cost matrix; `src/generate_data.py` creates transparent synthetic demand; `src/validate.py` checks balance and censoring; `src/forecast.py` fits naive and censor-aware Negative-Binomial GLMs; `src/policy.py` implements the newsvendor quantity rule and policy simulation; `src/evidence.py` generates evidence; `tests/test_requirements.py` contains requirement/acceptance tests.

For this workflow, synthetic true demand is evaluation-only and must never be used as a training feature. To make the submission your own, replace the example menu/costs in `config.yaml`, collect real spot counts, document an observed surprising day and complete the report TODOs.
