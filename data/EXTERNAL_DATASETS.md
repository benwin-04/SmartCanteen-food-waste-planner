# Datasets

## Used in this project (download yourself, do not commit)

| File | Source | Rows | Used for |
|---|---|---|---|
| `train_1.csv` | Kaggle "Food Demand Forecasting" (Genpact hackathon data; search the title on Kaggle, the file is the training table) | 456,548 weekly rows, 77 centres x 51 meals, 145 weeks | Training and testing the demand model (orders = demand) |
| `Dataset_Propely.csv` | Kaggle "Food Waste Dataset from a University Canteen": https://www.kaggle.com/datasets/rahuljangir78/food-waste-dataset-from-a-university-canteen | 2,600 rows, 61 days | History tab and waste analytics (no learnable signal, see README) |

Check each dataset's licence on its Kaggle page before redistributing. The raw files are git-ignored; only the
aggregated outputs in `frontend/public/data/` are committed.

## Candidates for a better canteen-specific dataset (not downloadable from the build sandbox)

- IEEE DataPort "Food portions sales canteen context" (TU Dresden, CC BY 4.0): daily portions sold per dish.
  Needs a free login; the dataset page listed no downloadable files when checked during this project.
- Finland school food waste 2024-2025: https://zenodo.org/records/20825233 (daily waste, diners, menu cycle).
  Useful for a prepared/sold/leftover check (FR-01) once downloaded.
- FAO Food Loss and Waste Database: context and benchmarking only.
- HPI Food Waste Dataset (Hugging Face): plate-leftover images, a separate computer-vision task.

To add one, drop the CSV in `data/raw/` and write a loader like `load_demand()` in `src/real_demand.py`.
