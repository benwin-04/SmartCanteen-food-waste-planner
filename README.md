# Smart Canteen Food Waste Planner

React + Vite frontend, FastAPI backend, and a machine-learning workflow trained only on the real Kaggle dataset **Food Waste Dataset from a University Canteen**.

## 1. Download the real dataset

Dataset: https://www.kaggle.com/datasets/rahuljangir78/food-waste-dataset-from-a-university-canteen

Install the Kaggle CLI and configure your Kaggle API token (Kaggle account → Settings → API → Create New Token). Then run:

```bash
pip install kaggle
python -m kaggle datasets download -d rahuljangir78/food-waste-dataset-from-a-university-canteen -p data --unzip
```

Keep the downloaded CSV in `data/`. If the dataset contains one CSV, the API discovers it automatically. To select a particular CSV when multiple files exist, set `CANTEEN_DATASET=data/your-file.csv`.

**No generated or synthetic CSV is used as a fallback.** The old generated demand examples are not used by the React application.

## 2. Run the application

### Windows

```powershell
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
cd frontend
npm install
npm run build
cd ..
uvicorn api.main:app --reload
```

Open http://127.0.0.1:8000.

For frontend development, run the API in one terminal with `uvicorn api.main:app --reload`, then in another terminal:

```bash
cd frontend
npm install
npm run dev
```

Open http://localhost:5173.

## 3. Dataset and model

The loader accepts the Kaggle dataset's human-readable headers (for example, `Canteen Section`, `Food Category`, `Waste Weight kg`, `Unit Price per kg`, and `Cost Loss`) and normalizes them to the model schema. Date is required for chronological model validation; Meal is retained when present and otherwise marked Unspecified. Cost loss is recalculated as waste kg × unit price per kg.

The waste-weight target is `Waste_Weight_kg`. CatBoost (when installed) and Random Forest are compared against a category-median baseline. Evaluation uses a chronological holdout from the latest 20% of distinct dates, with MAE, RMSE and R². The best candidate is refitted on all real rows for inference.

**Important limitation:** this dataset records waste, category, section and price. It does not include diners/attendance, prepared quantity, quantity sold or stock-outs. It can estimate recorded waste weight; it cannot, by itself, learn customer demand or a reliable quantity-to-prepare policy. Forecasts should be treated as experimental and evaluated against later observed waste.

## 4. Application features

- React dashboard with food-waste KPIs and charts.
- Menu/category reference management.
- Waste analytics and train/evaluate model action.
- Waste prediction with P10–P90 residual range and estimated cost loss.
- Searchable and filterable historical records.
- PDF summary and CSV export downloads.
- No dataset upload control in the React application.

The React build is served by FastAPI from the same origin in production. The Streamlit prototype is no longer the launch path.
