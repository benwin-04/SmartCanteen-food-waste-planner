# Smart Canteen Food Waste Planner

[![Tests](https://github.com/benwin-04/SmartCanteen-food-waste-planner/actions/workflows/tests.yml/badge.svg)](https://github.com/benwin-04/SmartCanteen-food-waste-planner/actions/workflows/tests.yml)
[![Deploy](https://github.com/benwin-04/SmartCanteen-food-waste-planner/actions/workflows/deploy.yml/badge.svg)](https://github.com/benwin-04/SmartCanteen-food-waste-planner/actions/workflows/deploy.yml)
![React](https://img.shields.io/badge/React-18-61dafb?logo=react&logoColor=white)
![Python](https://img.shields.io/badge/Python-3.11-3776ab?logo=python&logoColor=white)
![scikit-learn](https://img.shields.io/badge/scikit--learn-gradient%20boosting-f7931e?logo=scikitlearn&logoColor=white)

**Demand forecasting and decision analytics for a canteen kitchen (project ML-05):
how many portions of each dish should we prepare next week, and what does that cost in waste and lost sales?**

### [Open the live app](https://benwin-04.github.io/SmartCanteen-food-waste-planner/)

[![Dashboard](docs/screenshots/dashboard.png)](https://benwin-04.github.io/SmartCanteen-food-waste-planner/)

A static React website: no server, no database, nothing to wake up. The model is trained offline in Python on real
data and the results are shipped as small files. The browser only does look-ups and the newsvendor arithmetic, which
is why the first screen appears in about 0.4 s and the key numbers in about 1.1 s on a simulated slow 4G connection.

## Results at a glance

| | |
|---|---|
| Forecast error on 7 weeks the model never saw | **25.9% WAPE** (best simple rule: 32.5%) |
| Prediction range reliability (P10 to P90) | **79.5%** of actual orders inside the range (target 80%) |
| Simulated cost vs a "recent average + 10%" manager rule | **about 25% lower** (95% interval 23.2-27.2%, assumed costs) |
| Leftover units vs the manager rule | about 30% fewer, with more orders served |
| Canteen waste log (2,600 rows) | **No learnable signal**: no model beats the average, so it is used for history only |

These are simulated savings under stated assumptions, not measured savings from a real kitchen.

## What the app does

- **Dashboard**: headline accuracy, model versus reality on unseen weeks, cost of each policy, canteen waste overview.
- **Menu & costs**: every item with price, weekly orders and a 52-week trend. One cost panel (unit cost, salvage,
  shortage penalty, safety cap) drives every quantity in the app.
- **Predict**: pick an outlet and item, switch promotion, homepage feature or discount on or off, and get the quantity
  to prepare with its P10-P90 range. Managers can override any quantity with a reason (capped by the safety limit).
- **History**: the real canteen waste log with filters, heatmap and CSV download.
- **Model**: validation, accuracy by segment, range reliability, drivers, policy comparison, shortage-penalty sweep, the
  waste-log signal check and a requirement coverage table.
- **Downloads**: plan, model summary and waste summary as PDF; plan, forecasts for all outlets, back-test and waste log as CSV.

## Screenshots

| | |
|---|---|
| **Predict**: quantity, range and what-if controls<br>[![Predict](docs/screenshots/predict.png)](docs/screenshots/predict.png) | **Plan for all items** with manager overrides<br>[![Plan table](docs/screenshots/plan-table.png)](docs/screenshots/plan-table.png) |
| **Menu & costs**: the assumptions that drive every quantity<br>[![Menu](docs/screenshots/menu.png)](docs/screenshots/menu.png) | **History**: real canteen waste log<br>[![History](docs/screenshots/history.png)](docs/screenshots/history.png) |
| **Model**: validation and accuracy<br>[![Model validation](docs/screenshots/model-validation.png)](docs/screenshots/model-validation.png) | **Model**: segments, calibration and drivers<br>[![Model evidence](docs/screenshots/model-evidence.png)](docs/screenshots/model-evidence.png) |
| **Downloads**: PDF and CSV reports<br>[![Downloads](docs/screenshots/downloads.png)](docs/screenshots/downloads.png) | **Phone layout**: dashboard, predict and menu drawer<br>[![Mobile](docs/screenshots/mobile.png)](docs/screenshots/mobile.png) |

## Run it

You need Node 20+ for the website and, only to retrain, Python 3.11+.

### A. Run the website (trained results are already in `frontend/public/data/`)

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173
# production build:
npm run build
npm run preview      # http://localhost:4173
```

Open it through one of these servers. Double-clicking `dist/index.html` will not work, because browsers block
`fetch()` of local JSON from `file://`.

### B. Retrain on the real data and rebuild the website data

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# put the two Kaggle files in data/raw/ (they are git-ignored), then:
python scripts/build_artifacts.py --demand data/raw/train_1.csv --waste data/raw/Dataset_Propely.csv
```

This takes about a minute and rewrites `frontend/public/data/`. Run `npm run build` again afterwards.

### C. Tests

```bash
pytest                       # 25 Python tests: pipeline, no-leakage, calibration, newsvendor, saved results
cd frontend && npm test      # 6 tests: the browser maths equals the Python maths on 250 stored cases
```

### D. Put it online (free)

GitHub Pages: repo **Settings -> Pages -> Source: GitHub Actions**, then push to `main`.
`.github/workflows/deploy.yml` tests and builds `frontend/` and publishes it at `https://<user>.github.io/<repo>/`.
Alternative: drag the `frontend/dist` folder onto https://app.netlify.com/drop.

## How it works

```
Kaggle CSVs --> Python: features, gradient boosting, calibration, newsvendor, back-test
                      |
                      v
        JSON + CSV files in frontend/public/data   --> static React site (GitHub Pages)
                                                         look-ups + decision maths in the browser
```

**Model.** Gradient boosting (scikit-learn `HistGradientBoostingRegressor`, Poisson loss). Monotone constraints mean a
promotion, homepage feature or deeper discount can never lower the forecast, and a higher price change never raises it.
22 features: outlet, meal, orders 1-4 and 52 weeks ago, 4/8/26-week averages, volatility, series age, price, base price,
discount, promotion and feature flags (this week and last), week of year. Every demand feature uses only earlier
weeks; price and promotion flags of the forecast week count as planned and known.

**Prediction range.** Distribution-free. The residuals of three rolling 6-week calibration windows (56,193 rows, weeks
121-138) become 40 quantile levels per forecast-size bucket and promotion flag. P10-P90 covers 79.5% of unseen rows
(75.9% in promotion weeks, where it is slightly narrow).

**Decision layer (newsvendor).** The critical ratio `Cu / (Cu + Co)` of shortage cost to shortage-plus-surplus cost
picks the demand quantile to prepare, capped by a safety limit. Costs are inputs (ingredient cost, salvage, shortage
penalty, safety cap) and are printed on every report.

### Validation (time-ordered; nothing from the test weeks is used for training, choosing or calibration)

Train weeks <= 126, choose rounds on 127-132, calibrate on 121-138 with rolling refits, **test on weeks 139-145**
(21,797 rows, one week ahead):

| Model | WAPE | RMSLE |
|---|---|---|
| Last week's orders | 34.2% | 0.668 |
| Rolling 4-week mean | 32.5% | 0.595 |
| Poisson regression | 27.3% | 0.499 |
| **Gradient boosting** | **25.9%** | 0.478 |

Policy back-test on the same weeks with default costs (ingredient cost 40% of price, no salvage, shortage penalty 25%
of price): forecast + 10% saves 24.8% (95% bootstrap interval 22.7-26.9%) and the newsvendor 25.1% (23.2-27.2%) against the
manager rule "4-week mean + 10%". The two model-based policies are statistically tied at default costs; the newsvendor
pulls ahead when the shortage penalty changes, because it re-chooses the quantity and a fixed rule cannot.

### The canteen waste log has no learnable signal

On the 2,600-row waste table every model (category median, random forest, gradient boosting; the original CatBoost scored
R^2 -0.009) was no better than predicting the average, in both the 80/20 split and a rolling-origin check. Weights are
uniform between 0.1 and 5 kg, and the best single factor (weekday) explains 0.43% of the variance. The table is therefore
used for history and cost context only. Details are in the Model tab ("Waste-log signal check").

## Data

| Dataset | Rows | Used for |
|---|---|---|
| Kaggle *Food Demand Forecasting* (Genpact), `train_1.csv` | 456,548 weekly rows: 77 outlets x 51 meals x 145 weeks | Training and testing the demand model. Orders are treated as demand; no sold-out or leftover columns exist. It is a meal-delivery business used as a stand-in for canteen outlets and dishes. Currency is not stated; the app shows rupees. |
| Kaggle *Food Waste Dataset from a University Canteen*, `Dataset_Propely.csv` | 2,600 rows, 61 days (2025-06-11 to 2025-08-10) | History tab and cost context. Not used to recommend quantities. |

Raw files are never committed. Check each dataset's licence before redistributing. More candidates: `data/EXTERNAL_DATASETS.md`.

## SRS coverage

| ID | Status |
|---|---|
| FR-01 prepared = sold + leftover | **Not covered**: neither dataset has prepared or sold counts |
| FR-02 baseline + candidate model | Done on real data (3 baselines, 2 candidates) |
| FR-03 safe-quantity rules | Done: safety cap, quantity 0 when selling below cost; stock-out censoring is **not** possible with this data |
| FR-04 waste vs lost-sales cost under 3 policies | Done (manager rule, forecast + 10%, newsvendor) |
| FR-05 uncertainty + manager override | Done (P10-P90, override with reason, capped by the safety limit) |
| NFR-01 shelf-life rules | Partly: a cap, but no per-dish shelf life in the data |
| NFR-02 costs, assumptions, horizon declared | Done on every report |
| NFR-03 closure-day correction | **Not covered** (no closure dates in the data) |
| AT-01 sales vs demand | **Not covered with real data** (needs sold-out flags) |
| AT-02 event cancelled -> advice changes | Done via the promotion / feature toggles |
| AT-03 shortage penalty changed | Done (sweep and live panel) |

## Limitations

- The demand data is a delivery business, not a canteen: the numbers show the method, not your canteen's demand.
- Orders are used as demand; if the best seller sold out, true demand was higher (no sold-out flag exists to correct it).
- Costs are assumptions. Savings depend on them, so change them in the Menu tab.
- One-week-ahead only. The 52-week features are empty for series with under a year of history (the model handles missing values natively); those series are less accurate.
- To use a real canteen, give it a file with date, dish, prepared, sold, leftover and sold-out time, and re-run `scripts/build_artifacts.py` with a loader for it.

## Roadmap

1. Collect a real canteen ledger (prepared, sold, leftover, sold-out time) to enable FR-01 and AT-01.
2. Censoring-aware demand reconstruction for days with an early sell-out.
3. Daily horizon with timetable, exam and holiday calendars and weather.
4. Per-dish cost, price, shelf life and capacity limits.
5. Optional Google sign-in with saved settings per manager.

## Project layout

```
frontend/                    React 18 + Vite site (src/tabs, src/lib/decision.js = newsvendor in the browser)
frontend/public/data/        model card, per-outlet forecasts, calibration, history, CSV downloads (generated)
src/real_demand.py           features, model, calibration, newsvendor, policy back-test
src/waste_log.py             waste-log signal check
src/export.py                writes the website data
scripts/build_artifacts.py   one-command retrain
tests/                       pytest;  frontend/tests: node tests
docs/screenshots/            images used in this README
.github/workflows/           tests.yml (Python + front end) and deploy.yml (GitHub Pages)
```

## Author

Benwin Benny ([@benwin-04](https://github.com/benwin-04)), B.E. Computer Science and Engineering, Jansons Institute of Technology. Mini ML project ML-05.
