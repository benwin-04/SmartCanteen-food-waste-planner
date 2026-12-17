# Smart Canteen Food Waste Planner (ML-05)

Demand forecast + decision analytics for a canteen kitchen: **how many portions of each dish should we prepare next
week, and what does that cost in waste and lost sales?**

A static React website (no server, no database, nothing to wake up). The models are trained offline in Python on real
data; the browser only does look-ups and the newsvendor arithmetic, which is why it opens in about a second.

Tabs: **Dashboard**, **Menu & costs**, **Predict** (pick an outlet, toggle promotion / homepage feature / discount,
override any quantity with a reason), **History** (canteen waste log), **Model** (validation, uncertainty, policies,
requirement coverage), **Downloads** (PDF and CSV).

## Run it

You need Node 20+ (for the website) and, only if you want to retrain, Python 3.11+.

### A. Just run the website (the trained results are already in `frontend/public/data/`)

```bash
cd frontend
npm install
npm run dev          # http://localhost:5173  (live reload)
# or a production build:
npm run build
npm run preview      # http://localhost:4173
```

Open it through one of these servers. Double-clicking `dist/index.html` will not work because browsers block
`fetch()` of local JSON from `file://`.

### B. Retrain on the real data and rebuild the website data

```bash
python -m venv .venv
.venv\Scripts\activate            # macOS/Linux: source .venv/bin/activate
pip install -r requirements.txt

# put the two Kaggle files in data/raw/ (they are git-ignored), then:
python scripts/build_artifacts.py --demand data/raw/train_1.csv --waste data/raw/Dataset_Propely.csv
```

About a minute. It rewrites `frontend/public/data/` (model card, per-outlet forecasts, calibration table, history,
downloadable CSVs). Then `npm run build` again.

### C. Tests

```bash
pytest                       # 25 Python tests (pipeline, no-leakage, calibration, newsvendor, saved results)
cd frontend && npm test      # 6 tests: the browser maths equals the Python maths on 250 stored cases
```

### D. Put it online (free)

GitHub Pages: repo **Settings -> Pages -> Source: GitHub Actions**, then push to `main`. `.github/workflows/deploy.yml`
tests and builds `frontend/` and publishes it at `https://<user>.github.io/<repo>/`.
Alternative: drag the `frontend/dist` folder onto https://app.netlify.com/drop.

## Data

| Dataset | Rows | Used for |
|---|---|---|
| Kaggle *Food Demand Forecasting* (Genpact), `train_1.csv` | 456,548 weekly rows: 77 outlets x 51 meals x 145 weeks | Training and testing the demand model. Orders are treated as demand; no sold-out or leftover columns exist. It is a meal-delivery business used as a stand-in for canteen outlets and dishes. Currency is not stated; the app shows rupees. |
| Kaggle *Food Waste Dataset from a University Canteen*, `Dataset_Propely.csv` | 2,600 rows, 61 days (2025-06-11 to 2025-08-10) | History tab and cost context. Not used to recommend quantities (see below). |

Raw files are never committed. Check each dataset's licence before redistributing. More candidates: `data/EXTERNAL_DATASETS.md`.

## Model

**Gradient boosting** (scikit-learn `HistGradientBoostingRegressor`, Poisson loss, monotone constraints so that a
promotion, homepage feature or deeper discount can never lower the forecast and a higher price never raises it).
22 features: outlet, meal, orders 1-4 and 52 weeks ago, 4/8/26-week averages, volatility, age of the series, price,
base price, discount, promotion and feature flags (this week and last), week of year. Every demand feature uses only
earlier weeks; price and promotion flags of the forecast week count as planned and known.

**Prediction range.** Distribution-free: the residuals of three rolling 6-week calibration windows (56,193 rows, weeks
121-138) are turned into 40 quantile levels per forecast-size bucket and promotion flag. P10-P90 covers 79.5% of unseen
rows (nominal 80%; 75.9% in promotion weeks, where it is a little narrow).

**Decision layer.** Newsvendor: the critical ratio `Cu / (Cu + Co)` of shortage cost to shortage-plus-surplus cost picks
the quantile to prepare. Costs are inputs (ingredient cost, salvage, shortage penalty, safety cap) and are printed on every report.

### Validation (time-ordered, nothing from the test weeks seen in training or calibration)

Train weeks <= 126, choose rounds on 127-132, calibrate on 121-138 with rolling refits, **test on weeks 139-145**
(21,797 rows, one week ahead):

| Model | WAPE | RMSLE |
|---|---|---|
| Last week's orders | 34.2% | 0.668 |
| Rolling 4-week mean | 32.5% | 0.595 |
| Poisson regression | 27.3% | 0.499 |
| **Gradient boosting** | **25.9%** | 0.478 |

Policy back-test on the same weeks with the default costs (ingredient cost 40% of price, no salvage, shortage penalty
25% of price): the model-based plans cost about **25% less** than the manager rule "4-week mean + 10%"
(forecast + 10%: 24.8%, 95% bootstrap interval 22.6-26.8%; newsvendor: 25.1%, 23.1-27.1%). The two model-based
policies are statistically tied at default costs; the newsvendor pulls ahead
when the shortage penalty changes, because it re-chooses the quantity and the fixed rule cannot.
These are simulated savings under stated assumptions, not measured savings from a real kitchen.

### The canteen waste log has no learnable signal

On the 2,600-row waste table every model (category median, random forest, gradient boosting; the original CatBoost scored
R^2 -0.009) was no better than predicting the average, in both the 80/20 split and a rolling-origin check. Weights are
uniform between 0.1 and 5 kg; the best single factor (meal type) explains 0.4% of the variance. So the table is used for
history and cost context only. Details are in the Model tab ("Waste-log signal check").

## SRS coverage

| ID | Status |
|---|---|
| FR-02 baseline + candidate model | Done on real data (3 baselines, 2 candidates) |
| FR-03 safe-quantity rules | Done: safety cap, quantity 0 when selling below cost; stock-out censoring is **not** possible with this data |
| FR-04 waste vs lost-sales cost under 3 policies | Done (manager rule, forecast + 10%, newsvendor) |
| FR-05 uncertainty + manager override | Done (P10-P90, override with reason, capped by the safety limit) |
| NFR-02 costs, assumptions, horizon declared | Done on every report |
| AT-02 event cancelled -> advice changes | Done via the promotion / feature toggles |
| AT-03 shortage penalty changed | Done (sweep and live panel) |
| FR-01 prepared = sold + leftover | **Not covered**: neither dataset has prepared or sold counts |
| NFR-01 shelf-life rules | Partly: a cap, but no per-dish shelf life in the data |
| NFR-03 closure-day correction, AT-01 sales vs demand | **Not covered with real data** (needs sold-out flags / closure dates) |

## Limitations

- The demand data is a delivery business, not a canteen: the numbers show the method, not your canteen's demand.
- Orders are used as demand; if the best seller sold out, true demand was higher (no sold-out flag exists to correct it).
- Costs are assumptions. Savings depend on them, so change them in the Menu tab.
- One-week-ahead only. The 52-week features are empty for series with under a year of history (the model handles missing values natively); those series are less accurate.
- To use a real canteen, give it a file with date, dish, prepared, sold, leftover and sold-out time, and re-run `scripts/build_artifacts.py` with a loader for it.

## Layout

```
frontend/            React 18 + Vite site (src/tabs, src/lib/decision.js = newsvendor in the browser)
frontend/public/data model card, per-outlet forecasts, calibration, history, CSV downloads (generated)
src/real_demand.py   features, model, calibration, newsvendor, policy back-test
src/waste_log.py     waste-log signal check
src/export.py        writes the website data
scripts/build_artifacts.py   one-command retrain
tests/               pytest;  frontend/tests: node tests
```
