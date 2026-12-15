# Smart Canteen Food Waste Planner (ML-05)

Demand forecast + decision analytics for a campus canteen: baselines, a censor-aware demand model,
newsvendor prep quantities, a 3-policy cost simulation, a manager app with override, and acceptance tests.

## Run it (3 commands)
```bash
pip install -r requirements.txt
python run_all.py --regen      # generates data, runs everything, writes outputs/ (evidence, plots, test log, report draft)
streamlit run app/app.py       # manager app (take screenshots for the report)
pytest -v                      # the 17 requirement / acceptance tests on their own
```

## Folder map
| Path | What it is |
|---|---|
| `config.yaml` | **Your items, cost matrix, shelf-life caps, seed, manager rule.** Edit this first. |
| `src/generate_data.py` | Transparent synthetic demand + manager prep rule; hidden true demand in `data/_eval_only_true_demand.csv` |
| `src/validate.py` | FR-01 balance check, censoring flag (FR-03) |
| `src/forecast.py` | FR-02 baselines + negative-binomial GLM (naive vs censor-aware EM) |
| `src/policy.py` | Newsvendor quantity rule, expected costs, 3-policy Monte Carlo, override log, savings statement |
| `src/evidence.py` | Tables behind AT-01 / AT-02 / AT-03, model comparison, spot-count check |
| `tests/test_requirements.py` | One or more tests per FR / NFR / AT |
| `app/app.py` | Streamlit app: P10-P90 per item, override box, closure-day exclusion, event + penalty controls |
| `outputs/` | All evidence files, figures, `test_log.txt`, `report_draft.md/.docx` |

## Make it YOURS before submitting (the brief rejects copied work)
1. **Items and costs** in `config.yaml`: choose your own 6-8 items and your own price / unit cost / shortage
   penalty / shelf-life cap (Section 08). Change `seed` and `start_date` too. Then `python run_all.py --regen`.
2. **2 real spot-count days**: fill `data/spot_counts.csv` (same columns as `canteen_log.csv`; one row per item
   per day, counted by you at the canteen). `run_all.py` then writes `outputs/spot_check.csv`.
3. **Surprising day**: edit `data/surprise_day_note.md` with the surprising day you actually observed, and say
   how the model treated it.
4. **Report**: finish `outputs/report_draft.docx` (all TODOs: names, data collection, AI-tool use, limitations).
5. **Be able to explain** the censoring idea, the newsvendor rule and every test: mentors will ask.

## Screenshots to take (UI evidence + logs)
* App table with P10-P90 + chart (FR-05)  * Override saved + override log (FR-05)
* Closure-day exclusion panel (NFR-03)    * Event ticked vs unticked (AT-02)
* Penalty multiplier 1.0 vs 3.0 (AT-03)   * Terminal output of `pytest -v` (or `outputs/test_log.txt`)

## Limits to state honestly
* The pipeline is built for the "synthetic demand + 2 real spot-count days" data path. Model-vs-truth metrics and the
  oracle Monte Carlo need the synthetic truth file. For a real 4-week log, score against sales on un-censored rows
  and call `simulate_policies(..., source="model")`.
* Results hold for the stated costs, 1 test week and synthetic assumptions (NFR-02). The forecast+10% buffer policy is
  close to the quantile policy in this data; most of the saving comes from the demand model.
