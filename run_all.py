"""Run the whole project and write ALL evidence into outputs/.

    python run_all.py            # use existing data/canteen_log.csv (or generate it if missing)
    python run_all.py --regen    # regenerate the synthetic data first (after editing config.yaml)
"""
import subprocess
import sys
import warnings

import matplotlib
import numpy as np
import pandas as pd

matplotlib.use("Agg")
import matplotlib.pyplot as plt  # noqa: E402

from src import evidence as ev  # noqa: E402
from src.common import (DATA, LOG_PATH, OUT, OVERRIDE_LOG, ROOT, load_config, load_log,  # noqa: E402
                        load_manual_exclusions, load_truth, split_by_time)
from src.forecast import DemandModel  # noqa: E402
from src.generate_data import write_all  # noqa: E402
from src.policy import log_override, recommend, savings_statement, simulate_policies  # noqa: E402
from src.validate import add_censor_flag, check_balance, inject_errors, validate  # noqa: E402

warnings.filterwarnings("ignore")
C = dict(blue="#2F6DB5", orange="#E08A1E", green="#3A9A5B", purple="#8E5BA8", grey="#8A8F98")
plt.rcParams.update({"figure.dpi": 130, "axes.spines.top": False, "axes.spines.right": False,
                     "axes.grid": True, "grid.alpha": 0.25, "font.size": 9})
CAPTION = "Costs & assumptions: config.yaml (Rs/unit) | horizon: held-out test week | seed {seed}"


def save(fig, name):
    fig.tight_layout()
    fig.savefig(OUT / name, bbox_inches="tight")
    plt.close(fig)


def main():
    OUT.mkdir(exist_ok=True)
    cfg = load_config()
    if "--regen" in sys.argv or not LOG_PATH.exists():
        write_all(cfg)
        print("generated synthetic data")
    log, truth = load_log(), load_truth()
    excl = load_manual_exclusions()
    train, test = split_by_time(log, cfg)
    cap = CAPTION.format(seed=cfg["seed"])

    # ---------------- FR-01
    issues = validate(log)
    bal = issues["balance"]
    bal.to_csv(OUT / "fr01_violations_real_data.csv", index=False)
    bad_df, idx = inject_errors(log, n=5, seed=1)
    caught = check_balance(bad_df)
    caught.assign(injected=True).to_csv(OUT / "fr01_injected_error_test.csv")
    with open(OUT / "fr01_validation_log.txt", "w") as f:
        f.write(f"FR-01 validation of {len(log)} rows\n"
                f"  missing columns      : {issues['missing_columns'] or 'none'}\n"
                f"  negative values      : {len(issues['negative_values'])}\n"
                f"  sold > prepared      : {len(issues['sold_gt_prepared'])}\n"
                f"  duplicates           : {len(issues['duplicates'])}\n"
                f"  balance violations   : {len(bal)}  (prepared != sold + leftover [+ documented disposal])\n"
                f"  rows with documented disposal (accepted): {(log['other_disposal_units'] > 0).sum()}\n\n"
                f"Self-test: corrupted {len(idx)} rows on purpose -> check flagged {len(caught)} rows; "
                f"all injected rows caught = {set(caught.index) == set(idx)}\n")

    # ---------------- FR-03 censoring + models
    cs = ev.censoring_summary(train)
    cs.to_csv(OUT / "fr03_censoring_summary.csv", index=False)
    naive = DemandModel(cfg, censor_aware=False).fit(train, excl)
    aware = DemandModel(cfg, censor_aware=True).fit(train, excl)
    aware.coef_table().to_csv(OUT / "fr02_model_coefficients.csv")
    fig, ax = plt.subplots(figsize=(6, 3.2))
    ax.bar(cs["item_id"], cs["censored_share"] * 100, color=C["orange"])
    ax.set_ylabel("% of services sold out"), ax.tick_params(axis="x", rotation=25)
    ax.set_title("FR-03: stock-outs hide true demand (censored services, training weeks 1-5)")
    save(fig, "fig_fr03_censoring_share.png")

    # ---------------- FR-02 model comparison
    t2 = ev.fr02_table(cfg, log, test, naive, aware, truth)
    t2.to_csv(OUT / "fr02_model_comparison.csv", index=False)
    fig, ax = plt.subplots(figsize=(6.5, 3.2))
    short = ["A: same weekday\nlast week", "B: rolling\n7-day mean", "C1: NB GLM\nnaive", "C2: NB GLM\ncensor-aware"]
    ax.bar(short, t2["WAPE_vs_true_demand"] * 100, color=[C["grey"], C["grey"], C["blue"], C["green"]])
    ax.set_ylabel("WAPE vs true demand (%)  - lower is better")
    ax.set_title("FR-02: baselines vs candidate model (test week)\n" + cap, fontsize=8)
    save(fig, "fig_fr02_model_comparison.png")

    # ---------------- FR-03 quantity rules + FR-05 uncertainty
    next_rows = test[test["service_date"] == test["service_date"].min()]
    rec_test = recommend(aware, test, cfg)
    rec_test.to_csv(OUT / "fr03_quantity_rules_test_week.csv", index=False)
    rec_next = recommend(aware, next_rows, cfg)
    rec_next.to_csv(OUT / "fr05_uncertainty_next_service.csv", index=False)
    best, at1_rows, at1_item = ev.at01_evidence(train, naive, aware, truth)
    r = rec_test[rec_test["item_id"] == best].merge(
        test.reset_index(drop=True)[["service_date", "item_id", "units_prepared"]].assign(
            service_date=lambda d: d["service_date"]), on=["service_date", "item_id"])
    t_true = truth.merge(test[["service_date", "item_id"]], on=["service_date", "item_id"])
    t_true = t_true[t_true["item_id"] == best].sort_values("service_date")
    r = r.sort_values("service_date")
    fig, ax = plt.subplots(figsize=(7, 3.4))
    x = [d.strftime("%a %d") for d in r["service_date"]]
    ax.fill_between(x, r["p10"], r["p90"], color=C["blue"], alpha=0.18, label="P10-P90 demand band")
    ax.plot(x, r["mean_demand"], color=C["blue"], label="forecast mean")
    ax.plot(x, t_true["true_demand"].values, "o", color="black", label="true demand (synthetic)")
    ax.step(x, r["units_prepared"], where="mid", color=C["orange"], label="manager prep today")
    ax.plot(x, r["recommended_qty"], "s", color=C["green"], label="recommended qty")
    ax.set_title(f"FR-05: per-item uncertainty - {best}, test week")
    ax.legend(fontsize=7, ncol=2)
    save(fig, "fig_fr05_uncertainty_best_seller.png")

    # ---------------- FR-04 policy simulation
    pol, by_item, _, _ = simulate_policies(cfg, aware, test, truth)
    pol.to_csv(OUT / "fr04_policy_comparison.csv", index=False)
    by_item.to_csv(OUT / "fr04_cost_by_item.csv", index=False)
    stmt = savings_statement(cfg, pol, n_days=test["service_date"].nunique(), n_items=len(cfg["items"]))
    (OUT / "nfr02_savings_statement.txt").write_text(stmt)
    fig, ax = plt.subplots(figsize=(6.5, 3.6))
    lbl = ["1 manager\nrule", "2 forecast\n+10% buffer", "3 quantile\n(newsvendor)"]
    ax.bar(lbl, pol["mc_waste_cost"], color=C["orange"], label="waste cost")
    ax.bar(lbl, pol["mc_lost_sales_cost"], bottom=pol["mc_waste_cost"], color=C["purple"], label="lost-sales cost")
    ax.set_ylabel("expected cost over horizon (Rs)")
    ax.set_title(f"FR-04: three policies, {cfg['mc_draws']} Monte Carlo draws, "
                 f"{test['service_date'].nunique()} service days x {len(cfg['items'])} items\n" + cap, fontsize=8)
    ax.legend()
    save(fig, "fig_fr04_policy_costs.png")

    # ---------------- AT-01
    at1_rows.to_csv(OUT / "at01_best_seller_censored_rows.csv", index=False)
    at1_item.to_csv(OUT / "at01_censoring_bias_by_item.csv", index=False)
    adv = ev.at01_advice(cfg, naive, aware, next_rows, best)
    adv.to_csv(OUT / "at01_advice_naive_vs_censor_aware.csv", index=False)
    fig, ax = plt.subplots(figsize=(7.5, 3.5))
    xs, w = np.arange(len(at1_item)), 0.2
    for k, (col, lab, colr) in enumerate([("units_sold", "observed sales", C["grey"]),
                                          ("naive_forecast", "naive model (sales = demand)", C["orange"]),
                                          ("censor_aware_forecast", "censor-aware model", C["green"]),
                                          ("true_demand", "true demand (synthetic)", "black")]):
        ax.bar(xs + (k - 1.5) * w, at1_item[col], w, label=lab, color=colr)
    ax.set_xticks(xs, at1_item["item_id"], rotation=20)
    ax.set_ylabel("mean units on sold-out services")
    ax.set_title("AT-01: when an item sells out, sales understate demand; the naive model inherits the bias")
    ax.legend(fontsize=7)
    save(fig, "fig_at01_censoring_bias.png")

    # ---------------- AT-02
    ev_rows = test[test["event_flag"] == 1]
    at2 = ev.at02_evidence(cfg, aware, ev_rows)
    at2.to_csv(OUT / "at02_event_cancelled.csv", index=False)
    fig, ax = plt.subplots(figsize=(7, 3.3))
    xs = np.arange(len(at2))
    ax.bar(xs - 0.2, at2["qty_with_event"], 0.4, color=C["blue"], label="event planned")
    ax.bar(xs + 0.2, at2["qty_event_cancelled"], 0.4, color=C["orange"], label="event cancelled")
    ax.set_xticks(xs, at2["item_id"], rotation=20)
    ax.set_ylabel("recommended prep qty")
    ax.set_title(f"AT-02: event on {str(at2['service_date'].iloc[0])[:10]} cancelled -> prep advice drops")
    ax.legend()
    save(fig, "fig_at02_event_cancelled.png")

    # ---------------- AT-03
    at3 = ev.at03_evidence(cfg, aware, next_rows)
    at3.to_csv(OUT / "at03_penalty_sweep.csv", index=False)
    fig, axs = plt.subplots(1, 2, figsize=(9, 3.4))
    for it, g in at3.groupby("item_id"):
        axs[0].plot(g["penalty_scale"], g["recommended_qty"], marker="o", label=it)
    axs[0].set_xlabel("shortage penalty x (1.0 = config value)"), axs[0].set_ylabel("recommended qty")
    axs[0].set_title("Quantity vs shortage penalty")
    axs[0].legend(fontsize=6, ncol=3, loc="upper center", bbox_to_anchor=(0.5, -0.22))
    s = at3.groupby("penalty_scale")[["exp_waste_cost", "exp_lost_sales_cost", "exp_total_cost",
                                      "exp_total_cost_if_qty_unchanged"]].sum()
    axs[1].plot(s.index, s["exp_total_cost"], "o-", color=C["green"], label="re-optimised qty")
    axs[1].plot(s.index, s["exp_total_cost_if_qty_unchanged"], "s--", color=C["orange"], label="old qty kept")
    axs[1].set_xlabel("shortage penalty x"), axs[1].set_ylabel("expected total cost, 1 service (Rs)")
    axs[1].set_title("Expected cost trade-off"), axs[1].legend(fontsize=7)
    save(fig, "fig_at03_penalty_sweep.png")

    # ---------------- optional: 2 real spot-count days
    sp = DATA / "spot_counts.csv"
    if sp.exists() and len(pd.read_csv(sp)) > 0:
        spot = pd.read_csv(sp, parse_dates=["service_date"])
        print("spot-count FR-01 violations:", len(check_balance(spot)))
        ev.spot_check(cfg, aware, spot).to_csv(OUT / "spot_check.csv", index=False)

    # ---------------- demo override (only if you have not logged real ones yet)
    if not OVERRIDE_LOG.exists():
        row = next_rows.reset_index(drop=True).iloc[0]
        log_override(aware, row, int(rec_next.loc[0, "recommended_qty"]) + 5,
                     "DEMO from run_all.py - replace by real overrides made in the app", cfg)

    # ---------------- tests -> log
    res = subprocess.run([sys.executable, "-m", "pytest", "-v", "tests", "-p", "no:cacheprovider"],
                         cwd=ROOT, capture_output=True, text=True)
    (OUT / "test_log.txt").write_text(res.stdout + res.stderr)
    print(res.stdout.splitlines()[-1])

    # ---------------- report draft
    write_report(cfg, t2, cs, pol, stmt, at1_item, at2, at3, adv, best, res.stdout)
    try:    # optional: Word version of the draft (needs pandoc; silently skipped otherwise)
        subprocess.run(["pandoc", "outputs/report_draft.md", "-o", "outputs/report_draft.docx"],
                       cwd=ROOT, check=True, capture_output=True)
    except (FileNotFoundError, subprocess.CalledProcessError):
        pass
    print("outputs written to", OUT)


def md(df, floatfmt="{:.2f}"):
    df = df.copy()
    for c in df.columns:
        if pd.api.types.is_float_dtype(df[c]):
            df[c] = df[c].map(lambda v: floatfmt.format(v))
    head = "| " + " | ".join(map(str, df.columns)) + " |\n|" + "---|" * len(df.columns) + "\n"
    return head + "\n".join("| " + " | ".join(map(str, r)) + " |" for r in df.to_numpy())


def write_report(cfg, t2, cs, pol, stmt, at1_item, at2, at3, adv, best, test_out):
    p = pol.set_index("policy")
    b, n_ = p.loc["1_current_manager_rule"], p.loc["3_quantile_newsvendor"]
    f_ = p.loc["2_forecast_plus_10pct_buffer"]
    s = t2.set_index("model")
    keep = ["service_date", "item_id", "qty_with_event", "qty_event_cancelled", "qty_change"]
    g3 = at3.groupby("penalty_scale")[["exp_short_units", "exp_waste_units", "exp_total_cost",
                                       "exp_total_cost_if_qty_unchanged"]].sum().reset_index()
    passed = [l for l in test_out.splitlines() if "PASSED" in l]
    txt = f"""# Smart Canteen Food Waste Planner (ML-05) - Report DRAFT

**Team / students:** TODO  |  **Mentor:** TODO  |  **Item set:** {', '.join(cfg['items'])}

> DRAFT generated from the code outputs. Replace every TODO with your own text, and re-run
> `python run_all.py` after changing `config.yaml` so all numbers below are your own.

## 1. Problem and scope
How much of each menu item should the canteen prepare to cut waste without frequent stock-outs?
Scope: next-service demand per item and recommended prep quantities under unit cost, shelf-life and
shortage-penalty assumptions. No automated food-safety judgements (NFR-01): quantities never exceed the
shelf-life cap in `config.yaml`.

## 2. Data (Section 05)
Transparent synthetic log, {cfg['n_weeks']} weeks x 6 service days x {len(cfg['items'])} items, generated by
`src/generate_data.py` (seed {cfg['seed']}); true demand is kept in a separate evaluation-only file and never used
for training. TODO: describe your 2 days of real spot counts (`data/spot_counts.csv`) and how you collected them.
Surprising demand day: see `data/surprise_day_note.md` - TODO: describe the one YOU observed.

## 3. Method
* FR-01 `src/validate.py`: prepared = sold + leftover (+ documented disposal).
* FR-02 baselines (same weekday last week; rolling 7-day mean) and a pooled Negative-Binomial GLM
  (item, weekday, day type, event, event x lunch, promo, rain). Time-based split: weeks 1-5 train, week 6 test.
* FR-03 a sold-out row means demand >= sold (right-censored). The censor-aware model fits by EM
  (E-step: replace sold by E[D | D >= sold]; M-step: refit GLM, update dispersion by censored likelihood).
  Quantity rule = newsvendor: demand quantile at Cu/(Cu+Co), then clipped at the shelf-life cap.
* FR-04 Monte Carlo cost simulation of three policies.  FR-05 per-item P10-P90 band + manager override
  (logged with expected cost change) in the Streamlit app.  NFR-03 closure days / manual exclusions.

## 4. Results
### FR-01 validation
See `outputs/fr01_validation_log.txt`: 0 balance violations in the log; 5 deliberately corrupted rows were all caught.

### FR-03 censoring
{md(cs)}

![censoring](outputs/fig_fr03_censoring_share.png)

### FR-02 model comparison (test week; errors vs true demand, so only possible with synthetic data)
{md(t2, "{:.3f}")}

The censor-aware model reduces WAPE from {s.loc['C1_NB_GLM_naive (sales=demand)', 'WAPE_vs_true_demand']:.3f} (naive) to
{s.loc['C2_NB_GLM_censor_aware', 'WAPE_vs_true_demand']:.3f} and its P10-P90 band covers
{100 * s.loc['C2_NB_GLM_censor_aware', 'P10_P90_coverage_of_true_demand']:.0f}% of true demand (target 80%; naive:
{100 * s.loc['C1_NB_GLM_naive (sales=demand)', 'P10_P90_coverage_of_true_demand']:.0f}%). WAPE against *observed sales* is not a fair
yardstick for the censor-aware model, because observed sales are a lower bound on demand on sold-out days.

![models](outputs/fig_fr02_model_comparison.png)
![uncertainty](outputs/fig_fr05_uncertainty_best_seller.png)

### FR-04 policy comparison (Monte Carlo, expected Rs over the test week)
{md(pol[['policy', 'mc_waste_cost', 'mc_lost_sales_cost', 'mc_total_cost', 'mc_total_p05', 'mc_total_p95', 'mc_fill_rate', 'mc_stockout_prob']], "{:.2f}")}

![policies](outputs/fig_fr04_policy_costs.png)

Expected total cost falls from Rs {b['mc_total_cost']:,.0f} (manager rule) to Rs {n_['mc_total_cost']:,.0f}
(quantile policy) and Rs {f_['mc_total_cost']:,.0f} (forecast + 10% buffer). Be honest about what this shows: most of the
gain comes from the demand model (which knows about events, weekday and exam effects); the quantile policy and the
simple buffer policy are close in this week, so do not claim the newsvendor rule alone is responsible.

```
{stmt}
```

### AT-01 best seller sells out early (`{best}` is the best seller)
Mean units on sold-out services per item - observed sales vs naive vs censor-aware vs truth:

{md(at1_item, "{:.1f}")}

Note: the sold-out services are the high-demand days (selection), so even the censor-aware *average* forecast stays below
true demand on them; what matters is that it is clearly closer than the naive model, which inherits the sales bias.

Advice for the next service:

{md(adv)}

![at01](outputs/fig_at01_censoring_bias.png)

### AT-02 planned event cancelled
{md(at2[keep])}

![at02](outputs/fig_at02_event_cancelled.png)

### AT-03 mentor changes the shortage penalty (one service, all items)
{md(g3)}

![at03](outputs/fig_at03_penalty_sweep.png)

## 5. Requirement-to-test mapping
| Requirement | Test (pytest) | Evidence file |
|---|---|---|
| FR-01 | `test_FR01_*` (3 tests) | `outputs/fr01_validation_log.txt`, `fr01_injected_error_test.csv` |
| FR-02 | `test_FR02_*` | `outputs/fr02_model_comparison.csv`, `fig_fr02_model_comparison.png` |
| FR-03 | `test_FR03_*` | `outputs/fr03_censoring_summary.csv`, `fr03_quantity_rules_test_week.csv` |
| FR-04 | `test_FR04_*` | `outputs/fr04_policy_comparison.csv`, `fig_fr04_policy_costs.png` |
| FR-05 | `test_FR05_*` | `outputs/fr05_uncertainty_next_service.csv`, `override_log.csv`, app screenshots |
| NFR-01 | `test_NFR01_*`, assertion in `simulate_policies` | `fr03_quantity_rules_test_week.csv` (cap_binding) |
| NFR-02 | `test_NFR02_*` | `outputs/nfr02_savings_statement.txt` |
| NFR-03 | `test_NFR03_*` | `data/manual_exclusions.csv`, app closure-day panel screenshot |
| AT-01 | `test_AT01_*` | `at01_*.csv`, `fig_at01_censoring_bias.png` |
| AT-02 | `test_AT02_*` | `at02_event_cancelled.csv`, `fig_at02_event_cancelled.png` |
| AT-03 | `test_AT03_*` | `at03_penalty_sweep.csv`, `fig_at03_penalty_sweep.png` |

Test log (`outputs/test_log.txt`): {len(passed)} tests passed.

## 6. Limitations
* Synthetic data: results show the method works on data with known truth; they are not a claim about a real canteen.
* TODO: what the 2 real spot-count days showed, and how the model scored on them (`outputs/spot_check.csv`).
* Dispersion and effects are estimated from 5 weeks only; the P10-P90 band is a model-based approximation.
* Savings hold only for the stated costs, horizon (1 test week) and assumptions.

## 7. AI tools used
TODO: state honestly which AI tools helped (e.g. Google AI Studio / Claude for code scaffolding) and what you
changed, verified and understood yourself.
"""
    (OUT / "report_draft.md").write_text(txt)


if __name__ == "__main__":
    main()
