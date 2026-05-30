# Mortgage Competing-Risks Default Model

A leakage-safe, end-to-end credit-risk modeling pipeline on the **Freddie Mac
Single-Family Loan-Level Dataset** schema. It estimates the probability that a
newly originated mortgage defaults within a fixed horizon, treating **prepayment
as a competing risk**, and benchmarks three modeling approaches under a strict
out-of-time validation design.

The repository ships a **synthetic data generator** that reproduces the Freddie
Mac schema and a realistic competing-risks structure, so the whole pipeline runs
out of the box. Drop the real (registration-gated) Freddie Mac extracts into
`data/` with the same columns and nothing else changes.

---

## Why this project

* **Statistically honest.** Default and prepayment are modeled jointly as
  competing risks; ignoring prepayment biases default probabilities downward.
* **No leakage.** Only origination-time characteristics and lagged macro context
  are used as predictors — never post-origination loan state (current
  delinquency, current UPB, ...). All preprocessing statistics are fit on the
  training split only, enforced structurally with scikit-learn pipelines.
* **Quantified.** Every model emits a comparable probability of default within
  `H` months and is scored on the same out-of-time loans with discrimination,
  calibration, and stability metrics.

---

## The three models (all harmonized to P(default within H months))

| Track | Model | Role |
|-------|-------|------|
| A | WOE logistic **scorecard** | Interpretable, regulator-friendly baseline |
| B | **LightGBM** with monotone constraints (FICO↓, LTV↑, DTI↑) | Non-linear challenger |
| C | Discrete-time **competing-risks hazard** | Two cause-specific logistic hazards (default, prepay) combined into a cumulative incidence function (CIF), read off at age H |

The hazard model is the statistical centerpiece: it uses the full person-period
(loan-month) panel, handles right-censoring naturally, and yields the CIF that
the cross-sectional models approximate.

---

## Pipeline modules (`creditrisk/`)

| Module | Responsibility |
|--------|----------------|
| `config.py` | Single source of truth for every modeling decision (mirrors `config.yaml`) |
| `synth_data.py` | Freddie-schema synthetic data generator (replace with real data) |
| `ingest.py` | Load + schema-validate; map Freddie sentinel missing-codes to NaN |
| `events.py` | Derive competing-risks terminal events (default / prepay / censored); empirical CIF |
| `split.py` | Out-of-time split by vintage; person-period expansion; rare-event subsampling with inverse-probability weights |
| `features.py` | Origination static features + time-varying macro overlay (lagged unemployment, HPI-based updated LTV, rate incentive) |
| `preprocess.py` | In-house WOE/IV transformer + median-impute/standardize/one-hot ColumnTransformer (fit on TRAIN only) |
| `models.py` | The three modeling tracks + CIF construction |
| `evaluate.py` | AUC/Gini, KS, AUPRC, Brier, reliability table, PSI; calibration & CIF plots |
| `explain.py` | Scorecard IV ranking, LightGBM gain importance, IV-vs-importance cross-check, model card |

---

## Quickstart

```bash
python -m venv .venv && source .venv/bin/activate     # Python 3.11 recommended
pip install -r requirements.txt

python run_pipeline.py            # generate synthetic data, then run everything
python run_pipeline.py --no-regen # reuse existing data/ files
```

Outputs are written to `outputs/`:

* `metrics_table.csv` — discrimination & calibration per model, per split
* `psi_table.csv` — population stability (train vs test)
* `scorecard_iv.csv`, `lgbm_importance.csv` — feature rankings
* `calibration_test.png`, `empirical_cif.png` — diagnostic plots
* `model_card.md` — a written summary of purpose, validation, results, limits

---

## Using the real Freddie Mac data

1. Register for the Single-Family Loan-Level Dataset on the Freddie Mac site and
   download the origination + monthly performance files.
2. Map their columns to the names this pipeline expects (see `ingest.ORIG_REQUIRED`
   and `ingest.PERF_REQUIRED`) and write them to `data/origination.csv` and
   `data/performance.csv` (pipe-delimited). Confirm the exact column names and
   the delinquency-status / zero-balance code definitions against the official
   Freddie Mac User Guide — they vary slightly by release.
3. Supply real macro series (free): FHFA House Price Index (state/MSA), BLS state
   unemployment, Freddie PMMS mortgage rate, as `data/macro.csv`.
4. Run with `--no-regen`.

For the full dataset (hundreds of millions of loan-months), swap the pandas
ingest/expansion layer for **polars** or **DuckDB** — the module boundaries make
this a localized change.

---

## Leakage controls (checklist)

* Train/valid/test split strictly by origination vintage; loans cannot cross splits.
* No post-origination loan state is ever used as a predictor.
* Imputation, standardization, and WOE binning are fit on TRAIN only.
* Macro variables are lagged for publication delay.
* Rare-event subsampling is applied to TRAIN only, with `1/tau` weights so the
  weighted MLE — intercept included — stays consistent for the population.
* Person-period rows for a loan never exceed its terminal age.

---

## Environment

* **Python 3.11 recommended** (broadest wheel coverage); verified on 3.12.
* Dependencies and tested versions are in `requirements.txt`. The code
  deliberately avoids APIs deprecated as of scikit-learn 1.8 (e.g. it uses a
  large `C` instead of `penalty=None`) and the heavy `ortools`/`optbinning`
  dependency (an in-house WOE binner is included).

## Limitations

* Absolute metrics here come from synthetic data and are illustrative; the value
  is in the methodology and the relative comparison.
* Macro uses lagged-but-revised values, not true point-in-time vintages.
* Predicted probabilities should be recalibrated before any monetary use.
