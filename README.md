# Mortgage Competing-Risks Credit Risk Platform

An end-to-end mortgage credit-risk modeling pipeline built on the **Freddie Mac Single-Family Loan-Level Dataset**, comparing interpretable scorecard, monotonic gradient-boosting, and discrete-time competing-risks approaches under leakage-safe out-of-time validation.

The full research run used approximately **450K mortgages and 30M+ monthly performance records**. The strongest model achieved **0.81 out-of-time AUC / 0.62 Gini**.

Because the original Freddie Mac loan-level extracts are registration-gated and are not redistributed in this repository, the public codebase also includes a **synthetic Freddie-schema data generator** so the pipeline can be run end-to-end without proprietary or restricted data.

> **Important:** the synthetic generator is provided for reproducibility and demonstration.
> The reported 450K-loan scale and 0.81 AUC / 0.62 Gini are results from the real Freddie Mac research run, not synthetic-data metrics.

---

## Project Summary

The project asks a practical credit-risk question:

> **How should mortgage default risk be modeled when borrowers can either default, prepay, or remain active?**

Prepayment matters because it removes a mortgage from future default exposure. Treating prepayment as ordinary censoring without explicitly considering the competing event can distort cumulative default-risk estimates.

The pipeline therefore benchmarks three approaches that all produce a comparable probability of default within a fixed horizon:

| Track | Model                                      | Purpose                                                                |
| ----- | ------------------------------------------ | ---------------------------------------------------------------------- |
| A     | WOE Logistic Scorecard                     | Interpretable credit-risk baseline                                     |
| B     | Monotonic LightGBM                         | Non-linear challenger with economically sensible monotonic constraints |
| C     | Discrete-Time Competing-Risks Hazard Model | Explicitly models default and prepayment as competing events           |

---

## Key Results

### Real Freddie Mac research run

| Metric                      |                             Result |
| --------------------------- | ---------------------------------: |
| Mortgages                   |                              ~450K |
| Monthly performance records |                               30M+ |
| Validation design           | Out-of-time by origination vintage |
| Strongest OOT AUC           |                           **0.81** |
| Strongest OOT Gini          |                           **0.62** |

These are **model-validation results**, not business-impact estimates.

They should not be interpreted as:

* realized loss reduction;
* underwriting approval performance;
* production-bank deployment;
* regulatory validation.

---

## Modeling Framework

### 1. WOE Logistic Scorecard

The scorecard provides an interpretable benchmark based on:

* Weight of Evidence transformation;
* logistic regression;
* train-only preprocessing;
* interpretable directional effects.

This establishes a traditional credit-risk baseline against which more flexible models can be compared.

---

### 2. Monotonic LightGBM

The gradient-boosting model captures non-linear relationships while preserving economically sensible directional behavior for important risk variables.

Examples include monotonic treatment of variables such as:

* borrower credit quality;
* loan-to-value;
* debt-to-income.

The objective is to gain non-linear predictive power without allowing obviously implausible risk relationships.

---

### 3. Discrete-Time Competing-Risks Hazard Model

The competing-risks model is the statistical centerpiece of the project.

Each mortgage contributes monthly observations until:

* default;
* prepayment; or
* censoring.

Two cause-specific hazards are estimated:

```text
Default hazard
Prepayment hazard
```

These are combined into a cumulative incidence framework to estimate:

```text
P(default within H months)
```

while accounting for the fact that a prepaid mortgage is no longer exposed to future default.

This formulation also allows the model to use the full loan-month performance structure rather than reducing each mortgage to a single cross-sectional observation.

---

## Data

The full research analysis used the **Freddie Mac Single-Family Loan-Level Dataset**.

The research sample contained approximately:

```text
450K mortgages
30M+ monthly performance records
```

The pipeline works with two major data layers:

### Origination characteristics

Examples include:

* credit score;
* original LTV;
* DTI;
* original interest rate;
* loan purpose;
* occupancy;
* property characteristics;
* geography;
* origination vintage.

### Monthly performance

Monthly records are used to determine:

* continuing performance;
* default;
* prepayment;
* censoring;
* event timing.

Where macroeconomic context is incorporated, variables are lagged to reduce look-ahead leakage.

---

## Leakage-Safe Research Design

The research pipeline was designed around out-of-time validation rather than random row splitting.

Key controls include:

* train / validation / test separation by **origination vintage**;
* no loan appearing across multiple splits;
* preprocessing fit on the training sample only;
* no use of future loan-performance information as origination-time predictors;
* lagged macroeconomic information;
* person-period observations ending at each loan's terminal event;
* rare-event sampling restricted to the training stage where applicable.

This matters because mortgage performance data are longitudinal: a naïve random split can allow information from the same loan or later economic periods to leak into model development.

---

## Evaluation

Models are evaluated on the same out-of-time framework using metrics such as:

* ROC AUC;
* Gini;
* KS;
* AUPRC;
* Brier score;
* calibration;
* population stability.

The strongest tested specification achieved:

```text
OOT AUC  = 0.81
OOT Gini = 0.62
```

Model comparison focuses not only on discrimination but also on:

* calibration;
* stability across vintages;
* interpretability;
* consistency of risk relationships.

---

## Stress-Test Extension

A separate scenario-analysis extension examined how a severe modeled **AI-related labor-market displacement shock** could propagate through regional mortgage credit exposure.

Under the severe modeled scenario:

```text
Expected loss ≈ 3.8× baseline
≈96% of modeled losses concentrated in high-exposure regions
```

These numbers are **conditional stress-test outputs**.

They are not:

* observed historical losses;
* predictions that such a scenario will occur;
* model-validation metrics;
* realized portfolio outcomes.

The purpose of the exercise was to connect loan-level credit modeling with a forward-looking macro / labor-market stress scenario.

The public repository primarily focuses on the underlying mortgage-risk modeling pipeline; the stress-test figures should therefore be interpreted separately from the core model-performance results.

---

## Public Repository vs. Original Research Run

The real Freddie Mac extracts used in the research are **not included in this repository**.

To keep the code runnable, the repository ships a synthetic-data generator that reproduces the expected schema and competing-risks structure.

Therefore there are two distinct use cases:

### Reproduce the software pipeline

```bash
python run_pipeline.py
```

This generates synthetic input data and exercises the complete modeling workflow.

### Re-run on Freddie Mac data

Place properly mapped Freddie Mac origination and monthly-performance extracts in the expected data location and run:

```bash
python run_pipeline.py --no-regen
```

The synthetic run is a software demonstration.

The reported ~450K loans, 30M+ performance records, and 0.81 / 0.62 OOT performance metrics refer to the **real-data research run**.

---

## Pipeline Components

The implementation separates the major research stages into dedicated modules.

| Module            | Responsibility                                                 |
| ----------------- | -------------------------------------------------------------- |
| `config.py`       | Modeling and pipeline configuration                            |
| `synth_data.py`   | Synthetic Freddie-schema data generation                       |
| `ingest.py`       | Data loading and schema validation                             |
| `events.py`       | Default / prepayment / censoring event construction            |
| `split.py`        | Out-of-time splitting and person-period construction           |
| `features.py`     | Static and time-varying feature construction                   |
| `preprocess.py`   | WOE transformation and model preprocessing                     |
| `models.py`       | Scorecard, LightGBM, and competing-risks models                |
| `evaluate.py`     | Discrimination, calibration, stability, and diagnostic metrics |
| `explain.py`      | Feature diagnostics and model-card outputs                     |
| `run_pipeline.py` | End-to-end orchestration                                       |

---

## Quickstart

Create an environment and install dependencies:

```bash
python -m venv .venv

# macOS / Linux
source .venv/bin/activate

# Windows
# .venv\Scripts\activate

pip install -r requirements.txt
```

Run the public synthetic demonstration:

```bash
python run_pipeline.py
```

Reuse existing input files:

```bash
python run_pipeline.py --no-regen
```

---

## Outputs

The pipeline produces artifacts such as:

```text
metrics_table.csv
psi_table.csv
scorecard_iv.csv
lgbm_importance.csv
calibration_test.png
empirical_cif.png
model_card.md
```

These support model comparison across:

* discrimination;
* calibration;
* stability;
* feature importance;
* competing-risk behavior.

---

## Using Freddie Mac Data

Freddie Mac's Single-Family Loan-Level Dataset requires users to obtain the data through the appropriate Freddie Mac access process.

The raw data are intentionally not committed to this repository.

To reproduce the real-data workflow:

1. obtain the relevant origination and monthly-performance files;
2. map their fields to the schema expected by the pipeline;
3. verify delinquency and zero-balance event definitions against the applicable Freddie Mac documentation;
4. provide the required macroeconomic series where used;
5. run the pipeline without regenerating synthetic data.

For substantially larger samples, the current pandas-based ingestion layer can also be replaced with a more scalable backend such as DuckDB or Polars without changing the statistical design.

---

## Research Boundaries

This project is a research prototype, not a production underwriting system.

It does **not** claim:

* production deployment at a financial institution;
* real lending decisions;
* realized credit-loss savings;
* regulatory approval;
* calibrated dollar-loss forecasts suitable for capital allocation;
* guaranteed performance outside the evaluated samples.

The project demonstrates:

* large-scale longitudinal credit-risk analysis;
* leakage-aware model validation;
* interpretable vs. non-linear model comparison;
* competing-risks modeling;
* stress-testing discipline;
* careful separation between empirical results and modeled scenarios.

---

## Limitations

Important limitations include:

* real Freddie Mac raw data cannot be redistributed with the repository;
* the public synthetic demonstration does not reproduce the reported real-data performance metrics;
* macroeconomic series may rely on lagged revised releases rather than fully vintage point-in-time datasets;
* performance estimates remain sample- and period-dependent;
* probability estimates would require additional calibration, governance, and validation before monetary or underwriting use;
* the AI-displacement analysis is a hypothetical stress scenario rather than an observed historical shock.

---

## What This Project Demonstrates

The project combines three perspectives on credit risk:

**Traditional credit modeling**

```text
WOE scorecard
```

**Machine learning**

```text
Monotonic LightGBM
```

**Longitudinal event modeling**

```text
Competing-risks hazard model
```

under a common out-of-time validation framework.

The central research principle is:

> **Credit-risk performance should be measured on future vintages, competing borrower outcomes should be modeled explicitly, and scenario results should remain clearly separated from observed empirical evidence.**
