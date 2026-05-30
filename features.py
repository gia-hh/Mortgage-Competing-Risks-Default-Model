"""Module 4: feature engineering + macro overlay + missing handling.

Builds two feature views from the same leakage-safe rules:

* cross-sectional (one row/loan) for the scorecard and LightGBM challenger,
  with target = "default within `horizon_months` of origination";
* person-period (one row/loan-month) for the discrete-time hazard model, with
  time-varying macro joined at each calendar month (unemployment lagged for
  publication delay; HPI used to build an updated-LTV proxy).

No post-origination loan state (delinquency status, current UPB, ...) is ever
used as a predictor -> the model answers an underwriting question, not a
behavioral one.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# ---- feature groups (shared across modules) ----
XS_NUMERIC = ["fico", "orig_ltv", "orig_dti", "orig_rate", "log_upb", "num_units",
              "unemployment_orig"]
XS_CATEGORICAL = ["loan_purpose", "occupancy", "channel", "property_type", "state",
                  "first_time_buyer"]
XS_FLAGS = ["fico_missing", "orig_dti_missing"]

HAZARD_NUMERIC = ["age", "age2", "fico", "orig_ltv", "orig_dti", "rate_incentive",
                  "updated_ltv", "unemployment"]
HAZARD_FLAGS = ["fico_missing", "orig_dti_missing"]


def _macro_dicts(macro: pd.DataFrame) -> dict[str, dict]:
    return {
        "unemployment": {(r.state, r.month): r.unemployment for r in macro.itertuples()},
        "hpi": {(r.state, r.month): r.hpi for r in macro.itertuples()},
        "pmms_rate": {(r.state, r.month): r.pmms_rate for r in macro.itertuples()},
    }


def build_static_features(orig: pd.DataFrame, macro: pd.DataFrame) -> pd.DataFrame:
    """Per-loan static features incl. origination-time macro (known at t0)."""
    df = orig.copy()
    df["log_upb"] = np.log(df["orig_upb"].clip(lower=1))
    df["first_time_buyer"] = (df["first_time_buyer"] == "Y").astype(int)

    mlook = _macro_dicts(macro)
    keys = list(zip(df["state"], df["first_pay_month"].astype(str)))
    df["unemployment_orig"] = [mlook["unemployment"].get(k, np.nan) for k in keys]
    df["hpi_orig"] = [mlook["hpi"].get(k, np.nan) for k in keys]
    return df


def build_cross_sectional(orig: pd.DataFrame, events: pd.DataFrame,
                          macro: pd.DataFrame, cfg) -> pd.DataFrame:
    """One row per loan with the horizon-H binary default target.

    Eligibility (so the label is well-defined):
      * defaulted within H        -> y=1
      * observed at least H months -> y=0  (survived, or any event after H)
      * prepaid before H           -> y=0  (competing event = not a default)
      * censored before H          -> excluded (status unknown)
    """
    feats = build_static_features(orig, macro)
    ev = events[["loan_id", "event_type", "event_age", "split"]]
    df = feats.merge(ev, on="loan_id", how="inner")
    H = cfg.horizon_months

    default_in_h = (df["event_type"] == "default") & (df["event_age"] <= H)
    observed_h = df["event_age"] >= H
    prepay_before_h = (df["event_type"] == "prepay") & (df["event_age"] < H)

    eligible = default_in_h | observed_h | prepay_before_h
    df = df[eligible].copy()
    df["y"] = default_in_h[eligible].astype(int).to_numpy()
    return df


def build_pp_features(pp: pd.DataFrame, orig: pd.DataFrame, macro: pd.DataFrame,
                      cfg) -> pd.DataFrame:
    """Attach static drivers and time-varying macro to the person-period panel."""
    cols = ["loan_id", "state", "first_pay_month", "orig_rate", "orig_ltv", "fico",
            "orig_dti", "fico_missing", "orig_dti_missing"]
    df = pp.merge(orig[cols], on="loan_id", how="left")

    # calendar month of each loan-month, vectorized period arithmetic
    base = pd.PeriodIndex(df["first_pay_month"].astype(str), freq="M")
    cal = base + (df["age"].to_numpy() - 1)
    cal_lag = cal - cfg.macro_lag_months
    df["_cal"] = cal.astype(str)
    df["_cal_lag"] = cal_lag.astype(str)
    df["_orig_m"] = df["first_pay_month"].astype(str)

    mlook = _macro_dicts(macro)
    hpi = mlook["hpi"]
    unemp = mlook["unemployment"]
    pmms = mlook["pmms_rate"]

    def lk(series, state, month):
        return np.array([series.get((s, m), np.nan) for s, m in zip(state, month)])

    st = df["state"].to_numpy()
    hpi_orig = lk(hpi, st, df["_orig_m"].to_numpy())
    hpi_cur = lk(hpi, st, df["_cal"].to_numpy())
    pmms_cur = lk(pmms, st, df["_cal"].to_numpy())
    df["unemployment"] = lk(unemp, st, df["_cal_lag"].to_numpy())

    df["updated_ltv"] = df["orig_ltv"] * (hpi_orig / np.where(hpi_cur == 0, np.nan, hpi_cur))
    df["rate_incentive"] = df["orig_rate"] - pmms_cur
    df["age2"] = (df["age"].astype(float)) ** 2

    return df.drop(columns=["_cal", "_cal_lag", "_orig_m", "first_pay_month"])


def summarize_missingness(df: pd.DataFrame, cols: list[str]) -> pd.DataFrame:
    rows = [(c, float(df[c].isna().mean())) for c in cols if c in df.columns]
    return pd.DataFrame(rows, columns=["feature", "missing_rate"])


def run(cfg, data: dict, split_out: dict) -> dict:
    orig, macro = data["origination"], data["macro"]
    xs = build_cross_sectional(orig, split_out["events"], macro, cfg)
    pp_feat = build_pp_features(split_out["pp"], orig, macro, cfg)
    pp_train_feat = build_pp_features(split_out["pp_train"], orig, macro, cfg)

    miss = summarize_missingness(xs, XS_NUMERIC + XS_FLAGS)
    print(f"[features] cross-sectional rows={len(xs):,} (eligible), "
          f"default rate={xs['y'].mean():.2%}")
    print(f"[features] person-period feature rows={len(pp_feat):,}")
    return {"xs": xs, "pp_feat": pp_feat, "pp_train_feat": pp_train_feat,
            "missingness": miss}
