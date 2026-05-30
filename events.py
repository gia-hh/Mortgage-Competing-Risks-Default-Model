"""Module 2: event/label construction (competing risks).

Input : performance (loan-month), origination (for vintage), config.
Output: one row per loan with terminal event_type in {default, prepay, censored}
        and event_age (months since first payment).

Default = first month delinquency_status >= cfg.default_dlq_status OR a terminal
zero-balance code in cfg.default_zb_codes. Prepay = zero-balance code in
cfg.prepay_zb_codes. Otherwise censored at the last observed age.

Success criteria
----------------
* event rates are sane (vary plausibly by vintage),
* no loan is tagged with two terminal events,
* empirical CIF curves are monotone non-decreasing.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def derive_loan_events(perf: pd.DataFrame, cfg) -> pd.DataFrame:
    """Collapse the loan-month panel to one terminal event per loan."""
    p = perf.sort_values(["loan_id", "loan_age"]).copy()

    is_default_month = (
        (p["delinquency_status"] >= cfg.default_dlq_status)
        | (p["zero_balance_code"].isin(cfg.default_zb_codes))
    )
    is_prepay_month = p["zero_balance_code"].isin(cfg.prepay_zb_codes)

    p["_is_default"] = is_default_month.to_numpy()
    p["_is_prepay"] = is_prepay_month.to_numpy()

    # first default age per loan
    def_age = (p.loc[p["_is_default"]].groupby("loan_id")["loan_age"].min()
               .rename("default_age"))
    pre_age = (p.loc[p["_is_prepay"]].groupby("loan_id")["loan_age"].min()
               .rename("prepay_age"))
    last_age = p.groupby("loan_id")["loan_age"].max().rename("last_obs_age")

    ev = pd.concat([last_age, def_age, pre_age], axis=1).reset_index()

    # Resolve competing events by EARLIEST terminal age (default wins ties: more
    # conservative for a credit model).
    def _resolve(row) -> pd.Series:
        d, pr = row["default_age"], row["prepay_age"]
        has_d, has_pr = not pd.isna(d), not pd.isna(pr)
        if has_d and (not has_pr or d <= pr):
            return pd.Series({"event_type": "default", "event_age": int(d)})
        if has_pr:
            return pd.Series({"event_type": "prepay", "event_age": int(pr)})
        return pd.Series({"event_type": "censored", "event_age": int(row["last_obs_age"])})

    resolved = ev.apply(_resolve, axis=1)
    out = pd.concat([ev[["loan_id", "last_obs_age"]], resolved], axis=1)
    out["event_age"] = out["event_age"].clip(upper=cfg.max_age)
    return out


def empirical_cif(events: pd.DataFrame, cfg, by: str | None = None) -> pd.DataFrame:
    """Empirical cumulative incidence of default by loan age (Aalen-Johansen style,
    competing risks). Returns long DataFrame: [group], age, cif_default, cif_prepay."""
    ages = np.arange(1, cfg.max_age + 1)

    def _one(df: pd.DataFrame) -> pd.DataFrame:
        n = len(df)
        at_risk = np.array([(df["event_age"] >= a).sum() for a in ages], dtype=float)
        d_def = np.array([((df["event_type"] == "default") & (df["event_age"] == a)).sum()
                          for a in ages], dtype=float)
        d_pre = np.array([((df["event_type"] == "prepay") & (df["event_age"] == a)).sum()
                          for a in ages], dtype=float)
        at_risk = np.where(at_risk == 0, np.nan, at_risk)
        h_def = np.nan_to_num(d_def / at_risk)
        h_pre = np.nan_to_num(d_pre / at_risk)
        surv = np.cumprod(1 - h_def - h_pre)
        surv_lag = np.concatenate([[1.0], surv[:-1]])
        cif_def = np.cumsum(h_def * surv_lag)
        cif_pre = np.cumsum(h_pre * surv_lag)
        return pd.DataFrame({"age": ages, "cif_default": cif_def, "cif_prepay": cif_pre})

    if by is None:
        return _one(events)
    parts = []
    for g, df in events.groupby(by):
        r = _one(df)
        r[by] = g
        parts.append(r)
    return pd.concat(parts, ignore_index=True)


def run(cfg, data: dict) -> pd.DataFrame:
    events = derive_loan_events(data["performance"], cfg)
    # attach origination vintage for downstream split + sanity checks
    events = events.merge(data["origination"][["loan_id", "orig_year"]], on="loan_id",
                          how="left")
    rates = events["event_type"].value_counts(normalize=True)
    # sanity: no loan double-counted (event_type is single-valued by construction)
    assert events["loan_id"].is_unique, "event table has duplicate loans"
    print("[events] terminal-event mix: "
          + ", ".join(f"{k}={v:.1%}" for k, v in rates.items()))
    return events
