"""Module 1: ingestion and schema validation.

Input : raw Freddie-style origination/performance/macro files.
Output: clean DataFrames with sentinel missing-codes mapped to NaN and a
        validation report.

Success criteria
----------------
* row counts are loaded as expected,
* the loan_id primary key is unique in origination,
* declared columns are present,
* Freddie sentinel "not available" codes are converted to explicit NaN.
"""
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path

import numpy as np
import pandas as pd

from .synth_data import DTI_SENTINEL, FICO_SENTINEL

ORIG_REQUIRED = {
    "loan_id", "fico", "orig_ltv", "orig_dti", "orig_rate", "orig_upb",
    "loan_purpose", "occupancy", "channel", "num_units", "first_time_buyer",
    "property_type", "state", "orig_year", "first_pay_month",
}
PERF_REQUIRED = {"loan_id", "month", "loan_age", "delinquency_status", "zero_balance_code"}


@dataclass
class ValidationReport:
    ok: bool
    messages: list[str]

    def raise_if_failed(self) -> None:
        if not self.ok:
            raise ValueError("Schema validation failed:\n  - " + "\n  - ".join(self.messages))


def validate_schema(df: pd.DataFrame, required: set[str], name: str) -> ValidationReport:
    msgs: list[str] = []
    missing = required - set(df.columns)
    if missing:
        msgs.append(f"{name}: missing columns {sorted(missing)}")
    return ValidationReport(ok=not msgs, messages=msgs)


def map_sentinel_missing(orig: pd.DataFrame) -> pd.DataFrame:
    """Convert Freddie 'not available' sentinel codes to NaN + add missing flags."""
    out = orig.copy()
    out["fico_missing"] = (out["fico"] == FICO_SENTINEL).astype(int)
    out["orig_dti_missing"] = (out["orig_dti"] == DTI_SENTINEL).astype(int)
    out.loc[out["fico"] == FICO_SENTINEL, "fico"] = np.nan
    out.loc[out["orig_dti"] == DTI_SENTINEL, "orig_dti"] = np.nan
    return out


def load_origination(cfg) -> pd.DataFrame:
    df = pd.read_csv(cfg.data_dir / "origination.csv", sep="|")
    validate_schema(df, ORIG_REQUIRED, "origination").raise_if_failed()
    if df["loan_id"].duplicated().any():
        raise ValueError("origination: loan_id is not unique (primary-key violation)")
    df = map_sentinel_missing(df)
    return df


def load_performance(cfg) -> pd.DataFrame:
    df = pd.read_csv(cfg.data_dir / "performance.csv", sep="|",
                     dtype={"zero_balance_code": "string"})
    validate_schema(df, PERF_REQUIRED, "performance").raise_if_failed()
    # Empty zero-balance code -> missing
    df["zero_balance_code"] = df["zero_balance_code"].fillna("").astype(str).str.strip()
    return df


def load_macro(cfg) -> pd.DataFrame:
    df = pd.read_csv(cfg.data_dir / "macro.csv", sep="|")
    return df


def run(cfg) -> dict[str, pd.DataFrame]:
    orig = load_origination(cfg)
    perf = load_performance(cfg)
    macro = load_macro(cfg)
    print(f"[ingest] origination={len(orig):,}  performance={len(perf):,}  "
          f"macro={len(macro):,}  fico_missing={orig['fico_missing'].mean():.2%}")
    return {"origination": orig, "performance": perf, "macro": macro}
