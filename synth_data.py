"""Synthetic data generator (NOT a pipeline module).

The real Freddie Mac Single-Family Loan-Level Dataset requires registration and
is far too large to ship. This module fabricates data with the SAME SCHEMA and
a realistic competing-risks structure so the entire pipeline can be executed and
tested. Swap `data/*.csv` for the real files to run on production data; the
downstream modules read the same columns.

Files produced (pipe-delimited, like Freddie):
    origination.csv   - one row per loan
    performance.csv   - one row per loan-month
    macro.csv         - (state, month) -> unemployment, hpi; plus national pmms
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

STATES = ["CA", "TX", "FL", "NY", "PA", "IL", "OH", "GA", "NC", "MI"]
PURPOSES = ["P", "C", "N"]          # purchase / cash-out refi / no-cash refi
OCCUPANCY = ["P", "S", "I"]         # primary / second / investor
CHANNELS = ["R", "B", "C"]         # retail / broker / correspondent
PROP_TYPES = ["SF", "CO", "PU", "MH"]

# Freddie sentinel codes for "not available" that the ingest layer maps to NaN.
FICO_SENTINEL = 9999
DTI_SENTINEL = 999


def _sigmoid(x: np.ndarray) -> np.ndarray:
    return 1.0 / (1.0 + np.exp(-x))


def _month_range(start: str, end: str) -> pd.PeriodIndex:
    return pd.period_range(start=start, end=end, freq="M")


def generate_macro(start_year: int, end_year: int, cutoff: str,
                   rng: np.random.Generator) -> pd.DataFrame:
    """Generate a (state, month) macro panel plus a national mortgage rate."""
    months = _month_range(f"{start_year}-01", cutoff)
    n = len(months)
    # National unemployment as a slow random walk with a recession bump.
    nat_u = 5.0 + np.cumsum(rng.normal(0, 0.05, n))
    nat_u = np.clip(nat_u, 3.0, 12.0)
    # National 30y mortgage rate (PMMS-like), gently declining with noise.
    pmms = np.clip(5.0 - np.linspace(0, 1.5, n) + np.cumsum(rng.normal(0, 0.03, n)),
                   2.5, 7.0)

    rows = []
    for st in STATES:
        state_offset = rng.normal(0, 0.8)
        u = np.clip(nat_u + state_offset + rng.normal(0, 0.15, n), 2.5, 14.0)
        # HPI index starting at 100, drifting up with a state-specific trend.
        trend = rng.uniform(0.001, 0.004)
        hpi = 100.0 * np.cumprod(1 + trend + rng.normal(0, 0.004, n))
        for i, m in enumerate(months):
            rows.append((st, str(m), round(u[i], 3), round(hpi[i], 3),
                         round(pmms[i], 4)))
    return pd.DataFrame(rows, columns=["state", "month", "unemployment", "hpi",
                                       "pmms_rate"])


def generate_loans(cfg, macro: pd.DataFrame, rng: np.random.Generator):
    """Simulate loans and their month-by-month competing-risks trajectories."""
    n = cfg.n_loans
    cutoff = pd.Period(cfg.obs_cutoff, freq="M")

    # O(1) macro lookups (MultiIndex .loc in a loop is far too slow)
    unemp_map = {(r.state, r.month): r.unemployment for r in macro.itertuples()}
    pmms_map = {(r.state, r.month): r.pmms_rate for r in macro.itertuples()}

    # ---- origination characteristics ----
    orig_year = rng.integers(cfg.vintage_start_year, cfg.vintage_end_year + 1, n)
    orig_month_num = rng.integers(1, 13, n)
    fico = np.clip(rng.normal(740, 50, n), 580, 820).round().astype(float)
    oltv = np.clip(rng.normal(75, 12, n), 30, 97).round(1)
    odti = np.clip(rng.normal(35, 8, n), 5, 50).round(1)
    state = rng.choice(STATES, n)
    purpose = rng.choice(PURPOSES, n, p=[0.5, 0.2, 0.3])
    occ = rng.choice(OCCUPANCY, n, p=[0.85, 0.05, 0.10])
    channel = rng.choice(CHANNELS, n, p=[0.5, 0.2, 0.3])
    units = rng.choice([1, 2, 3, 4], n, p=[0.9, 0.06, 0.025, 0.015])
    first_time = rng.choice(["Y", "N"], n, p=[0.25, 0.75])
    prop = rng.choice(PROP_TYPES, n, p=[0.7, 0.15, 0.1, 0.05])
    orig_upb = (np.clip(rng.normal(250_000, 90_000, n), 40_000, 800_000)
                / 1000).round() * 1000
    orig_term = np.full(n, 360)

    # rate at origination ~ national pmms at that month + risk-based add-on + noise
    orig_month = [pd.Period(f"{y}-{m:02d}", freq="M")
                  for y, m in zip(orig_year, orig_month_num)]
    nat_rate_at_orig = np.array([
        pmms_map.get((s, str(mo)), 5.0) for s, mo in zip(state, orig_month)
    ])
    orig_rate = np.clip(
        nat_rate_at_orig + (740 - fico) * 0.004 + (oltv - 75) * 0.006
        + rng.normal(0, 0.2, n), 2.5, 9.0).round(3)

    # ---- inject missingness via Freddie sentinels ----
    fico_obs = fico.copy()
    fico_obs[rng.random(n) < 0.02] = FICO_SENTINEL
    odti_obs = odti.copy()
    odti_obs[rng.random(n) < 0.03] = DTI_SENTINEL

    loan_ids = np.array([f"L{ i:08d}" for i in range(n)])

    origination = pd.DataFrame({
        "loan_id": loan_ids,
        "fico": fico_obs,
        "orig_ltv": oltv,
        "orig_dti": odti_obs,
        "orig_rate": orig_rate,
        "orig_upb": orig_upb.astype(int),
        "orig_term": orig_term,
        "loan_purpose": purpose,
        "occupancy": occ,
        "channel": channel,
        "num_units": units,
        "first_time_buyer": first_time,
        "property_type": prop,
        "state": state,
        "orig_year": orig_year,
        "first_pay_month": [str(mo) for mo in orig_month],
    })

    # ---- simulate trajectories (use TRUE fico/dti, not the sentinel-masked ones) ----
    # standardized drivers
    z_fico = (740 - fico) / 50.0          # higher => riskier
    z_oltv = (oltv - 75) / 12.0
    z_odti = (odti - 35) / 8.0

    perf_rows = []
    rng_traj = np.random.default_rng(cfg.seed + 1)
    for i in range(n):
        st = state[i]
        start = orig_month[i]
        max_obs_age = min(cfg.max_age,
                          (cutoff.year - start.year) * 12 + (cutoff.month - start.month))
        if max_obs_age < 1:
            continue
        event_type = "censored"
        event_age = max_obs_age
        for age in range(1, max_obs_age + 1):
            cal = start + (age - 1)
            cal_s = str(cal)
            u = unemp_map.get((st, cal_s), 5.0)
            cur_rate = pmms_map.get((st, cal_s), orig_rate[i])
            z_u = (u - 5.0) / 1.5
            # hump-shaped age effect (peak around age 30)
            age_hump = -((age - 30) ** 2) / 800.0
            # default monthly hazard
            lin_d = (-6.4 + 0.55 * z_fico[i] + 0.45 * z_oltv[i] + 0.30 * z_odti[i]
                     + 0.50 * z_u + age_hump)
            h_d = _sigmoid(lin_d)
            # prepay monthly hazard driven by rate incentive
            incentive = orig_rate[i] - cur_rate
            lin_p = -4.6 + 0.9 * incentive + 0.015 * age
            h_p = _sigmoid(lin_p)
            draw = rng_traj.random()
            dlq = 0
            zb = ""
            if draw < h_d:
                event_type = "default"
                event_age = age
                dlq = cfg.default_dlq_status     # reaches 180 DPD this month
            elif draw < h_d + h_p:
                event_type = "prepay"
                event_age = age
                zb = "01"
            # ramp delinquency in the 5 months before a default to exercise parser
            if event_type == "default" and age <= event_age:
                dlq = max(0, cfg.default_dlq_status - (event_age - age))
                dlq = min(dlq, cfg.default_dlq_status)
            perf_rows.append((loan_ids[i], str(cal), age, dlq, zb))
            if event_type != "censored":
                break

    performance = pd.DataFrame(
        perf_rows,
        columns=["loan_id", "month", "loan_age", "delinquency_status", "zero_balance_code"],
    )
    return origination, performance


def main(cfg, root: Path) -> None:
    rng = np.random.default_rng(cfg.seed)
    macro = generate_macro(cfg.vintage_start_year, cfg.vintage_end_year, cfg.obs_cutoff, rng)
    origination, performance = generate_loans(cfg, macro, rng)
    origination.to_csv(cfg.data_dir / "origination.csv", sep="|", index=False)
    performance.to_csv(cfg.data_dir / "performance.csv", sep="|", index=False)
    macro.to_csv(cfg.data_dir / "macro.csv", sep="|", index=False)
    print(f"[synth] origination={len(origination):,} rows, "
          f"performance={len(performance):,} rows, macro={len(macro):,} rows")
