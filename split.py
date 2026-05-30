"""Module 3: split design, person-period panel, rare-event subsampling.

Input : events (one row/loan), config.
Output: events with a `split` column; a person-period (loan-month) panel for the
        discrete-time hazard model; a weighted, subsampled TRAIN person-period.

Key leakage controls
---------------------
* split is purely out-of-time, by origination vintage year -> loans cannot leak
  across train/valid/test,
* person-period rows for a loan never exceed its terminal age (no future info),
* rare-event subsampling is applied to TRAIN ONLY and corrected with inverse-
  probability weights (weight = 1/tau for sampled survival months) so that the
  weighted MLE -- intercept included -- stays consistent for the population.
"""
from __future__ import annotations

import numpy as np
import pandas as pd


def assign_oot_split(events: pd.DataFrame, cfg) -> pd.DataFrame:
    y = events["orig_year"].to_numpy()
    v0, v1 = cfg.valid_vintage_range
    t0, t1 = cfg.test_vintage_range
    split = np.full(len(events), "unused", dtype=object)
    split[y <= cfg.train_vintage_max] = "train"
    split[(y >= v0) & (y <= v1)] = "valid"
    split[(y >= t0) & (y <= t1)] = "test"
    out = events.copy()
    out["split"] = split
    return out


def build_person_period(events: pd.DataFrame, cfg) -> pd.DataFrame:
    """Expand each loan to rows for age = 1 .. event_age (vectorized)."""
    ev = events[["loan_id", "event_type", "event_age", "split"]].copy()
    counts = ev["event_age"].to_numpy().astype(int)
    counts = np.clip(counts, 1, cfg.max_age)

    loan_ids = np.repeat(ev["loan_id"].to_numpy(), counts)
    etype = np.repeat(ev["event_type"].to_numpy(), counts)
    eage = np.repeat(ev["event_age"].to_numpy().astype(int), counts)
    split = np.repeat(ev["split"].to_numpy(), counts)
    offsets = np.repeat(np.cumsum(counts) - counts, counts)
    age = (np.arange(len(loan_ids)) - offsets + 1).astype(int)

    pp = pd.DataFrame({"loan_id": loan_ids, "age": age, "split": split,
                       "_etype": etype, "_eage": eage})
    pp["y_default"] = ((pp["_etype"] == "default") & (pp["age"] == pp["_eage"])).astype(int)
    pp["y_prepay"] = ((pp["_etype"] == "prepay") & (pp["age"] == pp["_eage"])).astype(int)
    return pp.drop(columns=["_etype", "_eage"])


def subsample_nonevents(pp_train: pd.DataFrame, cfg,
                        rng: np.random.Generator) -> pd.DataFrame:
    """Keep every event month; keep a fraction `tau` of survival months; weight
    the survival months by 1/tau so the weighted likelihood is unbiased."""
    tau = cfg.neg_sample_rate
    is_event = (pp_train["y_default"] == 1) | (pp_train["y_prepay"] == 1)
    events = pp_train[is_event].copy()
    survival = pp_train[~is_event]

    if tau < 1.0:
        mask = rng.random(len(survival)) < tau
        survival = survival[mask].copy()
        survival["weight"] = 1.0 / tau
    else:
        survival = survival.copy()
        survival["weight"] = 1.0
    events["weight"] = 1.0
    out = pd.concat([events, survival], ignore_index=True)
    return out


def run(cfg, events: pd.DataFrame, rng: np.random.Generator) -> dict:
    events = assign_oot_split(events, cfg)
    counts = events["split"].value_counts()
    # leakage assertion: a loan belongs to exactly one split (true by construction)
    assert events["loan_id"].is_unique

    pp = build_person_period(events, cfg)
    # invariant: no person-period age beyond the loan's terminal age
    bad = pp.merge(events[["loan_id", "event_age"]], on="loan_id")
    assert (bad["age"] <= bad["event_age"]).all(), "person-period exceeds terminal age"

    pp_train_full = pp[pp["split"] == "train"]
    pp_train = subsample_nonevents(pp_train_full, cfg, rng)

    print(f"[split] loans by split: " + ", ".join(f"{k}={v:,}" for k, v in counts.items()))
    print(f"[split] person-period rows: full={len(pp):,}  "
          f"train_full={len(pp_train_full):,}  train_subsampled={len(pp_train):,}")
    return {"events": events, "pp": pp, "pp_train": pp_train}
