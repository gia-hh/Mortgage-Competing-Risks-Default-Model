"""Module 0: central configuration.

A single source of truth for every global modeling decision so the whole
pipeline is reproducible from one object. Mirrors `config.yaml`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path


@dataclass
class Config:
    # ----- reproducibility -----
    seed: int = 42

    # ----- paths -----
    data_dir: Path = Path("data")
    out_dir: Path = Path("outputs")

    # ----- synthetic-data generation (for a runnable demo; replace with real data) -----
    n_loans: int = 15_000
    vintage_start_year: int = 2010
    vintage_end_year: int = 2018
    # All performance observed up to this calendar month (inclusive). Anything
    # still active afterwards is right-censored.
    obs_cutoff: str = "2021-12"
    base_default_rate: float = 0.06   # rough lifetime default share, for the simulator
    base_prepay_rate: float = 0.45    # rough lifetime prepay share, for the simulator

    # ----- event definition (Module 2) -----
    # Default = first month delinquency status >= this code (Freddie: 6 == 180 DPD).
    default_dlq_status: int = 6
    # Zero-balance codes (verify against the official Freddie data dictionary).
    prepay_zb_codes: tuple[str, ...] = ("01",)            # prepaid / matured
    default_zb_codes: tuple[str, ...] = ("03", "09")      # short sale / REO disposition

    # ----- split (Module 3) -----
    train_vintage_max: int = 2015         # train: origination year <= 2015
    valid_vintage_range: tuple[int, int] = (2016, 2016)
    test_vintage_range: tuple[int, int] = (2017, 2018)

    # ----- person-period (Module 3) -----
    max_age: int = 60                     # cap loan age (months) modeled
    # Rare-event subsampling: keep ALL event-months, sample this fraction of
    # non-event months (train only). Set to 1.0 to disable.
    neg_sample_rate: float = 0.15

    # ----- harmonized evaluation horizon (Module 7) -----
    horizon_months: int = 24              # "default within H months of origination"

    # ----- macro overlay (Module 4) -----
    macro_lag_months: int = 2             # respect publication lag

    # ----- LightGBM (Module 6) -----
    lgbm_params: dict = field(default_factory=lambda: {
        "objective": "binary",
        "learning_rate": 0.03,
        "num_leaves": 31,
        "min_child_samples": 200,
        "subsample": 0.8,
        "subsample_freq": 1,
        "colsample_bytree": 0.8,
        "reg_lambda": 1.0,
        "n_estimators": 2000,
        "verbosity": -1,
    })

    def resolve(self, root: Path) -> "Config":
        """Make relative paths absolute under a project root."""
        self.data_dir = root / self.data_dir
        self.out_dir = root / self.out_dir
        self.data_dir.mkdir(parents=True, exist_ok=True)
        self.out_dir.mkdir(parents=True, exist_ok=True)
        return self
