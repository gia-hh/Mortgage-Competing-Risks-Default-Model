"""Module 5: preprocessing + WOE binning (fit on TRAIN only).

Two leakage-safe transformers:

* WOETransformer  - weight-of-evidence encoding + information value, used by the
  scorecard. Implemented in-house (no heavy `ortools`/`optbinning` dependency)
  so the pipeline installs cleanly; swap in `optbinning` for production.
* make_preprocessor - median-impute (+ optional standardize) numeric columns and
  one-hot encode categoricals, for the LightGBM and hazard tracks.

Every statistic (bin edges, WOE values, medians, scaler mean/std) is learned on
the training split and merely applied to valid/test.
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.compose import ColumnTransformer
from sklearn.impute import SimpleImputer
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, StandardScaler

EPS = 1e-6


class WOETransformer:
    """Weight-of-evidence encoder. y=1 denotes the 'bad' (default) class."""

    def __init__(self, numeric: list[str], categorical: list[str], n_bins: int = 8):
        self.numeric = numeric
        self.categorical = categorical
        self.n_bins = n_bins
        self.edges_: dict[str, np.ndarray] = {}
        self.woe_maps_: dict[str, dict] = {}
        self.iv_: dict[str, float] = {}

    @staticmethod
    def _woe_iv(bins: pd.Series, y: np.ndarray) -> tuple[dict, float]:
        total_good = max((y == 0).sum(), 1)
        total_bad = max((y == 1).sum(), 1)
        woe_map, iv = {}, 0.0
        df = pd.DataFrame({"bin": bins.astype(object), "y": y})
        for b, grp in df.groupby("bin", dropna=False, sort=False):
            good = (grp["y"] == 0).sum()
            bad = (grp["y"] == 1).sum()
            dist_good = (good + EPS) / total_good
            dist_bad = (bad + EPS) / total_bad
            woe = float(np.log(dist_good / dist_bad))
            woe_map[b] = woe
            iv += (dist_good - dist_bad) * woe
        return woe_map, float(iv)

    def _num_bins(self, col: str, values: pd.Series) -> pd.Series:
        v = pd.to_numeric(values, errors="coerce")
        if col not in self.edges_:
            _, edges = pd.qcut(v.dropna(), q=self.n_bins, duplicates="drop", retbins=True)
            edges[0], edges[-1] = -np.inf, np.inf
            self.edges_[col] = edges
        binned = pd.cut(v, bins=self.edges_[col])
        # represent missing as its own labeled bin
        return binned.astype(object).where(~v.isna(), other="__MISSING__")

    def fit(self, X: pd.DataFrame, y: np.ndarray) -> "WOETransformer":
        y = np.asarray(y)
        for c in self.numeric:
            bins = self._num_bins(c, X[c])
            self.woe_maps_[c], self.iv_[c] = self._woe_iv(bins, y)
        for c in self.categorical:
            bins = X[c].astype(object).fillna("__MISSING__")
            self.woe_maps_[c], self.iv_[c] = self._woe_iv(bins, y)
        return self

    def transform(self, X: pd.DataFrame) -> pd.DataFrame:
        out = pd.DataFrame(index=X.index)
        for c in self.numeric:
            bins = self._num_bins(c, X[c])
            out[c] = bins.map(self.woe_maps_[c]).fillna(0.0).astype(float)
        for c in self.categorical:
            bins = X[c].astype(object).fillna("__MISSING__")
            out[c] = bins.map(self.woe_maps_[c]).fillna(0.0).astype(float)  # unseen -> neutral
        return out

    def fit_transform(self, X: pd.DataFrame, y: np.ndarray) -> pd.DataFrame:
        return self.fit(X, y).transform(X)


def make_preprocessor(numeric: list[str], categorical: list[str],
                      scale: bool) -> ColumnTransformer:
    num_steps = [("impute", SimpleImputer(strategy="median"))]
    if scale:
        num_steps.append(("scale", StandardScaler()))
    transformers = [("num", Pipeline(num_steps), numeric)]
    if categorical:
        transformers.append(
            ("cat", OneHotEncoder(handle_unknown="ignore", sparse_output=False),
             categorical))
    return ColumnTransformer(transformers, remainder="drop", verbose_feature_names_out=True)


def monotone_vector(feature_names: list[str], signs: dict[str, int]) -> list[int]:
    """Map a fitted preprocessor's output feature names to a LightGBM monotone
    constraint vector. `signs` keys are base numeric feature names."""
    vec = []
    for name in feature_names:
        base = name.split("__", 1)[-1]
        vec.append(signs.get(base, 0))
    return vec
