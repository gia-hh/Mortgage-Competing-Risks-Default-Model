"""Module 6: modeling (three tracks, harmonized to P(default within H months)).

Track A  WOE logistic scorecard           - interpretable, regulator-friendly baseline.
Track B  LightGBM with monotone constraints - non-linear challenger.
Track C  discrete-time competing-risks hazard - two cause-specific logistic
         hazards (default, prepay) on the person-period panel; combined into a
         cumulative incidence function and read off at age H.

All three emit, per eligible loan, a probability of default within `horizon_months`
so their lift is directly comparable on the same out-of-time loans.
"""
from __future__ import annotations

import lightgbm as lgb
import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression

from . import features as F
from .preprocess import WOETransformer, make_preprocessor, monotone_vector
from .split import build_person_period  # noqa: F401  (kept for API symmetry)

MONOTONE_SIGNS = {"fico": -1, "orig_ltv": 1, "orig_dti": 1}


# --------------------------------------------------------------------------- #
# Track A: scorecard
# --------------------------------------------------------------------------- #
def train_scorecard(xs_train: pd.DataFrame):
    woe = WOETransformer(F.XS_NUMERIC, F.XS_CATEGORICAL)
    Xtr = woe.fit_transform(xs_train, xs_train["y"].to_numpy())
    clf = LogisticRegression(max_iter=1000, solver="lbfgs")
    clf.fit(Xtr, xs_train["y"].to_numpy())
    return {"woe": woe, "clf": clf}


def predict_scorecard(model, xs: pd.DataFrame) -> np.ndarray:
    X = model["woe"].transform(xs)
    return model["clf"].predict_proba(X)[:, 1]


# --------------------------------------------------------------------------- #
# Track B: LightGBM
# --------------------------------------------------------------------------- #
def train_lgbm(xs_train: pd.DataFrame, xs_valid: pd.DataFrame, cfg):
    pre = make_preprocessor(F.XS_NUMERIC + F.XS_FLAGS, F.XS_CATEGORICAL, scale=False)
    Xtr = pre.fit_transform(xs_train)
    names = list(pre.get_feature_names_out())
    mono = monotone_vector(names, MONOTONE_SIGNS)
    Xtr = pd.DataFrame(Xtr, columns=names, index=xs_train.index)

    params = dict(cfg.lgbm_params)
    params["monotone_constraints"] = mono
    clf = lgb.LGBMClassifier(**params, random_state=cfg.seed)

    Xva = pd.DataFrame(pre.transform(xs_valid), columns=names, index=xs_valid.index)
    clf.fit(Xtr, xs_train["y"].to_numpy(),
            eval_set=[(Xva, xs_valid["y"].to_numpy())], eval_metric="auc",
            callbacks=[lgb.early_stopping(50, verbose=False), lgb.log_evaluation(0)])
    return {"pre": pre, "clf": clf, "feature_names": names}


def predict_lgbm(model, xs: pd.DataFrame) -> np.ndarray:
    X = pd.DataFrame(model["pre"].transform(xs), columns=model["feature_names"],
                     index=xs.index)
    return model["clf"].predict_proba(X)[:, 1]


# --------------------------------------------------------------------------- #
# Track C: discrete-time competing-risks hazard
# --------------------------------------------------------------------------- #
def fit_cause_specific_hazards(pp_train_feat: pd.DataFrame, cfg):
    cols = F.HAZARD_NUMERIC + F.HAZARD_FLAGS
    pre = make_preprocessor(cols, [], scale=True)
    Xtr = pre.fit_transform(pp_train_feat)
    w = pp_train_feat["weight"].to_numpy()

    # C=1e9 -> effectively unregularized (weighted) MLE. Note: sklearn 1.8
    # deprecated penalty=None in favor of a large C, and a near-MLE fit is what
    # makes the inverse-probability weights recover the population intercept.
    m_def = LogisticRegression(max_iter=2000, solver="lbfgs", C=1e9)
    m_def.fit(Xtr, pp_train_feat["y_default"].to_numpy(), sample_weight=w)
    m_pre = LogisticRegression(max_iter=2000, solver="lbfgs", C=1e9)
    m_pre.fit(Xtr, pp_train_feat["y_prepay"].to_numpy(), sample_weight=w)
    return {"pre": pre, "default": m_def, "prepay": m_pre}


def _predict_hazards(model, pp_feat: pd.DataFrame) -> tuple[np.ndarray, np.ndarray]:
    X = model["pre"].transform(pp_feat)
    h_def = model["default"].predict_proba(X)[:, 1]
    h_pre = model["prepay"].predict_proba(X)[:, 1]
    return h_def, h_pre


def build_prediction_grid(loan_ids: np.ndarray, cfg) -> pd.DataFrame:
    """A person-period grid of ages 1..H for the given loans (independent of when
    each loan actually terminated) so CIF(H) is always well-defined."""
    H = cfg.horizon_months
    n = len(loan_ids)
    grid = pd.DataFrame({
        "loan_id": np.repeat(loan_ids, H),
        "age": np.tile(np.arange(1, H + 1), n),
    })
    return grid


def cif_default_at_horizon(grid_feat: pd.DataFrame, h_def: np.ndarray,
                           h_pre: np.ndarray) -> pd.DataFrame:
    """Aalen-Johansen CIF for the default cause, evaluated at the last grid age."""
    g = grid_feat[["loan_id", "age"]].copy()
    g["h_def"] = h_def
    g["h_pre"] = h_pre
    g = g.sort_values(["loan_id", "age"])
    # per-loan survival up to (not including) the current month, then CIF contribution
    g["_surv_step"] = (1.0 - g["h_def"] - g["h_pre"]).to_numpy()
    g["_surv_prev"] = (g.groupby("loan_id")["_surv_step"]
                       .transform(lambda s: s.shift(1, fill_value=1.0).cumprod()))
    g["_contrib"] = g["h_def"] * g["_surv_prev"]
    cif = g.groupby("loan_id")["_contrib"].sum().rename("p_hazard").reset_index()
    return cif


def predict_hazard_pd(model, eligible_loan_ids: np.ndarray, orig, macro,
                      cfg) -> pd.DataFrame:
    grid = build_prediction_grid(eligible_loan_ids, cfg)
    grid_feat = F.build_pp_features(grid, orig, macro, cfg)
    h_def, h_pre = _predict_hazards(model, grid_feat)
    return cif_default_at_horizon(grid_feat, h_def, h_pre)


# --------------------------------------------------------------------------- #
# Orchestration
# --------------------------------------------------------------------------- #
def run(cfg, data: dict, split_out: dict, feat: dict) -> dict:
    xs = feat["xs"].copy()
    xs_train = xs[xs["split"] == "train"]
    xs_valid = xs[xs["split"] == "valid"]

    scard = train_scorecard(xs_train)
    lgbm = train_lgbm(xs_train, xs_valid, cfg)
    hazard = fit_cause_specific_hazards(feat["pp_train_feat"], cfg)

    preds = xs[["loan_id", "split", "y"]].copy()
    preds["p_scorecard"] = predict_scorecard(scard, xs)
    preds["p_lgbm"] = predict_lgbm(lgbm, xs)

    haz_pd = predict_hazard_pd(hazard, xs["loan_id"].to_numpy(),
                               data["origination"], data["macro"], cfg)
    preds = preds.merge(haz_pd, on="loan_id", how="left")

    print(f"[models] trained scorecard, lgbm (best_iter="
          f"{lgbm['clf'].best_iteration_}), competing-risks hazard")
    print(f"[models] mean predicted PD(H): scorecard={preds['p_scorecard'].mean():.3f} "
          f"lgbm={preds['p_lgbm'].mean():.3f} hazard={preds['p_hazard'].mean():.3f} "
          f"actual={preds['y'].mean():.3f}")
    return {"scorecard": scard, "lgbm": lgbm, "hazard": hazard, "preds": preds}
