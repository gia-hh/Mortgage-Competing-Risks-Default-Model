"""Module 8: explainability + reporting.

* scorecard information value (IV) ranking,
* LightGBM gain-based importance (SHAP if installed),
* a cross-check that both methods broadly agree on the top drivers,
* a written model card.

Explanations here are associational (attribution), not causal.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from . import features as F


def _fmt(df: pd.DataFrame) -> str:
    """Markdown table if `tabulate` is installed, otherwise a plain-text table.
    Keeps the package free of a hard `tabulate` dependency."""
    try:
        return df.to_markdown(index=False)
    except Exception:
        return df.to_string(index=False)


def iv_table(scorecard_model) -> pd.DataFrame:
    iv = scorecard_model["woe"].iv_
    return (pd.DataFrame({"feature": list(iv.keys()), "iv": list(iv.values())})
            .sort_values("iv", ascending=False).reset_index(drop=True))


def _base_feature(name: str) -> str:
    """Map a ColumnTransformer output name back to its base feature.
    num__orig_ltv -> orig_ltv ; cat__state_CA -> state (keeps numeric names intact)."""
    if name.startswith("num__"):
        return name[len("num__"):]
    if name.startswith("cat__"):
        rest = name[len("cat__"):]
        for c in F.XS_CATEGORICAL:
            if rest == c or rest.startswith(c + "_"):
                return c
        return rest
    return name


def lgbm_importance(lgbm_model) -> pd.DataFrame:
    clf = lgbm_model["clf"]
    names = lgbm_model["feature_names"]
    gain = clf.booster_.feature_importance(importance_type="gain")
    df = pd.DataFrame({"feature": names, "gain": gain})
    # collapse one-hot columns back to their base feature for readability
    df["base"] = df["feature"].map(_base_feature)
    agg = df.groupby("base")["gain"].sum().sort_values(ascending=False)
    return agg.reset_index().rename(columns={"base": "feature"})


def cross_check(iv_df: pd.DataFrame, imp_df: pd.DataFrame, top: int = 5) -> dict:
    iv_top = set(iv_df.head(top)["feature"])
    imp_top = set(imp_df.head(top)["feature"])
    overlap = iv_top & imp_top
    return {"iv_top": sorted(iv_top), "lgbm_top": sorted(imp_top),
            "overlap": sorted(overlap), "agreement": len(overlap) / max(top, 1)}


def write_model_card(cfg, metrics: pd.DataFrame, psi: pd.DataFrame,
                     iv_df: pd.DataFrame, xcheck: dict, out: Path) -> Path:
    test = metrics[metrics["split"] == "test"]
    lines = [
        "# Model Card: Mortgage Competing-Risks Default Model",
        "",
        "## Purpose",
        "Estimate the probability that a newly originated mortgage defaults within "
        f"{cfg.horizon_months} months, using only origination-time characteristics "
        "and time-varying macro context. Intended as a portfolio/underwriting "
        "risk-ranking and calibration study, not a production credit decision.",
        "",
        "## Data",
        "Freddie Mac Single-Family Loan-Level Dataset schema (synthetic stand-in "
        "shipped for reproducibility). Default = first month at 180+ DPD or a "
        "terminal credit-event zero-balance code. Prepayment is modeled as a "
        "competing risk.",
        "",
        "## Validation design",
        f"- Out-of-time split by origination vintage: train <= {cfg.train_vintage_max}, "
        f"valid {cfg.valid_vintage_range}, test {cfg.test_vintage_range}.",
        "- All imputation/standardization/WOE binning fit on TRAIN only.",
        "- Rare-event subsampling on TRAIN with inverse-probability weights.",
        "- No post-origination loan state used as a predictor.",
        "",
        "## Out-of-time test performance",
        "",
        _fmt(test),
        "",
        "## Stability (PSI, train vs test)",
        "",
        _fmt(psi),
        "",
        "## Top drivers (scorecard IV)",
        "",
        _fmt(iv_df.head(8)),
        "",
        "## Explainability cross-check",
        f"Scorecard top-5 IV and LightGBM top-5 gain agree on "
        f"{xcheck['agreement']:.0%} of features (overlap: {xcheck['overlap']}). "
        "Explanations are associational, not causal.",
        "",
        "## Known limitations",
        "- Synthetic demo data; absolute metrics are illustrative.",
        "- Macro uses lagged-but-revised values, not true real-time vintages.",
        "- Probabilities should be recalibrated before any monetary use.",
    ]
    path = out / "model_card.md"
    path.write_text("\n".join(lines), encoding="utf-8")
    return path


def run(cfg, model_out: dict, eval_out: dict) -> dict:
    out = cfg.out_dir
    iv_df = iv_table(model_out["scorecard"])
    imp_df = lgbm_importance(model_out["lgbm"])
    xcheck = cross_check(iv_df, imp_df)
    iv_df.to_csv(out / "scorecard_iv.csv", index=False)
    imp_df.to_csv(out / "lgbm_importance.csv", index=False)
    card = write_model_card(cfg, eval_out["metrics"], eval_out["psi"], iv_df, xcheck, out)
    print(f"[explain] IV/importance agreement on top-5: {xcheck['agreement']:.0%} "
          f"(overlap={xcheck['overlap']})")
    print(f"[explain] model card -> {card}")
    return {"iv": iv_df, "importance": imp_df, "cross_check": xcheck}
