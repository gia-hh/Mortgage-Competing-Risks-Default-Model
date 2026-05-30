"""Module 7: evaluation and validation.

Discrimination : AUC / Gini, KS, AUPRC.
Calibration    : Brier score, reliability table (predicted vs observed by decile).
Stability      : PSI (train vs test predicted-score distribution).

All metrics are computed per model on the out-of-time valid/test splits, on the
same eligible loans, so lift over the scorecard baseline is apples-to-apples.
"""
from __future__ import annotations

from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from sklearn.metrics import (average_precision_score, brier_score_loss,
                             roc_auc_score)

MODELS = ["p_scorecard", "p_lgbm", "p_hazard"]
LABELS = {"p_scorecard": "Scorecard (WOE+LR)", "p_lgbm": "LightGBM",
          "p_hazard": "Competing-risks hazard"}


def compute_ks(y: np.ndarray, p: np.ndarray) -> float:
    order = np.argsort(p)
    y = np.asarray(y)[order]
    pos = np.cumsum(y) / max(y.sum(), 1)
    neg = np.cumsum(1 - y) / max((1 - y).sum(), 1)
    return float(np.max(np.abs(pos - neg)))


def discrimination(y: np.ndarray, p: np.ndarray) -> dict:
    auc = roc_auc_score(y, p)
    return {"auc": float(auc), "gini": float(2 * auc - 1),
            "ks": compute_ks(y, p), "auprc": float(average_precision_score(y, p)),
            "brier": float(brier_score_loss(y, p))}


def reliability_table(y: np.ndarray, p: np.ndarray, n_bins: int = 10) -> pd.DataFrame:
    df = pd.DataFrame({"y": np.asarray(y), "p": np.asarray(p)})
    df["bin"] = pd.qcut(df["p"].rank(method="first"), q=n_bins, labels=False)
    g = df.groupby("bin").agg(n=("y", "size"), predicted=("p", "mean"),
                              observed=("y", "mean")).reset_index()
    return g


def compute_psi(expected: np.ndarray, actual: np.ndarray, bins: int = 10) -> float:
    edges = np.quantile(expected, np.linspace(0, 1, bins + 1))
    edges[0], edges[-1] = -np.inf, np.inf
    e = np.histogram(expected, bins=edges)[0] / max(len(expected), 1)
    a = np.histogram(actual, bins=edges)[0] / max(len(actual), 1)
    e = np.clip(e, 1e-4, None)
    a = np.clip(a, 1e-4, None)
    return float(np.sum((a - e) * np.log(a / e)))


def _metrics_table(preds: pd.DataFrame) -> pd.DataFrame:
    rows = []
    for split in ["valid", "test"]:
        sub = preds[(preds["split"] == split) & preds["p_hazard"].notna()]
        if sub.empty:
            continue
        y = sub["y"].to_numpy()
        for m in MODELS:
            d = discrimination(y, sub[m].to_numpy())
            d.update({"split": split, "model": LABELS[m]})
            rows.append(d)
    cols = ["split", "model", "auc", "gini", "ks", "auprc", "brier"]
    return pd.DataFrame(rows)[cols]


def _psi_table(preds: pd.DataFrame) -> pd.DataFrame:
    tr = preds[preds["split"] == "train"]
    te = preds[preds["split"] == "test"]
    rows = [{"model": LABELS[m], "psi_train_vs_test": compute_psi(
        tr[m].dropna().to_numpy(), te[m].dropna().to_numpy())} for m in MODELS]
    return pd.DataFrame(rows)


def _calibration_plot(preds: pd.DataFrame, out: Path) -> None:
    te = preds[(preds["split"] == "test") & preds["p_hazard"].notna()]
    fig, ax = plt.subplots(figsize=(6, 6))
    ax.plot([0, 1], [0, 1], "k--", lw=1, label="perfect")
    for m in MODELS:
        rt = reliability_table(te["y"].to_numpy(), te[m].to_numpy())
        ax.plot(rt["predicted"], rt["observed"], "o-", label=LABELS[m])
    ax.set_xlabel("Mean predicted PD")
    ax.set_ylabel("Observed default rate")
    ax.set_title("Calibration (out-of-time test)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "calibration_test.png", dpi=120)
    plt.close(fig)


def _cif_plot(empirical_cif: pd.DataFrame, out: Path) -> None:
    fig, ax = plt.subplots(figsize=(7, 5))
    ax.plot(empirical_cif["age"], empirical_cif["cif_default"], label="default")
    ax.plot(empirical_cif["age"], empirical_cif["cif_prepay"], label="prepay")
    ax.set_xlabel("Loan age (months)")
    ax.set_ylabel("Cumulative incidence")
    ax.set_title("Empirical competing-risks CIF (all loans)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out / "empirical_cif.png", dpi=120)
    plt.close(fig)


def run(cfg, model_out: dict, events: pd.DataFrame) -> dict:
    from .events import empirical_cif
    preds = model_out["preds"]
    out = cfg.out_dir

    metrics = _metrics_table(preds)
    psi = _psi_table(preds)
    metrics.to_csv(out / "metrics_table.csv", index=False)
    psi.to_csv(out / "psi_table.csv", index=False)

    _calibration_plot(preds, out)
    emp = empirical_cif(events, cfg)
    _cif_plot(emp, out)

    # headline: test-set lift over the scorecard baseline
    test = metrics[metrics["split"] == "test"].set_index("model")
    base = test.loc[LABELS["p_scorecard"], "gini"]
    print("\n[evaluate] Out-of-time TEST metrics")
    print(metrics[metrics["split"] == "test"].to_string(index=False))
    print("\n[evaluate] Gini lift over scorecard baseline (test):")
    for m in ["p_lgbm", "p_hazard"]:
        g = test.loc[LABELS[m], "gini"]
        print(f"    {LABELS[m]:28s} {g - base:+.4f} Gini")
    print("\n[evaluate] PSI (train vs test):")
    print(psi.to_string(index=False))
    return {"metrics": metrics, "psi": psi}
