"""4-panel ML diagnostics figure: loss curves, train vs. test scatter, feature importance.

Usage:
    python -m src.visualization.visualize
"""
from __future__ import annotations

import joblib
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import seaborn as sns

from src.common.tools import load_config, project_path

LOSS_COLOR, TEST_COLOR, WIN_COLOR, TRAIN_COLOR = "#1d3557", "#e63946", "#2a9d8f", "#457b9d"


def _plot_loss_curve(ax, stage: dict, title: str) -> None:
    tr_c, te_c = stage["train_curve"], stage["test_curve"]
    iters = range(1, len(tr_c) + 1)
    ax.plot(iters, tr_c, label=f"GBR Train Loss (end={tr_c[-1]:.3f})", color=LOSS_COLOR, linewidth=2.2)
    ax.plot(iters, te_c, label=f"GBR Test Loss (end={te_c[-1]:.3f})", color=TEST_COLOR, linewidth=2.2, linestyle="--")
    rep, win = stage["report"], stage["winner"]
    win_loss = float(rep.loc[rep["Model"] == win, "Test_Loss_NormMSE"].iloc[0])
    ax.axhline(win_loss, color=WIN_COLOR, linestyle=":", linewidth=2, label=f"{win} Test Loss ({win_loss:.3f})")
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Boosting Iterations (Trees)")
    ax.set_ylabel("Normalized MSE Loss")
    ax.legend(fontsize=9)


def _plot_pred_vs_actual(ax, stage: dict) -> None:
    pipe, win = stage["split_pipeline"], stage["winner"]
    ytr, yte = stage["y_train"], stage["y_test"]
    ptr, pte = pipe.predict(stage["X_train"]), pipe.predict(stage["X_test"])
    row = stage["report"].loc[stage["report"]["Model"] == win].iloc[0]
    ax.scatter(ytr, ptr, alpha=0.65, color=TRAIN_COLOR, s=55, label=f"Train (Acc={row['Train_Accuracy_%']:.1f}%, R²={row['Train_R2']:.3f})")
    ax.scatter(yte, pte, alpha=0.95, color=TEST_COLOR, s=80, edgecolor="black", label=f"Holdout Test (Acc={row['Test_Accuracy_%']:.1f}%, R²={row['Test_R2']:.3f})")
    lims = [min(ytr.min(), yte.min()) - 600, max(ytr.max(), yte.max()) + 600]
    ax.plot(lims, lims, "k--", linewidth=1.2, label="1:1 Perfect Prediction")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(f"Stage 2 Harvest Yield ({win}): Train vs. Holdout Test", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Actual Real Biometric Harvest Yield (kg/ha)")
    ax.set_ylabel("Model Predicted Harvest Yield (kg/ha)")
    ax.legend(fontsize=9, loc="upper left")


def _plot_importance(ax, pipeline, features: list[str]) -> None:
    est = pipeline.named_steps["model"]
    vals = est.feature_importances_ if hasattr(est, "feature_importances_") else np.abs(est.coef_)
    pd.Series(vals, index=features).sort_values(ascending=True).tail(10).plot(kind="barh", ax=ax, color=WIN_COLOR, edgecolor="black")
    ax.set_title("Top 10 Real Plant + NASA POWER Drivers of Fruit Set (Stage 1)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Relative Feature Importance")


def plot_diagnostics(diagnostics: dict, bundle: dict):
    sns.set_theme(style="whitegrid", palette="deep")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11.5))
    _plot_loss_curve(axes[0, 0], diagnostics["stage1"], "Stage 1 (0-45 DAT -> 60 DAT Fruit Load): Train vs. Test Loss Curve")
    _plot_loss_curve(axes[0, 1], diagnostics["stage2"], "Stage 2 (60 DAT -> Harvest Yield kg/ha): Train vs. Test Loss Curve")
    _plot_pred_vs_actual(axes[1, 0], diagnostics["stage2"])
    _plot_importance(axes[1, 1], bundle["stage1_pipeline"], bundle["stage1_features"])
    fig.tight_layout()
    return fig


def visualize(cfg: dict, diagnostics: dict | None = None, bundle: dict | None = None):
    """Build and save the diagnostics figure from the saved training artifacts."""
    diagnostics = joblib.load(project_path(cfg["results"]["diagnostics"])) if diagnostics is None else diagnostics
    bundle = joblib.load(project_path(cfg["model"]["bundle_path"])) if bundle is None else bundle
    fig = plot_diagnostics(diagnostics, bundle)
    out = project_path(cfg["reports"]["diagnostics_figure"], make_parent=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[Visualize] Saved figure -> {cfg['reports']['diagnostics_figure']}")
    return fig


if __name__ == "__main__":
    visualize(load_config())
