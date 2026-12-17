"""Produce model diagnostic plots and (once harvested) Predicted-vs-Real comparison plots.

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
    ax.plot(iters, tr_c, label=f"Train Loss (end={tr_c[-1]:.3f})", color=LOSS_COLOR, linewidth=2.2)
    ax.plot(iters, te_c, label=f"Test Loss (end={te_c[-1]:.3f})", color=TEST_COLOR, linewidth=2.2, linestyle="--")
    rep, win = stage["report"], stage["winner"]
    win_loss = float(rep.loc[rep["Model"] == win, "Test_Loss_NormMSE"].iloc[0])
    ax.axhline(win_loss, color=WIN_COLOR, linestyle=":", linewidth=2, label=f"{win} Test Loss ({win_loss:.3f})")
    ax.set_title(title, fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Boosting Iterations (Trees)")
    ax.set_ylabel("Normalized MSE Loss")
    ax.legend(fontsize=8.5)


def _plot_pred_vs_actual(ax, stage: dict) -> None:
    pipe, win = stage["split_pipeline"], stage["winner"]
    ytr, yte = stage["y_train"], stage["y_test"]
    ptr, pte = pipe.predict(stage["X_train"]), pipe.predict(stage["X_test"])
    row = stage["report"].loc[stage["report"]["Model"] == win].iloc[0]
    ax.scatter(ytr, ptr, alpha=0.45, color=TRAIN_COLOR, s=28, label=f"Train (Acc={row['Train_Accuracy_%']:.1f}%, R²={row['Train_R2']:.3f})")
    ax.scatter(yte, pte, alpha=0.88, color=TEST_COLOR, s=48, edgecolor="black", linewidth=0.5, label=f"Holdout Test (Acc={row['Test_Accuracy_%']:.1f}%, R²={row['Test_R2']:.3f})")
    lims = [min(ytr.min(), yte.min()) - 800, max(ytr.max(), yte.max()) + 800]
    ax.plot(lims, lims, "k--", linewidth=1.2, label="1:1 Perfect Fit")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title(f"Model 3: Real WorldVeg Yield ({win}, N=899)", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Actual Field-Weighed Yield (kg/ha)")
    ax.set_ylabel("Model Predicted Yield (kg/ha)")
    ax.legend(fontsize=8.5, loc="upper left")


def _plot_importance(ax, pipeline, features: list[str]) -> None:
    est = pipeline.named_steps["model"]
    if hasattr(est, "feature_importances_"):
        vals = est.feature_importances_
    elif hasattr(est, "coef_"):
        vals = np.abs(est.coef_)
    elif hasattr(est, "estimators_"):
        # VotingRegressor: average feature_importances_ across tree sub-estimators
        imps = [e.feature_importances_ for e in est.estimators_ if hasattr(e, "feature_importances_")]
        vals = np.mean(imps, axis=0) if imps else np.ones(len(features)) / len(features)
    else:
        vals = np.ones(len(features)) / len(features)
    nice_names = {
        "survival_7dat_pct": "Plant Survival (%)",
        "vigor_30dat_mean": "Plant Vigor Score (1-5)",
        "canopy_30dat_cm": "Canopy Width (cm)",
        "height_30dat_cm": "Plant Height (cm)",
        "nasa_rain_mm_0_30d": "Early Rain (0-30 DAT)",
        "nasa_solar_mj_0_30d": "Early Sunlight (0-30 DAT)",
        "nasa_soil_wetness_0_30d": "Early Soil Wetness",
        "nasa_rain_mm_30_60d": "Flowering Rain (30-60 DAT)",
        "nasa_soil_wetness_30_60d": "Flowering Soil Wetness",
        "nasa_vpd_kpa_30_60d": "Air Dryness / VPD (30-60 DAT)",
        "nasa_warm_nights_30_60d": "Warm Nights >=24.2C",
    }
    idx = [nice_names.get(f, f) for f in features]
    pd.Series(vals, index=idx).sort_values(ascending=True).tail(10).plot(kind="barh", ax=ax, color=WIN_COLOR, edgecolor="black")
    ax.set_title("Model 2: Top Plant & NASA Weather Drivers of Fruit Set", fontsize=11.5, fontweight="bold")
    ax.set_xlabel("Relative Importance")


def plot_diagnostics(diagnostics: dict, bundle: dict):
    sns.set_theme(style="whitegrid", palette="deep")
    fig, axes = plt.subplots(2, 2, figsize=(16, 11.5))
    _plot_loss_curve(axes[0, 0], diagnostics["early_fruit"], "Model 2 (DNTY + NASA): Early -> Fruits/Plant Loss")
    _plot_loss_curve(axes[0, 1], diagnostics["real_yield"], "Model 3 (WorldVeg N=899): Harvest Yield Loss")
    _plot_pred_vs_actual(axes[1, 0], diagnostics["real_yield"])
    _plot_importance(axes[1, 1], bundle["early_fruit_pipeline"], bundle["early_fruit_features"])
    fig.tight_layout()
    return fig


def plot_real_harvest_eval(eval_df: pd.DataFrame, out_path) -> None:
    fig, ax = plt.subplots(figsize=(7.5, 6))
    ax.scatter(eval_df["actual_yield_kg_per_ha"], eval_df["predicted_yield_kg_per_ha"], s=65, color=LOSS_COLOR, edgecolor="black", alpha=0.85)
    lims = [
        min(eval_df["actual_yield_kg_per_ha"].min(), eval_df["predicted_yield_kg_per_ha"].min()) - 800,
        max(eval_df["actual_yield_kg_per_ha"].max(), eval_df["predicted_yield_kg_per_ha"].max()) + 800,
    ]
    ax.plot(lims, lims, "r--", label="1:1 Exact Match")
    ax.set_xlim(lims)
    ax.set_ylim(lims)
    ax.set_title("Frozen Predictions vs. Real Future Harvest Yield (kg/ha)", fontweight="bold")
    ax.set_xlabel("Actual Real Harvested Yield (kg/ha)")
    ax.set_ylabel("Previously Predicted Yield (kg/ha)")
    ax.legend()
    fig.tight_layout()
    fig.savefig(out_path, dpi=150, bbox_inches="tight")
    plt.close(fig)


def visualize(cfg: dict, diagnostics: dict | None = None, bundle: dict | None = None):
    diagnostics = joblib.load(project_path(cfg["results"]["diagnostics"])) if diagnostics is None else diagnostics
    bundle = joblib.load(project_path(cfg["model"]["bundle_path"])) if bundle is None else bundle
    fig = plot_diagnostics(diagnostics, bundle)
    out = project_path(cfg["visualization"]["diagnostics_figure"], make_parent=True)
    fig.savefig(out, dpi=150, bbox_inches="tight")
    print(f"[Visualize] Saved diagnostics figure -> {cfg['visualization']['diagnostics_figure']}")

    eval_path = project_path(cfg["results"]["evaluation_report"])
    if eval_path.exists():
        eval_df = pd.read_csv(eval_path)
        if not eval_df.empty:
            fut_out = project_path(cfg["visualization"]["future_eval_figure"], make_parent=True)
            plot_real_harvest_eval(eval_df, fut_out)
            print(f"[Visualize] Saved future real-harvest figure -> {cfg['visualization']['future_eval_figure']}")
    return fig


if __name__ == "__main__":
    visualize(load_config())
