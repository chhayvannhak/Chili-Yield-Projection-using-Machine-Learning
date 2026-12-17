"""Shared utilities: config loading, path resolution, and evaluation metrics."""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

import numpy as np
import pandas as pd
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score
import yaml

PROJECT_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PROJECT_ROOT / "config.yaml"


def load_config(path: str | Path = CONFIG_PATH) -> dict:
    """Read config.yaml into a dictionary."""
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


def project_path(rel: str | Path, make_parent: bool = False) -> Path:
    """Resolve a path relative to the repository root."""
    p = Path(rel)
    p = p if p.is_absolute() else PROJECT_ROOT / p
    if make_parent:
        p.parent.mkdir(parents=True, exist_ok=True)
    return p


def save_json(data: Any, rel: str | Path) -> Path:
    path = project_path(rel, make_parent=True)
    path.write_text(json.dumps(data, indent=2, default=str), encoding="utf-8")
    return path


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray, scale_std: float | None = None) -> dict[str, float]:
    """Weighted Accuracy (100 - WAPE %), R2, Normalized MSE Loss, RMSE, MAE, and Mean Bias."""
    y_t = np.asarray(y_true, dtype="float64")
    y_p = np.asarray(y_pred, dtype="float64")
    std_val = float(np.std(y_t)) if scale_std is None else float(scale_std)
    std_val = max(std_val, 1.0)

    wape = float(np.sum(np.abs(y_t - y_p)) / max(float(np.sum(np.abs(y_t))), 1.0) * 100.0)
    r2 = float(r2_score(y_t, y_p)) if len(y_t) >= 2 else float("nan")
    return {
        "Accuracy_%": round(max(0.0, 100.0 - wape), 2),
        "R2": round(r2, 4) if not np.isnan(r2) else np.nan,
        "Norm_MSE_Loss": round(float(mean_squared_error(y_t / std_val, y_p / std_val)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_t, y_p))), 1),
        "MAE": round(float(mean_absolute_error(y_t, y_p)), 1),
        "Bias_Pred_Minus_Actual": round(float(np.mean(y_p - y_t)), 1),
    }


def benchmark_row(task: str, model_name: str, n_train: int, n_test: int, m_tr: dict, m_te: dict, m_cv: dict) -> dict:
    """Standard benchmark row comparing Train, Unseen Test, and 5-Fold CV performance."""
    return {
        "Task": task,
        "Model": model_name,
        "Train_Samples": n_train,
        "Test_Samples": n_test,
        "Train_Accuracy_%": m_tr["Accuracy_%"],
        "Test_Accuracy_%": m_te["Accuracy_%"],
        "5Fold_CV_Accuracy_%": m_cv["Accuracy_%"],
        "Train_R2": m_tr["R2"],
        "Test_R2": m_te["R2"],
        "5Fold_CV_R2": m_cv["R2"],
        "Train_Loss_NormMSE": m_tr["Norm_MSE_Loss"],
        "Test_Loss_NormMSE": m_te["Norm_MSE_Loss"],
        "Train_RMSE": m_tr["RMSE"],
        "Test_RMSE": m_te["RMSE"],
        "Train_MAE": m_tr["MAE"],
        "Test_MAE": m_te["MAE"],
    }
