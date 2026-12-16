"""Regression metrics shared by training, prediction, and real-test evaluation."""
from __future__ import annotations

import numpy as np
from sklearn.metrics import mean_absolute_error, mean_squared_error, r2_score


def calc_metrics(y_true: np.ndarray, y_pred: np.ndarray, scale_std: float) -> dict[str, float]:
    """Accuracy % (100 - MAPE), R2, normalized MSE loss, RMSE and MAE."""
    mape = float(np.mean(np.abs(y_true - y_pred) / np.maximum(np.abs(y_true), 1.0)) * 100.0)
    return {
        "Accuracy_%": round(max(0.0, 100.0 - mape), 2),
        "R2": round(float(r2_score(y_true, y_pred)), 4),
        "Norm_MSE_Loss": round(float(mean_squared_error(y_true / scale_std, y_pred / scale_std)), 4),
        "RMSE": round(float(np.sqrt(mean_squared_error(y_true, y_pred))), 1),
        "MAE": round(float(mean_absolute_error(y_true, y_pred)), 1),
    }


def benchmark_row(task: str, model_name: str, n_train: int, n_test: int, m_tr: dict, m_te: dict, m_cv: dict) -> dict:
    """One row of the train vs. test accuracy & loss benchmark report."""
    return {
        "Task": task, "Model": model_name,
        "Train_Samples": n_train, "Test_Samples": n_test,
        "Train_Accuracy_%": m_tr["Accuracy_%"], "Test_Accuracy_%": m_te["Accuracy_%"], "5Fold_CV_Accuracy_%": m_cv["Accuracy_%"],
        "Train_R2": m_tr["R2"], "Test_R2": m_te["R2"], "5Fold_CV_R2": m_cv["R2"],
        "Train_Loss_NormMSE": m_tr["Norm_MSE_Loss"], "Test_Loss_NormMSE": m_te["Norm_MSE_Loss"],
        "Train_RMSE": m_tr["RMSE"], "Test_RMSE": m_te["RMSE"],
        "Train_MAE": m_tr["MAE"], "Test_MAE": m_te["MAE"],
    }
