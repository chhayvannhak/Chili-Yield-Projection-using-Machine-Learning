"""Train, benchmark and tune the two chained yield models, then save the production bundle.

Stage 1: early (7-45 DAT) measurements + climate -> 60 DAT fruits/ha
Stage 2: fruit set + climate                     -> harvest yield kg/ha

Usage:
    python -m src.model.train
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, KFold, cross_val_predict, train_test_split

from src.common.tools import load_config, project_path
from src.data import dataio
from src.evaluate.metrics import benchmark_row, calc_metrics
from src.model import model as M
from src.preprocess.build_features import STAGE1_TARGET, select_yield_target


def benchmark_and_tune_task(df_sub: pd.DataFrame, feat_cols: list[str], target_col: str, task_label: str, cfg: dict) -> dict:
    """Benchmark all candidates + a GridSearchCV-tuned ExtraTrees; pick the winner by K-fold CV MAE."""
    seed, mcfg = cfg["model"]["random_state"], cfg["model"]
    X = df_sub[feat_cols].reset_index(drop=True)
    y = df_sub[target_col].to_numpy(dtype="float64")

    # Stratified quantile bins so train and holdout test share the same target range
    bins = pd.qcut(y, q=4, labels=False, duplicates="drop")
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=mcfg["test_size"], random_state=seed, stratify=bins)
    y_std, y_all_std = float(np.std(y_tr)), float(np.std(y))
    kf = KFold(n_splits=mcfg["cv_folds"], shuffle=True, random_state=seed)

    rows = []
    best_name, best_pipe, best_cv_mae = None, None, float("inf")
    for m_name, est in M.candidate_models(seed).items():
        pipe = M.make_pipe(est).fit(X_tr, y_tr)
        cv_pred = cross_val_predict(M.make_pipe(est), X, y, cv=kf)
        m_tr, m_te = calc_metrics(y_tr, pipe.predict(X_tr), y_std), calc_metrics(y_te, pipe.predict(X_te), y_std)
        m_cv = calc_metrics(y, cv_pred, y_all_std)
        rows.append(benchmark_row(task_label, m_name, len(y_tr), len(y_te), m_tr, m_te, m_cv))
        if m_name != M.BASELINE_NAME and m_cv["MAE"] < best_cv_mae:
            best_cv_mae, best_name, best_pipe = m_cv["MAE"], m_name, pipe

    # Hyperparameter tuning via GridSearchCV on the training split
    gs = GridSearchCV(M.tuning_model(seed), param_grid=M.TUNING_GRID, scoring="neg_mean_absolute_error", cv=4).fit(X_tr, y_tr)
    gs_tr, gs_te = calc_metrics(y_tr, gs.predict(X_tr), y_std), calc_metrics(y_te, gs.predict(X_te), y_std)
    gs_cv = calc_metrics(y, cross_val_predict(gs.best_estimator_, X, y, cv=kf), y_all_std)
    rows.append(benchmark_row(task_label, M.TUNED_NAME, len(y_tr), len(y_te), gs_tr, gs_te, gs_cv))
    if gs_cv["MAE"] < best_cv_mae:
        best_cv_mae, best_name, best_pipe = gs_cv["MAE"], M.TUNED_NAME, gs.best_estimator_

    # Iterative train vs. test loss curve (boosting iterations)
    prep = M.make_preprocessor()
    Xtr_s, Xte_s = prep.fit_transform(X_tr), prep.transform(X_te)
    gbr = M.loss_curve_model(seed).fit(Xtr_s, y_tr)
    tr_curve = [mean_squared_error(y_tr / y_std, yp / y_std) for yp in gbr.staged_predict(Xtr_s)]
    te_curve = [mean_squared_error(y_te / y_std, yp / y_std) for yp in gbr.staged_predict(Xte_s)]

    # Refit the winning pipeline on 100% of labeled data for production
    prod_pipe = clone(best_pipe).fit(X, y)
    return {
        "report": pd.DataFrame(rows), "winner": best_name, "split_pipeline": best_pipe, "prod_pipeline": prod_pipe,
        "X_train": X_tr, "X_test": X_te, "y_train": y_tr, "y_test": y_te,
        "train_curve": tr_curve, "test_curve": te_curve,
    }


def train(cfg: dict, blocks: pd.DataFrame | None = None) -> dict:
    """Train both stages and save the model bundle, benchmark report and diagnostics."""
    blocks = dataio.load_blocks(cfg) if blocks is None else blocks
    target = select_yield_target(blocks, cfg)
    df_s1 = blocks.dropna(subset=[STAGE1_TARGET]).reset_index(drop=True)
    df_s2 = blocks.dropna(subset=[target]).reset_index(drop=True)

    s1 = benchmark_and_tune_task(df_s1, M.STAGE1_FEATURES, STAGE1_TARGET, f"Stage 1: Early -> 60DAT Fruits/ha (N={len(df_s1)} Real)", cfg)
    s2 = benchmark_and_tune_task(df_s2, M.STAGE2_FEATURES, target, f"Stage 2: FruitSet -> Harvest Yield kg/ha (N={len(df_s2)} Real)", cfg)
    benchmark = pd.concat([s1["report"], s2["report"]], ignore_index=True)

    bundle = {
        "farm_coordinates": (cfg["farm"]["lat"], cfg["farm"]["lon"]),
        "stage1_winner": s1["winner"], "stage1_features": M.STAGE1_FEATURES, "stage1_pipeline": s1["prod_pipeline"],
        "stage2_winner": s2["winner"], "stage2_features": M.STAGE2_FEATURES, "stage2_pipeline": s2["prod_pipeline"],
        "target_col_trained": target,
    }
    diagnostics = {"stage1": s1, "stage2": s2, "target_col": target}

    joblib.dump(bundle, project_path(cfg["model"]["bundle_path"], make_parent=True))
    joblib.dump(diagnostics, project_path(cfg["results"]["diagnostics"], make_parent=True))
    dataio.save_table(benchmark, cfg["results"]["benchmark"])

    print(f"[Train] Stage 1 winner (by CV MAE): {s1['winner']}")
    print(f"[Train] Stage 2 winner (by CV MAE): {s2['winner']} | target = {target}")
    print(f"[Train] Saved model bundle -> {cfg['model']['bundle_path']}")
    return {"bundle": bundle, "benchmark": benchmark, "diagnostics": diagnostics}


if __name__ == "__main__":
    train(load_config())
