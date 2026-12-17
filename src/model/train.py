"""Train, benchmark & save the 3 real-world ML models (WorldVeg + DNTY + NASA POWER).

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

from src.common.tools import benchmark_row, calc_metrics, load_config, project_path
from src.data import dataio
from src.model import model as M
from src.preprocess.build_features import EARLY_TARGET, build_worldveg_datasets


def _train_benchmark_task(
    df_sub: pd.DataFrame,
    feat_cols: list[str],
    target_col: str,
    task_label: str,
    cfg: dict,
    stratify_col: pd.Series | None = None,
) -> dict:
    seed, mcfg = cfg["model"]["random_state"], cfg["model"]
    X = df_sub[feat_cols].reset_index(drop=True)
    y = df_sub[target_col].to_numpy(dtype="float64")

    strat = pd.qcut(y, q=4, labels=False, duplicates="drop") if stratify_col is None else stratify_col
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=mcfg["test_size"], random_state=seed, stratify=strat)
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

    gs = GridSearchCV(M.tuning_model(seed), param_grid=M.TUNING_GRID, scoring="neg_mean_absolute_error", cv=4).fit(X_tr, y_tr)
    gs_tr, gs_te = calc_metrics(y_tr, gs.predict(X_tr), y_std), calc_metrics(y_te, gs.predict(X_te), y_std)
    gs_cv = calc_metrics(y, cross_val_predict(gs.best_estimator_, X, y, cv=kf), y_all_std)
    rows.append(benchmark_row(task_label, M.TUNED_NAME, len(y_tr), len(y_te), gs_tr, gs_te, gs_cv))
    if gs_cv["MAE"] < best_cv_mae:
        best_cv_mae, best_name, best_pipe = gs_cv["MAE"], M.TUNED_NAME, gs.best_estimator_

    prep = M.make_preprocessor()
    Xtr_s, Xte_s = prep.fit_transform(X_tr), prep.transform(X_te)
    gbr = M.loss_curve_model(seed).fit(Xtr_s, y_tr)
    tr_curve = [mean_squared_error(y_tr / y_std, yp / y_std) for yp in gbr.staged_predict(Xtr_s)]
    te_curve = [mean_squared_error(y_te / y_std, yp / y_std) for yp in gbr.staged_predict(Xte_s)]

    prod_pipe = clone(best_pipe).fit(X, y)
    return {
        "report": pd.DataFrame(rows), "winner": best_name, "split_pipeline": best_pipe, "prod_pipeline": prod_pipe,
        "X_train": X_tr, "X_test": X_te, "y_train": y_tr, "y_test": y_te,
        "train_curve": tr_curve, "test_curve": te_curve,
    }


def train(cfg: dict, blocks: pd.DataFrame | None = None) -> dict:
    """Train all 3 real-world models and save bundle, benchmarks & diagnostics."""
    blocks = dataio.load_blocks(cfg) if blocks is None else blocks
    pod_df, yield_df = build_worldveg_datasets(cfg)
    dnty_early_df = blocks.dropna(subset=[EARLY_TARGET]).reset_index(drop=True)

    m_pod = _train_benchmark_task(
        pod_df, M.POD_WEIGHT_FEATURES, "fruitweight", f"Model 1: Pod Weight g (WorldVeg N={len(pod_df)})", cfg
    )
    m_early = _train_benchmark_task(
        dnty_early_df, M.EARLY_FRUIT_FEATURES, EARLY_TARGET, f"Model 2: Early -> Fruits/Plant (DNTY+NASA N={len(dnty_early_df)})", cfg
    )
    m_yield = _train_benchmark_task(
        yield_df, M.REAL_YIELD_FEATURES, "yield_kg_ha", f"Model 3: Harvest Yield kg/ha (WorldVeg N={len(yield_df)})",
        cfg, stratify_col=yield_df["stress_level"],
    )

    benchmark = pd.concat([m_pod["report"], m_early["report"], m_yield["report"]], ignore_index=True)

    hot_ctrl = yield_df.loc[
        (yield_df["stress_level"] == 0) & (yield_df["fruitlength"].between(4.5, 9.5)) & (yield_df["fruitwidth"].between(0.7, 1.8))
    ]
    dnty_med_60 = float(dnty_early_df[EARLY_TARGET].median())
    wv_med_total = float(hot_ctrl["fruitno"].median()) if not hot_ctrl.empty else 88.0
    seasonal_flush_ratio = float(np.clip(wv_med_total / max(dnty_med_60, 1.0), 2.2, 3.6))

    bundle = {
        "farm_coordinates": (cfg["farm"]["lat"], cfg["farm"]["lon"]),
        "pod_weight_winner": m_pod["winner"], "pod_weight_features": M.POD_WEIGHT_FEATURES, "pod_weight_pipeline": m_pod["prod_pipeline"],
        "early_fruit_winner": m_early["winner"], "early_fruit_features": M.EARLY_FRUIT_FEATURES, "early_fruit_pipeline": m_early["prod_pipeline"],
        "yield_winner": m_yield["winner"], "yield_features": M.REAL_YIELD_FEATURES, "yield_pipeline": m_yield["prod_pipeline"],
        "seasonal_flush_ratio": seasonal_flush_ratio,
    }
    diagnostics = {"pod_weight": m_pod, "early_fruit": m_early, "real_yield": m_yield}

    joblib.dump(bundle, project_path(cfg["model"]["bundle_path"], make_parent=True))
    joblib.dump(diagnostics, project_path(cfg["results"]["diagnostics"], make_parent=True))
    dataio.save_table(benchmark, cfg["results"]["benchmarks"])

    print(f"[Train] Model 1 (Pod Weight g):  {m_pod['winner']}")
    print(f"[Train] Model 2 (Fruits/Plant):  {m_early['winner']}")
    print(f"[Train] Model 3 (Real Yield kg): {m_yield['winner']} | Flush Ratio = {seasonal_flush_ratio:.2f}x")
    print(f"[Train] Saved model bundle -> {cfg['model']['bundle_path']}")
    return {"bundle": bundle, "benchmark": benchmark, "diagnostics": diagnostics}


if __name__ == "__main__":
    train(load_config())
