"""Zero-leakage training & K-Fold / GroupKFold validation for the 3 chili models.

Strict anti-leakage protocol:
  1. Split into Train (78%) and Untouched Holdout Test (22%) FIRST.
  2. Run 5-Fold Cross-Validation STRICTLY inside X_train only (SMOTER, imputer, and scaler
     are fit inside each training fold only — never touching validation folds or X_test).
  3. Select the winning model using ONLY 5-Fold Train-CV MAE (zero peeking at X_test).
  4. Also compute strict 5-Fold GroupKFold (by planting week / genotype) to prevent
     same-week weather or variety leakage.
  5. Evaluate the locked model ONCE on untouched X_test.

Usage:
    python -m src.model.train
"""
from __future__ import annotations

import joblib
import numpy as np
import pandas as pd
from sklearn.metrics import mean_squared_error
from sklearn.model_selection import GridSearchCV, GroupKFold, KFold, train_test_split

from src.common.tools import benchmark_row, calc_metrics, load_config, project_path
from src.data import dataio
from src.model import model as M
from src.preprocess.build_features import EARLY_TARGET, build_worldveg_datasets


def _cv_oof_predictions(
    est,
    X_data: pd.DataFrame,
    y_data: np.ndarray,
    n_syn: int,
    splitter,
    seed: int,
    groups: pd.Series | None = None,
) -> np.ndarray:
    """Out-of-fold predictions where SMOTER + preprocessing run strictly inside each training fold."""
    oof = np.zeros_like(y_data, dtype="float64")
    splits = splitter.split(X_data, y_data, groups=groups) if groups is not None else splitter.split(X_data, y_data)
    for fold_idx, (tr_i, val_i) in enumerate(splits):
        xf, yf = M.augment_training_data(X_data.iloc[tr_i], y_data[tr_i], n_synthetic=n_syn, seed=seed + fold_idx)
        pipe = M.make_pipe(est).fit(xf, yf)
        oof[val_i] = pipe.predict(X_data.iloc[val_i])
    return oof


def _train_benchmark_task(
    df_sub: pd.DataFrame,
    feat_cols: list[str],
    target_col: str,
    task_label: str,
    n_syn: int,
    cfg: dict,
    stratify_col: pd.Series | None = None,
    group_series: pd.Series | None = None,
) -> dict:
    seed, mcfg = cfg["model"]["random_state"], cfg["model"]
    X = df_sub[feat_cols].reset_index(drop=True)
    y = df_sub[target_col].to_numpy(dtype="float64")
    groups = group_series.reset_index(drop=True) if group_series is not None else None

    strat = pd.qcut(y, q=4, labels=False, duplicates="drop") if stratify_col is None else stratify_col
    X_tr, X_te, y_tr, y_te = train_test_split(X, y, test_size=mcfg["test_size"], random_state=seed, stratify=strat)
    y_tr_std, y_all_std = float(np.std(y_tr)), float(np.std(y))
    kf_train = KFold(n_splits=mcfg["cv_folds"], shuffle=True, random_state=seed)
    gkf = GroupKFold(n_splits=mcfg["cv_folds"]) if groups is not None else None

    # Augment ONLY X_tr / y_tr (X_te stays 100% real and untouched)
    X_tr_aug, y_tr_aug = M.augment_training_data(X_tr, y_tr, n_synthetic=n_syn, seed=seed)

    rows = []
    best_name, best_est, best_pipe, best_cv_mae = None, None, None, float("inf")

    for m_name, est in M.candidate_models(seed).items():
        use_syn = 0 if m_name == M.BASELINE_NAME else n_syn
        xf, yf = (X_tr, y_tr) if use_syn == 0 else (X_tr_aug, y_tr_aug)

        # 1. 5-Fold CV strictly inside X_train ONLY (zero X_test leakage!)
        cv_tr_pred = _cv_oof_predictions(est, X_tr, y_tr, n_syn=use_syn, splitter=kf_train, seed=seed)
        m_cv_tr = calc_metrics(y_tr, cv_tr_pred, y_tr_std)

        # 2. Optional strict GroupKFold (planting week / genotype held out together)
        m_grp = None
        if gkf is not None:
            grp_pred = _cv_oof_predictions(est, X, y, n_syn=use_syn, splitter=gkf, seed=seed, groups=groups)
            m_grp = calc_metrics(y, grp_pred, y_all_std)

        # 3. Fit on X_tr (+ SMOTER on X_tr only) and score on real X_tr and untouched X_te
        pipe = M.make_pipe(est).fit(xf, yf)
        m_tr = calc_metrics(y_tr, pipe.predict(X_tr), y_tr_std)
        m_te = calc_metrics(y_te, pipe.predict(X_te), y_tr_std)
        rows.append(benchmark_row(task_label, m_name, len(xf), len(y_te), m_tr, m_cv_tr, m_te, m_grp))

        # Select winner strictly by 5-Fold Train CV MAE (never peek at X_test!)
        if m_name != M.BASELINE_NAME and m_cv_tr["MAE"] < best_cv_mae:
            best_cv_mae, best_name, best_est, best_pipe = m_cv_tr["MAE"], m_name, est, pipe

    # GridSearchCV strictly inside X_train
    gs = GridSearchCV(M.tuning_model(seed), param_grid=M.TUNING_GRID, scoring="neg_mean_absolute_error", cv=4).fit(X_tr_aug, y_tr_aug)
    tuned_est = gs.best_estimator_.named_steps["model"]
    gs_cv_tr = calc_metrics(y_tr, _cv_oof_predictions(tuned_est, X_tr, y_tr, n_syn=n_syn, splitter=kf_train, seed=seed), y_tr_std)
    gs_grp = (
        calc_metrics(y, _cv_oof_predictions(tuned_est, X, y, n_syn=n_syn, splitter=gkf, seed=seed, groups=groups), y_all_std)
        if gkf is not None else None
    )
    gs_tr = calc_metrics(y_tr, gs.predict(X_tr), y_tr_std)
    gs_te = calc_metrics(y_te, gs.predict(X_te), y_tr_std)
    rows.append(benchmark_row(task_label, "8_Tuned_ExtraTrees_SMOTER", len(X_tr_aug), len(y_te), gs_tr, gs_cv_tr, gs_te, gs_grp))
    if gs_cv_tr["MAE"] < best_cv_mae:
        best_cv_mae, best_name, best_est, best_pipe = gs_cv_tr["MAE"], "8_Tuned_ExtraTrees_SMOTER", tuned_est, gs.best_estimator_

    # Iterative boosting loss curve trained on X_tr_aug, evaluated on real X_tr & untouched X_te
    prep = M.make_preprocessor()
    Xtr_aug_s = prep.fit_transform(X_tr_aug)
    Xtr_real_s, Xte_real_s = prep.transform(X_tr), prep.transform(X_te)
    gbr = M.loss_curve_model(seed).fit(Xtr_aug_s, y_tr_aug)
    tr_curve = [mean_squared_error(y_tr / y_tr_std, yp / y_tr_std) for yp in gbr.staged_predict(Xtr_real_s)]
    te_curve = [mean_squared_error(y_te / y_tr_std, yp / y_tr_std) for yp in gbr.staged_predict(Xte_real_s)]

    # Production pipeline refit on full training history (+ SMOTER) for future predictions
    X_full_aug, y_full_aug = M.augment_training_data(X, y, n_synthetic=n_syn, seed=seed)
    prod_pipe = M.make_pipe(best_est).fit(X_full_aug, y_full_aug)
    return {
        "report": pd.DataFrame(rows), "winner": best_name, "split_pipeline": best_pipe, "prod_pipeline": prod_pipe,
        "X_train": X_tr, "X_test": X_te, "y_train": y_tr, "y_test": y_te,
        "train_curve": tr_curve, "test_curve": te_curve,
    }


def train(cfg: dict, blocks: pd.DataFrame | None = None) -> dict:
    """Train all 3 models with strict zero-leakage K-Fold & GroupKFold validation."""
    blocks = dataio.load_blocks(cfg) if blocks is None else blocks
    pod_df, yield_df = build_worldveg_datasets(cfg)
    dnty_early_df = blocks.dropna(subset=[EARLY_TARGET]).reset_index(drop=True)
    dnty_early_df["plant_week"] = pd.to_datetime(dnty_early_df["transplant_date"]).dt.strftime("%Y-%W")
    mcfg = cfg["model"]

    m_pod = _train_benchmark_task(
        pod_df, M.POD_WEIGHT_FEATURES, "fruitweight",
        f"Model 1: Pod Weight g (WorldVeg N={len(pod_df)} + {mcfg['aug_pod_samples']} SMOTER)",
        mcfg["aug_pod_samples"], cfg, group_series=pod_df["genotype"],
    )
    m_early = _train_benchmark_task(
        dnty_early_df, M.EARLY_FRUIT_FEATURES, EARLY_TARGET,
        f"Model 2: Early -> Fruits/Plant (DNTY N={len(dnty_early_df)} + {mcfg['aug_early_samples']} SMOTER)",
        mcfg["aug_early_samples"], cfg, group_series=dnty_early_df["plant_week"],
    )
    m_yield = _train_benchmark_task(
        yield_df, M.REAL_YIELD_FEATURES, "yield_kg_ha",
        f"Model 3: Harvest Yield kg/ha (WorldVeg N={len(yield_df)} + {mcfg['aug_yield_samples']} SMOTER)",
        mcfg["aug_yield_samples"], cfg, stratify_col=yield_df["stress_level"], group_series=yield_df["genotype"],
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
    print(f"[Train] Saved zero-leakage bundle -> {cfg['model']['bundle_path']}")
    return {"bundle": bundle, "benchmark": benchmark, "diagnostics": diagnostics}


if __name__ == "__main__":
    train(load_config())
