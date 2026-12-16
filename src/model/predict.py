"""Score blocks with the saved model bundle (chained Stage 1 -> Stage 2) + Engine A 7-day forecast.

Usage:
    python -m src.model.predict                         # score the processed training sheet
    python -m src.model.predict --input path/to/new.xlsx  # score any new DNTY CSV/XLSX test sheet
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from src.common.tools import load_config, project_path
from src.data import dataio
from src.evaluate.metrics import calc_metrics
from src.preprocess.build_features import WEIGHED_TARGET, build_block_dataset


def load_bundle(cfg: dict) -> dict:
    return joblib.load(project_path(cfg["model"]["bundle_path"]))


def engine_a_forecast(scored: pd.DataFrame, nasa_daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Next 7-day harvest volume + NASA POWER thermal-GDD first-pick date for every block."""
    agro = cfg["agronomy"]
    nasa_idx = nasa_daily.set_index("date").sort_index()
    as_of = pd.Timestamp(cfg["farm"]["as_of_date"])
    g7_list, m7_list, pick_dt_list = [], [], []

    for _, r in scored.iterrows():
        tdt = r["transplant_date"]
        cum_gdd = float(nasa_idx.loc[tdt:as_of, "daily_capped_gdd"].sum()) if tdt <= as_of else 0.0
        rem_gdd = max(0.0, agro["first_pick_gdd"] - cum_gdd)
        if rem_gdd > 0:
            est_first_pick = as_of + pd.Timedelta(days=int(np.ceil(rem_gdd / agro["forecast_gdd_per_day"])))
        else:
            est_first_pick = tdt + pd.Timedelta(days=75)
        pick_dt_list.append(est_first_pick.strftime("%Y-%m-%d"))

        age = int((as_of - tdt).days)
        if 72 <= age <= 145:
            rip = float(r["ripening_share_75plus"]) if pd.notna(r["ripening_share_75plus"]) else 0.20
            f_7d = float(r["predicted_or_actual_fruits_60dat_per_plant"]) * rip
            wt_g = float(r["estimated_pod_weight_g"]) if pd.notna(r["estimated_pod_weight_g"]) else 9.5
            g7 = (float(r["live_plants_block"]) * f_7d * wt_g) / 1000.0
            m7 = g7 * float(r["marketable_fraction_est"])
        else:
            g7 = m7 = 0.0
        g7_list.append(round(g7, 1))
        m7_list.append(round(m7, 1))

    scored["nasa_predicted_first_pick_date"] = pick_dt_list
    scored["engine_a_next_7d_gross_kg"] = g7_list
    scored["engine_a_next_7d_marketable_kg"] = m7_list
    return scored


def score_blocks(df_blocks: pd.DataFrame, bundle: dict, nasa_daily: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, dict]:
    """Chained ML inference + Engine A forecast + real-test metrics if Stage 8 weights exist."""
    scored = df_blocks.copy()

    # Stage 1: predict 60 DAT fruits/plant for pre-fruiting blocks (<60 DAT)
    pred_f60_ha = np.clip(bundle["stage1_pipeline"].predict(scored[bundle["stage1_features"]]), 0.0, None)
    scored["predicted_or_actual_fruits_60dat_per_plant"] = scored["fruits_60dat_per_plant"].fillna(
        pred_f60_ha / np.maximum(scored["live_plants_per_ha"], 1.0)
    )

    # Stage 2: actual 60 DAT fruit count when available, else the Stage 1 prediction
    X_s2 = scored[bundle["stage2_features"]].copy()
    X_s2["fruits_60dat_per_plant"] = scored["predicted_or_actual_fruits_60dat_per_plant"]
    scored["ml_predicted_yield_kg_per_ha"] = np.clip(bundle["stage2_pipeline"].predict(X_s2), 0.0, None).round(1)
    scored["ml_predicted_yield_kg"] = (scored["ml_predicted_yield_kg_per_ha"] * scored["planted_area_ha"]).round(1)

    scored = engine_a_forecast(scored, nasa_daily, cfg)

    # Real-test accuracy & loss once Stage 8 weighed harvest kg is entered
    test_eval = {}
    if scored[WEIGHED_TARGET].notna().any():
        sub = scored.dropna(subset=[WEIGHED_TARGET])
        yt, yp = sub[WEIGHED_TARGET].to_numpy(), sub["ml_predicted_yield_kg_per_ha"].to_numpy()
        test_eval = calc_metrics(yt, yp, max(float(np.std(yt)), 1.0))
        test_eval["Evaluated_Blocks_With_Stage8_Weights"] = len(sub)
    return scored, test_eval


def evaluate_on_real_test_dataset(test_sheet_path: str | Path, cfg: dict | None = None) -> pd.DataFrame:
    """Plug-and-play entry point: score any new DNTY test Excel/CSV file with the saved bundle."""
    cfg = load_config() if cfg is None else cfg
    nasa = dataio.load_nasa_power(cfg)
    df_new, _ = build_block_dataset(Path(test_sheet_path), nasa, cfg)
    scored, metrics = score_blocks(df_new, load_bundle(cfg), nasa, cfg)
    if metrics:
        print("=== REAL STAGE-8 WEIGHED TEST ACCURACY & LOSS ===", metrics)
    else:
        print(f"[Scored {len(scored)} blocks] Stage 8 weighed kg column is blank; returning live ML yield projections.")
    return scored


def predict(cfg: dict, blocks: pd.DataFrame | None = None, nasa_daily: pd.DataFrame | None = None,
            bundle: dict | None = None) -> tuple[pd.DataFrame, dict]:
    """Score the processed block table and save predictions (+ Stage 8 metrics if available)."""
    blocks = dataio.load_blocks(cfg) if blocks is None else blocks
    nasa_daily = dataio.load_nasa_power(cfg) if nasa_daily is None else nasa_daily
    bundle = load_bundle(cfg) if bundle is None else bundle

    scored, stage8_eval = score_blocks(blocks, bundle, nasa_daily, cfg)
    dataio.save_table(scored, cfg["results"]["predictions"])
    project_path(cfg["results"]["stage8_eval"], make_parent=True).write_text(json.dumps(stage8_eval, indent=2), encoding="utf-8")
    print(f"[Predict] Scored {len(scored)} blocks -> {cfg['results']['predictions']}")
    return scored, stage8_eval


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", help="New DNTY CSV/XLSX sheet to score with the saved model bundle")
    args = parser.parse_args()
    config = load_config()
    if args.input:
        out = evaluate_on_real_test_dataset(args.input, config)
        out_path = project_path(f"results/{Path(args.input).stem}_predictions.csv", make_parent=True)
        out.to_csv(out_path, index=False)
        print(f"Saved -> {out_path}")
    else:
        predict(config)
