"""Evaluate model predictions against REAL harvested yields (future harvest comparison).

Workflow:
  1. `predict.py` saves frozen predictions to `results/predictions.csv` and creates `data/processed/actual_harvest_input.csv`.
  2. When real harvest weights arrive on the planned future date, enter `actual_marketable_kg` in
     `data/processed/actual_harvest_input.csv` (or pass an updated DNTY Stage 8 CSV/XLSX via `--actuals`).
  3. Run `python -m src.evaluate.evaluate` to compute real-world Accuracy (%), R2, MAE, RMSE & Bias!

Usage:
    python -m src.evaluate.evaluate
    python -m src.evaluate.evaluate --actuals path/to/harvested_sheet.csv
"""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from src.common.tools import calc_metrics, load_config, project_path, save_json
from src.data import dataio
from src.preprocess.build_features import WEIGHED_TARGET, build_block_dataset


def _load_actual_harvests(actuals_path: Path, cfg: dict) -> pd.DataFrame:
    """Load real harvested yields from either the simple actual_harvest_input.csv OR an updated DNTY Stage 8 sheet."""
    if not actuals_path.exists():
        return pd.DataFrame(columns=["batch_id", "actual_harvest_date", "actual_marketable_kg", "actual_yield_kg_per_ha"])

    if actuals_path.suffix.lower() == ".csv":
        probe = pd.read_csv(actuals_path, nrows=3)
        if "actual_marketable_kg" in probe.columns:
            df = pd.read_csv(actuals_path, dtype={"batch_id": str})
            df["actual_marketable_kg"] = pd.to_numeric(df["actual_marketable_kg"], errors="coerce")
            df["planted_area_ha"] = pd.to_numeric(df["planted_area_ha"], errors="coerce").fillna(cfg["agronomy"]["block_area_ha"])
            df = df.loc[df["actual_marketable_kg"].notna() & (df["actual_marketable_kg"] > 0)].copy()
            df["actual_yield_kg_per_ha"] = (df["actual_marketable_kg"] / df["planted_area_ha"]).round(1)
            return df[["batch_id", "actual_harvest_date", "actual_marketable_kg", "actual_yield_kg_per_ha"]]

    # Otherwise parse as an updated DNTY wide Excel/CSV sheet with Stage 8 weights filled
    nasa = dataio.load_nasa_power(cfg)
    blocks_new, _ = build_block_dataset(actuals_path, nasa, cfg)
    sub = blocks_new.loc[blocks_new[WEIGHED_TARGET].notna()].copy()
    sub["actual_marketable_kg"] = (sub[WEIGHED_TARGET] * sub["planted_area_ha"]).round(1)
    sub["actual_yield_kg_per_ha"] = sub[WEIGHED_TARGET]
    sub["actual_harvest_date"] = ""
    return sub[["batch_id", "actual_harvest_date", "actual_marketable_kg", "actual_yield_kg_per_ha"]]


def evaluate(cfg: dict, actuals_path: str | Path | None = None) -> dict:
    """Compare frozen predictions (`results/predictions.csv`) against real future harvest data."""
    preds_path = project_path(cfg["results"]["predictions"])
    if not preds_path.exists():
        raise FileNotFoundError("No frozen predictions found. Run `python -m src.model.predict` first.")
    preds = pd.read_csv(preds_path, dtype={"batch_id": str, "zone_id": str, "block_id": str})

    act_file = Path(actuals_path) if actuals_path else project_path(cfg["data"]["actual_harvest_input"])
    actuals = _load_actual_harvests(act_file, cfg)

    bench_path = project_path(cfg["results"]["benchmarks"])
    bench_df = pd.read_csv(bench_path) if bench_path.exists() else pd.DataFrame()

    merged = preds.merge(actuals, on="batch_id", how="inner")
    if merged.empty:
        # Pending real harvest: summarize upcoming harvest schedule + offline validation benchmarks
        schedule = (
            preds.assign(harvest_month=pd.to_datetime(preds["estimated_first_harvest_date"]).dt.strftime("%Y-%m"))
            .groupby("harvest_month", as_index=False)
            .agg(blocks=("batch_id", "count"), predicted_total_yield_kg=("predicted_total_yield_kg", "sum"))
            .sort_values("harvest_month")
        )
        summary = {
            "status": "PENDING_FUTURE_HARVEST",
            "frozen_blocks_predicted": int(len(preds)),
            "harvested_blocks_evaluated": 0,
            "where_to_enter_real_yields": str(cfg["data"]["actual_harvest_input"]),
            "upcoming_harvest_schedule": schedule.to_dict(orient="records"),
        }
        save_json(summary, cfg["results"]["evaluation_summary"])
        print(f"[Evaluate] 0 real harvest rows entered yet in {cfg['data']['actual_harvest_input']}.")
        print(f"           Frozen predictions for {len(preds)} blocks are locked and ready for comparison!")
        print("           Upcoming planned harvest schedule:")
        print(schedule.to_string(index=False))
        return summary

    # Real Future Harvest Evaluation Metrics
    merged["error_kg_per_ha"] = (merged["predicted_yield_kg_per_ha"] - merged["actual_yield_kg_per_ha"]).round(1)
    merged["abs_error_kg_per_ha"] = merged["error_kg_per_ha"].abs().round(1)
    merged["error_pct"] = ((merged["error_kg_per_ha"] / merged["actual_yield_kg_per_ha"]) * 100.0).round(2)

    m_ha = calc_metrics(merged["actual_yield_kg_per_ha"].to_numpy(), merged["predicted_yield_kg_per_ha"].to_numpy())
    m_block = calc_metrics(
        merged["actual_marketable_kg"].to_numpy(),
        merged["predicted_total_yield_kg"].to_numpy(),
    )

    eval_cols = [
        "batch_id", "zone_id", "block_id", "planted_area_ha", "prediction_date", "actual_harvest_date",
        "predicted_yield_kg_per_ha", "actual_yield_kg_per_ha", "error_kg_per_ha", "error_pct",
        "predicted_total_yield_kg", "actual_marketable_kg",
    ]
    eval_df = merged[eval_cols].sort_values(["zone_id", "block_id"]).reset_index(drop=True)
    dataio.save_table(eval_df, cfg["results"]["evaluation_report"])

    summary = {
        "status": "EVALUATED_ON_REAL_HARVEST",
        "harvested_blocks_evaluated": int(len(eval_df)),
        "pending_blocks": int(len(preds) - len(eval_df)),
        "per_hectare_metrics": m_ha,
        "per_block_kg_metrics": m_block,
    }
    save_json(summary, cfg["results"]["evaluation_summary"])

    print(f"[Evaluate] Compared {len(eval_df)} harvested blocks against frozen predictions:")
    print(f"  - Accuracy (100 - WAPE): {m_ha['Accuracy_%']}%")
    print(f"  - R2 Score:              {m_ha['R2']}")
    print(f"  - MAE:                   {m_ha['MAE']} kg/ha  ({m_block['MAE']} kg/block)")
    print(f"  - RMSE:                  {m_ha['RMSE']} kg/ha")
    print(f"  - Mean Bias (Pred-Real): {m_ha['Bias_Pred_Minus_Actual']:+.1f} kg/ha")
    print(f"  - Saved detailed report -> {cfg['results']['evaluation_report']}")
    return summary


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--actuals", help="Optional path to CSV/XLSX containing actual harvested weights")
    args = parser.parse_args()
    evaluate(load_config(), actuals_path=args.actuals)
