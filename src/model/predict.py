"""Generate chili yield predictions & save frozen forecasts for future real-harvest comparison.

Usage:
    python -m src.model.predict                         # score all Damnak Troyoeung blocks -> results/predictions.csv
    python -m src.model.predict --input path/to/new.csv # score any new DNTY sheet
    python -m src.model.predict --json '{"planting_date": "2026-08-15", "area_hectares": 1.0, "plant_survival_percent": 95}'
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import pandas as pd

from src.common.tools import load_config, project_path
from src.data import dataio
from src.preprocess.build_features import build_block_dataset, extract_nasa_windows


def load_bundle(cfg: dict) -> dict:
    return joblib.load(project_path(cfg["model"]["bundle_path"]))


def _weather_stress_index(rain_30_60: float, wet_30_60: float, warm_nights_30_60: float) -> float:
    score = 0.0
    if pd.notna(warm_nights_30_60):
        score += float(np.clip((warm_nights_30_60 - 8.0) / 14.0, 0.0, 1.0)) * 0.65
    if pd.notna(rain_30_60) and rain_30_60 > 260.0:
        score += float(np.clip((rain_30_60 - 260.0) / 250.0, 0.0, 1.0)) * 0.45
    if pd.notna(wet_30_60) and wet_30_60 > 0.72:
        score += float(np.clip((wet_30_60 - 0.72) / 0.16, 0.0, 1.0)) * 0.35
    return float(np.clip(score, 0.0, 1.6))


def predict_blocks_df(df: pd.DataFrame, bundle: dict, nasa_daily: pd.DataFrame, cfg: dict) -> pd.DataFrame:
    """Predict pod weight, fruit set, full-season yield (kg/ha & total kg), and harvest dates."""
    agro = cfg["agronomy"]
    out = df.copy()

    fl = out["fruit_length_75dat_cm"].fillna(6.2) if "fruit_length_75dat_cm" in out.columns else pd.Series(6.2, index=out.index)
    fd = out["fruit_diameter_75dat_cm"].fillna(1.02) if "fruit_diameter_75dat_cm" in out.columns else pd.Series(1.02, index=out.index)
    pod_vol = np.pi * (fd / 2.0) ** 2 * fl

    X_pod = pd.DataFrame({"fruitlength": fl, "fruitwidth": fd, "pod_vol_cm3": pod_vol})
    out["estimated_pod_weight_g"] = np.clip(bundle["pod_weight_pipeline"].predict(X_pod), 1.5, 18.0).round(2)

    pred_f60 = np.clip(bundle["early_fruit_pipeline"].predict(out[bundle["early_fruit_features"]]), 4.0, 75.0)
    out["fruit_count_source"] = np.where(out["fruits_60dat_per_plant"].notna(), "actual_60dat", "predicted_early_ml")
    out["estimated_fruits_per_plant"] = out["fruits_60dat_per_plant"].fillna(pd.Series(pred_f60, index=out.index)).round(2)

    stress = np.array([
        _weather_stress_index(r.get("nasa_rain_mm_30_60d", np.nan), r.get("nasa_soil_wetness_30_60d", np.nan), r.get("nasa_warm_nights_30_60d", np.nan))
        for _, r in out.iterrows()
    ])
    flush_ratio = float(bundle.get("seasonal_flush_ratio", 2.8))
    season_fruits = out["estimated_fruits_per_plant"] * flush_ratio * (1.0 - 0.12 * stress)

    X_yield = pd.DataFrame({
        "stress_level": stress,
        "fruitno": season_fruits,
        "fruitlength": fl,
        "fruitwidth": fd,
        "pod_vol_cm3": pod_vol,
        "total_fruit_vol_cm3": season_fruits * pod_vol,
        "DATmaturity": 75.0,
    })
    base_yield = np.clip(bundle["yield_pipeline"].predict(X_yield), 1200.0, 32000.0)
    density_scale = np.clip(out["live_plants_per_ha"] / float(agro["worldveg_ref_plants_per_ha"]), 0.45, 1.75)

    out["prediction_date"] = cfg["farm"]["as_of_date"]
    out["weather_stress_score"] = np.round(stress, 2)
    out["predicted_yield_kg_per_ha"] = np.round(base_yield * density_scale, 1)
    out["predicted_total_yield_kg"] = np.round(out["predicted_yield_kg_per_ha"] * out["planted_area_ha"], 1)

    # Thermal-GDD first harvest date & next 7-day volume
    nasa_idx = nasa_daily.set_index("date").sort_index()
    as_of = pd.Timestamp(cfg["farm"]["as_of_date"])
    pick_dates, next7_gross, next7_mkt = [], [], []
    for _, r in out.iterrows():
        tdt = pd.Timestamp(r["transplant_date"])
        cum_gdd = float(nasa_idx.loc[tdt:as_of, "daily_capped_gdd"].sum()) if tdt <= as_of else 0.0
        rem_gdd = max(0.0, agro["first_pick_gdd"] - cum_gdd)
        est_pick = as_of + pd.Timedelta(days=int(np.ceil(rem_gdd / agro["forecast_gdd_per_day"]))) if rem_gdd > 0 else (tdt + pd.Timedelta(days=75))
        pick_dates.append(est_pick.strftime("%Y-%m-%d"))

        age = int((as_of - tdt).days)
        if 72 <= age <= 150:
            rip = float(r["ripening_share_75plus"]) if ("ripening_share_75plus" in r and pd.notna(r["ripening_share_75plus"])) else 0.22
            f_7d = float(r["estimated_fruits_per_plant"]) * rip
            g7 = (float(r["live_plants_block"]) * f_7d * float(r["estimated_pod_weight_g"])) / 1000.0
            m7 = g7 * float(r["marketable_fraction_est"])
        else:
            g7 = m7 = 0.0
        next7_gross.append(round(g7, 1))
        next7_mkt.append(round(m7, 1))

    out["estimated_first_harvest_date"] = pick_dates
    out["next_7d_gross_harvest_kg"] = next7_gross
    out["next_7d_marketable_harvest_kg"] = next7_mkt
    return out


def build_zone_summary(scored: pd.DataFrame) -> pd.DataFrame:
    zs = (
        scored.groupby("zone_id", as_index=False)
        .agg(
            active_blocks=("batch_id", "count"),
            planted_area_ha=("planted_area_ha", "sum"),
            live_plants=("live_plants_block", lambda s: int(round(s.sum()))),
            mean_survival_pct=("survival_7dat_pct", "mean"),
            next_7d_marketable_kg=("next_7d_marketable_harvest_kg", "sum"),
            predicted_total_yield_kg=("predicted_total_yield_kg", "sum"),
        )
        .sort_values("zone_id")
    )
    zs["predicted_yield_kg_per_ha"] = (zs["predicted_total_yield_kg"] / zs["planted_area_ha"]).round(1)
    zs["mean_survival_pct"] = zs["mean_survival_pct"].round(1)
    zs["planted_area_ha"] = zs["planted_area_ha"].round(2)
    zs["next_7d_marketable_kg"] = zs["next_7d_marketable_kg"].round(1)
    zs["predicted_total_yield_kg"] = zs["predicted_total_yield_kg"].round(1)

    tot_area = float(zs["planted_area_ha"].sum())
    tot_kg = float(zs["predicted_total_yield_kg"].sum())
    total = pd.DataFrame([{
        "zone_id": "FARM_TOTAL",
        "active_blocks": int(zs["active_blocks"].sum()),
        "planted_area_ha": round(tot_area, 2),
        "live_plants": int(zs["live_plants"].sum()),
        "mean_survival_pct": round(float(scored["survival_7dat_pct"].mean()), 1),
        "next_7d_marketable_kg": round(float(zs["next_7d_marketable_kg"].sum()), 1),
        "predicted_total_yield_kg": round(tot_kg, 1),
        "predicted_yield_kg_per_ha": round(tot_kg / tot_area, 1),
    }])
    return pd.concat([zs, total], ignore_index=True)


def _create_actual_harvest_template_if_missing(scored: pd.DataFrame, cfg: dict) -> None:
    """Create a blank actual-harvest logging sheet once so farm teams can fill real yields on harvest day."""
    tpl_path = project_path(cfg["data"]["actual_harvest_input"], make_parent=True)
    if tpl_path.exists():
        return
    tpl = scored[["batch_id", "zone_id", "block_id", "transplant_date", "planted_area_ha", "estimated_first_harvest_date", "predicted_total_yield_kg"]].copy()
    tpl["transplant_date"] = pd.to_datetime(tpl["transplant_date"]).dt.strftime("%Y-%m-%d")
    tpl["actual_harvest_date"] = ""
    tpl["actual_gross_kg"] = ""
    tpl["actual_marketable_kg"] = ""
    tpl["sample_fruit_weight_g"] = ""
    tpl.to_csv(tpl_path, index=False)
    print(f"[Predict] Created blank future harvest log sheet -> {cfg['data']['actual_harvest_input']}")


def predict_single_block(
    payload: dict[str, Any],
    cfg: dict | None = None,
    nasa_daily: pd.DataFrame | None = None,
    bundle: dict | None = None,
) -> dict[str, Any]:
    """Simple plain-English single-block prediction from a Python dict / JSON payload."""
    cfg = load_config() if cfg is None else cfg
    agro = cfg["agronomy"]
    nasa_daily = dataio.load_nasa_power(cfg) if nasa_daily is None else nasa_daily
    bundle = load_bundle(cfg) if bundle is None else bundle

    def _opt(*keys: str, default: float = np.nan) -> float:
        for k in keys:
            v = payload.get(k)
            if v is not None and v != "":
                return float(v)
        return default

    t_dt = pd.to_datetime(payload.get("planting_date") or payload.get("transplant_date") or cfg["farm"]["as_of_date"])
    area_ha = _opt("area_hectares", "planted_area_ha", default=float(agro["block_area_ha"]))
    plants_ha = _opt("plants_per_hectare", "plants_per_ha", default=float(agro["plants_per_ha"]))
    surv = float(np.clip(_opt("plant_survival_percent", "survival_7dat_pct", default=90.0), 10.0, 100.0))
    live_ha = (surv / 100.0) * plants_ha

    climate = extract_nasa_windows(t_dt, nasa_daily.set_index("date").sort_index(), agro["warm_night_tmin_c"])
    ttt = _opt("good_fruit_shape_percent", "true_to_type_pct", default=78.0)
    row = pd.DataFrame([{
        "batch_id": str(payload.get("block_name") or payload.get("batch_id") or "SINGLE_BLOCK"),
        "zone_id": str(payload.get("zone_id") or "Z01"),
        "block_id": str(payload.get("block_name") or "CUSTOM"),
        "transplant_date": t_dt,
        "planted_area_ha": area_ha,
        "survival_7dat_pct": surv,
        "live_plants_per_ha": live_ha,
        "live_plants_block": live_ha * area_ha,
        "vigor_30dat_mean": _opt("plant_vigor_score", "vigor_30dat_mean"),
        "canopy_30dat_cm": _opt("canopy_width_cm", "canopy_30dat_cm"),
        "height_30dat_cm": _opt("plant_height_cm", "height_30dat_cm"),
        "fruits_60dat_per_plant": _opt("fruits_per_plant", "fruits_60dat_per_plant"),
        "fruit_length_75dat_cm": _opt("fruit_length_cm", "fruit_length_75dat_cm"),
        "fruit_diameter_75dat_cm": _opt("fruit_diameter_cm", "fruit_diameter_75dat_cm"),
        "ripening_share_75plus": _opt("ripe_fruit_ratio", "ripening_share_75plus"),
        "marketable_fraction_est": float(np.clip(0.60 + 0.32 * (ttt / 100.0), 0.65, 0.92)),
        **climate,
    }])
    r = predict_blocks_df(row, bundle, nasa_daily, cfg).iloc[0]
    return {
        "block_name": str(r["batch_id"]),
        "planting_date": t_dt.strftime("%Y-%m-%d"),
        "area_hectares": round(area_ha, 2),
        "live_plants": int(round(live_ha * area_ha)),
        "fruit_count_source": str(r["fruit_count_source"]),
        "estimated_fruits_per_plant": float(r["estimated_fruits_per_plant"]),
        "estimated_pod_weight_g": float(r["estimated_pod_weight_g"]),
        "predicted_yield_kg_per_hectare": float(r["predicted_yield_kg_per_ha"]),
        "predicted_total_yield_kg": float(r["predicted_total_yield_kg"]),
        "estimated_first_harvest_date": str(r["estimated_first_harvest_date"]),
        "next_7d_marketable_harvest_kg": float(r["next_7d_marketable_harvest_kg"]),
    }


def predict(cfg: dict, blocks: pd.DataFrame | None = None, nasa_daily: pd.DataFrame | None = None,
            bundle: dict | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Predict all blocks, freeze results/predictions.csv, build zone summary, and ensure harvest sheet exists."""
    blocks = dataio.load_blocks(cfg) if blocks is None else blocks
    nasa_daily = dataio.load_nasa_power(cfg) if nasa_daily is None else nasa_daily
    bundle = load_bundle(cfg) if bundle is None else bundle

    scored = predict_blocks_df(blocks, bundle, nasa_daily, cfg)
    zones = build_zone_summary(scored)
    dataio.save_table(scored, cfg["results"]["predictions"])
    dataio.save_table(zones, cfg["results"]["zone_summary"])
    _create_actual_harvest_template_if_missing(scored, cfg)
    print(f"[Predict] Scored {len(scored)} blocks -> {cfg['results']['predictions']}")
    print(f"[Predict] Zone rollup -> {cfg['results']['zone_summary']}")
    return scored, zones


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--input", help="New DNTY CSV/XLSX sheet to score")
    parser.add_argument("--json", dest="json_payload", help="JSON string for single-block prediction")
    args = parser.parse_args()
    config = load_config()
    if args.json_payload:
        print(json.dumps(predict_single_block(json.loads(args.json_payload), config), indent=2))
    elif args.input:
        nasa = dataio.load_nasa_power(config)
        df_new, _ = build_block_dataset(Path(args.input), nasa, config)
        scored_new = predict_blocks_df(df_new, load_bundle(config), nasa, config)
        out_p = project_path(f"results/{Path(args.input).stem}_predictions.csv", make_parent=True)
        scored_new.to_csv(out_p, index=False)
        print(f"[Predict] Scored {len(scored_new)} blocks -> {out_p}")
    else:
        predict(config)
