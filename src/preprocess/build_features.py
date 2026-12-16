"""Clean the DNTY field sheet and engineer block-level features + yield targets.

Joins leak-free phenological NASA POWER windows (0-30 / 30-60 / 60-75 DAT) to every
planted block and computes the biometric (75 DAT) and weighed (Stage 8) yield targets.

Usage:
    python -m src.preprocess.build_features
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from src.common.tools import load_config, project_path
from src.data import dataio
from src.preprocess.cleaning import parse_date, safe_float, slice_numbers

STAGE1_TARGET = "fruits_60dat_per_ha"
BIOMETRIC_TARGET = "biometric_harvest_yield_kg_ha"
WEIGHED_TARGET = "actual_weighed_stage8_kg_ha"


def _read_sheet(path: Path) -> pd.DataFrame:
    if path.suffix.lower() in {".xlsx", ".xlsm", ".xls"}:
        return pd.read_excel(path, header=None)
    return pd.read_csv(path, header=None, low_memory=False)


def _window_mean(w: pd.DataFrame, col: str) -> float:
    return float(w[col].mean()) if not w.empty else np.nan


def _window_sum(w: pd.DataFrame, col: str) -> float:
    return float(w[col].sum()) if not w.empty else np.nan


def _r(v: float, nd: int):
    return round(v, nd) if not np.isnan(v) else np.nan


def build_block_dataset(sheet_path: str | Path, nasa_daily: pd.DataFrame, cfg: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Ingest a DNTY wide CSV/XLSX, clean field typos, and join real NASA POWER phenological windows."""
    agro = cfg["agronomy"]
    plants_per_ha, block_area_ha = agro["plants_per_ha"], agro["block_area_ha"]
    max_obs_ref = pd.Timestamp(cfg["farm"]["as_of_date"])

    raw = _read_sheet(Path(sheet_path))
    hdr = next((r for r in range(10) if "plant batch" in str(raw.iloc[r, 0] or "").lower()), 3)
    p_row = raw.iloc[hdr + 1].fillna("").astype(str).str.strip().tolist()
    s_row = raw.iloc[hdr + 2].fillna("").astype(str).str.strip().tolist()

    def fcol(lst, pat, st=0):
        return next((i for i in range(st, len(lst)) if pat in lst[i].lower()), -1)

    # Locate stage / measurement column blocks in the multi-row header
    c_s2, c_s3 = fcol(p_row, "7 dat establishment"), fcol(p_row, "30 dat vegetative")
    c_vig, c_hgt = fcol(p_row, "plant vigor score", c_s3), fcol(p_row, "plant height", c_s3)
    c_ca, c_cb = fcol(p_row, "canopy diameter (cm) a", c_s3), fcol(p_row, "canopy diameter (cm) b", c_s3)
    c_br = fcol(p_row, "branching", c_s3)
    c_s4 = fcol(p_row, "45 dat flowering")
    c_flw = fcol(p_row, "plant flowering", c_s4)
    c_s5 = fcol(p_row, "60 dat fruit set")
    c_frt = fcol(p_row, "young/developing fruits", c_s5)
    c_ori, c_shp = fcol(p_row, "fruit orientation", c_s5), fcol(p_row, "fruit shape", c_s5)
    c_s6_t = fcol(p_row, "75 dat first harvest")
    c_s6_a = fcol(s_row, "harvest date", c_s6_t)
    c_flen, c_fdia, c_s7 = fcol(p_row, "fruit length", c_s6_t), fcol(p_row, "fruit diameter", c_s6_t), fcol(p_row, "75 dat+ maturity")
    c_s8_mkt = fcol(p_row, "marketable fruit", max(fcol(p_row, "75-150 dat harvest"), 0))

    nasa_idx = nasa_daily.set_index("date").sort_index()
    rows, anomalies = [], []
    cur_zone, cur_tag = None, "B1"

    for r_i in range(hdr + 3, len(raw)):
        arr = raw.iloc[r_i].to_numpy()
        pb, zn, blk = (str(arr[i] if pd.notna(arr[i]) else "").strip() for i in range(3))
        if pb.lower().startswith("dat / stage"):
            break
        if zn != "":
            cur_zone = f"Z{int(float(zn)):02d}"
            if pb == "":
                cur_tag = "B1"
        if pb != "":
            cur_tag = pb.lstrip("#").strip().upper()
        if blk == "" or cur_zone is None:
            continue

        clean_blk = blk.upper().replace("*", "_ALT")
        t_dt, _ = parse_date(arr[3])
        if pd.isna(t_dt):
            continue
        s2_dt, _ = parse_date(arr[c_s2])
        if pd.notna(s2_dt) and t_dt > s2_dt:
            t_dt = s2_dt - pd.Timedelta(days=7)

        b_id = f"{cur_zone}_{clean_blk}_{cur_tag}"

        # --- 7 DAT establishment ---
        s2_live, s2_dead = safe_float(arr[c_s2 + 1]), safe_float(arr[c_s2 + 2])
        live_20 = min(20.0, s2_live) if s2_live is not None else 20.0
        if s2_live is not None and s2_dead is not None and abs((s2_live + s2_dead) - 20.0) > 0.01:
            anomalies.append({"batch_id": b_id, "stage": "7 DAT", "issue": f"Stand sum {s2_live}+{s2_dead} != 20"})

        # --- 30 DAT vegetative ---
        vig, hgt = slice_numbers(arr, c_vig, c_vig + 20), slice_numbers(arr, c_hgt, c_hgt + 20)
        ca, cb, br = slice_numbers(arr, c_ca, c_ca + 20), slice_numbers(arr, c_cb, c_cb + 20), slice_numbers(arr, c_br, c_br + 20)
        if len(cb) > 0 and cb.max() > 55.0:
            anomalies.append({"batch_id": b_id, "stage": "30 DAT", "issue": f"Canopy B outlier {cb.max()} cm winsorized"})
            cb = np.where(cb > 55.0, np.median(cb[cb <= 55.0]), cb)
        if len(ca) > 0 and len(ca) == len(cb):
            can_mean = float(np.mean((ca + cb) / 2.0))
        else:
            can_mean = float(np.mean(ca)) if len(ca) > 0 else np.nan

        # --- 45 / 60 DAT flowering & fruit set ---
        flw = slice_numbers(arr, c_flw, c_flw + 20)
        s5_dt, _ = parse_date(arr[c_s5])
        frt = slice_numbers(arr, c_frt, c_frt + 20)

        # Guard against premature/unanchored 45/60 DAT counts on newly planted blocks
        age_days = int((max_obs_ref - t_dt).days)
        if len(frt) > 0 and pd.isna(s5_dt) and age_days < 50:
            anomalies.append({"batch_id": b_id, "stage": "60 DAT", "issue": f"Block is only {age_days} DAT (planted {t_dt.strftime('%Y-%m-%d')}); unanchored 45/60 DAT entries ignored"})
            flw, frt = np.array([]), np.array([])

        ttt = safe_float(arr[c_shp]) if c_shp >= 0 else None

        # --- 75 DAT first harvest biometrics ---
        flen_r, fdia_r = slice_numbers(arr, c_flen, c_flen + 20), slice_numbers(arr, c_fdia, c_fdia + 20)
        if len(fdia_r) > 0 and ((fdia_r > 2.5).any() or (fdia_r < 0.3).any()):
            anomalies.append({"batch_id": b_id, "stage": "75 DAT", "issue": f"Fruit diameter typo {fdia_r[(fdia_r > 2.5) | (fdia_r < 0.3)].tolist()} cm removed"})
        if len(flen_r) > 0 and (flen_r < 3.0).any():
            anomalies.append({"batch_id": b_id, "stage": "75 DAT", "issue": f"Fruit length typo {flen_r[flen_r < 3.0].tolist()} cm removed"})
        flen, fdia = flen_r[flen_r >= 3.0], fdia_r[(fdia_r >= 0.3) & (fdia_r <= 2.5)]

        # --- 75+ DAT maturity (green / turning / red counts) ---
        g_c, t_c, r_c = (safe_float(arr[c_s7 + 1]), safe_float(arr[c_s7 + 2]), safe_float(arr[c_s7 + 3])) if c_s7 >= 0 else (None, None, None)
        tot_mat = float(g_c or 0) + float(t_c or 0) + float(r_c or 0)
        rip_frac = ((float(t_c or 0) + float(r_c or 0)) / tot_mat) if (any(x is not None for x in (g_c, t_c, r_c)) and tot_mat > 0) else np.nan

        # --- Stage 8 actual weighed marketable kg (once populated) ---
        actual_stage8_mkt_kg = safe_float(arr[c_s8_mkt + 1]) if c_s8_mkt >= 0 else None

        # --- Real NASA POWER windows anchored to each block's transplant date ---
        w0_30 = nasa_idx.loc[t_dt: t_dt + pd.Timedelta(days=30)]
        w30_60 = nasa_idx.loc[t_dt + pd.Timedelta(days=31): t_dt + pd.Timedelta(days=60)]
        w60_75 = nasa_idx.loc[t_dt + pd.Timedelta(days=61): t_dt + pd.Timedelta(days=75)]

        surv_pct = (live_20 / 20.0) * 100.0
        live_ha = (surv_pct / 100.0) * plants_per_ha
        frt_mean = float(frt.mean()) if len(frt) > 0 else np.nan
        flen_m = float(flen.mean()) if len(flen) > 0 else np.nan
        fdia_m = float(fdia.mean()) if len(fdia) > 0 else np.nan
        ttt_pct = min(100.0, (ttt / 20.0) * 100.0) if ttt is not None else np.nan

        # Biometric pod weight & marketable yield/ha
        if not np.isnan(flen_m) and not np.isnan(fdia_m):
            pod_wt_g = agro["spec_pod_weight_g"] * ((fdia_m / agro["spec_diam_cm"]) ** 2) * (flen_m / agro["spec_length_cm"])
        else:
            pod_wt_g = np.nan
        mkt_frac = float(np.clip(0.60 + 0.32 * ((ttt_pct if not np.isnan(ttt_pct) else 75.0) / 100.0), 0.65, 0.92))
        biometric_kg_ha = (live_ha * frt_mean * 2.4 * pod_wt_g * mkt_frac / 1000.0) if (not np.isnan(frt_mean) and not np.isnan(pod_wt_g)) else np.nan
        weighed_kg_ha = (actual_stage8_mkt_kg / block_area_ha) if (actual_stage8_mkt_kg is not None and actual_stage8_mkt_kg > 0) else np.nan

        if not np.isnan(rip_frac):
            latest_stage = "75+ DAT Maturity"
        elif not np.isnan(flen_m):
            latest_stage = "75 DAT First Harvest"
        elif not np.isnan(frt_mean):
            latest_stage = "60 DAT Fruit Set"
        elif len(flw) > 0:
            latest_stage = "45 DAT Flowering"
        elif len(vig) > 0:
            latest_stage = "30 DAT Vegetative"
        else:
            latest_stage = "7 DAT Establishment"

        rows.append({
            "batch_id": b_id, "zone_id": cur_zone, "zone_num": int(cur_zone[1:]), "block_id": clean_blk,
            "transplant_date": t_dt, "planted_area_ha": block_area_ha, "latest_stage": latest_stage,
            "survival_7dat_pct": round(surv_pct, 2), "live_plants_per_ha": round(live_ha, 1), "live_plants_block": round(live_ha * block_area_ha, 1),
            "vigor_30dat_mean": float(vig.mean()) if len(vig) > 0 else np.nan,
            "vigor_30dat_std": float(vig.std()) if len(vig) > 0 else np.nan,
            "height_30dat_cm": float(hgt.mean()) if len(hgt) > 0 else np.nan,
            "canopy_30dat_cm": _r(can_mean, 2),
            "branches_30dat": float(br.mean()) if len(br) > 0 else np.nan,
            "flowers_45dat_mean": float(flw.mean()) if len(flw) > 0 else np.nan,
            "flowering_45dat_pct": float((flw > 0).mean() * 100.0) if len(flw) > 0 else np.nan,
            # NASA POWER 0-30 DAT vegetative window
            "nasa_gdd_0_30d": _window_mean(w0_30, "daily_capped_gdd"),
            "nasa_rain_mm_0_30d": _window_sum(w0_30, "rainfall_mm"),
            "nasa_solar_mj_0_30d": _window_mean(w0_30, "solar_radiation_mj_m2"),
            "nasa_soil_wetness_0_30d": _window_mean(w0_30, "nasa_rootzone_soil_wetness"),
            # NASA POWER 30-60 DAT flowering & fruit-set window
            "nasa_gdd_30_60d": _window_mean(w30_60, "daily_capped_gdd"),
            "nasa_rain_mm_30_60d": _window_sum(w30_60, "rainfall_mm"),
            "nasa_solar_mj_30_60d": _window_mean(w30_60, "solar_radiation_mj_m2"),
            "nasa_soil_wetness_30_60d": _window_mean(w30_60, "nasa_rootzone_soil_wetness"),
            "nasa_vpd_kpa_30_60d": _window_mean(w30_60, "vpd_kpa"),
            "nasa_warm_nights_30_60d": float((w30_60["tmin_c"] >= agro["warm_night_tmin_c"]).sum()) if not w30_60.empty else np.nan,
            # NASA POWER 60-75 DAT pod-bulking window
            "nasa_rain_mm_60_75d": _window_sum(w60_75, "rainfall_mm"),
            "nasa_solar_mj_60_75d": _window_mean(w60_75, "solar_radiation_mj_m2"),
            "nasa_soil_wetness_60_75d": _window_mean(w60_75, "nasa_rootzone_soil_wetness"),
            "nasa_vpd_kpa_60_75d": _window_mean(w60_75, "vpd_kpa"),
            # 60 DAT & 75 DAT field outcomes
            "fruits_60dat_per_plant": _r(frt_mean, 2),
            "fruits_60dat_per_ha": round(live_ha * frt_mean, 0) if not np.isnan(frt_mean) else np.nan,
            "true_to_type_pct": _r(ttt_pct, 1),
            "fruit_length_75dat_cm": _r(flen_m, 2),
            "fruit_diameter_75dat_cm": _r(fdia_m, 2),
            "ripening_share_75plus": _r(rip_frac, 3),
            "estimated_pod_weight_g": _r(pod_wt_g, 2),
            "marketable_fraction_est": round(mkt_frac, 3),
            BIOMETRIC_TARGET: _r(biometric_kg_ha, 1),
            WEIGHED_TARGET: _r(weighed_kg_ha, 1),
        })

    anomalies_df = pd.DataFrame(anomalies, columns=["batch_id", "stage", "issue"])
    return pd.DataFrame(rows), anomalies_df


def select_yield_target(blocks: pd.DataFrame, cfg: dict) -> str:
    """Use weighed Stage 8 kg/ha once enough blocks are weighed, otherwise the biometric 75 DAT yield."""
    n_weighed = int(blocks[WEIGHED_TARGET].notna().sum())
    return WEIGHED_TARGET if n_weighed >= cfg["model"]["min_weighed_blocks"] else BIOMETRIC_TARGET


def preprocess(cfg: dict, nasa_daily: pd.DataFrame | None = None) -> tuple[pd.DataFrame, pd.DataFrame]:
    """Build and save the processed block table + cleaned anomaly log."""
    nasa_daily = dataio.load_nasa_power(cfg) if nasa_daily is None else nasa_daily
    blocks, anomalies = build_block_dataset(project_path(cfg["data"]["field_sheet"]), nasa_daily, cfg)
    dataio.save_table(blocks, cfg["data"]["blocks"])
    dataio.save_table(anomalies, cfg["data"]["anomalies"])

    target = select_yield_target(blocks, cfg)
    print(f"[Preprocess] {len(blocks)} blocks across {blocks['zone_id'].nunique()} zones | {len(anomalies)} anomalies cleaned")
    print(f"  - Stage 1 labeled blocks (60 DAT fruit set): {int(blocks[STAGE1_TARGET].notna().sum())}")
    print(f"  - Stage 2 labeled blocks ({target}): {int(blocks[target].notna().sum())}")
    print(f"  - Pre-fruiting blocks (<60 DAT, forecast cohort): {int(blocks[STAGE1_TARGET].isna().sum())}")
    return blocks, anomalies


if __name__ == "__main__":
    preprocess(load_config())
