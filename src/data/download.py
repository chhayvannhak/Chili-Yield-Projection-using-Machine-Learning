"""Download / refresh NASA POWER AG daily climate & WorldVeg Capsicum field trial data.

Usage:
    python -m src.data.download
"""
from __future__ import annotations

import json
import urllib.request

import numpy as np
import pandas as pd

from src.common.tools import load_config, project_path

NASA_RENAME = {
    "T2M_MAX": "tmax_c", "T2M_MIN": "tmin_c", "T2M": "tmean_c", "T2MDEW": "tdew_c", "RH2M": "rh_mean_pct",
    "PRECTOTCORR": "rainfall_mm", "ALLSKY_SFC_SW_DWN": "solar_radiation_mj_m2", "WS2M": "wind_speed_2m_m_s",
    "GWETTOP": "nasa_surface_soil_wetness", "GWETROOT": "nasa_rootzone_soil_wetness",
}
WORLDVEG_URL = "https://raw.githubusercontent.com/Nfumia/Capsicum_selection/main/pepperGenotypeMeansWithCluster.csv"


def add_climate_indices(df: pd.DataFrame, gdd_base: float = 12.8, gdd_cap: float = 30.0) -> pd.DataFrame:
    df = df.copy()
    df["date"] = pd.to_datetime(df["date"])
    if "vpd_kpa" not in df.columns or df["vpd_kpa"].isna().all():
        es = 0.3054 * (
            np.exp(17.27 * df["tmax_c"] / (df["tmax_c"] + 237.3))
            + np.exp(17.27 * df["tmin_c"] / (df["tmin_c"] + 237.3))
        )
        df["vpd_kpa"] = (es * (1.0 - df["rh_mean_pct"].clip(10, 100) / 100.0)).clip(0.0).round(3)
    df["daily_capped_gdd"] = (
        (df["tmax_c"].clip(gdd_base, gdd_cap) + df["tmin_c"].clip(gdd_base, gdd_cap)) / 2.0 - gdd_base
    ).clip(0.0)
    return df.sort_values("date").reset_index(drop=True)


def download_nasa_power(cfg: dict) -> pd.DataFrame:
    """Download NASA POWER AG daily weather for the farm coordinates."""
    farm, api = cfg["farm"], cfg["nasa_power"]
    url = (
        f"{api['url']}?parameters={api['parameters']}&community=AG"
        f"&longitude={farm['lon']}&latitude={farm['lat']}&start={api['start']}&end={api['end']}&format=JSON"
    )
    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "DSSA-Chili/1.0"}), timeout=45) as resp:
        prop = json.loads(resp.read().decode("utf-8"))["properties"]["parameter"]

    rows = []
    for d in sorted(prop["T2M_MAX"].keys()):
        r = {"date": f"{d[:4]}-{d[4:6]}-{d[6:8]}", "source": "NASA_POWER_AG"}
        for k, ser in prop.items():
            v = float(ser.get(d, -999.0))
            r[k] = np.nan if v <= -990.0 else v
        rows.append(r)

    df = pd.DataFrame(rows).rename(columns=NASA_RENAME)
    df["is_forecast"] = 0
    df = add_climate_indices(df, cfg["agronomy"]["gdd_base_c"], cfg["agronomy"]["gdd_cap_c"])

    out = project_path(cfg["data"]["raw_nasa_power"], make_parent=True)
    df.to_csv(out, index=False)
    print(f"[Download] Saved {len(df):,} NASA POWER days -> {cfg['data']['raw_nasa_power']}")
    return df


def download_worldveg_trials(cfg: dict) -> pd.DataFrame:
    """Download WorldVeg G2P-Sol Capsicum field trial dataset (899 plots)."""
    df = pd.read_csv(WORLDVEG_URL)
    out = project_path(cfg["data"]["raw_worldveg"], make_parent=True)
    df.to_csv(out, index=False)
    print(f"[Download] Saved {len(df):,} WorldVeg plots -> {cfg['data']['raw_worldveg']}")
    return df


if __name__ == "__main__":
    config = load_config()
    download_nasa_power(config)
    download_worldveg_trials(config)
