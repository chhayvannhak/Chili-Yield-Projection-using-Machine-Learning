"""Download / refresh real NASA POWER AG daily climate for the farm coordinates.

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


def download_nasa_power(cfg: dict) -> pd.DataFrame:
    """Query https://power.larc.nasa.gov and overwrite the cached raw CSV."""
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
    es = 0.3054 * (np.exp(17.27 * df["tmax_c"] / (df["tmax_c"] + 237.3)) + np.exp(17.27 * df["tmin_c"] / (df["tmin_c"] + 237.3)))
    df["vpd_kpa"] = (es * (1.0 - df["rh_mean_pct"].clip(10, 100) / 100.0)).clip(0.0).round(3)
    df["is_forecast"] = 0

    out = project_path(cfg["data"]["nasa_power"], make_parent=True)
    df.to_csv(out, index=False)
    print(f"[NASA POWER] Downloaded {len(df):,} days -> {out}")
    return df


if __name__ == "__main__":
    download_nasa_power(load_config())
