"""Load and save raw, processed, and evaluation datasets."""
from __future__ import annotations

import json

import pandas as pd

from src.common.tools import project_path
from src.data.download import add_climate_indices, download_nasa_power, download_worldveg_trials

BLOCK_STR_COLS = {"batch_id": str, "zone_id": str, "block_id": str, "latest_stage": str}


def load_nasa_power(cfg: dict, refresh: bool = False) -> pd.DataFrame:
    path = project_path(cfg["data"]["raw_nasa_power"])
    df = download_nasa_power(cfg) if (refresh or not path.exists()) else pd.read_csv(path)
    agro = cfg["agronomy"]
    return add_climate_indices(df, agro["gdd_base_c"], agro["gdd_cap_c"])


def load_worldveg_trials(cfg: dict, refresh: bool = False) -> pd.DataFrame:
    path = project_path(cfg["data"]["raw_worldveg"])
    return download_worldveg_trials(cfg) if (refresh or not path.exists()) else pd.read_csv(path)


def load_soilgrids(cfg: dict) -> dict:
    return json.loads(project_path(cfg["data"]["raw_soilgrids"]).read_text(encoding="utf-8"))


def save_table(df: pd.DataFrame, rel_path: str) -> None:
    df.to_csv(project_path(rel_path, make_parent=True), index=False)


def load_blocks(cfg: dict) -> pd.DataFrame:
    return pd.read_csv(
        project_path(cfg["data"]["processed_blocks"]),
        dtype=BLOCK_STR_COLS,
        parse_dates=["transplant_date"],
        float_precision="round_trip",
    )


def load_anomalies(cfg: dict) -> pd.DataFrame:
    path = project_path(cfg["data"]["interim_anomalies"])
    if not path.exists():
        return pd.DataFrame(columns=["batch_id", "stage", "issue"])
    try:
        return pd.read_csv(path, dtype=str)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=["batch_id", "stage", "issue"])
