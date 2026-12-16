"""Load / save the project datasets (raw sources and processed block table)."""
from __future__ import annotations

import json

import pandas as pd

from src.common.tools import project_path
from src.data.download import download_nasa_power

# Text columns in the processed block table (keep as str when reading back from CSV)
BLOCK_STR_COLS = {"batch_id": str, "zone_id": str, "block_id": str, "latest_stage": str}


def load_nasa_power(cfg: dict, refresh: bool = False) -> pd.DataFrame:
    """Load cached real NASA POWER AG daily data (or refresh it from the API) and add capped GDD."""
    path = project_path(cfg["data"]["nasa_power"])
    df = download_nasa_power(cfg) if (refresh or not path.exists()) else pd.read_csv(path)

    agro = cfg["agronomy"]
    base, cap = agro["gdd_base_c"], agro["gdd_cap_c"]
    df["date"] = pd.to_datetime(df["date"])
    df["daily_capped_gdd"] = ((df["tmax_c"].clip(base, cap) + df["tmin_c"].clip(base, cap)) / 2.0 - base).clip(0.0)
    return df.sort_values("date").reset_index(drop=True)


def load_soilgrids(cfg: dict) -> dict:
    """Load the real ISRIC SoilGrids v2.0 profile at the farm coordinates."""
    return json.loads(project_path(cfg["data"]["soilgrids"]).read_text(encoding="utf-8"))


def save_table(df: pd.DataFrame, rel_path: str) -> None:
    df.to_csv(project_path(rel_path, make_parent=True), index=False)


def load_blocks(cfg: dict) -> pd.DataFrame:
    """Load the processed block-level feature table produced by `src.preprocess.build_features`."""
    return pd.read_csv(
        project_path(cfg["data"]["blocks"]), dtype=BLOCK_STR_COLS,
        parse_dates=["transplant_date"], float_precision="round_trip",
    )


def load_anomalies(cfg: dict) -> pd.DataFrame:
    path = project_path(cfg["data"]["anomalies"])
    try:
        return pd.read_csv(path, dtype=str)
    except pd.errors.EmptyDataError:
        return pd.DataFrame(columns=["batch_id", "stage", "issue"])
