"""10-zone board summary + consolidated weekly Excel report.

Usage:
    python -m src.report.board_report
"""
from __future__ import annotations

import numpy as np
import pandas as pd
from openpyxl import Workbook
from openpyxl.styles import Alignment, Font, PatternFill
from openpyxl.utils import get_column_letter
from openpyxl.utils.dataframe import dataframe_to_rows

from src.common.tools import load_config, project_path
from src.data import dataio

BLOCK_EXPORT_COLS = [
    "batch_id", "zone_id", "block_id", "transplant_date", "latest_stage", "survival_7dat_pct", "live_plants_block",
    "canopy_30dat_cm", "fruits_60dat_per_plant", "fruit_length_75dat_cm", "fruit_diameter_75dat_cm",
    "nasa_rain_mm_30_60d", "nasa_soil_wetness_30_60d", "nasa_vpd_kpa_30_60d",
    "nasa_predicted_first_pick_date", "engine_a_next_7d_gross_kg", "engine_a_next_7d_marketable_kg",
    "ml_predicted_yield_kg_per_ha", "ml_predicted_yield_kg",
]
HEADER_FILL = PatternFill(start_color="1F4E78", end_color="1F4E78", fill_type="solid")
HEADER_FONT = Font(color="FFFFFF", bold=True)


def build_zone_board(scored: pd.DataFrame) -> pd.DataFrame:
    """Roll block predictions up to zones and append a FARM_TOTAL row."""
    zs = (
        scored.groupby("zone_id", as_index=False)
        .agg(
            active_blocks=("batch_id", "count"),
            planted_area_ha=("planted_area_ha", "sum"),
            live_plants=("live_plants_block", lambda s: int(round(s.sum()))),
            mean_survival_pct=("survival_7dat_pct", "mean"),
            next_7d_gross_kg_labor=("engine_a_next_7d_gross_kg", "sum"),
            next_7d_marketable_kg_buyer=("engine_a_next_7d_marketable_kg", "sum"),
            ml_projected_season_kg=("ml_predicted_yield_kg", "sum"),
        )
        .sort_values("zone_id")
    )
    zs["ml_projected_kg_per_ha"] = (zs["ml_projected_season_kg"] / zs["planted_area_ha"]).round(1)
    zs["mean_survival_pct"] = zs["mean_survival_pct"].round(1)
    zs["planted_area_ha"] = zs["planted_area_ha"].round(2)
    for c in ["next_7d_gross_kg_labor", "next_7d_marketable_kg_buyer", "ml_projected_season_kg"]:
        zs[c] = zs[c].round(1)

    tot_area = float(zs["planted_area_ha"].sum())
    tot_kg = float(zs["ml_projected_season_kg"].sum())
    total = pd.DataFrame([{
        "zone_id": "FARM_TOTAL",
        "active_blocks": int(zs["active_blocks"].sum()),
        "planted_area_ha": round(tot_area, 2),
        "live_plants": int(zs["live_plants"].sum()),
        "mean_survival_pct": round(float(scored["survival_7dat_pct"].mean()), 1),
        "next_7d_gross_kg_labor": round(float(zs["next_7d_gross_kg_labor"].sum()), 1),
        "next_7d_marketable_kg_buyer": round(float(zs["next_7d_marketable_kg_buyer"].sum()), 1),
        "ml_projected_season_kg": round(tot_kg, 1),
        "ml_projected_kg_per_ha": round(tot_kg / tot_area, 1),
    }])
    return pd.concat([zs, total], ignore_index=True)


def export_excel(sheets: dict[str, pd.DataFrame], path) -> None:
    """Write DataFrames to a styled workbook (blue header row, frozen panes, fixed widths)."""
    wb = Workbook()
    wb.remove(wb.active)
    for title, df in sheets.items():
        ws = wb.create_sheet(title=title)
        for r_idx, r in enumerate(dataframe_to_rows(df, index=False, header=True), start=1):
            ws.append([None if (isinstance(v, float) and np.isnan(v)) else v for v in r])
            if r_idx == 1:
                for cell in ws[1]:
                    cell.fill, cell.font, cell.alignment = HEADER_FILL, HEADER_FONT, Alignment(horizontal="center")
        ws.freeze_panes = "A2"
        for c_i in range(1, ws.max_column + 1):
            ws.column_dimensions[get_column_letter(c_i)].width = 23
    wb.save(path)


def report(cfg: dict, scored: pd.DataFrame | None = None, benchmark: pd.DataFrame | None = None,
           anomalies: pd.DataFrame | None = None) -> pd.DataFrame:
    """Build the zone board and export the weekly Excel report."""
    if scored is None:
        scored = pd.read_csv(project_path(cfg["results"]["predictions"]), dtype=dataio.BLOCK_STR_COLS, parse_dates=["transplant_date"])
    benchmark = pd.read_csv(project_path(cfg["results"]["benchmark"])) if benchmark is None else benchmark
    anomalies = dataio.load_anomalies(cfg) if anomalies is None else anomalies

    zone_board = build_zone_board(scored)
    blocks_export = scored[BLOCK_EXPORT_COLS].copy()
    blocks_export["transplant_date"] = pd.to_datetime(blocks_export["transplant_date"]).dt.strftime("%Y-%m-%d")

    out = project_path(cfg["reports"]["board_excel"], make_parent=True)
    export_excel({
        "ML_Train_Test_Benchmarks": benchmark,
        "Zone_Board_Summary": zone_board,
        f"All_{len(scored)}_Blocks_Predictions": blocks_export,
        "Data_Anomalies_Cleaned": anomalies,
    }, out)
    print(f"[Report] Exported board report -> {cfg['reports']['board_excel']}")
    return zone_board


if __name__ == "__main__":
    report(load_config())
