"""Run the full pipeline (or selected steps) end to end.

Usage:
    python -m src.pipeline                      # all steps
    python -m src.pipeline train predict        # selected steps
    python -m src.pipeline --refresh-nasa       # re-download NASA POWER first
"""
from __future__ import annotations

import argparse

from src.common.tools import load_config
from src.data import dataio
from src.model.predict import predict
from src.model.train import train
from src.preprocess.build_features import preprocess
from src.report.board_report import report
from src.visualization.visualize import visualize

STEPS = ["preprocess", "train", "predict", "visualize", "report"]


def run(steps: list[str] | None = None, refresh_nasa: bool = False) -> None:
    cfg = load_config()
    steps = steps or STEPS
    nasa = dataio.load_nasa_power(cfg, refresh=refresh_nasa)

    if "preprocess" in steps:
        preprocess(cfg, nasa)
    if "train" in steps:
        train(cfg)
    if "predict" in steps:
        predict(cfg, nasa_daily=nasa)
    if "visualize" in steps:
        visualize(cfg)
    if "report" in steps:
        report(cfg)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("steps", nargs="*", help=f"Steps to run (default: all): {', '.join(STEPS)}")
    parser.add_argument("--refresh-nasa", action="store_true", help="Re-download NASA POWER data before running")
    args = parser.parse_args()
    unknown = set(args.steps) - set(STEPS)
    if unknown:
        parser.error(f"unknown step(s) {sorted(unknown)}; choose from {STEPS}")
    run(args.steps, args.refresh_nasa)
