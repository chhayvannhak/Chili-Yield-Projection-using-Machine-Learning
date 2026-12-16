"""Model definitions: feature schemas, preprocessing pipeline, and candidate regressors."""
from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Stage 1: 7-45 DAT plant measurements + NASA 0-60 DAT climate -> 60 DAT fruits/ha
STAGE1_FEATURES = [
    "survival_7dat_pct", "vigor_30dat_mean", "vigor_30dat_std", "height_30dat_cm", "canopy_30dat_cm", "branches_30dat",
    "flowers_45dat_mean", "flowering_45dat_pct", "nasa_gdd_0_30d", "nasa_rain_mm_0_30d", "nasa_solar_mj_0_30d",
    "nasa_soil_wetness_0_30d", "nasa_gdd_30_60d", "nasa_rain_mm_30_60d", "nasa_solar_mj_30_60d",
    "nasa_soil_wetness_30_60d", "nasa_vpd_kpa_30_60d", "nasa_warm_nights_30_60d",
]

# Stage 2: fruit set + stand + NASA 30-75 DAT climate -> harvest yield kg/ha
STAGE2_FEATURES = [
    "live_plants_per_ha", "fruits_60dat_per_plant", "true_to_type_pct", "canopy_30dat_cm", "vigor_30dat_mean",
    "nasa_rain_mm_30_60d", "nasa_soil_wetness_30_60d", "nasa_vpd_kpa_30_60d",
    "nasa_rain_mm_60_75d", "nasa_solar_mj_60_75d", "nasa_soil_wetness_60_75d", "nasa_vpd_kpa_60_75d",
]

BASELINE_NAME = "0_Baseline_Mean"
TUNED_NAME = "6_Tuned_ExtraTrees_GridSearchCV"
TUNING_GRID = {"model__n_estimators": [150, 250], "model__max_depth": [4, 6, None], "model__min_samples_leaf": [2, 3]}


def make_preprocessor() -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])


def make_pipe(model) -> Pipeline:
    """Leak-free pipeline: median imputer + standard scaler fit on training data only."""
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", model)])


def candidate_models(seed: int) -> dict:
    return {
        BASELINE_NAME: DummyRegressor(strategy="mean"),
        "1_Ridge_Linear": RidgeCV(alphas=np.logspace(-1, 3, 30)),
        "2_Huber_Robust": HuberRegressor(max_iter=500),
        "3_RandomForest": RandomForestRegressor(n_estimators=200, max_depth=4, min_samples_leaf=2, random_state=seed),
        "4_ExtraTrees": ExtraTreesRegressor(n_estimators=200, max_depth=5, min_samples_leaf=2, random_state=seed),
        "5_GradientBoosting": GradientBoostingRegressor(n_estimators=90, learning_rate=0.04, max_depth=2, min_samples_leaf=3, subsample=0.85, random_state=seed),
    }


def tuning_model(seed: int) -> Pipeline:
    return make_pipe(ExtraTreesRegressor(random_state=seed))


def loss_curve_model(seed: int) -> GradientBoostingRegressor:
    """GBR used only to draw the iterative train vs. test loss curve (1..120 trees)."""
    return GradientBoostingRegressor(n_estimators=120, learning_rate=0.035, max_depth=2, min_samples_leaf=3, subsample=0.85, random_state=seed)
