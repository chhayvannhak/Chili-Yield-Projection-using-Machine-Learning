"""Model schemas, preprocessing pipelines, and candidate regressors."""
from __future__ import annotations

import numpy as np
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import ExtraTreesRegressor, GradientBoostingRegressor, HistGradientBoostingRegressor, RandomForestRegressor
from sklearn.impute import SimpleImputer
from sklearn.linear_model import HuberRegressor, RidgeCV
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler

# Model 1: Real pod weight (g) from length & diameter (WorldVeg N=899)
POD_WEIGHT_FEATURES = ["fruitlength", "fruitwidth", "pod_vol_cm3"]

# Model 2: Simple early plant inputs + NASA POWER weather -> 60 DAT fruits/plant (DNTY N=66)
EARLY_FRUIT_FEATURES = [
    "survival_7dat_pct",
    "vigor_30dat_mean",
    "canopy_30dat_cm",
    "height_30dat_cm",
    "nasa_rain_mm_0_30d",
    "nasa_solar_mj_0_30d",
    "nasa_soil_wetness_0_30d",
    "nasa_rain_mm_30_60d",
    "nasa_soil_wetness_30_60d",
    "nasa_vpd_kpa_30_60d",
    "nasa_warm_nights_30_60d",
]

# Model 3: Real WorldVeg weighed harvest yield (kg/ha) including physics-based total fruit volume/plant
REAL_YIELD_FEATURES = [
    "stress_level",
    "fruitno",
    "fruitlength",
    "fruitwidth",
    "pod_vol_cm3",
    "total_fruit_vol_cm3",
    "DATmaturity",
]

BASELINE_NAME = "0_Baseline_Mean"
TUNED_NAME = "6_Tuned_ExtraTrees_GridSearchCV"
TUNING_GRID = {"model__n_estimators": [180, 260], "model__max_depth": [6, 8, None], "model__min_samples_leaf": [2, 3]}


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
        "3_RandomForest": RandomForestRegressor(n_estimators=220, max_depth=6, min_samples_leaf=2, random_state=seed),
        "4_ExtraTrees": ExtraTreesRegressor(n_estimators=250, max_depth=8, min_samples_leaf=2, random_state=seed),
        "5_GradientBoosting": GradientBoostingRegressor(
            n_estimators=140, learning_rate=0.045, max_depth=3, min_samples_leaf=3, subsample=0.85, random_state=seed
        ),
        "5b_HistGradientBoosting": HistGradientBoostingRegressor(
            max_iter=150, learning_rate=0.05, max_depth=4, min_samples_leaf=6, random_state=seed
        ),
    }


def tuning_model(seed: int) -> Pipeline:
    return make_pipe(ExtraTreesRegressor(random_state=seed))


def loss_curve_model(seed: int) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=120, learning_rate=0.04, max_depth=3, min_samples_leaf=3, subsample=0.85, random_state=seed
    )
