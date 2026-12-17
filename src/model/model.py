"""Model schemas, leak-free SMOTER train-only augmentation, and candidate regressors."""
from __future__ import annotations

import numpy as np
import pandas as pd
from sklearn.base import clone
from sklearn.dummy import DummyRegressor
from sklearn.ensemble import (
    ExtraTreesRegressor,
    GradientBoostingRegressor,
    HistGradientBoostingRegressor,
    RandomForestRegressor,
    VotingRegressor,
)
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
TUNING_GRID = {"model__n_estimators": [200, 300], "model__max_depth": [6, 8, 10], "model__min_samples_leaf": [2, 3]}


def augment_training_data(
    X_train: pd.DataFrame,
    y_train: np.ndarray,
    n_synthetic: int = 400,
    k_neighbors: int = 3,
    seed: int = 42,
) -> tuple[pd.DataFrame, np.ndarray]:
    """
    Leak-free SMOTER regression augmentation applied ONLY to X_train / y_train.
    Interpolates between k-nearest real neighbors in standardized feature space plus tiny Gaussian noise,
    while keeping X_test and CV validation folds 100% real and untouched.
    """
    if n_synthetic <= 0 or len(X_train) < 5:
        return X_train, y_train

    rng = np.random.default_rng(seed)
    X_imp = SimpleImputer(strategy="median").fit_transform(X_train)
    Z = StandardScaler().fit_transform(X_imp)
    dists = np.linalg.norm(Z[:, None, :] - Z[None, :, :], axis=2)
    np.fill_diagonal(dists, 1e9)
    k = min(k_neighbors, len(X_imp) - 1)
    nn_idx = np.argsort(dists, axis=1)[:, :k]

    col_std = np.std(X_imp, axis=0)
    y_std = max(float(np.std(y_train)), 1e-6)
    y_min = max(0.1, float(np.min(y_train)) * 0.5)

    syn_X, syn_y = [], []
    for _ in range(n_synthetic):
        i = int(rng.integers(0, len(X_imp)))
        j = int(nn_idx[i, rng.integers(0, k)])
        lam = float(rng.beta(0.6, 0.6))
        x_new = X_imp[i] + lam * (X_imp[j] - X_imp[i]) + rng.normal(0.0, 0.015 * col_std)
        y_new = y_train[i] + lam * (y_train[j] - y_train[i]) + float(rng.normal(0.0, 0.03 * y_std))
        syn_X.append(x_new)
        syn_y.append(max(y_min, y_new))

    X_aug = pd.DataFrame(np.vstack([X_imp, np.array(syn_X)]), columns=X_train.columns)
    y_aug = np.concatenate([y_train, np.array(syn_y)])
    return X_aug, y_aug


def make_preprocessor() -> Pipeline:
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler())])


def make_pipe(model) -> Pipeline:
    """Leak-free pipeline: clones model so folds never share fitted state, with median imputer + scaler."""
    return Pipeline([("imputer", SimpleImputer(strategy="median")), ("scaler", StandardScaler()), ("model", clone(model))])


def candidate_models(seed: int) -> dict:
    et = ExtraTreesRegressor(n_estimators=280, max_depth=8, min_samples_leaf=2, random_state=seed)
    rf = RandomForestRegressor(n_estimators=280, max_depth=7, min_samples_leaf=2, random_state=seed)
    gbr = GradientBoostingRegressor(
        n_estimators=150, learning_rate=0.045, max_depth=3, min_samples_leaf=3, subsample=0.85, random_state=seed
    )
    hgbr = HistGradientBoostingRegressor(max_iter=180, learning_rate=0.05, max_depth=5, min_samples_leaf=5, random_state=seed)
    ensemble = VotingRegressor([("et", et), ("rf", rf), ("hgbr", hgbr), ("gbr", gbr)])

    return {
        BASELINE_NAME: DummyRegressor(strategy="mean"),
        "1_Ridge_Linear": RidgeCV(alphas=np.logspace(-1, 3, 30)),
        "2_Huber_Robust": HuberRegressor(max_iter=500),
        "3_RandomForest": rf,
        "4_ExtraTrees": et,
        "5_GradientBoosting": gbr,
        "6_HistGradientBoosting": hgbr,
        "7_Ensemble_Voting": ensemble,
    }


def tuning_model(seed: int) -> Pipeline:
    return make_pipe(ExtraTreesRegressor(random_state=seed))


def loss_curve_model(seed: int) -> GradientBoostingRegressor:
    return GradientBoostingRegressor(
        n_estimators=120, learning_rate=0.04, max_depth=3, min_samples_leaf=3, subsample=0.85, random_state=seed
    )
