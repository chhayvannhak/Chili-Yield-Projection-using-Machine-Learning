# Damnak Troyoeung — Red Sky 86 Chili Yield Prediction

End-to-end machine learning pipeline for forecasting **Red Sky 86 F1** chili yields, harvest timing, and weekly pick volumes at **Damnak Troyoeung (`12.140874, 104.0848521`, 148 m elevation)** using field QA/QC measurements, satellite weather, and weighed pepper trial data.

---

## Real-World Data Sources

- **Field QA/QC Observations** (`data/raw/QC_Chili_Planting_DNTY_Testing.csv`): `98` planted blocks across `10` zones (`87.22 ha`, `2,739,420` estimated live plants), tracking survival (7 DAT), vigor/canopy/height (30 DAT), fruit counts (60 DAT), and fruit length/diameter (75 DAT).
- **NASA POWER Agroclimatology** (`data/raw/NASA_POWER_Damnak_Troyoeung_Daily.csv`): `1,433` days (`2023-01-01` to `2026-11-26`) of daily Tmin, Tmax, rainfall (`PRECTOTCORR`), solar irradiance (`ALLSKY_SFC_SW_DWN`), vapor pressure deficit (`VPD`), warm nights ($\ge 24.2\,^\circ\text{C}$), and root-zone soil wetness (`GWETROOT`).
- **WorldVeg G2P-Sol *Capsicum* Trials** (`data/raw/WorldVeg_Capsicum_Trials.csv`): `899` scale-weighed pepper trial plots providing real single-pod weights and full-season marketable yield curves.

---

## Three-Model Forecasting Pipeline

Instead of predicting final harvest weight in one leap with missing late-season inputs, three connected models work sequentially:

1. **Model 1 — Pod Weight (`g`)**: Predicts single fruit weight from `fruitlength`, `fruitwidth`, and geometric `pod_vol_cm3` using `WorldVeg_Capsicum_Trials.csv` (`N = 899`).
2. **Model 2 — Early Field + NASA Weather → Fruits/Plant**: Predicts 60 DAT `fruits_per_plant` from early farmer measurements (`survival_7dat_pct`, `vigor_30dat_mean`, `canopy_30dat_cm`, `height_30dat_cm`) combined with 0–30 DAT and 30–60 DAT NASA POWER rainfall, solar radiation, VPD, soil wetness, and warm-night counts (`N = 66` observed DNTY blocks).
3. **Model 3 — Full-Season Harvest Yield (`kg/ha`)**: Predicts marketable fruit weight yield from fruit count, pod dimensions, fruit volume (`total_fruit_vol_cm3`), heat/climate stress, and days to maturity (`N = 899`), calibrated to farm stand density and multi-pick flush ratio (`3.60x`).

Each block prediction also estimates:
- **Thermal Harvest Timing**: Growing Degree Days (base `12.8 °C`, cap `30.0 °C`) to first red pick (`920.0 GDD`).
- **Next 7-Day Labor & Buyer Volume**: Gross and marketable harvest `kg` for active blocks between `72` and `150` DAT.

---

## Zero-Leakage Validation & Benchmark Results

All models enforce strict data isolation:
- **Train/Test Split First**: `GroupShuffleSplit` holds out entire chili varieties (`genotype`) on WorldVeg (`701` train / `198` untouched test); stratified splitting holds out `15` real DNTY blocks untouched (`51` train / `15` test).
- **Train-Only SMOTER Augmentation**: Synthetic samples (`+400` for Models 1 & 2, `+800` for Model 3) are generated strictly inside `X_train` and strictly inside each training fold during cross-validation. Validation folds and `X_test` remain 100% real, untouched records.
- **No Test Peeking**: Hyperparameter tuning and winner selection use **5-Fold CV MAE inside `X_train` only**, verified further with **5-Fold `GroupKFold`** (`genotype` for WorldVeg, `plant_week` for DNTY) before scoring `X_test` once.

| Model & Selected Winner | Train Samples *(Real + SMOTER)* | Untouched Test Samples | 5-Fold CV Acc % *(`X_train`)* | `GroupKFold` CV Acc % | **Untouched Test Acc %** | **Untouched Test $R^2$** | **Untouched Test MAE** |
| :--- | :---: | :---: | :---: | :---: | :---: | :---: | :---: |
| **Model 1: Pod Weight (g)** (`4_ExtraTrees`) | 1,101 *(701 + 400)* | 198 | 88.41% | 87.21% | **84.34%** | **0.9431** | **3.3 g** |
| **Model 2: Fruits/Plant** (`4_ExtraTrees`) | 451 *(51 + 400)* | 15 | 75.48% | 70.34% | **79.64%** | **0.7858** | **4.4 fruits** |
| **Model 3: Yield kg/ha** (`8_Tuned_ExtraTrees_SMOTER`) | 1,501 *(701 + 800)* | 198 | 85.19% | 85.93% | **87.17%** | **0.9464** | **1,064.7 kg/ha** |

### Current Farm-Wide Forecast Summary (`98` Active Blocks)

- **Active Area / Live Plants**: `87.22 ha` | `2,739,420` live plants (`87.2%` mean survival)
- **Next 7-Day Marketable Forecast**: `23,298.3 kg`
- **Full-Season Projected Marketable Yield**: `509,741.5 kg` (`5,844.3 kg/ha`)

---

## Running the Pipeline

Install dependencies in your virtual environment, then run individual stages or run the interactive notebook (`notebooks/chili_yield_pipeline.ipynb`):

```powershell
# (Optional) Refresh NASA POWER agroclimatology & WorldVeg datasets
.\.venv\Scripts\python.exe -m src.data.download

# 1. Clean raw QA/QC field records and join NASA POWER climate windows
.\.venv\Scripts\python.exe -m src.preprocess.build_features

# 2. Train, cross-validate (zero-leakage), and save models -> models/model_bundle.joblib
.\.venv\Scripts\python.exe -m src.model.train

# 3. Generate block & zone predictions -> results/predictions.csv, results/zone_predictions.csv
.\.venv\Scripts\python.exe -m src.model.predict

# 4. Compare frozen predictions against real future harvests -> results/real_harvest_evaluation.csv
.\.venv\Scripts\python.exe -m src.evaluate.evaluate

# 5. Export diagnostic & evaluation plots -> reports/figures/model_diagnostics.png
.\.venv\Scripts\python.exe -m src.visualization.visualize
```

On Unix/macOS with `make`, run `make all` to execute steps 1–5 end-to-end.

---

## Predicting for a New Field Block

You can score any single block with plain-English inputs using `predict_single_block` from `src.model.predict` (optional measurements fall back cleanly to agronomic defaults and Model 1/2 estimates):

```python
from src.model.predict import predict_single_block

result = predict_single_block({
    "block_name": "Z09_NEW_B1",
    "planting_date": "2026-09-15",
    "area_hectares": 0.89,
    "plants_per_hectare": 36000,
    "plant_survival_percent": 90.0,
    "plant_vigor_score": 3.8,       # 1-5 scale at 30 DAT
    "canopy_width_cm": 16.5,        # 30 DAT
    "plant_height_cm": 32.0,        # 30 DAT
    "fruits_per_plant": 38.0,       # optional (if omitted, Model 2 predicts from early data + NASA weather)
    "fruit_length_cm": 6.6,         # optional (75 DAT)
    "fruit_diameter_cm": 0.9,       # optional (75 DAT)
    "good_fruit_shape_percent": 78, # optional
    "ripe_fruit_ratio": 0.22,       # optional share turning red in next 7 days
})
print(result)
```

---

## Future Real-Harvest Evaluation

1. `predict` freezes all block predictions and creates `data/processed/actual_harvest_input.csv`.
2. When real harvest weights arrive on planned pick dates (`2026-09` through `2026-12`), enter `actual_harvest_date`, `actual_gross_kg`, `actual_marketable_kg`, and `sample_fruit_weight_g` in `data/processed/actual_harvest_input.csv`.
3. Run `.\.venv\Scripts\python.exe -m src.evaluate.evaluate` and `.\.venv\Scripts\python.exe -m src.visualization.visualize` to compute real-world MAE, accuracy, bias, and generate `reports/figures/predicted_vs_real_harvest.png`.
