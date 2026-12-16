# Damnak Troyoeung (Red Sky 86 F1) — End-to-End Chili Yield ML Pipeline

100% real-data Machine Learning workflow for **Damnak Troyoeung Chili Farm** (`12.140874°N, 104.0848521°E` — Prongil Commune, Phnom Kravanh District, Pursat Province, Cambodia), combining **real `P#1..P#20` field measurements**, **NASA POWER Data Access Viewer agroclimatology (`power.larc.nasa.gov`)**, and **ISRIC SoilGrids v2.0** soil properties. **All synthetic/made-up datasets have been removed.**

Structure adapted from [ml-project-structure-demo](https://github.com/kylebradbury/ml-project-structure-demo): reusable code in `src/`, every path and constant in `config.yaml`, and the notebook kept for interactive walkthroughs.

## Project Structure

```text
DSSA-Chili/
├── README.md
├── Makefile                     # Shortcuts: make preprocess / train / predict / ... / all
├── config.yaml                  # All paths, farm coordinates, agronomy constants, model settings
├── requirements.txt
├── data/
│   ├── raw/                     # Original, immutable inputs
│   │   ├── QC_Chili_Planting_DNTY_Testing.csv       # Real field dataset (98 blocks, 10 zones)
│   │   ├── NASA_POWER_Damnak_Troyoeung_Daily.csv    # Real NASA POWER AG daily climate + soil wetness
│   │   └── SoilGrids_Damnak_Troyoeung_Profile.json  # Real ISRIC SoilGrids v2.0 profile
│   ├── processed/               # Generated: cleaned block features + anomaly log
│   └── templates/
│       └── RedSky86_Input_Template.xlsx             # 6-sheet farm template for Stage 8 harvest weights
├── models/
│   └── dnty_chili_ml_models.joblib                  # Production Stage 1 + Stage 2 sklearn pipelines
├── notebooks/
│   └── RedSky86_Yield_Projection_Pipeline.ipynb     # 8-step walkthrough (calls src/)
├── results/                     # Generated: benchmark CSV, block predictions, Stage 8 test metrics
├── reports/
│   ├── RedSky86_Weekly_Board_Report.xlsx            # 10-zone forecast + metrics + QA/QC anomalies
│   └── figures/
│       └── train_vs_test_accuracy_and_loss.png      # 4-panel ML diagnostics
└── src/
    ├── pipeline.py              # Runs all steps end to end
    ├── common/tools.py          # Config loading + project-relative paths
    ├── data/                    # dataio.py (loaders/savers), download.py (NASA POWER API)
    ├── preprocess/              # cleaning.py (field-sheet parsing), build_features.py (features + targets)
    ├── model/                   # model.py (features, candidates), train.py, predict.py
    ├── evaluate/metrics.py      # Accuracy %, R², normalized MSE, RMSE, MAE
    ├── visualization/visualize.py  # Diagnostics figure
    └── report/board_report.py   # Zone rollup + Excel board report
```

## Getting Started

```powershell
uv venv .venv --python 3.12          # or: python -m venv .venv
uv pip install -r requirements.txt   # or: .venv\Scripts\pip install -r requirements.txt

.venv\Scripts\python.exe -m src.pipeline                  # run every step
.venv\Scripts\python.exe -m src.pipeline train predict    # run selected steps
.venv\Scripts\python.exe -m src.pipeline --refresh-nasa   # re-download NASA POWER first
```

With `make` installed (Linux/macOS, or Windows via Chocolatey), `make all`, `make train`, etc. do the same.

| Step | Command | Output |
|------|---------|--------|
| Download | `python -m src.data.download` | `data/raw/NASA_POWER_*.csv` |
| Preprocess | `python -m src.preprocess.build_features` | `data/processed/` |
| Train | `python -m src.model.train` | `models/`, `results/Train_Test_Accuracy_and_Loss_Report.csv` |
| Predict | `python -m src.model.predict` | `results/block_predictions.csv` |
| Visualize | `python -m src.visualization.visualize` | `reports/figures/` |
| Report | `python -m src.report.board_report` | `reports/RedSky86_Weekly_Board_Report.xlsx` |

**Score a new test sheet** (CSV/XLSX in the DNTY format) with the saved models:

```powershell
.venv\Scripts\python.exe -m src.model.predict --input data/raw/<new_test_sheet>.xlsx
```

Once Stage 8 weighed harvest kg is filled in, real-test accuracy and loss are printed automatically. After 15 or more blocks are weighed (`model.min_weighed_blocks`), retraining switches the yield target from biometric to weighed kg/ha.

## Standard 8-Step ML Workflow

1. **Data Acquisition**: Loads real DNTY block data + real **NASA POWER (`AG`)** daily records + **SoilGrids** profile (`src/data`).
2. **Data Cleaning & Anomaly Detection**: Scrubs caliper typos, `1900` Excel formula dates, and date-stage mismatches (`src/preprocess/cleaning.py`).
3. **Exploratory Data Analysis (EDA)**: NASA POWER monsoon rain, root-zone soil wetness, warm nights, solar radiation, and VPD correlations with fruit set (notebook).
4. **Feature Engineering & Target Formulation**: Leak-free phenological climate windows (`0–30`, `30–60`, `60–75 DAT`); auto-detects weighed Stage 8 `kg/ha` vs. biometric `75 DAT` yield (`src/preprocess/build_features.py`).
5. **Train / Holdout Test Split & `Pipeline`**: `SimpleImputer` + `StandardScaler` fit strictly on `X_train` (`src/model/model.py`).
6. **Baseline, Multi-Model Benchmarking & `GridSearchCV`**: `DummyMean`, `Ridge`, `Huber`, `RandomForest`, `ExtraTrees`, `GradientBoosting` (`src/model/train.py`).
7. **Train vs. Test Accuracy, Loss Curves & Feature Importance**: `Accuracy % (100 - MAPE)`, `R²`, `Normalized MSE Loss`, `RMSE`, `MAE` (`src/evaluate`, `src/visualization`).
8. **Serialization, 10-Zone Forecast & Real-Test Evaluator**: `models/dnty_chili_ml_models.joblib`, Engine A 7-day volume + GDD first-pick dates, Excel board report (`src/model/predict.py`, `src/report`).
