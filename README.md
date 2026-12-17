# Damnak Troyoeung — Chili Yield ML Project

Standardized machine learning project (following [ml-project-structure-demo](https://github.com/kylebradbury/ml-project-structure-demo)) predicting Red Sky 86 F1 chili yields at **Damnak Troyoeung (`12.140874, 104.0848521`)** from **100% real-world data**:

- **Real Field Observations**: `data/raw/QC_Chili_Planting_DNTY_Testing.csv` (`98` blocks across `10` zones)
- **Real Satellite Agroclimatology**: `data/raw/NASA_POWER_Damnak_Troyoeung_Daily.csv` (`1,433` days of NASA POWER AG daily temperature, rainfall, solar radiation, VPD, and root-zone soil wetness)
- **Real Weighed Pepper Trials**: `data/raw/WorldVeg_Capsicum_Trials.csv` (`899` real scale-weighed WorldVeg G2P-Sol *Capsicum* plots)

---

## Project Structure

```text
├── .gitignore
├── Makefile                       # Standardized pipeline commands
├── README.md
├── config.yaml                    # Centralized paths, coordinates, & parameters
├── requirements.txt
├── data/
│   ├── raw/                       # Immutable source CSV/JSON datasets
│   ├── interim/                   # Cleaned field-entry anomaly log
│   └── processed/                 # Engineered block dataset + actual_harvest_input.csv
├── models/                        # Saved trained scikit-learn models (model_bundle.joblib)
├── notebooks/
│   └── chili_yield_pipeline.ipynb # Clean end-to-end exploratory & evaluation notebook
├── reports/figures/               # Model diagnostics & Predicted-vs-Real harvest plots
├── results/                       # Benchmarks, frozen predictions & future harvest evaluation
└── src/
    ├── __init__.py
    ├── common/tools.py            # Config loader, path helpers, & metrics
    ├── data/
    │   ├── dataio.py              # Load/save datasets
    │   └── download.py            # Refresh NASA POWER & WorldVeg data
    ├── preprocess/
    │   └── build_features.py      # Clean DNTY sheet, NASA climate windows & WorldVeg volume
    ├── model/
    │   ├── model.py               # Feature lists & candidate model pipelines
    │   ├── train.py               # Train, benchmark & serialize models
    │   └── predict.py             # Freeze predictions & score new data
    ├── evaluate/
    │   └── evaluate.py            # Compare frozen predictions vs. Real Future Harvest weights
    └── visualization/
        └── visualize.py           # Generate loss curves & real-harvest evaluation plots
```

---

## Pipeline Workflow (Including Future Real-Harvest Evaluation)

Run each step individually or all together (`make all`):

```powershell
# 1. Clean raw field data + join NASA POWER climate windows
.\.venv\Scripts\python.exe -m src.preprocess.build_features

# 2. Train & benchmark 3 real-world ML models -> models/model_bundle.joblib
.\.venv\Scripts\python.exe -m src.model.train

# 3. Predict yields & lock frozen forecast -> results/predictions.csv + data/processed/actual_harvest_input.csv
.\.venv\Scripts\python.exe -m src.model.predict

# 4. On the planned future harvest day: fill actual_marketable_kg in data/processed/actual_harvest_input.csv, then run:
.\.venv\Scripts\python.exe -m src.evaluate.evaluate

# 5. Generate diagnostic & predicted-vs-real plots -> reports/figures/
.\.venv\Scripts\python.exe -m src.visualization.visualize
```
