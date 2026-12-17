#---------------------------------------------------
# Targets to run the model pipeline
# (Standardized after kylebradbury/ml-project-structure-demo)
# Windows PowerShell users: run the same commands with .\.venv\Scripts\python.exe
#---------------------------------------------------
PYTHON ?= .\.venv\Scripts\python.exe

# Download / refresh NASA POWER & WorldVeg data
download:
	$(PYTHON) -m src.data.download

# Clean field sheet + build features -> data/processed/
preprocess:
	$(PYTHON) -m src.preprocess.build_features

# Train, benchmark & save model bundle -> models/, results/
train:
	$(PYTHON) -m src.model.train

# Predict yield & freeze forecast -> results/predictions.csv + actual_harvest_input.csv
predict:
	$(PYTHON) -m src.model.predict

# Evaluate predictions against real harvested weights -> results/real_harvest_evaluation.csv
evaluate:
	$(PYTHON) -m src.evaluate.evaluate

# Produce diagnostic & evaluation figures -> reports/figures/
visualize:
	$(PYTHON) -m src.visualization.visualize

# Run all steps end-to-end
all: preprocess train predict evaluate visualize

.DEFAULT_GOAL := all
.PHONY: download preprocess train predict evaluate visualize all clean clean-results

clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +

clean-results:
	rm -rf data/interim/* data/processed/* models/* results/* reports/figures/*
