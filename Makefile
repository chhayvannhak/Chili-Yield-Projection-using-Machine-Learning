#---------------------------------------------------------------
# Damnak Troyoeung chili yield pipeline
# Windows without `make`: run the same commands with
#   .venv\Scripts\python.exe -m src.pipeline [step ...]
#---------------------------------------------------------------
PYTHON ?= python

# Re-download NASA POWER daily climate (overwrites data/raw cache)
download:
	$(PYTHON) -m src.data.download

# Clean field sheet + engineer block features -> data/processed/
preprocess:
	$(PYTHON) -m src.preprocess.build_features

# Benchmark, tune and save the two-stage model -> models/, results/
train:
	$(PYTHON) -m src.model.train

# Score all blocks + Engine A 7-day forecast -> results/
predict:
	$(PYTHON) -m src.model.predict

# Diagnostics figure -> reports/figures/
visualize:
	$(PYTHON) -m src.visualization.visualize

# Zone board + weekly Excel report -> reports/
report:
	$(PYTHON) -m src.report.board_report

# Run everything (default)
all: preprocess train predict visualize report

.DEFAULT_GOAL := all
.PHONY: download preprocess train predict visualize report all clean clean-results

#---------------------------------------------------------------
# Cleaning
#---------------------------------------------------------------
clean:
	find . -type d -name "__pycache__" -prune -exec rm -rf {} +

clean-results:
	rm -rf data/processed/* models/* results/* reports/figures/* reports/*.xlsx
