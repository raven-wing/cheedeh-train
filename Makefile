# Load environment variables from .env file if it exists
-include .env
export

# Check required environment variable
ifndef CHEEDEH_DATA_DIR
$(error CHEEDEH_DATA_DIR is not set. Create .env file from .env.example and set CHEEDEH_DATA_DIR)
endif

RUN = MPLBACKEND=Agg uv run python
RUN_GUI = uv run python
PYTEST = uv run pytest

.PHONY: help install test check-labels explore evaluate experiment export all clean view view-suspicious dashboard debug-cv check-clustering

help:
	@echo "Available targets:"
	@echo "  install              Install dependencies with uv"
	@echo "  test                 Run unit tests with pytest"
	@echo "  check-labels         Find potentially mislabeled training samples"
	@echo "  debug-cv             Debug CV accuracy issues"
	@echo "  check-clustering     Check temporal clustering in training data"
	@echo "  explore              Explore data and generate plots"
	@echo "  view                 Interactive 3D gesture viewer (browse all samples)"
	@echo "  view-suspicious      Interactive 3D viewer showing only mislabeled samples"
	@echo "  dashboard            Streamlit UI (data review, evaluation, train & export)"
	@echo "  evaluate             Evaluate all classifiers on train/test split"
	@echo "  experiment           Run all experiments (hyperparams, features, channels, threshold)"
	@echo "  export               Export final model to ONNX"
	@echo "  all                  Full pipeline: explore -> evaluate -> experiment -> export"
	@echo "  clean                Remove generated files and caches"

install:
	uv sync

test:
	$(PYTEST) tests/ -v

check-labels:
	$(RUN) scripts/find_mislabeled.py

debug-cv:
	$(RUN) scripts/debug_cv.py

check-clustering:
	$(RUN) scripts/check_temporal_clustering.py

view:
	uv run streamlit run scripts/dashboard/app.py

view-suspicious:
	uv run streamlit run scripts/dashboard/app.py

dashboard:
	uv run streamlit run scripts/dashboard/app.py

explore:
	$(RUN) cheedeh_train/data.py

evaluate:
	$(RUN) scripts/evaluate.py

experiment:
	$(RUN) scripts/experiment_all.py

export:
	$(RUN) scripts/export_onnx.py

pipeline: explore evaluate experiment

all: pipeline export

clean:
	rm -rf .pytest_cache __pycache__ cheedeh_train/__pycache__ tests/__pycache__ scripts/__pycache__
	rm -f *.png *.onnx *.db
	find . -type d -name "*.egg-info" -exec rm -rf {} + 2>/dev/null || true
	find . -type f -name "*.pyc" -delete
