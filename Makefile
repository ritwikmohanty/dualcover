PY ?= python3.12
VENV := .venv
BIN := $(VENV)/bin

.PHONY: setup inputs test lint demo ui api hooks

setup:
	$(PY) -m venv $(VENV)
	$(BIN)/pip install -q --upgrade pip
	$(BIN)/pip install -q -e ".[dev]"
	./scripts/install-hooks.sh

inputs:
	$(BIN)/python scripts/generate_inputs.py

test:
	$(BIN)/pytest

lint:
	$(BIN)/ruff check duco tests scripts app

demo:
	$(BIN)/duco run --inputs inputs --out outputs

ui:
	$(BIN)/streamlit run app/streamlit_app.py

api:
	$(BIN)/uvicorn duco.mock_insurers.app:app --port 8077

hooks:
	./scripts/install-hooks.sh
