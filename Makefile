PY ?= python

.PHONY: install data check-data nightly run fast test lint sql clean

install:
	$(PY) -m pip install -e ".[dev]"

data:
	$(PY) scripts/download_data.py

check-data:
	$(PY) scripts/verify_data.py

# no download: fails if raw data is missing or changed
nightly: check-data
	$(PY) -m secom_spc.pipeline --fast

run: data
	$(PY) -m secom_spc.pipeline

fast: data
	$(PY) -m secom_spc.pipeline --fast

test:
	$(PY) -m pytest -q

sql:
	$(PY) scripts/run_sql.py

lint:
	ruff check src tests scripts
