# macOS / Linux shortcuts. On Windows use the PowerShell scripts in scripts/.
PY := .venv/bin/python

.PHONY: setup test lint bench-selftest bench run-backend run-dashboard

setup:
	python3 -m venv .venv
	$(PY) -m pip install -e ".[dev]"
	$(PY) -m playwright install chromium
	cd dashboard && npm ci

test:
	$(PY) -m pytest

lint:
	$(PY) -m ruff check backend tests

bench-selftest:
	$(PY) -m backend.bench run --provider scripted

bench:
	$(PY) -m backend.bench run

run-backend:
	$(PY) -m backend

run-dashboard:
	cd dashboard && npm run dev
