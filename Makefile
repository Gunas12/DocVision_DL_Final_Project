.PHONY: setup test lint data data-docbank reproduce

setup:
	python -m venv .venv && . .venv/bin/activate && pip install -r requirements.txt pytest ruff

test:
	pytest -q

lint:
	ruff check src tests scripts

data:
	python scripts/download_data.py

data-docbank:
	python scripts/download_data.py --docbank-txt

# Available once user#4 adds scripts/reproduce.sh.
reproduce:
	bash scripts/reproduce.sh